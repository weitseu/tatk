"""Portfolio construction, multi-asset backtest, and PBO tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tatk import portfolio


@pytest.fixture
def returns_panel():
    rng = np.random.default_rng(19)
    idx = pd.date_range("2020-01-01", periods=400, freq="B")
    cols = ["A", "B", "C", "D"]
    data = rng.normal(0.0004, 0.012, size=(400, 4))
    return pd.DataFrame(data, index=idx, columns=cols)


# --------------------------------------------------------------------------- #
# Construction
# --------------------------------------------------------------------------- #
def test_equal_weight_sums_to_one():
    sel = pd.DataFrame({"A": [True, False], "B": [True, True], "C": [False, True]})
    w = portfolio.equal_weight(sel)
    assert np.allclose(w.sum(axis=1), [1.0, 1.0])
    assert w.iloc[0].tolist() == [0.5, 0.5, 0.0]


def test_equal_weight_empty_row_is_cash():
    sel = pd.DataFrame({"A": [False], "B": [False]})
    assert portfolio.equal_weight(sel).sum(axis=1).iloc[0] == 0.0


def test_top_n_selects_highest():
    score = pd.DataFrame({"A": [1.0], "B": [3.0], "C": [2.0], "D": [np.nan]})
    sel = portfolio.top_n(score, 2)
    assert sel.iloc[0].tolist() == [False, True, True, False]


def test_long_short_is_dollar_neutral():
    rng = np.random.default_rng(3)
    score = pd.DataFrame(rng.normal(size=(10, 10)))
    w = portfolio.long_short_from_score(score, quantile=0.3)
    assert np.allclose(w.sum(axis=1), 0.0, atol=1e-9)          # net neutral
    assert np.allclose(w.abs().sum(axis=1), 2.0, atol=1e-9)    # gross = 2


def test_inverse_volatility_favors_low_vol():
    idx = pd.date_range("2020-01-01", periods=60, freq="B")
    rng = np.random.default_rng(5)
    calm = rng.normal(0, 0.002, 60)
    wild = rng.normal(0, 0.02, 60)
    rets = pd.DataFrame({"calm": calm, "wild": wild}, index=idx)
    w = portfolio.inverse_volatility(rets, lookback=20).iloc[20:]  # skip warm-up
    assert (w["calm"] > w["wild"]).all()


def test_normalize_weights_gross():
    w = pd.DataFrame({"A": [2.0], "B": [-2.0]})
    out = portfolio.normalize_weights(w, gross=1.0)
    assert out.abs().sum(axis=1).iloc[0] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# Portfolio backtest
# --------------------------------------------------------------------------- #
def test_equal_weight_identical_assets_matches_single(returns_panel):
    rp = returns_panel.copy()
    rp["B"] = rp["A"]  # two identical assets
    weights = pd.DataFrame(
        {"A": 0.5, "B": 0.5}, index=rp.index
    )
    res = portfolio.run_portfolio_backtest(weights, returns=rp[["A", "B"]])
    # Portfolio of two identical assets earns that asset's return each bar; only
    # the first bar is zero (no weight held yet under the one-bar lag).
    expected = rp["A"].copy()
    expected.iloc[0] = 0.0
    np.testing.assert_allclose(res.returns.to_numpy(), expected.to_numpy(), atol=1e-12)


def test_portfolio_costs_reduce_returns(returns_panel):
    rng = np.random.default_rng(7)
    w = pd.DataFrame(
        rng.integers(0, 2, returns_panel.shape).astype(float),
        index=returns_panel.index,
        columns=returns_panel.columns,
    )
    free = portfolio.run_portfolio_backtest(w, returns=returns_panel, cost=0.0)
    charged = portfolio.run_portfolio_backtest(w, returns=returns_panel, cost=0.001)
    assert charged.summary()["total_return"] < free.summary()["total_return"]


def test_portfolio_no_lookahead(returns_panel):
    w = pd.DataFrame(0.25, index=returns_panel.index, columns=returns_panel.columns)
    res = portfolio.run_portfolio_backtest(w, returns=returns_panel)
    # First bar has no held weights (lagged) -> zero return.
    assert res.returns.iloc[0] == 0.0


def test_contributions_sum_to_gross(returns_panel):
    w = pd.DataFrame(0.25, index=returns_panel.index, columns=returns_panel.columns)
    res = portfolio.run_portfolio_backtest(w, returns=returns_panel)
    np.testing.assert_allclose(
        res.asset_contributions.sum(axis=1).to_numpy(),
        res.gross_returns.to_numpy(),
        atol=1e-12,
    )


# --------------------------------------------------------------------------- #
# PBO / CSCV
# --------------------------------------------------------------------------- #
def test_pbo_bounds_and_shape():
    rng = np.random.default_rng(0)
    m = pd.DataFrame(rng.normal(size=(500, 8)))
    res = portfolio.probability_of_backtest_overfitting(m, n_splits=8)
    assert 0.0 <= res.pbo <= 1.0
    assert res.n_combinations == 70  # C(8, 4)
    assert res.logits.size == 70


def test_pbo_high_for_pure_noise():
    # All strategies are noise -> selecting the IS-best has no OOS skill ->
    # PBO should be substantial (~0.5).
    rng = np.random.default_rng(1)
    m = pd.DataFrame(rng.normal(0, 0.01, size=(1000, 12)))
    res = portfolio.probability_of_backtest_overfitting(m, n_splits=10)
    assert res.pbo > 0.3


def test_pbo_low_when_one_strategy_truly_dominates():
    # One strategy has a real, persistent edge; the rest are noise. The IS winner
    # is (almost always) the real one, which also wins OOS -> low PBO.
    rng = np.random.default_rng(2)
    noise = rng.normal(0, 0.01, size=(1000, 11))
    winner = rng.normal(0.004, 0.01, size=(1000, 1))  # high Sharpe, persistent
    m = pd.DataFrame(np.hstack([noise, winner]))
    res = portfolio.probability_of_backtest_overfitting(m, n_splits=10)
    assert res.pbo < 0.1


def test_pbo_requires_even_splits():
    m = pd.DataFrame(np.zeros((100, 3)))
    with pytest.raises(ValueError):
        portfolio.probability_of_backtest_overfitting(m, n_splits=7)


def test_union_calendar_keeps_monday_equity_return():
    # Crypto trades on the weekend, the equity does not. The equity's Monday
    # return must be measured from Friday, not lost to the weekend gap.
    idx = pd.date_range("2024-01-05", "2024-01-08", freq="D")  # Fri, Sat, Sun, Mon
    prices = pd.DataFrame(
        {"spy": [100.0, np.nan, np.nan, 110.0], "btc": [50.0, 51.0, 52.0, 53.0]}, index=idx
    )
    weights = pd.DataFrame({"spy": 1.0, "btc": 0.0}, index=idx)
    res = portfolio.run_portfolio_backtest(weights, prices)
    assert res.returns.loc["2024-01-08"] == pytest.approx(0.10)
