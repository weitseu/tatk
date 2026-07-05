"""Backtester and metrics tests.

The centerpiece is the no-look-ahead check: a strategy that positions itself by
the *current* bar's return must NOT capture that return under the default lag,
because it could not have traded on it in time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import tatk
from tatk import backtest
from tatk.backtest import metrics


@pytest.fixture
def price_df():
    rng = np.random.default_rng(11)
    r = rng.normal(0.0004, 0.01, 500)
    close = 100 * np.exp(np.cumsum(r))
    idx = pd.date_range("2020-01-01", periods=500, freq="B")
    return pd.DataFrame({"close": close}, index=idx)


# --------------------------------------------------------------------------- #
# Engine correctness
# --------------------------------------------------------------------------- #
def test_buy_and_hold_matches_asset(price_df):
    pos = pd.Series(1.0, index=price_df.index)
    res = backtest.run_backtest(pos, price_df, cost=0.0)
    asset_total = price_df["close"].iloc[-1] / price_df["close"].iloc[0] - 1
    # Held from bar 1 onward (lag=1); first bar's return is missed -> ~equal.
    assert res.summary()["total_return"] == pytest.approx(asset_total, rel=0.02)


def test_no_lookahead_default_lag(price_df):
    asset_ret = price_df["close"].pct_change()
    # "Cheating" position: know today's return sign today.
    perfect = np.sign(asset_ret).fillna(0.0)

    honest = backtest.run_backtest(perfect, price_df, lag=1)   # can't trade in time
    cheat = backtest.run_backtest(perfect, price_df, lag=0)    # look-ahead

    # With look-ahead the strategy captures |returns| every bar -> huge Sharpe.
    assert cheat.summary()["sharpe"] > honest.summary()["sharpe"] + 5
    assert cheat.summary()["total_return"] > honest.summary()["total_return"]


def test_costs_reduce_returns(price_df):
    rng = np.random.default_rng(2)
    pos = pd.Series(rng.integers(0, 2, len(price_df)).astype(float), index=price_df.index)
    free = backtest.run_backtest(pos, price_df, cost=0.0)
    charged = backtest.run_backtest(pos, price_df, cost=0.001)
    assert charged.summary()["total_return"] < free.summary()["total_return"]
    assert (charged.costs >= 0).all()


def test_constant_position_has_zero_turnover_after_entry(price_df):
    pos = pd.Series(1.0, index=price_df.index)
    res = backtest.run_backtest(pos, price_df)
    # Only the initial entry creates turnover.
    assert res.turnover.iloc[2:].sum() == pytest.approx(0.0)


def test_flat_position_is_flat(price_df):
    pos = pd.Series(0.0, index=price_df.index)
    res = backtest.run_backtest(pos, price_df, cost=0.01)
    assert res.returns.abs().sum() == 0.0
    assert res.equity_curve.iloc[-1] == pytest.approx(1.0)


def test_result_index_aligned(price_df):
    pos = pd.Series(1.0, index=price_df.index)
    res = backtest.run_backtest(pos, price_df)
    assert res.returns.index.equals(price_df.index)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def test_max_drawdown_known():
    # +100% then -50% -> equity 1 -> 2 -> 1; max drawdown = -50%.
    r = pd.Series([1.0, -0.5])
    assert metrics.max_drawdown(r) == pytest.approx(-0.5)


def test_sharpe_zero_for_constant_returns():
    r = pd.Series([0.001] * 100)
    assert np.isnan(metrics.sharpe_ratio(r)) or metrics.sharpe_ratio(r) == 0 or np.isinf(
        metrics.sharpe_ratio(r)
    )


def test_sharpe_sign_tracks_mean():
    rng = np.random.default_rng(5)
    up = pd.Series(rng.normal(0.001, 0.005, 500))
    down = pd.Series(rng.normal(-0.001, 0.005, 500))
    assert metrics.sharpe_ratio(up) > 0
    assert metrics.sharpe_ratio(down) < 0


def test_psr_between_0_and_1_and_monotonic():
    rng = np.random.default_rng(6)
    weak = pd.Series(rng.normal(0.0002, 0.01, 300))
    strong = pd.Series(rng.normal(0.002, 0.01, 300))
    for s in (weak, strong):
        p = metrics.probabilistic_sharpe_ratio(s)
        assert 0.0 <= p <= 1.0
    assert metrics.probabilistic_sharpe_ratio(strong) > metrics.probabilistic_sharpe_ratio(weak)


def test_deflated_sharpe_below_psr_under_multiple_trials():
    rng = np.random.default_rng(7)
    r = pd.Series(rng.normal(0.001, 0.01, 400))
    psr = metrics.probabilistic_sharpe_ratio(r)
    dsr = metrics.deflated_sharpe_ratio(r, n_trials=50, sr_trials_std=0.5)
    assert dsr <= psr  # deflation can only lower confidence


def test_norm_ppf_roundtrip():
    from tatk.backtest.metrics import _norm_cdf, _norm_ppf

    for p in (0.01, 0.25, 0.5, 0.75, 0.99):
        assert _norm_cdf(_norm_ppf(p)) == pytest.approx(p, abs=1e-6)


# --------------------------------------------------------------------------- #
# Integration with indicators
# --------------------------------------------------------------------------- #
def test_end_to_end_rsi_strategy(ohlcv):
    rsi = tatk.rsi(ohlcv, 14)
    positions = (rsi < 30).astype(float)
    res = backtest.run_backtest(positions, ohlcv, cost=0.0005)
    s = res.summary()
    assert set(["sharpe", "max_drawdown", "psr", "exposure"]).issubset(s)
    assert 0.0 <= s["exposure"] <= 1.0
