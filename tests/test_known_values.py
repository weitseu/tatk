"""Hand-computed values on tiny inputs.

Each test states the arithmetic it checks, so a failure points at one formula.
The reference-implementation tests cover long random series; these cover the
first valid row, ties, flat and degenerate windows, and missing data.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import tatk
from tatk import backtest, research
from tatk.backtest import metrics

# StockCharts' RSI example: 15 closes give the first RSI(14).
RSI_CLOSES = [
    44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42,
    45.84, 46.08, 45.89, 46.03, 45.61, 46.28, 46.28,
]  # fmt: skip

# Five bars used for ATR and ADX by hand.
BARS = pd.DataFrame(
    {
        "high": [10.0, 11.0, 13.0, 11.0, 12.0],
        "low": [8.0, 9.0, 10.0, 9.0, 11.5],
        "close": [9.0, 10.5, 11.0, 10.0, 12.0],
    }
)


# --------------------------------------------------------------------------- #
# Wilder indicators
# --------------------------------------------------------------------------- #
def test_rsi_first_value_is_wilder_seeded():
    # Gains of the first 14 changes sum to 3.34, losses to 1.40.
    out = tatk.rsi(pd.Series(RSI_CLOSES), 14)
    assert out.iloc[:14].isna().all()
    assert out.iloc[14] == pytest.approx(100 - 100 / (1 + 3.34 / 1.40))  # 70.4641
    assert out.iloc[14] == pytest.approx(70.4641, abs=1e-4)


def test_rsi_second_value_uses_wilder_recursion():
    # Next close 46.00 is a loss of 0.28.
    out = tatk.rsi(pd.Series([*RSI_CLOSES, 46.00]), 14)
    avg_gain = (3.34 / 14 * 13 + 0.0) / 14
    avg_loss = (1.40 / 14 * 13 + 0.28) / 14
    assert out.iloc[15] == pytest.approx(100 - 100 / (1 + avg_gain / avg_loss))


def test_rsi_flat_is_50_and_gains_only_is_100():
    assert (tatk.rsi(pd.Series(np.full(30, 7.0)), 14).dropna() == 50.0).all()
    assert (tatk.rsi(pd.Series(np.arange(30.0)), 14).dropna() == 100.0).all()


def test_rsi_missing_close_masks_two_rows_and_resumes():
    close = pd.Series(np.linspace(100, 130, 40))
    close.iloc[25] = np.nan
    out = tatk.rsi(close, 14)
    assert out.iloc[25:27].isna().all()  # both changes touching row 25 are unknown
    assert out.iloc[27:].notna().all()


def test_atr_by_hand():
    # True ranges: 2, 2, 3, 2, 2. ATR(3) seeds with (2+2+3)/3 on row 2.
    out = tatk.atr(BARS, 3)
    assert out.iloc[:2].isna().all()
    assert out.iloc[2] == pytest.approx(7 / 3)
    assert out.iloc[3] == pytest.approx(20 / 9)  # (7/3 * 2 + 2) / 3
    assert out.iloc[4] == pytest.approx(58 / 27)  # (20/9 * 2 + 2) / 3


def test_adx_by_hand():
    # Rows 1-4: +DM = 1, 2, 0, 1; -DM = 0, 0, 1, 0; TR = 2, 3, 2, 2.
    # Wilder(2) seeds on row 2: ATR 2.5, +DM 1.5, -DM 0  -> +DI 60, DX 100.
    # Row 3: ATR 2.25, +DM 0.75, -DM 0.5 -> DX = 0.25 / 1.25 = 20.
    # Row 4: +DM 0.875, -DM 0.25 -> DX = 0.625 / 1.125 = 55.56.
    out = tatk.adx(BARS, 2)
    assert out["plus_di"].iloc[:2].isna().all()
    assert out["plus_di"].iloc[2] == pytest.approx(60.0)
    assert out["minus_di"].iloc[2] == pytest.approx(0.0)
    assert out["plus_di"].iloc[3] == pytest.approx(100 * 0.75 / 2.25)
    assert out["adx"].iloc[:3].isna().all()  # first ADX on row 2n - 1 = 3
    assert out["adx"].iloc[3] == pytest.approx((100 + 20) / 2)
    assert out["adx"].iloc[4] == pytest.approx(60 + (100 * 0.625 / 1.125 - 60) / 2)


def test_adx_no_movement_gives_zero_dx():
    flat = pd.DataFrame({"high": [10.0] * 8, "low": [9.0] * 8, "close": [9.5] * 8})
    out = tatk.adx(flat, 2)
    assert (out["adx"].dropna() == 0.0).all()


# --------------------------------------------------------------------------- #
# Other indicators
# --------------------------------------------------------------------------- #
def test_aroon_tie_counts_most_recent_bar():
    df = pd.DataFrame({"high": [1.0, 3.0, 2.0, 3.0, 1.0], "low": [0.0] * 5})
    up = tatk.aroon(df, 3)["aroon_up"]
    assert up.iloc[3] == pytest.approx(100.0)  # high of 3 retested today
    assert up.iloc[4] == pytest.approx(100 * 2 / 3)  # one bar ago


def test_mfi_and_uo_first_valid_rows(ohlcv):
    assert tatk.mfi(ohlcv, 5).first_valid_index() == ohlcv.index[5]
    uo = tatk.ultimate_oscillator(ohlcv, periods=(2, 3, 4))
    assert uo.first_valid_index() == ohlcv.index[4]


def test_mfi_no_flow_is_50():
    df = pd.DataFrame({"high": [2.0] * 6, "low": [1.0] * 6, "close": [1.5] * 6,
                       "volume": [100.0] * 6})  # fmt: skip
    assert (tatk.mfi(df, 3).dropna() == 50.0).all()


def test_bollinger_flat_window():
    bb = tatk.bollinger_bands(pd.Series(np.full(25, 0.1)), 20)
    last = bb.iloc[-1]
    assert last["upper"] == last["middle"] == last["lower"] == pytest.approx(0.1)
    assert last["bandwidth"] == 0.0
    assert np.isnan(last["percent_b"])


def test_realized_volatility_by_hand():
    out = tatk.realized_volatility(pd.Series([100.0, 110.0, 99.0]), period=2)
    expected = math.sqrt(252 / 2 * (math.log(1.1) ** 2 + math.log(0.9) ** 2))
    assert out.iloc[:2].isna().all()
    assert out.iloc[2] == pytest.approx(expected)


def test_drawdown_by_hand():
    close = pd.Series([100.0, 120.0, 90.0, 130.0, 117.0])
    np.testing.assert_allclose(tatk.drawdown(close, window=None), [0, 0, -0.25, 0, -0.1])
    # A 2-bar window has forgotten the 120 peak by the time 95 prints.
    recovering = pd.Series([100.0, 120.0, 90.0, 95.0])
    np.testing.assert_allclose(tatk.drawdown(recovering, window=None)[3], 95 / 120 - 1)
    np.testing.assert_allclose(tatk.drawdown(recovering, window=2), [0, 0, -0.25, 0])


def test_ema_missing_value_resumes():
    s = pd.Series([1.0, 2.0, np.nan, 4.0, 5.0])
    out = tatk.ema(s, 2)
    a = 2 / 3
    v1 = 1 + a * (2 - 1)
    v3 = v1 + a * (4 - v1)
    assert np.isnan(out.iloc[0]) and np.isnan(out.iloc[2])
    assert out.iloc[1] == pytest.approx(v1)
    assert out.iloc[3] == pytest.approx(v3)


# --------------------------------------------------------------------------- #
# Labels and event study
# --------------------------------------------------------------------------- #
def test_forward_return_methods():
    s = pd.Series([2.0, 3.0, -1.0, 4.0])
    np.testing.assert_allclose(
        research.forward_return(s, 1, method="diff"), [1.0, -4.0, 5.0, np.nan]
    )
    simple = research.forward_return(s, 1, method="simple")
    assert simple.iloc[0] == pytest.approx(0.5)
    assert simple.iloc[1] == pytest.approx(-1 / 3 - 1)  # future may be <= 0
    assert np.isnan(simple.iloc[2])  # base price <= 0
    log = research.forward_return(s, 1, method="log")
    assert log.iloc[0] == pytest.approx(math.log(1.5))
    assert np.isnan(log.iloc[1]) and np.isnan(log.iloc[2])


def test_event_study_quantiles_and_hit_rate():
    # Events on rows 0, 2, 4, 6 with 1-bar simple returns 0.1, -0.2, 0.3, 0.0.
    close = pd.Series([1.0, 1.1, 1.0, 0.8, 1.0, 1.3, 1.0, 1.0, 1.0])
    sig = pd.Series([i in (0, 2, 4, 6) for i in range(9)])
    es = research.event_study(sig, close, horizons=(1,), quantiles=(0.0, 0.5, 1.0))
    row = es.loc[1]
    assert row["n"] == 4
    assert row["mean"] == pytest.approx(0.05)
    assert row["p0"] == pytest.approx(-0.2) and row["p100"] == pytest.approx(0.3)
    assert row["p50"] == pytest.approx(0.05)  # midpoint of 0.0 and 0.1
    assert row["hit_rate"] == pytest.approx(0.5)


def test_event_study_declustering_keeps_first_of_each_run():
    close = pd.Series(np.linspace(100, 120, 30))
    sig = pd.Series([False] * 30)
    sig.iloc[[3, 4, 5, 6, 20, 21]] = True
    assert research.event_study(sig, close, horizons=(1,)).loc[1, "n"] == 6
    spaced = research.event_study(sig, close, horizons=(1,), min_spacing=5)
    assert spaced.loc[1, "n"] == 2  # rows 3 and 20


def test_event_study_missing_signal_leaves_baseline():
    close = pd.Series([1.0, 2.0, 1.0, 2.0, 1.0, 2.0])
    sig = pd.Series([np.nan, np.nan, 1.0, 0.0, 0.0, 0.0])
    es = research.event_study(sig, close, horizons=(1,))
    # Eligible rows 2-4 have returns +1, -0.5, +1.
    assert es.loc[1, "baseline"] == pytest.approx(0.5)
    assert es.loc[1, "baseline_hit_rate"] == pytest.approx(2 / 3)


def test_event_study_hac_equals_iid_at_horizon_one():
    rng = np.random.default_rng(1)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300))))
    sig = pd.Series(rng.random(300) < 0.3)
    a = research.event_study(sig, close, horizons=(1,), hac=True).loc[1, "sem"]
    b = research.event_study(sig, close, horizons=(1,), hac=False).loc[1, "sem"]
    assert a == pytest.approx(b)


def test_event_study_hac_band_covers_under_the_null():
    # Driftless log random walk with a persistent on/off signal: the true mean
    # 20-bar log return after an event is 0. Overlap makes the i.i.d. band far
    # too narrow; the HAC band should cover 0 close to 95% of the time.
    rng = np.random.default_rng(0)
    n_sims, n, h = 150, 1500, 20
    covered = {True: 0, False: 0}
    for _ in range(n_sims):
        close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))))
        sig = pd.Series(np.cumsum(rng.random(n) < 1 / 30) % 2 == 1)
        for hac in (True, False):
            row = research.event_study(sig, close, (h,), method="log", hac=hac).loc[h]
            covered[hac] += bool(row["ci_low"] <= 0 <= row["ci_high"])
    assert covered[True] / n_sims > 0.85
    assert covered[False] / n_sims < 0.6


# --------------------------------------------------------------------------- #
# Performance metrics
# --------------------------------------------------------------------------- #
def test_sortino_uses_all_periods():
    r = pd.Series([0.1, -0.05, 0.02, -0.01])
    tdd = math.sqrt((0.05**2 + 0.01**2) / 4)
    assert metrics.sortino_ratio(r) == pytest.approx(0.015 / tdd * math.sqrt(252))
    assert metrics.sortino_ratio(pd.Series([0.01, 0.02])) == math.inf
    assert math.isnan(metrics.sortino_ratio(pd.Series([0.0, 0.0])))


def test_max_drawdown_counts_initial_wealth_and_ruin():
    assert metrics.max_drawdown(pd.Series([-0.2, 0.1])) == pytest.approx(-0.2)
    assert metrics.max_drawdown(pd.Series([0.1, -1.5, 0.5])) == -1.0
    assert metrics.max_drawdown(pd.Series([0.1, 0.2])) == 0.0


def test_dsr_with_one_trial_equals_psr():
    r = pd.Series(np.random.default_rng(2).normal(0.001, 0.01, 500))
    psr = metrics.probabilistic_sharpe_ratio(r)
    assert metrics.deflated_sharpe_ratio(r, n_trials=1, sr_trials_std=0.5) == psr
    assert metrics.deflated_sharpe_ratio(r, n_trials=10, sr_trials_std=0.0) == psr
    assert metrics.deflated_sharpe_ratio(r, n_trials=10, sr_trials_std=0.5) < psr
    with pytest.raises(ValueError):
        metrics.deflated_sharpe_ratio(r, n_trials=0, sr_trials_std=0.5)
    with pytest.raises(ValueError):
        metrics.deflated_sharpe_ratio(r, n_trials=5, sr_trials_std=-1.0)


def test_psr_risk_free_shifts_returns():
    r = pd.Series(np.random.default_rng(3).normal(0.001, 0.01, 500))
    with_rf = metrics.probabilistic_sharpe_ratio(r, risk_free=0.0252)
    shifted = metrics.probabilistic_sharpe_ratio(r - 0.0252 / 252)
    assert with_rf == pytest.approx(shifted)


def test_backtest_stops_after_ruin():
    close = pd.Series([100.0, 100.0, 40.0, 80.0, 160.0])
    res = backtest.run_backtest(pd.Series(2.0, index=close.index), returns=close.pct_change())
    # Held from row 1 at 2x; row 2 loses 120% -> equity 0, then nothing.
    assert res.equity_curve.iloc[2] == 0.0
    assert (res.equity_curve.iloc[2:] == 0.0).all()
    assert (res.returns.iloc[3:] == 0.0).all()
    assert (res.positions.iloc[3:] == 0.0).all()
