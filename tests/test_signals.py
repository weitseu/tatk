"""Signal-layer tests.

Centerpieces: divergence and multi-timeframe must be point-in-time. We assert it
the same way as for indicators -- appending future bars must not change any past
signal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import tatk
from tatk import signals


# --------------------------------------------------------------------------- #
# Crossovers
# --------------------------------------------------------------------------- #
def test_crossover_known():
    a = pd.Series([1.0, 2.0, 3.0, 2.0, 1.0])
    b = pd.Series([2.0, 2.0, 2.0, 2.0, 2.0])
    up = signals.crossover(a, b)
    down = signals.crossunder(a, b)
    assert up.tolist() == [False, False, True, False, False]   # 2->3 crosses above 2
    assert down.tolist() == [False, False, False, False, True]  # 2->1 crosses below 2


def test_crossover_scalar_level():
    s = pd.Series([28.0, 32.0, 35.0])
    assert signals.cross_above_level(s, 30).tolist() == [False, True, False]


def test_crossover_signal_values():
    a = pd.Series([1.0, 3.0, 1.0])
    b = pd.Series([2.0, 2.0, 2.0])
    assert signals.crossover_signal(a, b).tolist() == [0, 1, -1]


def test_crossover_no_signal_during_warmup():
    a = pd.Series([np.nan, np.nan, 3.0, 4.0])
    b = pd.Series([2.0, 2.0, 2.0, 2.0])
    assert not signals.crossover(a, b).iloc[:2].any()


# --------------------------------------------------------------------------- #
# Threshold / combinators
# --------------------------------------------------------------------------- #
def test_regime_and_combinators():
    s = pd.Series([10.0, 30.0, 40.0])
    trend = signals.regime(s, 25, ">")
    assert trend.tolist() == [False, True, True]
    other = pd.Series([True, False, True])
    assert signals.all_of(trend, other).tolist() == [False, False, True]
    assert signals.any_of(trend, other).tolist() == [True, True, True]


def test_rising_falling():
    s = pd.Series([1.0, 2.0, 2.0, 1.0])
    assert signals.rising(s).tolist() == [False, True, False, False]
    assert signals.falling(s).tolist() == [False, False, False, True]


# --------------------------------------------------------------------------- #
# State: entries/exits -> positions
# --------------------------------------------------------------------------- #
def test_positions_hold_between_entry_and_exit():
    idx = range(6)
    entries = pd.Series([True, False, False, False, False, False], index=idx)
    exits = pd.Series([False, False, False, True, False, False], index=idx)
    pos = signals.positions_from_signals(entries, exits)
    assert pos.tolist() == [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]


def test_positions_long_short():
    idx = range(6)
    entries = pd.Series([True, False, False, False, False, False], index=idx)
    exits = pd.Series([False, False, True, False, False, False], index=idx)
    short_entries = pd.Series([False, False, False, True, False, False], index=idx)
    short_exits = pd.Series([False, False, False, False, False, True], index=idx)
    pos = signals.positions_from_signals(entries, exits, short_entries, short_exits)
    assert pos.tolist() == [1.0, 1.0, 0.0, -1.0, -1.0, 0.0]


def test_entry_wins_over_exit_same_bar():
    idx = range(3)
    both = pd.Series([True, False, False], index=idx)
    pos = signals.positions_from_signals(both, both)  # entry & exit on bar 0
    assert pos.iloc[0] == 1.0


# --------------------------------------------------------------------------- #
# Divergence (point-in-time)
# --------------------------------------------------------------------------- #
def _divergence_case():
    # Price: two troughs, the second a LOWER low. Oscillator: second trough a
    # HIGHER low -> a regular bullish divergence.
    n = 80
    close = np.concatenate([
        np.linspace(100, 90, 20),   # down to first trough ~90 at idx 19
        np.linspace(90, 100, 15),   # up
        np.linspace(100, 85, 15),   # down to lower trough ~85 at idx 49
        np.linspace(85, 105, 30),   # recover
    ])[:n]
    df = tatk.normalize_ohlcv(
        pd.DataFrame(
            {
                "high": close + 1,
                "low": close - 1,
                "close": close,
                "volume": np.full(n, 1e6),
            },
            index=pd.date_range("2022-01-03", periods=n, freq="B"),
        )
    )
    # Oscillator engineered with a higher low at the second price trough.
    osc = pd.Series(np.linspace(30, 45, n), index=df.index)
    return df, osc


def test_divergence_detects_bullish():
    df, osc = _divergence_case()
    div = signals.divergence(df, osc, left=4, right=4)
    assert div["bullish"].any()


def test_divergence_is_point_in_time():
    df, osc = _divergence_case()
    full = signals.divergence(df, osc, left=4, right=4)
    cut = 60
    part = signals.divergence(df.iloc[:cut], osc.iloc[:cut], left=4, right=4)
    pd.testing.assert_frame_equal(part, full.iloc[:cut])


def test_pivot_confirmation_is_delayed():
    df, osc = _divergence_case()
    right = 4
    piv = signals.pivots(df["low"], left=4, right=right, kind="low")
    # A pivot flag must sit at least `right` bars after the actual minimum.
    first_flag = piv.to_numpy().argmax()
    true_min = df["low"].to_numpy()[: first_flag + 1].argmin()
    assert first_flag - true_min == right


# --------------------------------------------------------------------------- #
# Multi-timeframe (no look-ahead across timeframes)
# --------------------------------------------------------------------------- #
def test_multi_timeframe_alignment_and_length(ohlcv):
    wk_rsi = signals.multi_timeframe(ohlcv, "W", tatk.rsi, period=14)
    assert len(wk_rsi) == len(ohlcv)
    assert wk_rsi.index.equals(ohlcv.index)


def test_multi_timeframe_no_lookahead(ohlcv):
    full = signals.multi_timeframe(ohlcv, "W", tatk.rsi, period=14)
    cut = 150
    part = signals.multi_timeframe(ohlcv.iloc[:cut], "W", tatk.rsi, period=14)
    # Overlap must match: HTF values may only use weeks closed by each base bar.
    pd.testing.assert_series_equal(part.iloc[:cut], full.iloc[:cut], check_names=False)


def test_resample_ohlcv_right_labeled(ohlcv):
    wk = signals.resample_ohlcv(ohlcv, "W")
    assert set(["open", "high", "low", "close", "volume"]).issubset(wk.columns)
    # Weekly high must be >= the max daily close within coverage.
    assert wk["high"].max() >= ohlcv["close"].max()


# --------------------------------------------------------------------------- #
# Universe (multi-asset)
# --------------------------------------------------------------------------- #
def test_map_indicator_and_rank(ohlcv):
    panel = {"A": ohlcv, "B": ohlcv * 1.01}
    matrix = signals.map_indicator(panel, tatk.rsi, period=14)
    assert list(matrix.columns) == ["A", "B"]
    ranks = signals.cross_sectional_rank(matrix)
    assert ranks.dropna().le(1.0).all().all()
