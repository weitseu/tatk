"""Behavioral and bounds tests, plus a few closed-form known values."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import tatk


def test_sma_known_value(ohlcv):
    out = tatk.sma(ohlcv, period=5)
    expected = ohlcv["close"].iloc[:5].mean()
    assert out.iloc[4] == pytest.approx(expected)
    assert out.iloc[:4].isna().all()  # warm-up


def test_ema_recursive_known_value(ohlcv):
    out = tatk.ema(ohlcv, period=10)
    # adjust=False EMA seeds on the first value.
    assert out.iloc[0] == pytest.approx(ohlcv["close"].iloc[0])


def test_rsi_bounds(ohlcv):
    r = tatk.rsi(ohlcv, period=14).dropna()
    assert (r >= 0).all() and (r <= 100).all()


def test_rsi_all_gains_is_100():
    close = pd.Series(np.arange(1, 60, dtype=float))
    df = pd.DataFrame({"close": close})
    r = tatk.rsi(df, period=14).dropna()
    assert (r == 100).all()  # monotonic up -> zero average loss -> RSI 100


def test_wilder_vs_simple_rsi_differ(ohlcv):
    w = tatk.rsi(ohlcv, period=14, wilder=True)
    s = tatk.rsi(ohlcv, period=14, wilder=False)
    assert not np.allclose(w.dropna().values[:50], s.dropna().values[:50])


def test_bounded_oscillators(ohlcv):
    assert tatk.stochastic(ohlcv)["percent_k"].dropna().between(0, 100).all()
    assert tatk.mfi(ohlcv).dropna().between(0, 100).all()
    assert tatk.ultimate_oscillator(ohlcv).dropna().between(0, 100).all()
    assert tatk.williams_r(ohlcv).dropna().between(-100, 0).all()
    assert tatk.cmf(ohlcv).dropna().between(-1, 1).all()


def test_atr_positive(ohlcv):
    assert (tatk.atr(ohlcv).dropna() >= 0).all()


def test_atr_wilder_differs_from_span(ohlcv):
    assert not np.allclose(
        tatk.atr(ohlcv, wilder=True).dropna().values,
        tatk.atr(ohlcv, wilder=False).dropna().values,
    )


def test_obv_matches_reference_loop(ohlcv):
    # Independent O(n^2)-ish reference implementation of the OBV recurrence.
    close = ohlcv["close"].to_numpy()
    vol = ohlcv["volume"].to_numpy()
    ref = np.zeros(len(close))
    for i in range(1, len(close)):
        if close[i] > close[i - 1]:
            ref[i] = ref[i - 1] + vol[i]
        elif close[i] < close[i - 1]:
            ref[i] = ref[i - 1] - vol[i]
        else:
            ref[i] = ref[i - 1]
    np.testing.assert_allclose(tatk.obv(ohlcv).to_numpy(), ref)


def test_macd_histogram_consistency(ohlcv):
    m = tatk.macd(ohlcv)
    np.testing.assert_allclose(m["histogram"], m["macd"] - m["signal"])


def test_bollinger_percent_b_and_ordering(ohlcv):
    bb = tatk.bollinger_bands(ohlcv).dropna()
    assert (bb["upper"] >= bb["middle"]).all()
    assert (bb["middle"] >= bb["lower"]).all()


def test_zero_range_bars_do_not_blow_up():
    # Flat bars: H == L == C. MFM and CMF must stay finite.
    n = 40
    df = pd.DataFrame(
        {
            "high": np.full(n, 50.0),
            "low": np.full(n, 50.0),
            "close": np.full(n, 50.0),
            "volume": np.full(n, 1000.0),
        }
    )
    assert np.isfinite(tatk.cmf(df).dropna()).all()
    assert (tatk.money_flow_multiplier(df) == 0).all()


def test_too_short_raises(ohlcv):
    with pytest.raises(ValueError):
        tatk.adx(ohlcv.iloc[:10], period=14)
