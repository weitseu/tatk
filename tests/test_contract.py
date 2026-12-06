"""The input and output contract every indicator promises.

* Any length of input works. Rows without enough history are ``NaN``; nothing
  raises because the series is short (a new listing, a fresh download).
* A Series is read as the close. Close-only indicators accept it; indicators
  that need highs, lows or volume say so clearly.
* Bad parameters raise at once, with the parameter's name.
* The output index is the input index.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import tatk
from tatk import backtest, portfolio, research

CLOSE_ONLY = {
    "sma": tatk.sma,
    "ema": tatk.ema,
    "wma": tatk.wma,
    "macd": tatk.macd,
    "rsi": tatk.rsi,
    "roc": tatk.roc,
    "bollinger_bands": tatk.bollinger_bands,
    "realized_volatility": tatk.realized_volatility,
    "drawdown": tatk.drawdown,
}
NEEDS_BARS = {
    "adx": tatk.adx,
    "aroon": tatk.aroon,
    "stochastic": tatk.stochastic,
    "cci": tatk.cci,
    "williams_r": tatk.williams_r,
    "ultimate_oscillator": tatk.ultimate_oscillator,
    "mfi": tatk.mfi,
    "atr": tatk.atr,
    "obv": tatk.obv,
    "cmf": tatk.cmf,
    "ad_line": tatk.ad_line,
}


@pytest.mark.parametrize("n", [0, 1, 2, 5])
def test_short_input_never_raises(all_indicators, ohlcv, n):
    for name, fn in all_indicators.items():
        out = fn(ohlcv.iloc[:n])
        assert len(out) == n, name


def test_series_input_is_close(ohlcv):
    close = ohlcv["close"]
    for name, fn in CLOSE_ONLY.items():
        from_series = pd.DataFrame(fn(close))
        from_frame = pd.DataFrame(fn(ohlcv))
        pd.testing.assert_frame_equal(from_series, from_frame, obj=name)


def test_series_input_rejected_where_bars_needed(ohlcv):
    for name, fn in NEEDS_BARS.items():
        with pytest.raises(ValueError, match="missing required column"):
            fn(ohlcv["close"])
        assert name


@pytest.mark.parametrize("bad", [0, -3, 2.5, True, "14", None])
def test_bad_period_raises(ohlcv, bad):
    with pytest.raises((TypeError, ValueError), match="period"):
        tatk.rsi(ohlcv, bad)
    with pytest.raises((TypeError, ValueError), match="period"):
        tatk.atr(ohlcv, bad)
    with pytest.raises((TypeError, ValueError), match="period"):
        tatk.sma(ohlcv, bad)


def test_numpy_integer_period_is_accepted(ohlcv):
    pd.testing.assert_series_equal(tatk.rsi(ohlcv, np.int64(14)), tatk.rsi(ohlcv, 14))


def test_missing_bar_is_local(ohlcv):
    gappy = ohlcv.copy()
    gappy.iloc[150] = np.nan
    for name, fn in {**CLOSE_ONLY, **NEEDS_BARS}.items():
        out = pd.DataFrame(fn(gappy))
        # A gap may blank a window, but values return once the window has passed.
        assert out.iloc[-1].notna().all(), f"{name} never recovered from one missing bar"


@pytest.mark.parametrize(
    ("fn", "kwargs"),
    [
        (research.forward_return, {"horizon": 0}),
        (research.event_study, {"horizons": (0,)}),
        (research.event_study, {"min_spacing": 0}),
    ],
)
def test_research_parameter_validation(ohlcv, fn, kwargs):
    with pytest.raises(ValueError):
        if fn is research.event_study:
            fn(ohlcv["close"] > 100, ohlcv, **kwargs)
        else:
            fn(ohlcv, **kwargs)


def test_cv_parameter_validation():
    with pytest.raises(ValueError):
        list(research.purged_kfold(10, n_splits=1))
    with pytest.raises(ValueError):
        list(research.purged_kfold(3, n_splits=5))
    with pytest.raises(ValueError):
        list(research.purged_kfold(100, embargo=-1))
    with pytest.raises(ValueError):
        list(research.walk_forward_splits(100, 20, 10, gap=-1))
    with pytest.raises(TypeError):
        list(research.walk_forward_splits(100, 20.0, 10))


def test_backtest_parameter_validation(ohlcv):
    pos = pd.Series(1.0, index=ohlcv.index)
    with pytest.raises(ValueError):
        backtest.run_backtest(pos, ohlcv, lag=-1)
    with pytest.raises(ValueError):
        backtest.run_backtest(pos, ohlcv, cost=-0.001)
    weights = pd.DataFrame({"a": pos})
    prices = pd.DataFrame({"a": ohlcv["close"]})
    with pytest.raises(ValueError):
        portfolio.run_portfolio_backtest(weights, prices, slippage=-0.001)


def test_nan_entries_are_not_events():
    entries = pd.Series([np.nan, True, np.nan, np.nan])
    exits = pd.Series([np.nan, np.nan, True, np.nan])
    from tatk import signals

    pos = signals.positions_from_signals(entries, exits)
    assert pos.tolist() == [0.0, 1.0, 0.0, 0.0]
