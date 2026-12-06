"""Trend indicators: moving averages, ADX/DMI, Aroon.

All functions take a normalized OHLCV frame (lower-case columns), or a Series read
as the close, and return a Series or DataFrame on the input index. Rows without
enough history are ``NaN``; a short input never raises.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from tatk.core.smoothing import ema as _ema
from tatk.core.smoothing import safe_divide, true_range, wilder_ema
from tatk.core.smoothing import sma as _sma
from tatk.core.smoothing import wma as _wma
from tatk.core.validation import Frame, as_frame, as_series, check_period, require_columns

__all__ = ["sma", "ema", "wma", "adx", "aroon"]


def sma(df: Frame, period: int = 20, column: str = "close") -> pd.Series:
    """Simple Moving Average.

    Interpretation: price above the SMA suggests an uptrend; below, a downtrend.
    """
    return _sma(as_series(df, column), period).rename(f"sma_{period}")


def ema(df: Frame, period: int = 12, column: str = "close") -> pd.Series:
    """Exponential Moving Average, ``alpha = 2 / (period + 1)`` (recursive).

    Seeded on the first value; the first ``period - 1`` rows are ``NaN``.
    """
    return _ema(as_series(df, column), period).rename(f"ema_{period}")


def wma(df: Frame, period: int = 20, column: str = "close") -> pd.Series:
    """Linearly Weighted Moving Average (recent bars weighted most)."""
    return _wma(as_series(df, column), period).rename(f"wma_{period}")


def adx(df: Frame, period: int = 14) -> pd.DataFrame:
    """Average Directional Index and Directional Movement (+DI / -DI).

    Wilder's definition (1978): directional movement and true range start on the
    second bar, where a prior bar exists; each is smoothed with Wilder's RMA,
    seeded with the average of its first ``period`` values. +DI and -DI are first
    available on row ``period``; ADX, a Wilder average of DX, on row
    ``2 * period - 1``. DX is 0 when both DI are 0 (no directional movement).

    Returns columns ``plus_di``, ``minus_di``, ``adx``. ``adx > 25`` typically
    indicates a strong trend; the sign of ``plus_di - minus_di`` gives direction.
    """
    period = check_period(period)
    frame = as_frame(df)
    require_columns(frame, ["high", "low", "close"])

    high = as_series(frame, "high")
    low = as_series(frame, "low")
    close = as_series(frame, "close")

    up_move = high.diff()
    down_move = -low.diff()
    known = up_move.notna() & down_move.notna()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0).where(known)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0).where(known)

    # True range over the same rows as directional movement (a prior bar exists).
    tr = true_range(high, low, close).where(close.shift(1).notna())
    atr = wilder_ema(tr, period)
    plus_di = 100 * safe_divide(wilder_ema(plus_dm, period), atr)
    minus_di = 100 * safe_divide(wilder_ema(minus_dm, period), atr)

    di_sum = plus_di + minus_di
    dx = 100 * safe_divide((plus_di - minus_di).abs(), di_sum, fill=0.0)
    adx_line = wilder_ema(dx, period)

    return pd.DataFrame(
        {"plus_di": plus_di, "minus_di": minus_di, "adx": adx_line}, index=frame.index
    )


def _bars_since_extreme(values: np.ndarray, window: int, kind: str) -> np.ndarray:
    """Bars since the most recent max (or min) within each trailing window."""
    out = np.full(len(values), np.nan)
    if len(values) < window:
        return out
    windows = sliding_window_view(values, window)[:, ::-1]  # newest first
    pick = np.argmax if kind == "max" else np.argmin
    with np.errstate(invalid="ignore"):
        since = pick(windows, axis=1).astype("float64")
    since[np.isnan(windows).any(axis=1)] = np.nan
    out[window - 1 :] = since
    return out


def aroon(df: Frame, period: int = 14) -> pd.DataFrame:
    """Aroon Up / Down: how recently the period high / low occurred (Chande, 1995).

    Returns columns ``aroon_up`` and ``aroon_down`` in [0, 100]. The window holds
    ``period + 1`` bars, so an extreme on the current bar gives 100 and one
    ``period`` bars ago gives 0. When the extreme is tied, the most recent bar
    counts: a retest of the high is a new high.
    """
    period = check_period(period)
    frame = as_frame(df)
    require_columns(frame, ["high", "low"])
    high = as_series(frame, "high").to_numpy()
    low = as_series(frame, "low").to_numpy()
    window = period + 1

    up = 100.0 * (period - _bars_since_extreme(high, window, "max")) / period
    down = 100.0 * (period - _bars_since_extreme(low, window, "min")) / period
    return pd.DataFrame({"aroon_up": up, "aroon_down": down}, index=frame.index)
