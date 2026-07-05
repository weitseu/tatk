"""Trend indicators: moving averages, ADX/DMI, Aroon.

All functions take a normalized OHLCV frame (lower-case columns) and return a
Series or DataFrame aligned to the input index. Warm-up rows are ``NaN``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tatk.core.smoothing import ema as _ema
from tatk.core.smoothing import safe_divide
from tatk.core.smoothing import sma as _sma
from tatk.core.smoothing import true_range
from tatk.core.smoothing import wilder_ema
from tatk.core.smoothing import wma as _wma
from tatk.core.validation import as_series, require_columns, require_length

__all__ = ["sma", "ema", "wma", "adx", "aroon"]


def sma(df: pd.DataFrame, period: int = 20, column: str = "close") -> pd.Series:
    """Simple Moving Average.

    Interpretation: price above the SMA suggests an uptrend; below, a downtrend.
    """
    require_length(df, period)
    return _sma(as_series(df, column), period).rename(f"sma_{period}")


def ema(df: pd.DataFrame, period: int = 12, column: str = "close") -> pd.Series:
    """Exponential Moving Average, ``alpha = 2 / (period + 1)`` (recursive).

    More responsive than the SMA; the building block of MACD.
    """
    require_length(df, period)
    return _ema(as_series(df, column), period).rename(f"ema_{period}")


def wma(df: pd.DataFrame, period: int = 20, column: str = "close") -> pd.Series:
    """Linearly Weighted Moving Average (recent bars weighted most)."""
    require_length(df, period)
    return _wma(as_series(df, column), period).rename(f"wma_{period}")


def adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Average Directional Index and Directional Movement (+DI / -DI).

    Uses **Wilder's smoothing** (``alpha = 1 / period``), matching the original
    DMI definition and standard platforms -- unlike a plain ``span`` EMA.

    Returns columns ``plus_di``, ``minus_di``, ``adx``. ``adx > 25`` typically
    indicates a strong trend; the sign of ``plus_di - minus_di`` gives direction.
    """
    require_columns(df, ["high", "low", "close"])
    require_length(df, period * 2)

    high = as_series(df, "high")
    low = as_series(df, "low")
    close = as_series(df, "close")

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

    atr = wilder_ema(true_range(high, low, close), period)
    plus_di = 100 * safe_divide(wilder_ema(plus_dm, period), atr)
    minus_di = 100 * safe_divide(wilder_ema(minus_dm, period), atr)

    di_sum = (plus_di + minus_di).replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / di_sum
    adx_line = wilder_ema(dx.fillna(0.0), period)

    return pd.DataFrame(
        {"plus_di": plus_di, "minus_di": minus_di, "adx": adx_line}, index=df.index
    )


def aroon(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Aroon Up / Down: how recently the period high / low occurred.

    Returns columns ``aroon_up`` and ``aroon_down`` in [0, 100]. A window of
    ``period + 1`` bars is used so that "0 bars since the extreme" maps to 100.
    """
    require_columns(df, ["high", "low"])
    require_length(df, period + 1)

    high = as_series(df, "high")
    low = as_series(df, "low")
    window = period + 1

    # argmax/argmin give the offset of the extreme within the window; converting
    # to "bars since extreme" and scaling yields the Aroon convention.
    aroon_up = high.rolling(window).apply(lambda v: 100 * (v.argmax()) / period, raw=True)
    aroon_down = low.rolling(window).apply(lambda v: 100 * (v.argmin()) / period, raw=True)

    return pd.DataFrame(
        {"aroon_up": aroon_up, "aroon_down": aroon_down}, index=df.index
    )
