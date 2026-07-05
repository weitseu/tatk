"""Moving-average and smoothing primitives shared across indicators.

Getting the smoothing right is the single biggest source of "my RSI doesn't
match my broker" discrepancies. J. Welles Wilder's indicators (RSI, ATR, ADX)
use a specific exponential smoothing with ``alpha = 1 / period`` -- *not* the
``alpha = 2 / (period + 1)`` used by a conventional EMA. Both are provided here
explicitly so each indicator can declare which one it means.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, period: int) -> pd.Series:
    """Simple moving average."""
    return series.rolling(window=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    """Standard exponential moving average, ``alpha = 2 / (period + 1)``.

    ``adjust=False`` makes it the recursive EMA used for charting/MACD.
    """
    return series.ewm(span=period, adjust=False).mean()


def wilder_ema(series: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothing (a.k.a. RMA / SMMA), ``alpha = 1 / period``.

    This is the smoothing implied by Wilder's original RSI, ATR and ADX
    definitions and by most trading platforms (TradingView's ``rma``).
    """
    return series.ewm(alpha=1.0 / period, adjust=False).mean()


def wma(series: pd.Series, period: int) -> pd.Series:
    """Linearly weighted moving average (most recent bar weighted highest)."""
    weights = np.arange(1, period + 1, dtype="float64")
    denom = weights.sum()
    return series.rolling(window=period).apply(
        lambda v: np.dot(v, weights) / denom, raw=True
    )


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """True Range: ``max(H-L, |H-Cprev|, |L-Cprev|)``.

    The first row is ``H - L`` because there is no prior close.
    """
    prev_close = close.shift(1)
    ranges = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    )
    return ranges.max(axis=1)


def safe_divide(
    numerator: pd.Series, denominator: pd.Series, fill: float = np.nan
) -> pd.Series:
    """Element-wise division that maps division-by-zero to ``fill`` (default NaN).

    Prevents ``inf`` values from silently propagating through indicators such as
    MFI, CMF and the Ultimate Oscillator on flat/zero-range bars.
    """
    denom = denominator.replace(0, np.nan)
    result = numerator / denom
    if not np.isnan(fill):
        result = result.fillna(fill)
    return result
