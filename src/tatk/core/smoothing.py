"""Moving-average and smoothing primitives shared across indicators.

Getting the smoothing right is the main source of "my RSI doesn't match my
broker" discrepancies. J. Welles Wilder's indicators (RSI, ATR, ADX) use
``alpha = 1 / period`` -- *not* the ``alpha = 2 / (period + 1)`` of a
conventional EMA -- and start from the simple average of the first ``period``
values (Wilder, *New Concepts in Technical Trading Systems*, 1978). Both
smoothings are provided here so each indicator can declare which one it means.

Missing values. A row whose input is missing gives ``NaN``. Rolling windows that
contain a missing value give ``NaN``. Recursive smoothings skip a missing input
and resume from their last state on the next valid one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from tatk.core.validation import check_period


def sma(series: pd.Series, period: int) -> pd.Series:
    """Simple moving average; ``NaN`` until ``period`` values are available."""
    period = check_period(period)
    return series.rolling(window=period, min_periods=period).mean()


def ema_unmasked(series: pd.Series, period: int) -> pd.Series:
    """Recursive EMA seeded on the first valid value, with no warm-up mask.

    Used inside indicators that chain EMAs (MACD) so that masking happens once,
    at the end, and does not move the seed of the next EMA.
    """
    period = check_period(period)
    out = series.ewm(span=period, adjust=False, ignore_na=True).mean()
    return out.where(series.notna())


def ema(series: pd.Series, period: int) -> pd.Series:
    """Standard exponential moving average, ``alpha = 2 / (period + 1)``.

    The recursion is seeded on the first valid value (``adjust=False``). The first
    ``period - 1`` values are ``NaN``: they depend mostly on the seed rather than on
    ``period`` bars of data. Some libraries (TA-Lib) seed with the SMA of the first
    ``period`` values instead. From the first shown row on, the two follow the same
    recursion, so their difference shrinks by a factor ``1 - alpha`` per bar: to
    about ``e^-2`` (14%) of its starting size after another ``period`` bars.
    """
    period = check_period(period)
    out = ema_unmasked(series, period)
    count = series.notna().cumsum()
    return out.where(count >= period)


def wilder_ema(series: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothing (RMA, SMMA): ``alpha = 1 / period``, seeded with an SMA.

    The first value is the mean of the first ``period`` valid inputs, at the row of
    the ``period``-th one; earlier rows are ``NaN``. After that,
    ``y[t] = y[t-1] + (x[t] - y[t-1]) / period``. This is Wilder's own definition
    (1978) and the one standard platforms use. Seeding on the first observation
    instead gives visibly different values for dozens of bars.
    """
    period = check_period(period)
    x = series.astype("float64")
    valid = x.notna().to_numpy()
    positions = np.flatnonzero(valid)
    if len(positions) < period:
        return pd.Series(np.nan, index=x.index, name=x.name)
    seed_at = positions[period - 1]
    seeded = x.copy()
    seeded.iloc[:seed_at] = np.nan
    seeded.iloc[seed_at] = x.iloc[positions[:period]].mean()
    out = seeded.ewm(alpha=1.0 / period, adjust=False, ignore_na=True).mean()
    return out.where(valid)


def wma(series: pd.Series, period: int) -> pd.Series:
    """Linearly weighted moving average (most recent bar weighted highest)."""
    period = check_period(period)
    x = series.to_numpy(dtype="float64")
    out = np.full(len(x), np.nan)
    if len(x) >= period:
        weights = np.arange(1, period + 1, dtype="float64")
        out[period - 1 :] = sliding_window_view(x, period) @ (weights / weights.sum())
    return pd.Series(out, index=series.index, name=series.name)


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """True Range: ``max(H-L, |H-Cprev|, |L-Cprev|)``.

    Where the prior close is unavailable (the first row, or after a missing
    close) the range is ``H - L``. A missing high or low gives ``NaN``.
    """
    prev_close = close.shift(1)
    ranges = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    )
    return ranges.max(axis=1).where(high.notna() & low.notna())


def safe_divide(
    numerator: pd.Series, denominator: pd.Series, fill: float = np.nan
) -> pd.Series:
    """Element-wise division that maps a zero denominator to ``fill`` (default NaN).

    ``fill`` applies only where both inputs are present and the denominator is
    zero, so a missing input still gives ``NaN``.
    """
    zero = denominator == 0
    result = numerator / denominator.mask(zero)
    if not np.isnan(fill):
        result = result.mask(zero & numerator.notna(), fill)
    return result
