"""Volatility indicators: Bollinger Bands, ATR."""

from __future__ import annotations

import pandas as pd

from tatk.core.smoothing import ema as _ema
from tatk.core.smoothing import sma, true_range, wilder_ema
from tatk.core.validation import as_series, require_columns, require_length

__all__ = ["bollinger_bands", "atr"]


def bollinger_bands(
    df: pd.DataFrame, period: int = 20, std_dev: float = 2.0, column: str = "close"
) -> pd.DataFrame:
    """Bollinger Bands.

    Returns ``middle`` (SMA), ``upper``, ``lower``, plus ``bandwidth`` and
    ``percent_b`` -- two derived series quants use directly as features:

    * ``bandwidth = (upper - lower) / middle`` -- normalized band width; low
      values flag a "squeeze" (volatility compression).
    * ``percent_b = (price - lower) / (upper - lower)`` -- where price sits in
      the band (0 = lower, 1 = upper), comparable across assets.

    Uses the population standard deviation (``ddof=0``), matching charting
    platforms rather than pandas' sample default.
    """
    require_length(df, period)
    price = as_series(df, column)
    middle = sma(price, period)
    std = price.rolling(window=period).std(ddof=0)
    upper = middle + std_dev * std
    lower = middle - std_dev * std
    bandwidth = (upper - lower) / middle
    percent_b = (price - lower) / (upper - lower)
    return pd.DataFrame(
        {
            "middle": middle,
            "upper": upper,
            "lower": lower,
            "bandwidth": bandwidth,
            "percent_b": percent_b,
        },
        index=df.index,
    )


def atr(df: pd.DataFrame, period: int = 14, wilder: bool = True) -> pd.Series:
    """Average True Range.

    ``wilder=True`` (default) uses Wilder's smoothing (``alpha = 1 / period``),
    the standard ATR definition. ``wilder=False`` uses a ``span`` EMA (the
    original notebook's behavior), which decays faster and reads lower.
    """
    require_columns(df, ["high", "low", "close"])
    require_length(df, period + 1)
    tr = true_range(as_series(df, "high"), as_series(df, "low"), as_series(df, "close"))
    smoothed = wilder_ema(tr, period) if wilder else _ema(tr, period)
    return smoothed.rename(f"atr_{period}")
