"""Volatility and drawdown indicators: Bollinger Bands, ATR, realized volatility,
drawdown."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tatk.core.smoothing import ema as _ema
from tatk.core.smoothing import safe_divide, sma, true_range, wilder_ema
from tatk.core.validation import Frame, as_frame, as_series, check_period, require_columns

__all__ = ["bollinger_bands", "atr", "realized_volatility", "drawdown"]

# Relative size below which a rolling standard deviation is float residue of a
# constant window, not dispersion.
_FLAT_TOLERANCE = 1e-12


def bollinger_bands(
    df: Frame, period: int = 20, std_dev: float = 2.0, column: str = "close"
) -> pd.DataFrame:
    """Bollinger Bands (Bollinger, 2001).

    Returns ``middle`` (SMA), ``upper``, ``lower``, plus two derived series:

    * ``bandwidth = (upper - lower) / middle``: normalized band width; low values
      flag a "squeeze". Meaningful for positive prices only.
    * ``percent_b = (price - lower) / (upper - lower)``: where price sits in the
      band (0 = lower, 1 = upper). ``NaN`` on a flat window, where the band has
      no width.

    Uses the population standard deviation (``ddof=0``), as charting platforms do.
    """
    period = check_period(period)
    price = as_series(df, column)
    middle = sma(price, period)
    std = price.rolling(window=period, min_periods=period).std(ddof=0)
    flat = std <= _FLAT_TOLERANCE * middle.abs().clip(lower=1.0)
    std = std.mask(flat, 0.0)
    upper = middle + std_dev * std
    lower = middle - std_dev * std
    width = (upper - lower).mask(flat, 0.0)
    return pd.DataFrame(
        {
            "middle": middle,
            "upper": upper,
            "lower": lower,
            "bandwidth": safe_divide(width, middle),
            "percent_b": safe_divide(price - lower, width),
        },
        index=price.index,
    )


def atr(df: Frame, period: int = 14, wilder: bool = True) -> pd.Series:
    """Average True Range (Wilder, 1978).

    ``wilder=True`` (default) smooths true range with Wilder's RMA, seeded with the
    average of the first ``period`` true ranges. The first bar's true range is its
    high minus low, so the first ATR is on row ``period - 1``. ``wilder=False``
    uses a ``span`` EMA instead.
    """
    period = check_period(period)
    frame = as_frame(df)
    require_columns(frame, ["high", "low", "close"])
    tr = true_range(as_series(frame, "high"), as_series(frame, "low"), as_series(frame, "close"))
    smoothed = wilder_ema(tr, period) if wilder else _ema(tr, period)
    return smoothed.rename(f"atr_{period}")


def realized_volatility(
    df: Frame,
    period: int = 20,
    periods_per_year: int = 252,
    column: str = "close",
) -> pd.Series:
    """Annualized realized volatility from the last ``period`` log returns.

    ``RV_t = sqrt(periods_per_year / period * sum(r_i^2))`` over the window, with
    ``r_i = ln(P_i / P_{i-1})``. The mean is not subtracted, the usual convention
    for realized variance. Returned as a decimal (0.20 = 20%). Needs positive
    prices; the first value is on row ``period``.
    """
    period = check_period(period)
    periods_per_year = check_period(periods_per_year, "periods_per_year")
    price = as_series(df, column)
    positive = price.where(price > 0)
    log_ret = np.log(positive / positive.shift(1))
    sum_sq = (log_ret**2).rolling(window=period, min_periods=period).sum()
    return np.sqrt(periods_per_year / period * sum_sq).rename(f"rv_{period}")


def drawdown(df: Frame, window: int | None = 252, column: str = "close") -> pd.Series:
    """Decline from the highest close over the last ``window`` bars, as a decimal.

    ``DD_t = P_t / max(P_{t-window+1}, ..., P_t) - 1``, so it is 0 at a new high and
    -0.2 twenty percent below it. ``window=None`` uses all history to date. Rows
    with fewer than ``window`` bars use the bars available, so a recent listing
    still reports its drawdown. Needs positive prices.
    """
    price = as_series(df, column)
    if window is None:
        peak = price.cummax()
    else:
        window = check_period(window, "window")
        peak = price.rolling(window=window, min_periods=1).max()
    return (safe_divide(price, peak) - 1).where(price.notna()).rename("drawdown")
