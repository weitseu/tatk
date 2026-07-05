"""Volume indicators: OBV, Chaikin Money Flow, Accumulation/Distribution Line."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tatk.core.smoothing import safe_divide
from tatk.core.validation import as_series, require_columns, require_length

__all__ = ["obv", "cmf", "ad_line", "money_flow_multiplier"]


def obv(df: pd.DataFrame) -> pd.Series:
    """On-Balance Volume (cumulative signed volume).

    Vectorized: volume is signed by ``sign(close.diff())`` and cumulatively
    summed -- O(n) instead of the original Python row loop.
    """
    require_columns(df, ["close", "volume"])
    require_length(df, 2)
    close = as_series(df, "close")
    volume = as_series(df, "volume")
    direction = np.sign(close.diff().fillna(0.0))
    signed = direction * volume
    signed.iloc[0] = 0.0  # first bar has no prior close; OBV starts at 0
    return signed.cumsum().rename("obv")


def money_flow_multiplier(df: pd.DataFrame) -> pd.Series:
    """Money Flow Multiplier ``((C-L) - (H-C)) / (H-L)`` in [-1, 1].

    Zero-range bars (``H == L``) map to 0 rather than +/-inf.
    """
    require_columns(df, ["high", "low", "close"])
    high = as_series(df, "high")
    low = as_series(df, "low")
    close = as_series(df, "close")
    return safe_divide((close - low) - (high - close), high - low, fill=0.0)


def cmf(df: pd.DataFrame, period: int = 21) -> pd.Series:
    """Chaikin Money Flow in [-1, 1]. ``>0`` buying pressure, ``<0`` selling."""
    require_columns(df, ["high", "low", "close", "volume"])
    require_length(df, period)
    mfv = money_flow_multiplier(df) * as_series(df, "volume")
    volume = as_series(df, "volume")
    return safe_divide(
        mfv.rolling(window=period).sum(), volume.rolling(window=period).sum()
    ).rename(f"cmf_{period}")


def ad_line(df: pd.DataFrame) -> pd.Series:
    """Accumulation/Distribution Line (cumulative money-flow volume)."""
    require_columns(df, ["high", "low", "close", "volume"])
    require_length(df, 2)
    mfv = money_flow_multiplier(df) * as_series(df, "volume")
    return mfv.cumsum().rename("ad_line")
