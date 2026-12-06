"""Volume indicators: OBV, Chaikin Money Flow, Accumulation/Distribution Line.

Cumulative indicators (OBV, A/D) skip a row with a missing input: that row is
``NaN`` and the running total resumes on the next complete row.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tatk.core.smoothing import safe_divide
from tatk.core.validation import as_series, check_period, require_columns

__all__ = ["obv", "cmf", "ad_line", "money_flow_multiplier"]


def obv(df: pd.DataFrame) -> pd.Series:
    """On-Balance Volume (Granville, 1963): cumulative volume signed by the close.

    Volume is added on an up close, subtracted on a down close, and ignored on an
    unchanged one. The first bar has no prior close, so OBV starts at 0. After a
    missing close the comparison is with the last known close.
    """
    require_columns(df, ["close", "volume"])
    close = as_series(df, "close")
    volume = as_series(df, "volume")
    prev = close.ffill().shift(1)
    direction = np.sign(close - prev).fillna(0.0)
    signed = (direction * volume).where(close.notna() & volume.notna())
    return signed.cumsum().rename("obv")


def money_flow_multiplier(df: pd.DataFrame) -> pd.Series:
    """Money Flow Multiplier ``((C-L) - (H-C)) / (H-L)`` in [-1, 1].

    Zero-range bars (``H == L``) map to 0 rather than +/-inf.
    """
    require_columns(df, ["high", "low", "close"])
    high = as_series(df, "high")
    low = as_series(df, "low")
    close = as_series(df, "close")
    return safe_divide((close - low) - (high - close), high - low, fill=0.0).rename("mfm")


def cmf(df: pd.DataFrame, period: int = 21) -> pd.Series:
    """Chaikin Money Flow in [-1, 1]. ``>0`` buying pressure, ``<0`` selling.

    A window with zero total volume is ``NaN``.
    """
    period = check_period(period)
    require_columns(df, ["high", "low", "close", "volume"])
    volume = as_series(df, "volume")
    mfv = money_flow_multiplier(df) * volume
    return safe_divide(
        mfv.rolling(window=period).sum(), volume.rolling(window=period).sum()
    ).rename(f"cmf_{period}")


def ad_line(df: pd.DataFrame) -> pd.Series:
    """Accumulation/Distribution Line (Chaikin): cumulative money-flow volume."""
    require_columns(df, ["high", "low", "close", "volume"])
    mfv = money_flow_multiplier(df) * as_series(df, "volume")
    return mfv.cumsum().rename("ad_line")
