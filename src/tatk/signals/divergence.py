"""Regular price/oscillator divergence detection.

Divergence -- price making a new extreme that the oscillator fails to confirm --
is one of the more useful and most fiddly signals to build correctly. The subtle
trap is look-ahead: a swing low at bar *i* can only be *known* once ``right``
later bars exist to confirm it is a local minimum. This module therefore emits
each divergence at its **confirmation bar** (``pivot + right``), never at the
pivot itself, so the signal is tradable in real time.

Regular bullish divergence: price prints a lower low while the oscillator prints
a higher low (waning downside momentum). Regular bearish divergence: price prints
a higher high while the oscillator prints a lower high.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tatk.core.validation import as_series

__all__ = ["pivots", "divergence"]


def _pivot_positions(values: np.ndarray, left: int, right: int, kind: str) -> list[int]:
    """Integer positions of confirmed local extrema.

    A pivot at ``i`` is the unique extreme of the window ``[i-left, i+right]``
    (uniqueness enforced via argmin/argmax at the center to avoid tie doubles).
    """
    n = len(values)
    out: list[int] = []
    for i in range(left, n - right):
        window = values[i - left : i + right + 1]
        if np.isnan(window).any():
            continue
        center = left
        if kind == "low" and int(np.argmin(window)) == center:
            out.append(i)
        elif kind == "high" and int(np.argmax(window)) == center:
            out.append(i)
    return out


def pivots(
    series: pd.Series, left: int = 5, right: int = 5, kind: str = "low"
) -> pd.Series:
    """Boolean Series marking confirmed pivots at their confirmation bar.

    ``kind`` is ``"low"`` or ``"high"``. The ``True`` is placed at ``pivot +
    right`` (when the pivot becomes knowable), not at the pivot bar.
    """
    if kind not in ("low", "high"):
        raise ValueError("kind must be 'low' or 'high'")
    values = series.to_numpy(dtype="float64")
    out = pd.Series(False, index=series.index)
    for i in _pivot_positions(values, left, right, kind):
        out.iloc[i + right] = True
    return out.rename(f"pivot_{kind}")


def divergence(
    df: pd.DataFrame,
    oscillator: pd.Series,
    left: int = 5,
    right: int = 5,
) -> pd.DataFrame:
    """Detect regular bullish/bearish divergence between price and an oscillator.

    Parameters
    ----------
    df : pd.DataFrame
        Normalized OHLCV (uses ``low`` for bullish, ``high`` for bearish pivots).
    oscillator : pd.Series
        Any oscillator aligned to ``df`` (e.g. ``tatk.rsi(df, 14)``).
    left, right : int
        Pivot confirmation window. Larger ``right`` = more reliable pivots but a
        longer confirmation delay.

    Returns a DataFrame of booleans (``bullish``, ``bearish``) with each signal
    stamped at its confirmation bar. Consecutive same-type pivots are compared.
    """
    low = as_series(df, "low").to_numpy(dtype="float64")
    high = as_series(df, "high").to_numpy(dtype="float64")
    osc = oscillator.to_numpy(dtype="float64")

    bullish = pd.Series(False, index=df.index)
    bearish = pd.Series(False, index=df.index)

    low_pivots = _pivot_positions(low, left, right, "low")
    # strict=False: pairing each pivot with its successor is deliberately ragged.
    for prev, cur in zip(low_pivots, low_pivots[1:], strict=False):
        if np.isnan(osc[prev]) or np.isnan(osc[cur]):
            continue
        # Price lower low, oscillator higher low -> bullish divergence.
        if low[cur] < low[prev] and osc[cur] > osc[prev]:
            bullish.iloc[cur + right] = True

    high_pivots = _pivot_positions(high, left, right, "high")
    for prev, cur in zip(high_pivots, high_pivots[1:], strict=False):
        if np.isnan(osc[prev]) or np.isnan(osc[cur]):
            continue
        # Price higher high, oscillator lower high -> bearish divergence.
        if high[cur] > high[prev] and osc[cur] < osc[prev]:
            bearish.iloc[cur + right] = True

    return pd.DataFrame({"bullish": bullish, "bearish": bearish}, index=df.index)
