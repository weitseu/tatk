"""Crossover and level-cross primitives.

Every function is strictly point-in-time: a cross at bar *t* is decided from bars
*t* and *t-1* only, so signals are safe to feed into the (one-bar-lagged)
backtester without leaking the future.
"""

from __future__ import annotations

import pandas as pd

__all__ = [
    "crossover",
    "crossunder",
    "crossover_signal",
    "cross_above_level",
    "cross_below_level",
]


def crossover(a: pd.Series, b: pd.Series | float) -> pd.Series:
    """True at bars where ``a`` crosses **above** ``b``.

    Condition: ``a[t] > b[t]`` and ``a[t-1] <= b[t-1]``. ``b`` may be a Series or
    a scalar level. NaN warm-up rows never produce a cross.
    """
    b_series = b if isinstance(b, pd.Series) else pd.Series(b, index=a.index)
    now = a > b_series
    prev = (a.shift(1) <= b_series.shift(1))
    return (now & prev).fillna(False).rename("crossover")


def crossunder(a: pd.Series, b: pd.Series | float) -> pd.Series:
    """True at bars where ``a`` crosses **below** ``b``."""
    b_series = b if isinstance(b, pd.Series) else pd.Series(b, index=a.index)
    now = a < b_series
    prev = (a.shift(1) >= b_series.shift(1))
    return (now & prev).fillna(False).rename("crossunder")


def crossover_signal(a: pd.Series, b: pd.Series | float) -> pd.Series:
    """+1 on an up-cross, -1 on a down-cross, 0 otherwise (int Series)."""
    up = crossover(a, b)
    down = crossunder(a, b)
    sig = pd.Series(0, index=a.index, dtype="int64")
    sig[up] = 1
    sig[down] = -1
    return sig.rename("cross_signal")


def cross_above_level(series: pd.Series, level: float) -> pd.Series:
    """True where ``series`` crosses up through a constant ``level``."""
    return crossover(series, level).rename("cross_above")


def cross_below_level(series: pd.Series, level: float) -> pd.Series:
    """True where ``series`` crosses down through a constant ``level``."""
    return crossunder(series, level).rename("cross_below")
