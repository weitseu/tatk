"""Threshold, regime and slope helpers, plus boolean-signal combinators."""

from __future__ import annotations

import functools

import pandas as pd

__all__ = [
    "above",
    "below",
    "between",
    "rising",
    "falling",
    "regime",
    "all_of",
    "any_of",
]


def above(series: pd.Series, level: float) -> pd.Series:
    """True while ``series > level``."""
    return (series > level).fillna(False).rename("above")


def below(series: pd.Series, level: float) -> pd.Series:
    """True while ``series < level``."""
    return (series < level).fillna(False).rename("below")


def between(series: pd.Series, low: float, high: float) -> pd.Series:
    """True while ``low <= series <= high``."""
    return series.between(low, high).fillna(False).rename("between")


def rising(series: pd.Series, periods: int = 1) -> pd.Series:
    """True where ``series`` has increased over the last ``periods`` bars."""
    return (series.diff(periods) > 0).fillna(False).rename("rising")


def falling(series: pd.Series, periods: int = 1) -> pd.Series:
    """True where ``series`` has decreased over the last ``periods`` bars."""
    return (series.diff(periods) < 0).fillna(False).rename("falling")


def regime(series: pd.Series, level: float, comparison: str = ">") -> pd.Series:
    """Boolean regime mask, e.g. ``regime(adx, 25)`` for "trending".

    ``comparison`` is one of ``">", ">=", "<", "<="``.
    """
    ops = {
        ">": series > level,
        ">=": series >= level,
        "<": series < level,
        "<=": series <= level,
    }
    if comparison not in ops:
        raise ValueError(f"comparison must be one of {list(ops)}")
    return ops[comparison].fillna(False).rename("regime")


def all_of(*signals: pd.Series) -> pd.Series:
    """Element-wise AND of boolean signals (aligned on the union index)."""
    if not signals:
        raise ValueError("all_of requires at least one signal")
    aligned = [s.astype("boolean") for s in signals]
    combined = functools.reduce(lambda x, y: x & y, aligned)
    return combined.fillna(False).astype(bool).rename("all_of")


def any_of(*signals: pd.Series) -> pd.Series:
    """Element-wise OR of boolean signals (aligned on the union index)."""
    if not signals:
        raise ValueError("any_of requires at least one signal")
    aligned = [s.astype("boolean") for s in signals]
    combined = functools.reduce(lambda x, y: x | y, aligned)
    return combined.fillna(False).astype(bool).rename("any_of")
