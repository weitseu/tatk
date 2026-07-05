"""Portfolio-weight construction from selections or cross-sectional scores.

Inputs and outputs are wide DataFrames (dates x tickers). Every constructor is
point-in-time: a weight at bar *t* uses only information available at *t*; the
one-bar trading lag is applied later by the portfolio backtester.
"""

from __future__ import annotations

import pandas as pd

__all__ = [
    "equal_weight",
    "top_n",
    "long_short_from_score",
    "inverse_volatility",
    "normalize_weights",
]


def equal_weight(selection: pd.DataFrame) -> pd.DataFrame:
    """Equal-weight the selected (truthy) assets in each row; weights sum to 1.

    Rows with nothing selected get all-zero weights (in cash).
    """
    sel = selection.astype("float64")
    counts = sel.sum(axis=1)
    return sel.div(counts.where(counts > 0), axis=0).fillna(0.0)


def top_n(score: pd.DataFrame, n: int, ascending: bool = False) -> pd.DataFrame:
    """Boolean selection of the top-``n`` assets per row by ``score``.

    ``ascending=False`` selects the highest scores (e.g. strongest momentum);
    NaN scores are never selected.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    ranks = score.rank(axis=1, ascending=ascending, method="first")
    return (ranks <= n) & score.notna()


def long_short_from_score(score: pd.DataFrame, quantile: float = 0.2) -> pd.DataFrame:
    """Dollar-neutral long/short weights from a cross-sectional score.

    Longs the top ``quantile`` and shorts the bottom ``quantile`` each row, with
    each leg equally weighted so the book is (approximately) dollar-neutral:
    longs sum to +1, shorts sum to -1. Requires enough non-NaN names per row.
    """
    if not 0 < quantile < 0.5:
        raise ValueError("quantile must be in (0, 0.5)")
    ranks = score.rank(axis=1, pct=True)
    longs = ranks > (1 - quantile)
    shorts = ranks <= quantile

    long_w = equal_weight(longs)
    short_w = equal_weight(shorts)
    return (long_w - short_w).fillna(0.0)


def inverse_volatility(returns: pd.DataFrame, lookback: int = 20) -> pd.DataFrame:
    """Risk-parity-style weights inversely proportional to trailing volatility.

    Uses a rolling standard deviation of ``returns`` (known at each bar), so the
    weights are point-in-time. Rows before the lookback fills, or with zero
    dispersion, produce zero weights.
    """
    vol = returns.rolling(lookback).std()
    inv = (1.0 / vol).where(vol > 0)  # keep float dtype; 0-vol -> NaN -> 0 weight
    total = inv.sum(axis=1)
    return inv.div(total.where(total > 0), axis=0).fillna(0.0)


def normalize_weights(weights: pd.DataFrame, gross: float = 1.0) -> pd.DataFrame:
    """Scale each row so gross exposure (sum of |weights|) equals ``gross``."""
    gross_sum = weights.abs().sum(axis=1)
    return weights.div(gross_sum.where(gross_sum > 0), axis=0).mul(gross).fillna(0.0)
