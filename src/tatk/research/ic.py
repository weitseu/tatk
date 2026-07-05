"""Information Coefficient (IC): does an indicator predict forward returns?

The IC is the correlation between a feature at bar *t* and the forward return
realized after *t*. It is the workhorse metric of quantitative factor research:

* **Pearson IC** measures a linear relationship.
* **Rank IC (Spearman)** measures a monotone relationship and is robust to the
  non-normal, outlier-heavy distributions typical of price data -- usually the
  more informative of the two.

``ic_decay`` computes the IC across several horizons to reveal how quickly any
predictive signal fades. ``rolling_ic`` shows whether the edge is stable over
time or concentrated in a few regimes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tatk.research.labeling import forward_return

__all__ = ["ICResult", "information_coefficient", "ic_decay", "rolling_ic"]


@dataclass
class ICResult:
    """Result of a single IC computation."""

    ic: float
    n: int
    t_stat: float
    p_value: float
    method: str

    def as_dict(self) -> dict:
        return {
            "ic": self.ic,
            "n": self.n,
            "t_stat": self.t_stat,
            "p_value": self.p_value,
            "method": self.method,
        }


def _correlation(x: np.ndarray, y: np.ndarray, method: str) -> float:
    if method == "spearman":
        x = pd.Series(x).rank().to_numpy()
        y = pd.Series(y).rank().to_numpy()
    elif method != "pearson":
        raise ValueError("method must be 'pearson' or 'spearman'")
    if x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def _t_and_p(r: float, n: int) -> tuple[float, float]:
    """Two-sided t-stat and p-value for a correlation coefficient.

    p-value uses SciPy's t-distribution when available; otherwise NaN (the
    t-stat alone is enough to gauge significance: |t| > ~2 ⇒ ~5% level).
    """
    if not np.isfinite(r) or n < 3 or abs(r) >= 1.0:
        return (np.nan, np.nan)
    t = r * np.sqrt((n - 2) / (1 - r**2))
    try:
        from scipy import stats  # optional

        p = 2 * stats.t.sf(abs(t), df=n - 2)
    except Exception:
        p = np.nan
    return (float(t), float(p))


def information_coefficient(
    feature: pd.Series,
    forward: pd.Series,
    method: str = "spearman",
) -> ICResult:
    """IC between a feature and an already-computed forward-return series.

    Aligns on the index and drops rows where either side is NaN, so warm-up
    periods and the unknown tail of ``forward`` are handled automatically.
    """
    joined = pd.concat([feature.rename("f"), forward.rename("r")], axis=1).dropna()
    n = len(joined)
    if n < 3:
        return ICResult(np.nan, n, np.nan, np.nan, method)
    r = _correlation(joined["f"].to_numpy(), joined["r"].to_numpy(), method)
    t, p = _t_and_p(r, n)
    return ICResult(ic=r, n=n, t_stat=t, p_value=p, method=method)


def ic_decay(
    feature: pd.Series,
    df: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 2, 3, 5, 10, 20),
    method: str = "spearman",
    column: str = "close",
    return_method: str = "log",
) -> pd.DataFrame:
    """IC of ``feature`` against forward returns at several horizons.

    Returns a DataFrame indexed by ``horizon`` with columns ``ic``, ``n``,
    ``t_stat``, ``p_value``. A signal with real edge typically shows the largest
    |IC| at short horizons that decays toward zero as the horizon grows.
    """
    rows = {}
    for h in horizons:
        fwd = forward_return(df, horizon=h, column=column, method=return_method)
        rows[h] = information_coefficient(feature, fwd, method=method).as_dict()
    out = pd.DataFrame(rows).T.drop(columns="method")
    out.index.name = "horizon"
    return out.astype({"n": "int64"})


def rolling_ic(
    feature: pd.Series,
    forward: pd.Series,
    window: int = 63,
    method: str = "spearman",
) -> pd.Series:
    """Rolling-window IC over time (default 63 bars ≈ one quarter).

    Reveals stability: a mean well above zero with a high hit-rate of positive
    windows is far more trustworthy than a large full-sample IC driven by one
    regime.
    """
    joined = pd.concat([feature.rename("f"), forward.rename("r")], axis=1)
    if method == "spearman":
        corr = joined["f"].rolling(window).corr(joined["r"], method="spearman") \
            if _pandas_supports_spearman() else _rolling_rank_corr(joined, window)
    else:
        corr = joined["f"].rolling(window).corr(joined["r"])
    return corr.rename(f"rolling_ic_{window}")


def _pandas_supports_spearman() -> bool:
    # Series.rolling().corr(method=...) doesn't accept a rank method; force fallback.
    return False


def _rolling_rank_corr(joined: pd.DataFrame, window: int) -> pd.Series:
    def _spear(idx_vals: np.ndarray) -> float:
        block = joined.iloc[int(idx_vals[0]) : int(idx_vals[-1]) + 1].dropna()
        if len(block) < 3:
            return np.nan
        return _correlation(block["f"].to_numpy(), block["r"].to_numpy(), "spearman")

    positions = pd.Series(np.arange(len(joined)), index=joined.index)
    return positions.rolling(window).apply(_spear, raw=True)
