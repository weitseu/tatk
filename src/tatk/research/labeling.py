"""Labels for evaluating indicators: forward returns and quantile buckets.

The core alignment convention used throughout the research layer:

    A feature observed at bar *t* is paired with the return realized *after* t,
    i.e. ``forward_return[t] = P[t+h] / P[t] - 1``.

Because the feature is point-in-time (known at *t*) and the label looks strictly
forward, evaluating ``corr(feature, forward_return)`` contains no look-ahead in
the feature -- exactly what you want when asking "does this indicator predict?".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tatk.core.validation import as_series

__all__ = ["forward_return", "quantile_returns"]


def forward_return(
    df: pd.DataFrame,
    horizon: int = 1,
    column: str = "close",
    method: str = "log",
) -> pd.Series:
    """Return realized from bar *t* to bar *t + horizon*, indexed at *t*.

    Parameters
    ----------
    horizon : int
        Number of bars ahead. Must be >= 1.
    method : {"log", "simple"}
        Log returns are additive across horizons (preferred for aggregation);
        simple returns are ``P[t+h]/P[t] - 1``.

    The final ``horizon`` rows are ``NaN`` (the future is unknown).
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    price = as_series(df, column)
    future = price.shift(-horizon)
    if method == "log":
        fwd = np.log(future / price)
    elif method == "simple":
        fwd = future / price - 1.0
    else:
        raise ValueError("method must be 'log' or 'simple'")
    return fwd.rename(f"fwd_ret_{horizon}")


def quantile_returns(
    feature: pd.Series,
    df: pd.DataFrame,
    horizon: int = 5,
    q: int = 5,
    column: str = "close",
    method: str = "log",
) -> pd.DataFrame:
    """Mean forward return per feature quantile -- a monotonicity check.

    Buckets ``feature`` into ``q`` quantiles and reports the average forward
    return in each. A genuinely predictive indicator shows a monotone gradient
    from the bottom to the top bucket; a flat profile means no linear edge.

    Returns a DataFrame indexed by quantile (0 = lowest feature values) with
    columns ``mean_return``, ``std``, ``count``, plus a ``top_minus_bottom``
    spread stored in ``df.attrs``.
    """
    fwd = forward_return(df, horizon=horizon, column=column, method=method)
    joined = pd.concat([feature.rename("feature"), fwd.rename("fwd")], axis=1).dropna()
    if joined.empty:
        raise ValueError("No overlapping non-NaN observations between feature and returns.")

    buckets = pd.qcut(joined["feature"], q=q, labels=False, duplicates="drop")
    grouped = joined["fwd"].groupby(buckets)
    out = pd.DataFrame(
        {
            "mean_return": grouped.mean(),
            "std": grouped.std(),
            "count": grouped.count(),
        }
    )
    out.index.name = "quantile"
    if len(out) >= 2:
        out.attrs["top_minus_bottom"] = float(
            out["mean_return"].iloc[-1] - out["mean_return"].iloc[0]
        )
    return out
