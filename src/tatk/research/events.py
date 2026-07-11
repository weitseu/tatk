"""Event studies: the forward-return profile conditional on a signal firing.

Given a boolean signal (e.g. "RSI crossed below 30"), an event study answers:
after this event, what is the average return over the next *k* bars, is it
statistically distinguishable from noise, and does it beat doing nothing?

This is the direct, interpretable complement to the IC: instead of a single
correlation it produces a *response curve* with confidence bands and a baseline
(unconditional) comparison.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tatk.research.labeling import forward_return

__all__ = ["event_study"]


def event_study(
    signal: pd.Series,
    df: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 2, 3, 5, 10, 20),
    column: str = "close",
    method: str = "log",
    z: float = 1.96,
) -> pd.DataFrame:
    """Average forward return following ``signal == True``, per horizon.

    Parameters
    ----------
    signal : pd.Series
        Boolean (or 0/1) series aligned to ``df``'s index. ``True`` marks an
        event bar; the return is measured from that bar forward.
    z : float
        Multiplier for the confidence band on the mean (1.96 ≈ 95%).

    Returns a DataFrame indexed by ``horizon`` with:

    ``n``            number of events with a defined forward return
    ``mean``         mean event forward return
    ``sem``          standard error of the mean
    ``ci_low/high``  confidence interval ``mean ± z * sem``
    ``hit_rate``     fraction of events with positive forward return
    ``baseline``     unconditional mean forward return (all bars)
    ``excess``       ``mean - baseline`` (edge over always-in)
    ``t_stat``       ``mean / sem`` (H0: mean event return = 0)
    """
    mask = signal.astype("boolean").fillna(False).astype(bool)
    if mask.sum() == 0:
        raise ValueError("signal has no True events.")

    rows = {}
    for h in horizons:
        fwd = forward_return(df, horizon=h, column=column, method=method)
        event_ret = fwd[mask.reindex(fwd.index, fill_value=False)].dropna()
        baseline = fwd.dropna()
        n = len(event_ret)
        mean = float(event_ret.mean()) if n else np.nan
        sd = float(event_ret.std(ddof=1)) if n > 1 else np.nan
        sem = sd / np.sqrt(n) if n > 1 else np.nan
        t_stat = mean / sem if sem and np.isfinite(sem) and sem > 0 else np.nan
        rows[h] = {
            "n": n,
            "mean": mean,
            "sem": sem,
            "ci_low": mean - z * sem if np.isfinite(sem) else np.nan,
            "ci_high": mean + z * sem if np.isfinite(sem) else np.nan,
            "hit_rate": float((event_ret > 0).mean()) if n else np.nan,
            "baseline": float(baseline.mean()) if len(baseline) else np.nan,
            "excess": mean - float(baseline.mean()) if len(baseline) else np.nan,
            "t_stat": t_stat,
        }
    out = pd.DataFrame(rows).T
    out.index.name = "horizon"
    return out.astype({"n": "int64"})
