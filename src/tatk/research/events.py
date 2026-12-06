"""Event studies: the forward-return profile conditional on a signal firing.

Given a signal (e.g. "RSI crossed below 30"), an event study answers: after this
event, what did the next *h* bars look like, how wide was the spread of outcomes,
and how does that compare with an ordinary bar from the same period?

Two statistical traps are handled explicitly.

* **Overlap.** Forward returns over *h* bars from events fewer than *h* bars apart
  share most of their path, so they are not independent. Treating them as
  independent understates the standard error, often by a factor of
  ``sqrt(h)`` for clustered signals. The default standard error is a
  Newey-West (1987) HAC estimate with Bartlett weights on the bar distance
  between events, the same correction Hansen and Hodrick (1980) motivate for
  overlapping forecast horizons.
* **Clustering.** A signal that stays on for many bars ("RSI below 30") produces
  runs of near-duplicate events. ``min_spacing`` keeps only the first event of
  each run, which is usually what "how often does this happen" means.

References
----------
Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite,
heteroskedasticity and autocorrelation consistent covariance matrix.
*Econometrica* 55(3), 703-708.

Hansen, L. P. and Hodrick, R. J. (1980). Forward exchange rates as optimal
predictors of future spot rates. *Journal of Political Economy* 88(5), 829-853.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from tatk.core.validation import Frame, as_series, check_period
from tatk.research.labeling import forward_return

__all__ = ["event_study"]


def _decluster(positions: np.ndarray, min_spacing: int) -> np.ndarray:
    """Keep events at least ``min_spacing`` bars after the previous kept event."""
    if min_spacing <= 1 or len(positions) == 0:
        return positions
    kept = [positions[0]]
    for p in positions[1:]:
        if p - kept[-1] >= min_spacing:
            kept.append(p)
    return np.asarray(kept)


def _hac_variance_of_mean(values: np.ndarray, positions: np.ndarray, horizon: int) -> float:
    """Variance of the sample mean with Bartlett weights on bar distance.

    ``Var(mean) = n / (n - 1) * (1 / n^2) * sum_{i,j} w(|t_i - t_j|) e_i e_j`` with
    ``e = values - mean`` and ``w(d) = max(0, 1 - d / horizon)``, i.e. Newey-West
    with lag ``L = horizon - 1`` measured in bars, not in event count. The
    weight matrix is positive semi-definite for any event times: the triangular
    kernel's Fourier transform, ``sinc^2``, is non-negative, so the kernel is
    positive definite by Bochner's theorem, and the estimate is never negative. The ``n / (n - 1)`` factor makes the
    ``horizon = 1`` case equal the usual ``s^2 / n``.
    """
    n = len(values)
    e = values - values.mean()
    total = float(e @ e)
    # Positions are distinct and sorted, so pairs within distance < horizon are at
    # most horizon - 1 events apart.
    for k in range(1, min(horizon, n)):
        d = positions[k:] - positions[:-k]
        w = np.clip(1.0 - d / horizon, 0.0, None)
        if not w.any():
            break
        total += 2.0 * float(np.sum(w * e[k:] * e[:-k]))
    return max(total, 0.0) / (n * (n - 1))


def _quantile_label(q: float) -> str:
    return f"p{q * 100:g}"


def event_study(
    signal: pd.Series,
    df: Frame,
    horizons: Sequence[int] = (1, 5, 10, 20),
    column: str = "close",
    method: str = "simple",
    *,
    min_spacing: int = 1,
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    z: float = 1.96,
    hac: bool = True,
) -> pd.DataFrame:
    """Forward-return distribution after ``signal`` fires, per horizon.

    Parameters
    ----------
    signal : pd.Series
        Boolean-like series (``True``/``False``, 1/0) on ``df``'s index. ``True``
        marks an event bar; the return is measured from that bar's close. A
        missing value (``NaN``/``NA``) means the signal was not computable on that
        bar, and the bar is left out of both the events and the baseline. Note
        that ``rsi < 30`` is ``False``, not missing, during RSI's warm-up; use
        ``(rsi < 30).where(rsi.notna())`` to keep warm-up bars out of the baseline.
    horizons : sequence of int
        Bars ahead.
    method : {"simple", "log", "diff"}
        Passed to :func:`~tatk.research.forward_return`. Use ``"diff"`` for yields.
    min_spacing : int
        Keep an event only if it is at least this many bars after the previous
        kept event. ``1`` keeps every event; the horizon of interest removes
        overlap between events entirely.
    quantiles : sequence of float
        Quantiles of the event returns to report, as columns ``p10``, ``p50``, ...
    z : float
        Multiplier for the confidence band on the mean (1.96 is about 95% under a
        normal approximation, which is rough for small ``n``).
    hac : bool
        If True (default), ``sem`` is the overlap-robust HAC estimate described in
        the module docstring; if False, the i.i.d. ``s / sqrt(n)``. With few
        non-overlapping periods the HAC band is still somewhat narrow: in a
        simulation with 1,500 bars and ``h = 20`` (75 non-overlapping periods) a
        nominal 95% band covered the true mean 91% of the time, against 36% for
        the i.i.d. band.

    Returns
    -------
    DataFrame indexed by ``horizon`` with columns:

    ``n``                  events with a defined forward return
    ``mean``, ``std``      of event returns
    ``p10``, ``p50``, ...  quantiles of event returns
    ``hit_rate``           fraction of event returns above 0
    ``baseline``           mean forward return over all eligible bars
    ``baseline_hit_rate``  fraction of eligible bars with a return above 0
    ``excess``             ``mean - baseline``
    ``sem``                standard error of ``mean``
    ``ci_low``, ``ci_high``  ``mean -/+ z * sem``
    ``t_stat``             ``excess / sem``

    ``t_stat`` treats the baseline as known. With thousands of eligible bars its
    own error is small next to ``sem``, but it is not zero.

    With no events the table still has one row per horizon, with ``n = 0`` and
    ``NaN`` statistics, so a caller can report "no history" without a special case.
    """
    min_spacing = check_period(min_spacing, "min_spacing")
    horizons = [check_period(h, "horizon") for h in horizons]
    quantiles = [float(q) for q in quantiles]
    if any(not 0.0 <= q <= 1.0 for q in quantiles):
        raise ValueError(f"quantiles must lie in [0, 1], got {quantiles}.")

    price = as_series(df, column)
    sig = signal.reindex(price.index)
    known = sig.notna().to_numpy()
    fired = sig.astype("boolean").fillna(False).to_numpy(dtype=bool) & known
    event_pos = _decluster(np.flatnonzero(fired), min_spacing)

    q_cols = [_quantile_label(q) for q in quantiles]
    rows: dict[int, dict[str, float]] = {}
    for h in horizons:
        fwd = forward_return(price, horizon=h, method=method).to_numpy()
        finite = np.isfinite(fwd)
        base = fwd[known & finite]
        pos = event_pos[finite[event_pos]]
        ev = fwd[pos]
        n = len(ev)

        row: dict[str, float] = {"n": n}
        row["mean"] = float(ev.mean()) if n else np.nan
        row["std"] = float(ev.std(ddof=1)) if n > 1 else np.nan
        qs = np.quantile(ev, quantiles) if n else [np.nan] * len(quantiles)
        row.update({c: float(v) for c, v in zip(q_cols, qs, strict=True)})
        row["hit_rate"] = float((ev > 0).mean()) if n else np.nan
        row["baseline"] = float(base.mean()) if len(base) else np.nan
        row["baseline_hit_rate"] = float((base > 0).mean()) if len(base) else np.nan
        row["excess"] = row["mean"] - row["baseline"]

        if n > 1:
            var = _hac_variance_of_mean(ev, pos, h) if hac else row["std"] ** 2 / n
            sem = float(np.sqrt(var))
        else:
            sem = np.nan
        row["sem"] = sem
        row["ci_low"] = row["mean"] - z * sem
        row["ci_high"] = row["mean"] + z * sem
        row["t_stat"] = row["excess"] / sem if sem > 0 else np.nan
        rows[h] = row

    columns = [
        "n", "mean", "std", *q_cols, "hit_rate", "baseline", "baseline_hit_rate",
        "excess", "sem", "ci_low", "ci_high", "t_stat",
    ]  # fmt: skip
    out = pd.DataFrame.from_dict(rows, orient="index", columns=columns)
    out.index.name = "horizon"
    out.attrs.update({"method": method, "min_spacing": min_spacing, "hac": hac})
    return out.astype({"n": "int64"})
