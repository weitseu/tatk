"""Probability of Backtest Overfitting (PBO) via Combinatorially Symmetric
Cross-Validation (CSCV).

When you evaluate *N* strategy configurations and keep the best, how likely is
that "winner" to be a product of overfitting rather than real edge? Bailey,
Borwein, López de Prado & Zhu (2015) answer it without a hold-out set:

1. Slice the return history into ``S`` disjoint contiguous blocks.
2. For every way of choosing ``S/2`` blocks as in-sample (IS) -- the complement
   is out-of-sample (OOS) -- rank the configs IS, pick the best, then look at
   where that same config ranks OOS.
3. PBO is the fraction of splits in which the IS winner lands in the *bottom
   half* OOS (its OOS rank logit ≤ 0).

PBO near 0.5 means the selection process has no skill -- the backtest is
overfit. A robust research pipeline wants PBO well below 0.5 for its chosen
strategy.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

__all__ = ["PBOResult", "probability_of_backtest_overfitting"]


@dataclass
class PBOResult:
    """Result of a CSCV/PBO analysis."""

    pbo: float
    logits: np.ndarray
    n_splits: int
    n_combinations: int
    n_strategies: int

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"PBOResult(pbo={self.pbo:.3f}, n_strategies={self.n_strategies}, "
            f"combinations={self.n_combinations})"
        )


def _sharpe(block: np.ndarray) -> np.ndarray:
    """Per-column Sharpe over a (rows x strategies) block; 0-vol columns -> -inf."""
    mean = block.mean(axis=0)
    sd = block.std(axis=0, ddof=1)
    out = np.full_like(mean, -np.inf, dtype="float64")
    ok = sd > 1e-15
    out[ok] = mean[ok] / sd[ok]
    return out


def probability_of_backtest_overfitting(
    returns_matrix: pd.DataFrame | np.ndarray,
    n_splits: int = 10,
    metric: Callable[[np.ndarray], np.ndarray] | None = None,
) -> PBOResult:
    """Estimate PBO for a matrix of per-strategy return series.

    Parameters
    ----------
    returns_matrix : DataFrame or ndarray, shape (T, N)
        Column ``j`` is the per-period return series of strategy/config ``j``.
    n_splits : int
        Number of blocks ``S`` (must be even). ``C(S, S/2)`` combinations are
        evaluated -- e.g. S=10 -> 252, S=16 -> 12,870.
    metric : callable, optional
        Maps a (rows x N) block to an array of N scores (higher = better).
        Defaults to per-column Sharpe.

    Returns
    -------
    PBOResult with the PBO estimate and the array of rank logits.
    """
    m = np.asarray(returns_matrix, dtype="float64")
    if m.ndim != 2:
        raise ValueError("returns_matrix must be 2-D (T x N).")
    if n_splits % 2 != 0:
        raise ValueError("n_splits must be even.")
    T, N = m.shape
    if N < 2:
        raise ValueError("Need at least 2 strategies to assess overfitting.")
    if T < n_splits:
        raise ValueError("Fewer rows than splits.")
    score = metric or _sharpe

    # Contiguous, near-equal blocks of row indices.
    blocks = [np.array(b) for b in np.array_split(np.arange(T), n_splits)]
    all_ids = set(range(n_splits))

    logits = []
    for is_ids in combinations(range(n_splits), n_splits // 2):
        oos_ids = sorted(all_ids - set(is_ids))
        is_rows = np.concatenate([blocks[i] for i in is_ids])
        oos_rows = np.concatenate([blocks[i] for i in oos_ids])

        is_perf = score(m[is_rows])
        oos_perf = score(m[oos_rows])

        best = int(np.argmax(is_perf))  # winner selected in-sample
        # OOS relative rank of the IS winner (1 = worst .. N = best).
        rank = int((oos_perf <= oos_perf[best]).sum())
        w = rank / (N + 1)
        w = min(max(w, 1e-6), 1 - 1e-6)
        logits.append(np.log(w / (1 - w)))

    logits_arr = np.asarray(logits)
    pbo = float((logits_arr <= 0).mean())
    return PBOResult(
        pbo=pbo,
        logits=logits_arr,
        n_splits=n_splits,
        n_combinations=len(logits_arr),
        n_strategies=N,
    )
