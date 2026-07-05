"""Leakage-aware cross-validation for time-series / financial ML.

Ordinary K-fold shuffles rows and leaks the future into the past, producing
backtests that look brilliant and fail live. Two disciplined alternatives:

* **Walk-forward** -- always train on the past, test on the immediately
  following block (expanding or rolling window). Mirrors live deployment.
* **Purged, embargoed K-fold** (López de Prado, *Advances in Financial Machine
  Learning*, ch. 7) -- contiguous test folds, with training samples whose label
  windows overlap the test fold *purged*, and a post-test *embargo* removing
  training samples immediately after the test block. Prevents leakage when
  labels are built from overlapping forward windows (as ``forward_return`` is).

Both yield ``(train_idx, test_idx)`` pairs of integer positions, usable with any
estimator or vectorized backtest.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

__all__ = ["walk_forward_splits", "purged_kfold"]


def walk_forward_splits(
    n_samples: int,
    train_size: int,
    test_size: int,
    step: int | None = None,
    expanding: bool = False,
    gap: int = 0,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield walk-forward ``(train_idx, test_idx)`` integer-position splits.

    Parameters
    ----------
    train_size : int
        Rolling training length (ignored for the lower bound when ``expanding``).
    test_size : int
        Length of each out-of-sample block.
    step : int, optional
        Advance between successive test blocks (defaults to ``test_size`` =
        non-overlapping test windows).
    expanding : bool
        If True, training starts at 0 and grows; otherwise it rolls with fixed
        length ``train_size``.
    gap : int
        Bars skipped between the end of training and the start of testing (use
        the label horizon to avoid label overlap at the boundary).
    """
    if train_size < 1 or test_size < 1:
        raise ValueError("train_size and test_size must be >= 1")
    step = test_size if step is None else step
    if step < 1:
        raise ValueError("step must be >= 1")

    test_start = train_size + gap
    while test_start + test_size <= n_samples:
        train_end = test_start - gap
        train_start = 0 if expanding else max(0, train_end - train_size)
        train_idx = np.arange(train_start, train_end)
        test_idx = np.arange(test_start, test_start + test_size)
        if len(train_idx) > 0:
            yield train_idx, test_idx
        test_start += step


def purged_kfold(
    n_samples: int,
    n_splits: int = 5,
    embargo: int = 0,
    label_horizon: int = 0,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield purged, embargoed K-fold ``(train_idx, test_idx)`` splits.

    Parameters
    ----------
    label_horizon : int
        Forward span of each label (e.g. the ``horizon`` used to build forward
        returns). Training samples ``i`` whose label window ``[i, i+horizon]``
        overlaps the test fold are purged.
    embargo : int
        Number of bars after the test fold to also exclude from training.

    Guarantees: no training index's label window intersects the test fold, and
    no training index falls in the embargo zone directly after it.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    indices = np.arange(n_samples)
    fold_bounds = np.linspace(0, n_samples, n_splits + 1).astype(int)

    for k in range(n_splits):
        test_start, test_end = fold_bounds[k], fold_bounds[k + 1]  # [start, end)
        test_idx = indices[test_start:test_end]
        if len(test_idx) == 0:
            continue

        # Purge: drop training samples whose label window [i, i+horizon] touches
        # the test fold. Embargo: drop the [test_end, test_end+embargo) band.
        purge_lo = test_start - label_horizon
        embargo_hi = test_end + embargo
        in_test_or_purged = (indices >= purge_lo) & (indices < embargo_hi)
        train_idx = indices[~in_test_or_purged]
        # Ensure the actual test rows are never in train.
        train_idx = train_idx[(train_idx < test_start) | (train_idx >= test_end)]
        if len(train_idx) > 0:
            yield train_idx, test_idx
