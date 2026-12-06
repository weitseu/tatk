"""Leakage-aware cross-validation for time-series / financial ML.

Ordinary K-fold shuffles rows and leaks the future into the past, producing
backtests that look brilliant and fail live. Two disciplined alternatives:

* **Walk-forward** -- always train on the past, test on the immediately
  following block (expanding or rolling window). Mirrors live deployment.
* **Purged, embargoed K-fold** (López de Prado, *Advances in Financial Machine
  Learning*, 2018, ch. 7) -- contiguous test folds. Training samples whose label
  windows overlap a test label window are *purged*, on both sides of the fold,
  and an *embargo* removes more training samples right after the fold.

Both yield ``(train_idx, test_idx)`` pairs of integer positions, usable with any
estimator or vectorized backtest.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from tatk.core.validation import check_period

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
        Bars skipped between the end of training and the start of testing. With
        labels over ``h`` bars, use ``gap >= h`` so that no training label reaches
        into the test block.
    """
    n_samples = check_period(n_samples, "n_samples", minimum=0)
    train_size = check_period(train_size, "train_size")
    test_size = check_period(test_size, "test_size")
    step = test_size if step is None else check_period(step, "step")
    gap = check_period(gap, "gap", minimum=0)

    test_start = train_size + gap
    while test_start + test_size <= n_samples:
        train_end = test_start - gap
        train_start = 0 if expanding else max(0, train_end - train_size)
        train_idx = np.arange(train_start, train_end)
        test_idx = np.arange(test_start, test_start + test_size)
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
        Forward span ``h`` of each label (the ``horizon`` used to build forward
        returns). Sample ``i`` has label window ``[i, i + h]``.
    embargo : int
        Extra bars after the purge zone to exclude from training.

    For a test fold ``[a, b)`` the excluded training range is
    ``[a - h, b + h + embargo)``. The left part ``[a - h, a)`` holds samples whose
    labels reach into the fold. The right part ``[b, b + h)`` holds samples
    whose label windows start inside the last test label window, so they share
    prices with the test labels. The embargo then guards against slower leakage,
    such as serially correlated features.

    Guarantees: no training label window ``[i, i + h]`` intersects any test label
    window, and every sample is tested exactly once.
    """
    n_samples = check_period(n_samples, "n_samples")
    n_splits = check_period(n_splits, "n_splits", minimum=2)
    embargo = check_period(embargo, "embargo", minimum=0)
    label_horizon = check_period(label_horizon, "label_horizon", minimum=0)
    if n_samples < n_splits:
        raise ValueError(f"n_samples ({n_samples}) must be >= n_splits ({n_splits}).")

    indices = np.arange(n_samples)
    fold_bounds = np.linspace(0, n_samples, n_splits + 1).astype(int)
    for k in range(n_splits):
        test_start, test_end = fold_bounds[k], fold_bounds[k + 1]  # [start, end)
        test_idx = indices[test_start:test_end]
        lo = test_start - label_horizon
        hi = test_end + label_horizon + embargo
        train_idx = indices[(indices < lo) | (indices >= hi)]
        yield train_idx, test_idx
