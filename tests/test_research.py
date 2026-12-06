"""Tests for the research/validation harness.

Emphasis on the properties that make results trustworthy: correct forward-return
alignment, a perfect predictor scoring IC ~ 1, and cross-validation splits that
provably contain no leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import tatk
from tatk import research


# --------------------------------------------------------------------------- #
# Labeling
# --------------------------------------------------------------------------- #
def test_forward_return_alignment_known_values():
    close = pd.Series([100.0, 110.0, 121.0, 133.1])
    df = pd.DataFrame({"close": close})
    fwd = research.forward_return(df, horizon=1, method="simple")
    # r_t = P[t+1]/P[t]-1 == 0.10 for each geometric step; last is NaN.
    np.testing.assert_allclose(fwd.iloc[:3].to_numpy(), [0.10, 0.10, 0.10])
    assert np.isnan(fwd.iloc[-1])


def test_forward_return_is_point_in_time_label():
    # Appending future bars must not change earlier forward-return values within
    # the still-defined region.
    df = pd.DataFrame({"close": np.linspace(100, 200, 50)})
    full = research.forward_return(df, horizon=5)
    part = research.forward_return(df.iloc[:30], horizon=5)
    # Only the first 30-5 rows are defined in the prefix; compare those.
    pd.testing.assert_series_equal(part.iloc[:25], full.iloc[:25])


def test_log_return_additivity():
    df = pd.DataFrame({"close": [100.0, 105.0, 110.25]})
    r2 = research.forward_return(df, horizon=2, method="log").iloc[0]
    r1a = research.forward_return(df, horizon=1, method="log").iloc[0]
    r1b = research.forward_return(df, horizon=1, method="log").iloc[1]
    assert r2 == pytest.approx(r1a + r1b)


# --------------------------------------------------------------------------- #
# Information Coefficient
# --------------------------------------------------------------------------- #
def test_perfect_predictor_has_unit_ic():
    fwd = pd.Series(np.random.default_rng(0).normal(size=200))
    feature = fwd.shift(1)  # feature[t] equals the return realized after t
    # Align so feature predicts the *next* return exactly.
    feat = fwd.copy()
    forward = fwd.copy()
    res = research.information_coefficient(feat, forward, method="pearson")
    assert res.ic == pytest.approx(1.0, abs=1e-9)
    assert res.n == 200
    _ = feature  # silence unused


def test_noise_has_near_zero_ic():
    rng = np.random.default_rng(1)
    feat = pd.Series(rng.normal(size=500))
    fwd = pd.Series(rng.normal(size=500))
    res = research.information_coefficient(feat, fwd, method="spearman")
    assert abs(res.ic) < 0.15  # no systematic relationship


def test_ic_decay_shape(ohlcv):
    rsi = tatk.rsi(ohlcv, 14)
    out = research.ic_decay(rsi, ohlcv, horizons=(1, 5, 10))
    assert list(out.index) == [1, 5, 10]
    assert set(["ic", "n", "t_stat", "p_value"]).issubset(out.columns)
    assert (out["n"] > 0).all()


def test_rolling_ic_runs(ohlcv):
    rsi = tatk.rsi(ohlcv, 14)
    fwd = research.forward_return(ohlcv, horizon=5)
    ric = research.rolling_ic(rsi, fwd, window=63)
    assert len(ric) == len(ohlcv)
    assert ric.dropna().between(-1, 1).all()


# --------------------------------------------------------------------------- #
# Event study
# --------------------------------------------------------------------------- #
def test_event_study_detects_constructed_edge():
    # Build a series where a flagged bar is reliably followed by an up move.
    rng = np.random.default_rng(3)
    n = 600
    signal = pd.Series(rng.random(n) < 0.1)
    steps = rng.normal(0, 0.001, n)
    steps[signal.shift(1, fill_value=False).to_numpy()] += 0.02  # bump AFTER event
    close = 100 * np.exp(np.cumsum(steps))
    df = pd.DataFrame({"close": close})
    es = research.event_study(signal, df, horizons=(1, 3), method="log")
    assert es.loc[1, "mean"] > es.loc[1, "baseline"]  # positive excess
    assert es.loc[1, "t_stat"] > 2  # statistically meaningful


def test_event_study_no_events_gives_empty_rows(ohlcv):
    es = research.event_study(pd.Series(False, index=ohlcv.index), ohlcv, horizons=(1, 5))
    assert list(es.index) == [1, 5]
    assert (es["n"] == 0).all()
    assert es["mean"].isna().all() and es["p50"].isna().all()
    assert es["baseline"].notna().all()  # the baseline still exists


# --------------------------------------------------------------------------- #
# Cross-validation
# --------------------------------------------------------------------------- #
def test_walk_forward_is_ordered_and_disjoint():
    splits = list(research.walk_forward_splits(100, train_size=40, test_size=10))
    assert splits
    for train, test in splits:
        assert train.max() < test.min()  # train strictly precedes test
        assert not set(train) & set(test)


def test_walk_forward_gap_respected():
    for train, test in research.walk_forward_splits(
        100, train_size=30, test_size=10, gap=5
    ):
        assert test.min() - train.max() - 1 >= 5


def test_purged_kfold_no_label_leakage():
    n, horizon, embargo = 100, 5, 2
    for train, test in research.purged_kfold(
        n, n_splits=5, embargo=embargo, label_horizon=horizon
    ):
        assert not set(train) & set(test)
        # No training label window [i, i+h] may intersect any test label window
        # [j, j+h], on either side of the fold.
        test_windows = [(j, j + horizon) for j in test]
        for i in train:
            for lo, hi in test_windows:
                assert i + horizon < lo or i > hi, (i, lo, hi)
        # Embargo: nothing in the `embargo` bars after the purge zone.
        t_hi = test.max()
        assert not any(t_hi < i <= t_hi + horizon + embargo for i in train)


def test_purged_kfold_exact_exclusion_zone():
    folds = list(research.purged_kfold(100, n_splits=5, embargo=2, label_horizon=3))
    train, test = folds[1]
    assert (test.min(), test.max()) == (20, 39)
    excluded = sorted(set(range(100)) - set(train.tolist()))
    assert excluded == list(range(17, 45))  # [20 - 3, 40 + 3 + 2)


def test_purged_kfold_covers_all_test_indices():
    n = 100
    seen: set[int] = set()
    for _, test in research.purged_kfold(n, n_splits=5):
        seen |= set(test.tolist())
    assert seen == set(range(n))
