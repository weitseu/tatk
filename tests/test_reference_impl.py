"""Cross-check every non-trivial indicator against an independent implementation.

The point of these tests is to catch *formula* errors -- a wrong smoothing, a
transposed sign, an off-by-one window -- that unit tests on bounds and shapes
cannot see. To do that credibly the reference must not share code with the thing
it is checking, so everything below is written directly from the published
formula as an explicit loop over numpy arrays, using no part of ``tatk.core``.

(This file previously compared against ``pandas-ta``. That package no longer
publishes a release installable on Python < 3.12, which broke CI; depending on a
third-party library to certify our correctness was the wrong call anyway. The
formulas are the ground truth, so we encode them here.)

Smoothing convention: Wilder's recursion is seeded on the first observation
(``rma[0] = x[0]``), matching ``ewm(alpha=1/n, adjust=False)``. Some texts seed
with the SMA of the first ``n`` bars instead; the two converge exponentially and
differ only during warm-up, which is why the comparisons below skip it.
"""

from __future__ import annotations

import numpy as np
import pytest

import tatk

# --------------------------------------------------------------------------- #
# Independent reference implementations (explicit loops, straight from formula)
# --------------------------------------------------------------------------- #


def rma(x: np.ndarray, n: int) -> np.ndarray:
    """Wilder's smoothing, alpha = 1/n, seeded on the first non-NaN value."""
    out = np.full(len(x), np.nan)
    prev = None
    for i, v in enumerate(x):
        if np.isnan(v):
            continue
        prev = v if prev is None else prev + (v - prev) / n
        out[i] = prev
    return out


def ema(x: np.ndarray, n: int) -> np.ndarray:
    """Conventional EMA, alpha = 2/(n+1), seeded on the first value."""
    alpha = 2.0 / (n + 1.0)
    out = np.empty(len(x))
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1 - alpha) * out[i - 1]
    return out


def sma(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    for i in range(n - 1, len(x)):
        out[i] = x[i - n + 1 : i + 1].mean()
    return out


def wma(x: np.ndarray, n: int) -> np.ndarray:
    w = np.arange(1, n + 1, dtype=float)
    out = np.full(len(x), np.nan)
    for i in range(n - 1, len(x)):
        out[i] = np.dot(x[i - n + 1 : i + 1], w) / w.sum()
    return out


def true_range(h: np.ndarray, low: np.ndarray, c: np.ndarray) -> np.ndarray:
    out = np.empty(len(h))
    out[0] = h[0] - low[0]  # no prior close on the first bar
    for i in range(1, len(h)):
        out[i] = max(h[i] - low[i], abs(h[i] - c[i - 1]), abs(low[i] - c[i - 1]))
    return out


def ref_rsi(c: np.ndarray, n: int = 14) -> np.ndarray:
    delta = np.diff(c, prepend=np.nan)
    gain, loss = np.clip(delta, 0, None), np.clip(-delta, 0, None)
    avg_gain, avg_loss = rma(gain, n), rma(loss, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    return np.where(avg_loss == 0, 100.0, rsi)  # no losses -> RSI 100 by convention


def ref_atr(h: np.ndarray, low: np.ndarray, c: np.ndarray, n: int = 14) -> np.ndarray:
    return rma(true_range(h, low, c), n)


def ref_adx(h: np.ndarray, low: np.ndarray, c: np.ndarray, n: int = 14):
    up = np.diff(h, prepend=np.nan)
    down = -np.diff(low, prepend=np.nan)
    with np.errstate(invalid="ignore"):
        plus_dm = np.where((up > down) & (up > 0), up, 0.0)
        minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    atr = rma(true_range(h, low, c), n)
    plus_di = 100.0 * rma(plus_dm, n) / atr
    minus_di = 100.0 * rma(minus_dm, n) / atr
    di_sum = plus_di + minus_di
    with np.errstate(divide="ignore", invalid="ignore"):
        dx = 100.0 * np.abs(plus_di - minus_di) / np.where(di_sum == 0, np.nan, di_sum)
    return plus_di, minus_di, rma(np.nan_to_num(dx, nan=0.0), n)


def ref_macd(c: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9):
    macd = ema(c, fast) - ema(c, slow)
    sig = ema(macd, signal)
    return macd, sig, macd - sig


def ref_stochastic(h, low, c, k: int = 14, d: int = 3):
    percent_k = np.full(len(c), np.nan)
    for i in range(k - 1, len(c)):
        hh, ll = h[i - k + 1 : i + 1].max(), low[i - k + 1 : i + 1].min()
        percent_k[i] = 100.0 * (c[i] - ll) / (hh - ll)
    return percent_k, sma(percent_k, d)


def ref_williams_r(h, low, c, n: int = 14):
    out = np.full(len(c), np.nan)
    for i in range(n - 1, len(c)):
        hh, ll = h[i - n + 1 : i + 1].max(), low[i - n + 1 : i + 1].min()
        out[i] = -100.0 * (hh - c[i]) / (hh - ll)
    return out


def ref_mfi(h, low, c, v, n: int = 14):
    tp = (h + low + c) / 3.0
    rmf = tp * v
    out = np.full(len(c), np.nan)
    for i in range(n, len(c)):
        pos = sum(rmf[j] for j in range(i - n + 1, i + 1) if tp[j] > tp[j - 1])
        neg = sum(rmf[j] for j in range(i - n + 1, i + 1) if tp[j] < tp[j - 1])
        out[i] = 100.0 if neg == 0 else 100.0 - 100.0 / (1.0 + pos / neg)
    return out


def ref_cci(h, low, c, n: int = 20):
    """Lambert's CCI: the MAD measures each window against *its own* mean."""
    tp = (h + low + c) / 3.0
    out = np.full(len(c), np.nan)
    for i in range(n - 1, len(c)):
        window = tp[i - n + 1 : i + 1]
        mean = window.mean()
        mad = np.abs(window - mean).mean()
        out[i] = (tp[i] - mean) / (0.015 * mad)
    return out


def ref_roc(c, n: int = 12):
    out = np.full(len(c), np.nan)
    for i in range(n, len(c)):
        out[i] = 100.0 * (c[i] - c[i - n]) / c[i - n]
    return out


def ref_cmf(h, low, c, v, n: int = 21):
    with np.errstate(divide="ignore", invalid="ignore"):
        mfm = np.where(h == low, 0.0, ((c - low) - (h - c)) / (h - low))
    mfv = mfm * v
    out = np.full(len(c), np.nan)
    for i in range(n - 1, len(c)):
        out[i] = mfv[i - n + 1 : i + 1].sum() / v[i - n + 1 : i + 1].sum()
    return out


# --------------------------------------------------------------------------- #
# Comparisons
# --------------------------------------------------------------------------- #
WARMUP = 40  # skip warm-up rows, where seeding conventions legitimately differ


def assert_matches(actual, expected, warmup: int = WARMUP, tol: float = 1e-9):
    a = np.asarray(actual, dtype=float)[warmup:]
    e = np.asarray(expected, dtype=float)[warmup:]
    assert not np.isnan(e).all(), "reference produced no values -- bad test"
    mask = ~(np.isnan(a) | np.isnan(e))
    assert mask.sum() > 50, "too few comparable points"
    np.testing.assert_allclose(a[mask], e[mask], rtol=tol, atol=tol)


@pytest.fixture
def arrays(ohlcv):
    return (
        ohlcv["high"].to_numpy(float),
        ohlcv["low"].to_numpy(float),
        ohlcv["close"].to_numpy(float),
        ohlcv["volume"].to_numpy(float),
    )


def test_sma_matches_reference(ohlcv, arrays):
    _, _, c, _ = arrays
    assert_matches(tatk.sma(ohlcv, 20), sma(c, 20))


def test_ema_matches_reference(ohlcv, arrays):
    _, _, c, _ = arrays
    assert_matches(tatk.ema(ohlcv, 20), ema(c, 20))


def test_wma_matches_reference(ohlcv, arrays):
    _, _, c, _ = arrays
    assert_matches(tatk.wma(ohlcv, 20), wma(c, 20))


def test_rsi_matches_reference(ohlcv, arrays):
    _, _, c, _ = arrays
    assert_matches(tatk.rsi(ohlcv, 14), ref_rsi(c, 14))


def test_atr_matches_reference(ohlcv, arrays):
    h, low, c, _ = arrays
    assert_matches(tatk.atr(ohlcv, 14), ref_atr(h, low, c, 14))


def test_adx_matches_reference(ohlcv, arrays):
    h, low, c, _ = arrays
    plus_di, minus_di, adx = ref_adx(h, low, c, 14)
    out = tatk.adx(ohlcv, 14)
    assert_matches(out["plus_di"], plus_di)
    assert_matches(out["minus_di"], minus_di)
    assert_matches(out["adx"], adx)


def test_macd_matches_reference(ohlcv, arrays):
    _, _, c, _ = arrays
    macd, signal, hist = ref_macd(c)
    out = tatk.macd(ohlcv)
    assert_matches(out["macd"], macd)
    assert_matches(out["signal"], signal)
    assert_matches(out["histogram"], hist)


def test_stochastic_matches_reference(ohlcv, arrays):
    h, low, c, _ = arrays
    k, d = ref_stochastic(h, low, c)
    out = tatk.stochastic(ohlcv)
    assert_matches(out["percent_k"], k)
    assert_matches(out["percent_d"], d)


def test_williams_r_matches_reference(ohlcv, arrays):
    h, low, c, _ = arrays
    assert_matches(tatk.williams_r(ohlcv, 14), ref_williams_r(h, low, c, 14))


def test_cci_matches_reference(ohlcv, arrays):
    h, low, c, _ = arrays
    assert_matches(tatk.cci(ohlcv, 20), ref_cci(h, low, c, 20))


def test_roc_matches_reference(ohlcv, arrays):
    _, _, c, _ = arrays
    assert_matches(tatk.roc(ohlcv, 12), ref_roc(c, 12))


def test_mfi_matches_reference(ohlcv, arrays):
    h, low, c, v = arrays
    assert_matches(tatk.mfi(ohlcv, 14), ref_mfi(h, low, c, v, 14))


def test_cmf_matches_reference(ohlcv, arrays):
    h, low, c, v = arrays
    assert_matches(tatk.cmf(ohlcv, 21), ref_cmf(h, low, c, v, 21))


def test_bollinger_matches_reference(ohlcv, arrays):
    _, _, c, _ = arrays
    n, k = 20, 2.0
    middle = sma(c, n)
    std = np.full(len(c), np.nan)
    for i in range(n - 1, len(c)):
        std[i] = c[i - n + 1 : i + 1].std(ddof=0)  # population std, as charts use
    out = tatk.bollinger_bands(ohlcv, n, k)
    assert_matches(out["middle"], middle)
    assert_matches(out["upper"], middle + k * std)
    assert_matches(out["lower"], middle - k * std)
