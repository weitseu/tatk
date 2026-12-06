"""Cross-check every non-trivial indicator against an independent implementation.

The point of these tests is to catch *formula* errors -- a wrong smoothing, a
transposed sign, an off-by-one window -- that unit tests on bounds and shapes
cannot see. To do that credibly the reference must not share code with the thing
it is checking, so everything below is written directly from the published
formula as an explicit loop over numpy arrays, using no part of ``tatk.core``.

The comparison starts at bar 0: the warm-up mask (which rows are ``NaN``) must
match exactly, and so must every value after it. Warm-up is where conventions
differ most, so it is where a test is most useful.

Smoothing conventions encoded here:

* Wilder's RMA (RSI, ATR, ADX) is seeded with the mean of the first ``n``
  values and then follows ``y = y + (x - y) / n`` (Wilder, 1978).
* The conventional EMA (MACD, ``ema``) is seeded on the first value, with
  ``alpha = 2 / (n + 1)``, and hidden for its first ``n - 1`` rows.
"""

from __future__ import annotations

import numpy as np
import pytest

import tatk

# --------------------------------------------------------------------------- #
# Independent reference implementations (explicit loops, straight from formula)
# --------------------------------------------------------------------------- #


def rma(x: np.ndarray, n: int) -> np.ndarray:
    """Wilder's smoothing: SMA of the first n valid values, then alpha = 1/n."""
    out = np.full(len(x), np.nan)
    seen: list[float] = []
    prev = None
    for i, v in enumerate(x):
        if np.isnan(v):
            continue
        if prev is None:
            seen.append(v)
            if len(seen) == n:
                prev = sum(seen) / n
                out[i] = prev
        else:
            prev = prev + (v - prev) / n
            out[i] = prev
    return out


def ema_raw(x: np.ndarray, n: int) -> np.ndarray:
    """Conventional EMA, alpha = 2/(n+1), seeded on the first value, no mask."""
    alpha = 2.0 / (n + 1.0)
    out = np.empty(len(x))
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1 - alpha) * out[i - 1]
    return out


def ema(x: np.ndarray, n: int) -> np.ndarray:
    out = ema_raw(x, n)
    out[: n - 1] = np.nan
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


def ratio_oscillator(up: float, down: float) -> float:
    if np.isnan(up) or np.isnan(down):
        return np.nan
    if down == 0:
        return 50.0 if up == 0 else 100.0
    return 100.0 - 100.0 / (1.0 + up / down)


def ref_rsi(c: np.ndarray, n: int = 14) -> np.ndarray:
    delta = np.diff(c, prepend=np.nan)
    gain = np.where(np.isnan(delta), np.nan, np.clip(delta, 0, None))
    loss = np.where(np.isnan(delta), np.nan, np.clip(-delta, 0, None))
    avg_gain, avg_loss = rma(gain, n), rma(loss, n)
    return np.array([ratio_oscillator(g, lo) for g, lo in zip(avg_gain, avg_loss, strict=True)])


def ref_atr(h: np.ndarray, low: np.ndarray, c: np.ndarray, n: int = 14) -> np.ndarray:
    return rma(true_range(h, low, c), n)


def ref_adx(h: np.ndarray, low: np.ndarray, c: np.ndarray, n: int = 14):
    size = len(c)
    plus_dm = np.full(size, np.nan)
    minus_dm = np.full(size, np.nan)
    tr = np.full(size, np.nan)
    for i in range(1, size):
        up, down = h[i] - h[i - 1], low[i - 1] - low[i]
        plus_dm[i] = up if (up > down and up > 0) else 0.0
        minus_dm[i] = down if (down > up and down > 0) else 0.0
        tr[i] = max(h[i] - low[i], abs(h[i] - c[i - 1]), abs(low[i] - c[i - 1]))
    atr = rma(tr, n)
    plus_di = 100.0 * rma(plus_dm, n) / atr
    minus_di = 100.0 * rma(minus_dm, n) / atr
    dx = np.full(size, np.nan)
    for i in range(size):
        s = plus_di[i] + minus_di[i]
        if not np.isnan(s):
            dx[i] = 0.0 if s == 0 else 100.0 * abs(plus_di[i] - minus_di[i]) / s
    return plus_di, minus_di, rma(dx, n)


def ref_macd(c: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9):
    macd = ema_raw(c, fast) - ema_raw(c, slow)
    sig = ema_raw(macd, signal)
    macd[: slow - 1] = np.nan
    sig[: slow + signal - 2] = np.nan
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
        out[i] = ratio_oscillator(pos, neg)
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


def ref_mfm(h, low, c):
    return np.array(
        [0.0 if hi == lo else ((cl - lo) - (hi - cl)) / (hi - lo) for hi, lo, cl in zip(h, low, c, strict=True)]
    )


def ref_cmf(h, low, c, v, n: int = 21):
    mfv = ref_mfm(h, low, c) * v
    out = np.full(len(c), np.nan)
    for i in range(n - 1, len(c)):
        out[i] = mfv[i - n + 1 : i + 1].sum() / v[i - n + 1 : i + 1].sum()
    return out


def ref_ad_line(h, low, c, v):
    return np.cumsum(ref_mfm(h, low, c) * v)


def ref_obv(c, v):
    out = np.zeros(len(c))
    for i in range(1, len(c)):
        step = v[i] if c[i] > c[i - 1] else (-v[i] if c[i] < c[i - 1] else 0.0)
        out[i] = out[i - 1] + step
    return out


def ref_aroon(h, low, n: int = 14):
    """Chande's Aroon over n+1 bars; a tied extreme counts at its latest bar."""
    up = np.full(len(h), np.nan)
    down = np.full(len(h), np.nan)
    for i in range(n, len(h)):
        hw, lw = h[i - n : i + 1], low[i - n : i + 1]
        last_max = max(j for j in range(n + 1) if hw[j] == hw.max())
        last_min = max(j for j in range(n + 1) if lw[j] == lw.min())
        up[i] = 100.0 * last_max / n  # last_max = n means "today"
        down[i] = 100.0 * last_min / n
    return up, down


def ref_ultimate(h, low, c, periods=(7, 14, 28), weights=(4.0, 2.0, 1.0)):
    size = len(c)
    bp = np.full(size, np.nan)
    tr = np.full(size, np.nan)
    for i in range(1, size):
        true_low = min(low[i], c[i - 1])
        bp[i] = c[i] - true_low
        tr[i] = max(h[i], c[i - 1]) - true_low
    out = np.full(size, np.nan)
    for i in range(max(periods), size):
        avgs = [bp[i - p + 1 : i + 1].sum() / tr[i - p + 1 : i + 1].sum() for p in periods]
        out[i] = 100.0 * sum(a * w for a, w in zip(avgs, weights, strict=True)) / sum(weights)
    return out


def ref_realized_vol(c, n: int = 20, ppy: int = 252):
    out = np.full(len(c), np.nan)
    for i in range(n, len(c)):
        r = [np.log(c[j] / c[j - 1]) for j in range(i - n + 1, i + 1)]
        out[i] = np.sqrt(ppy / n * sum(x * x for x in r))
    return out


def ref_drawdown(c, window: int | None):
    out = np.empty(len(c))
    for i in range(len(c)):
        start = 0 if window is None else max(0, i - window + 1)
        out[i] = c[i] / c[start : i + 1].max() - 1.0
    return out


def ref_bollinger(c, n: int = 20, k: float = 2.0):
    middle = sma(c, n)
    std = np.full(len(c), np.nan)
    for i in range(n - 1, len(c)):
        std[i] = c[i - n + 1 : i + 1].std(ddof=0)  # population std, as charts use
    upper, lower = middle + k * std, middle - k * std
    return middle, upper, lower, (upper - lower) / middle, (c - lower) / (upper - lower)


# --------------------------------------------------------------------------- #
# Comparisons
# --------------------------------------------------------------------------- #


def assert_matches(actual, expected, tol: float = 1e-9):
    """Same NaN mask from bar 0, and equal values wherever both are defined."""
    a = np.asarray(actual, dtype=float)
    e = np.asarray(expected, dtype=float)
    assert a.shape == e.shape
    assert not np.isnan(e).all(), "reference produced no values -- bad test"
    nan_a, nan_e = np.isnan(a), np.isnan(e)
    mismatch = np.flatnonzero(nan_a != nan_e)
    assert mismatch.size == 0, f"NaN mask differs first at row {mismatch[:5]}"
    np.testing.assert_allclose(a[~nan_a], e[~nan_e], rtol=tol, atol=tol)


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


@pytest.mark.parametrize("n", [2, 5, 14])
def test_rsi_matches_reference(ohlcv, arrays, n):
    _, _, c, _ = arrays
    assert_matches(tatk.rsi(ohlcv, n), ref_rsi(c, n))


@pytest.mark.parametrize("n", [1, 5, 14])
def test_atr_matches_reference(ohlcv, arrays, n):
    h, low, c, _ = arrays
    assert_matches(tatk.atr(ohlcv, n), ref_atr(h, low, c, n))


@pytest.mark.parametrize("n", [3, 14])
def test_adx_matches_reference(ohlcv, arrays, n):
    h, low, c, _ = arrays
    plus_di, minus_di, adx = ref_adx(h, low, c, n)
    out = tatk.adx(ohlcv, n)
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


def test_ad_line_matches_reference(ohlcv, arrays):
    h, low, c, v = arrays
    assert_matches(tatk.ad_line(ohlcv), ref_ad_line(h, low, c, v))


def test_obv_matches_reference(ohlcv, arrays):
    _, _, c, v = arrays
    assert_matches(tatk.obv(ohlcv), ref_obv(c, v))


@pytest.mark.parametrize("n", [5, 14, 25])
def test_aroon_matches_reference(ohlcv, arrays, n):
    h, low, _, _ = arrays
    up, down = ref_aroon(h, low, n)
    out = tatk.aroon(ohlcv, n)
    assert_matches(out["aroon_up"], up)
    assert_matches(out["aroon_down"], down)


def test_aroon_ties_match_reference_on_rounded_prices(ohlcv):
    # Rounding to whole units creates many tied highs and lows.
    rounded = ohlcv.round(0)
    up, down = ref_aroon(rounded["high"].to_numpy(), rounded["low"].to_numpy(), 14)
    out = tatk.aroon(rounded, 14)
    assert_matches(out["aroon_up"], up)
    assert_matches(out["aroon_down"], down)


def test_ultimate_oscillator_matches_reference(ohlcv, arrays):
    h, low, c, _ = arrays
    assert_matches(tatk.ultimate_oscillator(ohlcv), ref_ultimate(h, low, c))


def test_realized_volatility_matches_reference(ohlcv, arrays):
    _, _, c, _ = arrays
    assert_matches(tatk.realized_volatility(ohlcv, 20), ref_realized_vol(c, 20))


@pytest.mark.parametrize("window", [None, 1, 30])
def test_drawdown_matches_reference(ohlcv, arrays, window):
    _, _, c, _ = arrays
    assert_matches(tatk.drawdown(ohlcv, window=window), ref_drawdown(c, window))


def test_bollinger_matches_reference(ohlcv, arrays):
    _, _, c, _ = arrays
    middle, upper, lower, bandwidth, percent_b = ref_bollinger(c, 20, 2.0)
    out = tatk.bollinger_bands(ohlcv, 20, 2.0)
    assert_matches(out["middle"], middle)
    assert_matches(out["upper"], upper)
    assert_matches(out["lower"], lower)
    assert_matches(out["bandwidth"], bandwidth)
    assert_matches(out["percent_b"], percent_b)
