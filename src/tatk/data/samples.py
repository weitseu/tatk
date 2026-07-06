"""Deterministic synthetic sample data for docs, examples and tests.

These generators produce realistic-looking OHLCV with trends, ranges and
time-varying volatility, seeded so results are reproducible and no network is
needed. Swap ``sample_ohlcv()`` for ``load_yfinance(...)`` to use real data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tatk.core.validation import normalize_ohlcv

__all__ = ["sample_ohlcv", "sample_universe"]


def _bars_from_close(
    close: np.ndarray, rng: np.random.Generator, index: pd.DatetimeIndex
) -> pd.DataFrame:
    """Build a self-consistent OHLCV frame from a close path."""
    n = len(close)
    open_ = np.empty(n)
    open_[0] = close[0]
    open_[1:] = close[:-1]  # open = prior close
    wick = np.abs(rng.normal(0.0, 0.007, n)) * close
    high = np.maximum(open_, close) + wick
    low = np.minimum(open_, close) - wick
    ret = np.empty(n)
    ret[0] = 0.0
    ret[1:] = np.diff(close) / close[:-1]
    volume = (1_000_000 * (1 + 3 * np.abs(ret) / 0.015) * rng.uniform(0.7, 1.3, n)).round()
    return normalize_ohlcv(
        pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
            index=index,
        )
    )


def _regime_close(n: int, rng: np.random.Generator, s0: float) -> np.ndarray:
    """Regime-switching geometric random walk (trends interleaved with ranges)."""
    drift = np.zeros(n)
    i = 0
    while i < n:
        length = int(rng.integers(30, 90))
        mu = float(rng.choice([0.0013, 0.0004, 0.0, -0.0009]))
        drift[i : i + length] = mu
        i += length
    vol = 0.012 + 0.006 * np.abs(np.sin(np.linspace(0, 6 * np.pi, n)))
    ret = rng.normal(drift, vol)
    return s0 * np.exp(np.cumsum(ret))


def sample_ohlcv(
    n: int = 750,
    seed: int = 42,
    start: str = "2019-01-02",
    freq: str = "B",
    s0: float = 100.0,
) -> pd.DataFrame:
    """A single deterministic OHLCV series (~3 years of business days by default).

    The path switches between trending and ranging regimes with time-varying
    volatility, so indicators, crossovers and divergences all have something to
    react to.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq=freq)
    return _bars_from_close(_regime_close(n, rng, s0), rng, idx)


def sample_universe(
    tickers: list[str] | None = None,
    n: int = 750,
    seed: int = 7,
    start: str = "2019-01-02",
    freq: str = "B",
) -> dict[str, pd.DataFrame]:
    """A panel of deterministic OHLCV frames sharing a common market factor.

    Each asset is ``beta * market + idiosyncratic`` with its own drift, giving
    genuine cross-sectional dispersion for portfolio/momentum examples. Returns a
    ``dict[str, DataFrame]`` (a "panel") aligned on a common index.
    """
    if tickers is None:
        tickers = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH"]
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq=freq)
    market = rng.normal(0.0004, 0.010, n)

    panel: dict[str, pd.DataFrame] = {}
    for k, ticker in enumerate(tickers):
        asset_rng = np.random.default_rng(seed + 1 + k)
        beta = asset_rng.uniform(0.6, 1.4)
        idio_drift = asset_rng.normal(0.0003, 0.0004)
        idio = asset_rng.normal(idio_drift, 0.011, n)
        ret = beta * market + idio
        close = 100.0 * np.exp(np.cumsum(ret))
        panel[ticker] = _bars_from_close(close, asset_rng, idx)
    return panel
