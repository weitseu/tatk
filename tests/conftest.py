"""Shared fixtures: deterministic synthetic OHLCV so tests need no network."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _make_ohlcv(n: int = 300, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Geometric random walk for close, then build a self-consistent OHLC bar.
    returns = rng.normal(0.0005, 0.02, size=n)
    close = 100 * np.exp(np.cumsum(returns))
    open_ = np.empty(n)
    open_[0] = close[0]
    open_[1:] = close[:-1]  # open = prior close (typical for equities)
    spread = np.abs(rng.normal(0.0, 0.01, size=n)) * close
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    volume = rng.integers(1_000_000, 5_000_000, size=n).astype(float)
    idx = pd.date_range("2022-01-03", periods=n, freq="B")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    return _make_ohlcv()


@pytest.fixture
def all_indicators():
    """Every public indicator as (name, callable) taking only the OHLCV frame."""
    import tatk

    return {
        "sma": tatk.sma,
        "ema": tatk.ema,
        "wma": tatk.wma,
        "adx": tatk.adx,
        "aroon": tatk.aroon,
        "macd": tatk.macd,
        "rsi": tatk.rsi,
        "stochastic": tatk.stochastic,
        "cci": tatk.cci,
        "williams_r": tatk.williams_r,
        "roc": tatk.roc,
        "ultimate_oscillator": tatk.ultimate_oscillator,
        "mfi": tatk.mfi,
        "bollinger_bands": tatk.bollinger_bands,
        "atr": tatk.atr,
        "realized_volatility": tatk.realized_volatility,
        "drawdown": tatk.drawdown,
        "obv": tatk.obv,
        "cmf": tatk.cmf,
        "ad_line": tatk.ad_line,
    }
