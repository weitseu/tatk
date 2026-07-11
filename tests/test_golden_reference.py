"""Golden-value tests against an independent reference implementation.

Pins our indicators to ``pandas-ta`` within tolerance so future refactors can't
silently drift from the standard definitions. Skipped automatically when the
optional ``pandas-ta`` dependency is absent (``pip install tatk[reference]``).

Note: ``pandas-ta`` uses Wilder smoothing for RSI/ATR/ADX, so we compare against
our ``wilder=True`` defaults.
"""

from __future__ import annotations

import numpy as np
import pytest

pta = pytest.importorskip("pandas_ta")

import tatk  # noqa: E402  (must follow importorskip so the module skips cleanly)


def _close_after_warmup(a, b, warmup, rtol=1e-6, atol=1e-6):
    a = np.asarray(a, dtype=float)[warmup:]
    b = np.asarray(b, dtype=float)[warmup:]
    mask = ~(np.isnan(a) | np.isnan(b))
    np.testing.assert_allclose(a[mask], b[mask], rtol=rtol, atol=atol)


def test_rsi_matches_pandas_ta(ohlcv):
    ours = tatk.rsi(ohlcv, period=14, wilder=True)
    ref = pta.rsi(ohlcv["close"], length=14)
    _close_after_warmup(ours, ref, warmup=30, rtol=1e-4, atol=1e-4)


def test_atr_matches_pandas_ta(ohlcv):
    ours = tatk.atr(ohlcv, period=14, wilder=True)
    ref = pta.atr(ohlcv["high"], ohlcv["low"], ohlcv["close"], length=14, mamode="rma")
    _close_after_warmup(ours, ref, warmup=30, rtol=1e-4, atol=1e-4)


def test_sma_matches_pandas_ta(ohlcv):
    ours = tatk.sma(ohlcv, period=20)
    ref = pta.sma(ohlcv["close"], length=20)
    _close_after_warmup(ours, ref, warmup=25)


def test_macd_matches_pandas_ta(ohlcv):
    ours = tatk.macd(ohlcv)
    ref = pta.macd(ohlcv["close"], fast=12, slow=26, signal=9)
    _close_after_warmup(ours["macd"], ref.iloc[:, 0], warmup=40, rtol=1e-4, atol=1e-4)
