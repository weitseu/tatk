"""Tests for the synthetic sample-data generators."""

from __future__ import annotations

import pandas as pd

import tatk
from tatk import data


def test_sample_ohlcv_contract():
    df = data.sample_ohlcv(n=300)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert len(df) == 300
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df[["open", "high", "low", "close"]].notna().all().all()


def test_sample_ohlcv_bar_consistency():
    df = data.sample_ohlcv(n=400)
    assert (df["high"] >= df["low"]).all()
    assert (df["high"] >= df[["open", "close"]].max(axis=1) - 1e-9).all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1) + 1e-9).all()
    assert (df["volume"] > 0).all()


def test_sample_ohlcv_deterministic():
    a = data.sample_ohlcv(seed=1)
    b = data.sample_ohlcv(seed=1)
    c = data.sample_ohlcv(seed=2)
    pd.testing.assert_frame_equal(a, b)
    assert not a["close"].equals(c["close"])


def test_sample_universe():
    panel = data.sample_universe(tickers=["X", "Y", "Z"], n=250)
    assert set(panel) == {"X", "Y", "Z"}
    for df in panel.values():
        assert len(df) == 250
        assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    # Distinct assets, common calendar.
    assert not panel["X"]["close"].equals(panel["Y"]["close"])
    assert panel["X"].index.equals(panel["Z"].index)


def test_samples_feed_indicators():
    df = data.sample_ohlcv(n=300)
    assert tatk.rsi(df, 14).dropna().between(0, 100).all()
    assert tatk.adx(df, 14)["adx"].dropna().between(0, 100).all()
