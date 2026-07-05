"""Data-layer normalization, including the yfinance MultiIndex case."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tatk import normalize_ohlcv


def test_titlecase_columns():
    df = pd.DataFrame(
        {"Open": [1.0], "High": [2.0], "Low": [0.5], "Close": [1.5], "Volume": [100.0]}
    )
    out = normalize_ohlcv(df)
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]


def test_adj_close_maps_to_close_when_no_close():
    df = pd.DataFrame({"Adj Close": [1.5], "Volume": [100.0]})
    out = normalize_ohlcv(df)
    assert "close" in out.columns
    assert out["close"].iloc[0] == 1.5


def test_yfinance_multiindex_single_ticker():
    # Mimic yf.download("NVDA") -> columns like ("Close", "NVDA").
    cols = pd.MultiIndex.from_product(
        [["Open", "High", "Low", "Close", "Volume"], ["NVDA"]]
    )
    data = np.arange(10 * 5, dtype=float).reshape(10, 5)
    df = pd.DataFrame(data, columns=cols, index=pd.date_range("2024-01-01", periods=10))
    out = normalize_ohlcv(df, ticker="NVDA")
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert not isinstance(out.columns, pd.MultiIndex)
    # Columns must be 1-D Series now (this is what the .values.flatten() hack fixed).
    assert out["close"].ndim == 1


def test_sorts_unsorted_datetime_index():
    idx = pd.to_datetime(["2024-01-03", "2024-01-01", "2024-01-02"])
    df = pd.DataFrame({"Close": [3.0, 1.0, 2.0]}, index=idx)
    out = normalize_ohlcv(df)
    assert out.index.is_monotonic_increasing
    assert list(out["close"]) == [1.0, 2.0, 3.0]
