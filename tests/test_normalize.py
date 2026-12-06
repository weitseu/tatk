"""Data-layer normalization, including the yfinance MultiIndex case."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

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


def test_close_wins_over_adj_close_unless_asked():
    df = pd.DataFrame({"Close": [10.0], "Adj Close": [9.0], "High": [11.0], "Low": [8.0]})
    assert normalize_ohlcv(df)["close"].iloc[0] == 10.0
    assert normalize_ohlcv(df, prefer_adjusted=True)["close"].iloc[0] == 9.0


def test_two_columns_for_one_field_raise():
    df = pd.DataFrame([[1.0, 2.0]], columns=["close", "Close"])
    with pytest.raises(ValueError, match="Two columns"):
        normalize_ohlcv(df)


def test_multiindex_several_tickers_needs_ticker():
    cols = pd.MultiIndex.from_product(
        [["Close", "High", "Low"], ["SPY", "QQQ"]], names=["Price", "Ticker"]
    )
    df = pd.DataFrame(np.arange(18.0).reshape(3, 6), columns=cols)
    with pytest.raises(ValueError, match="ticker"):
        normalize_ohlcv(df)
    out = normalize_ohlcv(df, ticker="qqq")
    assert list(out.columns) == ["high", "low", "close"]
    assert out["close"].tolist() == [1.0, 7.0, 13.0]


def test_multiindex_ticker_named_like_a_field():
    # Lowe's trades as LOW; unnamed levels with the ticker first.
    cols = pd.MultiIndex.from_product([["LOW", "SPY"], ["close", "low", "high"]])
    df = pd.DataFrame(np.arange(12.0).reshape(2, 6), columns=cols)
    out = normalize_ohlcv(df, ticker="LOW")
    assert out["close"].tolist() == [0.0, 6.0]


def test_tz_aware_index_keeps_local_date():
    idx = pd.DatetimeIndex(["2024-03-01 00:00", "2024-03-04 00:00"]).tz_localize(
        "America/New_York"
    )
    out = normalize_ohlcv(pd.DataFrame({"Close": [1.0, 2.0]}, index=idx))
    assert out.index.tz is None
    assert list(out.index.strftime("%Y-%m-%d")) == ["2024-03-01", "2024-03-04"]


def test_duplicate_dates_raise():
    idx = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-02"])
    with pytest.raises(ValueError, match="Duplicate"):
        normalize_ohlcv(pd.DataFrame({"Close": [1.0, 2.0, 3.0]}, index=idx))


def test_string_dates_and_series_input():
    s = pd.Series([2.0, 1.0], index=["2024-01-02", "2024-01-01"])
    out = normalize_ohlcv(s)
    assert list(out.columns) == ["close"]
    assert isinstance(out.index, pd.DatetimeIndex)
    assert out["close"].tolist() == [1.0, 2.0]


def test_non_numeric_values_raise():
    with pytest.raises((ValueError, TypeError)):
        normalize_ohlcv(pd.DataFrame({"Close": ["1.0", "abc"]}))
