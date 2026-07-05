"""tatk -- Technical Analysis ToolKit.

A correctness-first library of technical indicators for quantitative research,
backtesting and trading. Indicators are point-in-time (no look-ahead), Wilder-
correct where it matters (RSI/ATR/ADX), and decoupled from any data source.

Quick start
-----------
>>> import tatk
>>> df = tatk.data.load_yfinance("NVDA", start="2024-01-01")  # normalized OHLCV
>>> rsi = tatk.rsi(df, period=14)
>>> bb = tatk.bollinger_bands(df, period=20, std_dev=2.0)

If you already have a DataFrame, normalize it first::

>>> df = tatk.normalize_ohlcv(my_frame)   # handles casing & yfinance MultiIndex
"""

from __future__ import annotations

from tatk import backtest, data, portfolio, research, signals
from tatk.core.validation import normalize_ohlcv
from tatk.indicators import (
    ad_line,
    adx,
    aroon,
    atr,
    bollinger_bands,
    cci,
    cmf,
    ema,
    macd,
    mfi,
    money_flow_multiplier,
    obv,
    roc,
    rsi,
    sma,
    stochastic,
    ultimate_oscillator,
    williams_r,
    wma,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "backtest",
    "data",
    "portfolio",
    "research",
    "signals",
    "normalize_ohlcv",
    # indicators (flat convenience API)
    "sma",
    "ema",
    "wma",
    "adx",
    "aroon",
    "macd",
    "rsi",
    "stochastic",
    "cci",
    "williams_r",
    "roc",
    "ultimate_oscillator",
    "mfi",
    "bollinger_bands",
    "atr",
    "obv",
    "cmf",
    "ad_line",
    "money_flow_multiplier",
]
