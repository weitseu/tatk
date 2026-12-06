"""tatk -- Technical Analysis ToolKit.

Technical indicators and simple research tools for studying market behavior.
A personal research library, not a trading system. Indicators use data up to
each bar only, follow Wilder's definitions for RSI/ATR/ADX, and accept any data
source once it is normalized.

Quick start
-----------
>>> import tatk
>>> df = tatk.data.load_yfinance("NVDA", start="2024-01-01")  # normalized OHLCV
>>> rsi = tatk.rsi(df, period=14)
>>> bb = tatk.bollinger_bands(df, period=20, std_dev=2.0)

If you already have a DataFrame, normalize it first::

>>> df = tatk.normalize_ohlcv(my_frame, ticker="NVDA")  # casing, MultiIndex, tz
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
    drawdown,
    ema,
    macd,
    mfi,
    money_flow_multiplier,
    obv,
    realized_volatility,
    roc,
    rsi,
    sma,
    stochastic,
    ultimate_oscillator,
    williams_r,
    wma,
)

__version__ = "0.2.0"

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
    "realized_volatility",
    "drawdown",
    "obv",
    "cmf",
    "ad_line",
    "money_flow_multiplier",
]
