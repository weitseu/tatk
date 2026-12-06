"""Technical indicators, grouped by family.

Every indicator consumes a normalized OHLCV frame (lower-case columns; see
:func:`tatk.core.normalize_ohlcv`) and returns a Series or DataFrame aligned to
the input index, with ``NaN`` warm-up rows. A short input gives ``NaN`` rows; it
never raises. A Series is read as the close.
"""

from __future__ import annotations

from tatk.indicators.momentum import (
    cci,
    macd,
    mfi,
    roc,
    rsi,
    stochastic,
    ultimate_oscillator,
    williams_r,
)
from tatk.indicators.trend import adx, aroon, ema, sma, wma
from tatk.indicators.volatility import atr, bollinger_bands, drawdown, realized_volatility
from tatk.indicators.volume import ad_line, cmf, money_flow_multiplier, obv

__all__ = [
    # trend
    "sma",
    "ema",
    "wma",
    "adx",
    "aroon",
    # momentum
    "macd",
    "rsi",
    "stochastic",
    "cci",
    "williams_r",
    "roc",
    "ultimate_oscillator",
    "mfi",
    # volatility
    "bollinger_bands",
    "atr",
    "realized_volatility",
    "drawdown",
    # volume
    "obv",
    "cmf",
    "ad_line",
    "money_flow_multiplier",
]
