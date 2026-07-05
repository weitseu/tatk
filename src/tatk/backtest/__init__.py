"""Vectorized backtesting and performance analytics.

>>> import tatk
>>> from tatk import backtest
>>> df = tatk.data.load_yfinance("SPY", start="2010-01-01")
>>> rsi = tatk.rsi(df, 14)
>>> positions = (rsi < 30).astype(float)          # long when oversold
>>> result = backtest.run_backtest(positions, df, cost=0.0005)
>>> result.summary()
"""

from __future__ import annotations

from tatk.backtest.engine import BacktestResult, run_backtest
from tatk.backtest.metrics import (
    annualized_return,
    annualized_volatility,
    calmar_ratio,
    deflated_sharpe_ratio,
    hit_rate,
    max_drawdown,
    performance_summary,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
    sortino_ratio,
)

__all__ = [
    "BacktestResult",
    "run_backtest",
    "annualized_return",
    "annualized_volatility",
    "calmar_ratio",
    "deflated_sharpe_ratio",
    "hit_rate",
    "max_drawdown",
    "performance_summary",
    "probabilistic_sharpe_ratio",
    "sharpe_ratio",
    "sortino_ratio",
]
