"""Portfolio construction, multi-asset backtesting, and overfitting diagnostics.

>>> import tatk
>>> from tatk import portfolio, signals
>>> panel = {t: tatk.data.load_yfinance(t, start="2015-01-01")
...          for t in ("AAPL", "MSFT", "GOOGL", "AMZN")}
>>> prices = signals.price_matrix(panel)                 # dates x tickers
>>> mom = signals.map_indicator(panel, tatk.roc, period=63)   # 3-month momentum
>>> weights = portfolio.long_short_from_score(mom, quantile=0.25)
>>> result = portfolio.run_portfolio_backtest(weights, prices, cost=0.0005)
>>> result.summary()
"""

from __future__ import annotations

from tatk.portfolio.backtest import PortfolioResult, run_portfolio_backtest
from tatk.portfolio.construction import (
    equal_weight,
    inverse_volatility,
    long_short_from_score,
    normalize_weights,
    top_n,
)
from tatk.portfolio.pbo import PBOResult, probability_of_backtest_overfitting

__all__ = [
    "PortfolioResult",
    "run_portfolio_backtest",
    "equal_weight",
    "top_n",
    "long_short_from_score",
    "inverse_volatility",
    "normalize_weights",
    "PBOResult",
    "probability_of_backtest_overfitting",
]
