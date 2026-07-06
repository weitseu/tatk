# tatk — Illustrated Guide

A function-by-function tour of the whole toolkit, with runnable, plotted examples.
Every notebook uses deterministic synthetic data (`tatk.data.sample_ohlcv` /
`sample_universe`) so it runs **offline and reproducibly** — swap in
`tatk.data.load_yfinance(...)` for real markets.

Read them in order; each builds on the previous.

| # | Notebook | Functions covered |
|---|----------|-------------------|
| 00 | [Overview](00_overview.ipynb) | the pipeline, install, a 12-line teaser |
| 01 | [Data & core](01_data_and_core.ipynb) | `load_yfinance`, `load_csv`, `sample_ohlcv`, `sample_universe`, `normalize_ohlcv`, `require_columns`, `require_length`, `as_series`, `sma`, `ema`, `wilder_ema`, `wma`, `true_range`, `safe_divide` |
| 02 | [Indicators](02_indicators.ipynb) | `sma`, `ema`, `wma`, `adx`, `aroon`, `macd`, `rsi`, `stochastic`, `cci`, `williams_r`, `roc`, `ultimate_oscillator`, `mfi`, `bollinger_bands`, `atr`, `obv`, `cmf`, `ad_line`, `money_flow_multiplier` |
| 03 | [Research](03_research.ipynb) | `forward_return`, `quantile_returns`, `information_coefficient`, `ic_decay`, `rolling_ic`, `event_study`, `walk_forward_splits`, `purged_kfold` |
| 04 | [Backtesting](04_backtesting.ipynb) | `run_backtest`, `performance_summary`, `annualized_return`, `annualized_volatility`, `sharpe_ratio`, `sortino_ratio`, `max_drawdown`, `calmar_ratio`, `hit_rate`, `probabilistic_sharpe_ratio`, `deflated_sharpe_ratio` |
| 05 | [Signals](05_signals.ipynb) | `crossover`, `crossunder`, `crossover_signal`, `cross_above_level`, `cross_below_level`, `above`, `below`, `between`, `rising`, `falling`, `regime`, `all_of`, `any_of`, `positions_from_signals`, `pivots`, `divergence`, `resample_ohlcv`, `multi_timeframe`, `price_matrix`, `map_indicator`, `cross_sectional_rank` |
| 06 | [Portfolio](06_portfolio.ipynb) | `equal_weight`, `top_n`, `long_short_from_score`, `inverse_volatility`, `normalize_weights`, `run_portfolio_backtest`, `probability_of_backtest_overfitting` |

## Running them

```bash
pip install -e ".[data,viz,dev]"
jupyter lab examples/guide/          # or: jupyter notebook
```

Then open `00_overview.ipynb` and run all cells. They need no network.

> Looking for a single quick script instead? See [`examples/showcase.py`](../showcase.py)
> (console) or [`examples/showcase.ipynb`](../showcase.ipynb) (one-page tour).
