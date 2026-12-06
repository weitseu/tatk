# Guide

A tour of every public function, one notebook per module. The notebooks use
synthetic data (`tatk.data.sample_ohlcv`), so they run offline and give the same
output each time. They are committed without output: run them to see the
charts. Swap in `tatk.data.load_yfinance(...)` for real data.

| # | Notebook | Covers |
| --- | --- | --- |
| 00 | [Overview](00_overview.ipynb) | how the modules fit together |
| 01 | [Data and core](01_data_and_core.ipynb) | `load_yfinance`, `load_csv`, `sample_ohlcv`, `sample_universe`, `normalize_ohlcv`, validation helpers, smoothing primitives |
| 02 | [Indicators](02_indicators.ipynb) | all 21 indicators |
| 03 | [Research](03_research.ipynb) | `forward_return`, `quantile_returns`, `information_coefficient`, `ic_decay`, `rolling_ic`, `event_study`, `walk_forward_splits`, `purged_kfold` |
| 04 | [Backtesting](04_backtesting.ipynb) | `run_backtest` and the performance metrics |
| 05 | [Signals](05_signals.ipynb) | crossovers, threshold masks, combinators, `positions_from_signals`, multi-timeframe and multi-asset helpers |
| 06 | [Portfolio](06_portfolio.ipynb) | weighting schemes, `run_portfolio_backtest`, `probability_of_backtest_overfitting` |

To run them:

```bash
pip install -e ".[data,viz,dev]"
jupyter lab examples/guide/
```

For a single script instead, see [`examples/showcase.py`](../showcase.py).
