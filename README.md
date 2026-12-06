# tatk

A small Python library of technical indicators, plus a few tools for asking what
an indicator reading has meant in the past.

It is a personal research tool. I use it to monitor markets and to learn how
they behave, not to trade. It is not a trading system, and nothing here is
investment advice.

## What it does

- **Computes indicators.** 21 of them: moving averages, RSI, MACD, ADX,
  Bollinger Bands, ATR, realized volatility, drawdown, volume flows. Each takes
  a pandas `DataFrame` of daily bars, or just a `Series` of closes, and returns a
  `Series` on the same dates.
- **Looks back at what followed.** `research.event_study` takes a condition
  ("RSI fell below 30") and reports what happened over the next *h* days in
  earlier cases: how often, the median move, the 10th-90th percentile range, and
  how that compares with an ordinary day.
- **Runs simple checks.** Information coefficients, leakage-aware
  cross-validation splits, a basic vectorized backtest, and a few statistics
  (Sharpe, drawdown, Probabilistic and Deflated Sharpe) for testing an idea
  before trusting it.

## Install

```bash
pip install "tatk[data] @ git+https://github.com/weitseu/tatk@v0.2.0"
```

The `data` extra adds `yfinance`. Requires Python 3.10+, numpy and pandas.

**Versions.** While the version is 0.x, a minor release (0.2 to 0.3) may change
the API or the numbers; patch releases (0.2.0 to 0.2.1) do not. Pin with
`~=0.2.0` in another project, and read [CHANGELOG.md](CHANGELOG.md) before
upgrading.

## Example

```python
import tatk
from tatk import research

df = tatk.data.load_yfinance("SPY", start="2000-01-01")

rsi = tatk.rsi(df, 14)
vol = tatk.realized_volatility(df, 20)       # annualized, 0.20 = 20%
dd = tatk.drawdown(df, window=252)           # distance below the 1-year high

# After RSI first dropped below 30, what did the next 5 and 20 days look like?
oversold = (rsi < 30).where(rsi.notna())     # warm-up days are "unknown", not "no"
research.event_study(oversold, df, horizons=(5, 20), min_spacing=20)
```

The last line returns one row per horizon, with columns `n`, `p10`, `p50`,
`p90`, `hit_rate`, `baseline` and a few more. Read it as a base rate: "in the
`n` earlier cases, the median 20-day return was `p50`; on an ordinary day it was
`baseline`". It is a description of the past, not a forecast. With a small `n`,
the range matters more than the median.

## Conventions

- **No look-ahead.** The value on day *t* uses data up to day *t* only. Tests
  check this by appending future bars and confirming past values do not change.
- **Warm-up is `NaN`.** A day without enough history has no value. A short
  series gives `NaN`s, not an error.
- **Wilder's definitions.** RSI, ATR and ADX use Wilder's smoothing
  ($\alpha = 1/n$, started from the average of the first $n$ values), as most
  charting platforms do.
- **One input format.** `tatk.normalize_ohlcv` turns provider output (yfinance
  multi-level columns, mixed casing, time zones) into lowercase `open, high, low,
  close, volume` columns on a sorted date index. It prefers `Close` over
  `Adj Close` and rejects duplicate dates.
- **Prices, not yields.** Ratio-based measures assume positive prices. For yields
  and spreads use differences: `research.forward_return(..., method="diff")`.

## Layout

| Module | Contents |
| --- | --- |
| `tatk` (top level) | the indicators, plus `normalize_ohlcv` |
| `tatk.data` | `load_yfinance`, `load_csv`, synthetic sample data |
| `tatk.research` | `event_study`, `forward_return`, information coefficient, CV splits |
| `tatk.signals` | crossovers, threshold masks, entry/exit to position, multi-timeframe |
| `tatk.backtest` | a single-asset vectorized backtest and performance metrics |
| `tatk.portfolio` | simple weighting schemes, a multi-asset backtest, overfitting test (PBO) |

## Examples

- [`examples/indicators/`](examples/indicators/): one notebook per indicator
  family: definition, purpose, how to read it, with charts.
- [`examples/guide/`](examples/guide/): a tour of every function, on synthetic
  data, so it runs offline.

The indicator notebooks and [`examples/showcase.ipynb`](examples/showcase.ipynb)
are committed with their charts, so they read fine on GitHub. The guide is
committed without output; run it locally.

## Limits

- Daily bars are the tested case. Intraday data should work but is not checked.
- The backtests are deliberately simple: positions are lagged one bar and costs
  are charged on turnover, but there is no order model, no position sizing, and
  the portfolio version ignores weight drift between rebalances.
- `ic_decay` t-statistics assume independent observations. With overlapping
  forward returns they overstate confidence. `event_study` corrects for overlap;
  the IC functions do not yet.

## Development

```bash
pip install -e ".[data,viz,dev]"
pytest
ruff check src tests
```

See [CHANGELOG.md](CHANGELOG.md) for what changed between versions.

## License

MIT. See [LICENSE](LICENSE).
