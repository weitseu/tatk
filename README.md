# tatk: Technical Analysis ToolKit

A **correctness-first** technical-analysis library for quantitative research,
backtesting and systematic trading. Charting apps like TradingView already draw
these indicators. What they don't tell you is whether an indicator predicts
anything, what it earns after costs, or whether a good-looking backtest was just
the luckiest of a hundred tries. This repository covers that path, from raw bars
to a strategy you have actually checked.

## The pipeline

Each layer is a small step that takes the output of the one before it. It is all
plain pandas: bars are a `DataFrame`, indicators and signals are a `Series`. So
you can print, plot, or replace any stage with your own code.

```
        data  ──▶  indicators  ──▶  signals  ──▶  backtest  ──▶  portfolio
   normalized      Series on        entries/      returns,        weights across
   OHLCV frame     the frame        exits →       equity,         a universe,
                                    positions     drawdown        overfitting test
                        │               │
                        └──▶ research ◀┘
                              does this actually predict anything?
```

1. **`data`** loads bars from yfinance, a CSV, or a synthetic generator, and
   normalizes them into one OHLCV frame with lowercase columns and a sorted
   `DatetimeIndex`. Provider quirks are handled here, once, so the rest of the
   toolkit never has to know where the bars came from.
2. **`indicators`** holds 19 trend, momentum, volatility and volume indicators.
   Each one takes the normalized frame and returns a `Series` on the same index:
   `rsi(df, 14)`, `macd(df)`, `bollinger_bands(df, 20)`.
3. **`signals`** turns indicator values into decisions: crossovers, threshold and
   regime masks, boolean combinators, confirmed divergence, plus multi-timeframe
   and multi-asset helpers. `positions_from_signals(entries, exits)` carries
   entry and exit events forward into a stepwise position.
4. **`research`** answers whether the signal is worth trading at all. Attach
   forward-return labels, measure the Information Coefficient and how it decays
   across horizons, run event studies with confidence bands, and split data with
   purged cross-validation that avoids leakage.
5. **`backtest`** is a vectorized engine that charges costs. Positions are
   shifted by `lag=1` inside the engine, so a signal computed on bar *t* is
   traded at *t+1* and cannot act on its own information. Costs and slippage are
   charged on turnover. Metrics go beyond Sharpe to drawdown, Calmar, and the
   Probabilistic and Deflated Sharpe ratios, which discount for multiple testing.
6. **`portfolio`** takes a single-asset strategy to a whole universe: score every
   ticker, build weights (equal, top-N, inverse-vol, or long-short by quantile),
   backtest the weight matrix, then run PBO (CSCV) to estimate the chance your
   best configuration was picked by overfitting.

`core/` sits underneath all of it and holds the pieces the layers share: Wilder
EMA, true range, safe divide, and frame validation.

### End to end

```python
import tatk
from tatk import research, signals, backtest

df = tatk.data.load_yfinance("SPY", start="2015-01-01")   # 1. normalized OHLCV
fast, slow = tatk.ema(df, 20), tatk.ema(df, 50)           # 2. indicators

research.ic_decay(tatk.rsi(df, 14), df, horizons=(1, 5, 10))   # 4. any signal?

positions = signals.positions_from_signals(                # 3. entries/exits to position
    entries=signals.crossover(fast, slow),
    exits=signals.crossunder(fast, slow),
)
result = backtest.run_backtest(positions, df, cost=0.0005)     # 5. costed, lagged
print(result.summary())
```

## What correctness-first means here

- **Point-in-time.** Every value at bar *t* uses only data up to *t*. A test
  appends future bars and checks that past values never change, so nothing in the
  pipeline can leak the future into a backtest.
- **Wilder-correct.** RSI, ATR and ADX use Wilder's smoothing (`α = 1/period`) by
  default, matching his original definitions and the standard platforms, rather
  than a plain `span` EMA. The legacy variants are still available with
  `wilder=False`.
- **Source-agnostic.** Indicators read a normalized OHLCV frame, so the yfinance
  MultiIndex-columns quirk and casing differences are fixed once in the data
  layer instead of being worked around in every indicator.
- **Tested.** Behavioral and bounds tests, an OBV reference cross-check, and
  every non-trivial indicator cross-checked against an independent implementation
  written straight from the published formula. CI runs on Python 3.10-3.12.

> Two illustrated notebook sets:
> **[Indicator reference](examples/indicators/)** shows what each indicator is, why
> it exists, and how to read it, with a chart for every one.
> **[Guide](examples/guide/)** is a function-by-function tour of the whole API.

## Package layout

```
src/tatk/
├── core/          # validation + smoothing primitives (Wilder EMA, true range, safe divide)
├── data/          # provider abstraction (yfinance, CSV) → normalized OHLCV
├── indicators/    # trend / momentum / volatility / volume
├── research/      # forward returns, Information Coefficient, event study, purged CV
├── backtest/      # vectorized engine + metrics (Sharpe/drawdown/PSR/DSR)
├── signals/       # crossovers, regime, divergence, positions, multi-timeframe, universe
└── portfolio/     # weight construction, multi-asset backtest, PBO (CSCV)
tests/             # point-in-time, bounds, reference cross-checks, normalization, research, backtest, signals, portfolio
examples/
├── indicators/    # illustrated indicator reference (definition, motivation, chart)
├── guide/         # function-by-function API tour (00 overview → 06 portfolio)
├── quickstart.py  # minimal plotted example
└── showcase.py    # one script exercising every layer
```