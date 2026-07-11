# tatk — Technical Analysis ToolKit

A **correctness-first** technical-analysis library for quantitative research,
backtesting and systematic trading. Charting apps (TradingView, etc.) already
*draw* these indicators; the goal here is everything that makes indicators
trustworthy in a research pipeline:

- **Point-in-time correct** — every value at bar *t* uses only data ≤ *t*. This
  is enforced by a test that appends future bars and asserts past values never
  change (no look-ahead → safe for backtests).
- **Wilder-correct** — RSI, ATR and ADX use Wilder's smoothing (`α = 1/period`)
  by default, matching his original definitions and standard platforms, instead
  of a plain `span` EMA. (Legacy variants remain available via `wilder=False`.)
- **Source-agnostic** — indicators consume a normalized OHLCV frame, so the
  yfinance MultiIndex-columns quirk and casing differences are handled once, in
  the data layer, not worked around per-indicator.
- **Tested** — behavioral/bounds tests, an OBV reference cross-check, and
  optional golden-value tests pinned to `pandas-ta`. CI on Python 3.10–3.12.

> New here? Two illustrated notebook sets:
> **[Indicator reference](examples/indicators/)** — what each indicator *is*, why it
> exists, and how to read it, with a chart for every one.
> **[Guide](examples/guide/)** — a function-by-function tour of the whole API.

## Install

```bash
pip install -e ".[data,viz,dev]"   # from a clone
```

Extras: `data` (yfinance), `viz` (matplotlib), `dev` (pytest/ruff/mypy/hypothesis),
`reference` (pandas-ta, for golden-value tests).

## Quick start

```python
import tatk

# Normalized OHLCV: lower-case columns, yfinance MultiIndex flattened.
df = tatk.data.load_yfinance("NVDA", start="2024-01-01")

rsi  = tatk.rsi(df, period=14)                    # Wilder RSI, Series
macd = tatk.macd(df)                              # DataFrame: macd/signal/histogram
bb   = tatk.bollinger_bands(df, period=20)        # +bandwidth & percent_b features
adx  = tatk.adx(df, period=14)                    # DataFrame: plus_di/minus_di/adx

# Already have a DataFrame? Normalize it first (handles casing & MultiIndex):
df = tatk.normalize_ohlcv(my_frame)
```

See [`examples/quickstart.py`](examples/quickstart.py) for a plotted example, or the
**[illustrated guide](examples/guide/)** — a numbered notebook series that walks through
every public function with runnable, plotted examples (offline-reproducible via the
built-in `tatk.data.sample_ohlcv` / `sample_universe` generators).

## Does the indicator actually predict? (research harness)

The part charting apps don't give you: statistical evidence of edge.

```python
import tatk
from tatk import research

df  = tatk.data.load_yfinance("SPY", start="2010-01-01")
rsi = tatk.rsi(df, 14)

research.ic_decay(rsi, df, horizons=(1, 5, 10, 20))      # Information Coefficient by horizon
research.event_study(rsi < 30, df, horizons=(1, 5, 10))  # forward-return profile after a signal
research.quantile_returns(rsi, df, horizon=5, q=5)        # monotonicity of the edge
```

On SPY 2010–2023 this shows RSI behaving as a mean-reversion signal (negative IC
that strengthens with horizon), with the RSI<30 "oversold" event delivering a
statistically significant positive excess return over the next few days.

For honest out-of-sample testing, split with leakage-aware CV:

```python
for train_idx, test_idx in research.purged_kfold(len(df), n_splits=5,
                                                  embargo=5, label_horizon=5):
    ...   # train on train_idx, evaluate on test_idx — no label overlap
```

## From indicators to signals to positions

The signal layer removes the hand-rolled glue between an indicator and a
backtest — all of it point-in-time:

```python
from tatk import signals

fast, slow = tatk.ema(df, 20), tatk.ema(df, 50)
entries = signals.crossover(fast, slow)      # EMA cross up
exits   = signals.crossunder(fast, slow)

# Higher-timeframe regime filter: only long when WEEKLY RSI > 50.
weekly_rsi = signals.multi_timeframe(df, "W", tatk.rsi, period=14)
entries = signals.all_of(entries, signals.regime(weekly_rsi, 50, ">"))

positions = signals.positions_from_signals(entries, exits)   # → feed to backtest
```

Also included: **regular price/oscillator divergence** (`signals.divergence`),
detected at the pivot's *confirmation* bar so it never peeks ahead; boolean
combinators (`all_of`/`any_of`); and multi-asset helpers
(`map_indicator`, `cross_sectional_rank`) for relative-strength work.

## Backtesting a signal (with costs, no look-ahead)

```python
from tatk import backtest

positions = (tatk.rsi(df, 14) < 35).astype(float)   # long while oversold
result = backtest.run_backtest(positions, df, cost=0.0005)   # 5 bps / side
result.summary()
# {'sharpe': 0.58, 'max_drawdown': -0.11, 'psr': 0.99, 'exposure': 0.045, ...}
```

The engine **lags positions by one bar** by default so a signal computed at the
close of bar *t* can only earn bar *t+1*'s return — the difference between a
realistic backtest and one that trades on information it never had. Every change
in position is **charged** against turnover. Metrics include Sharpe/Sortino,
max drawdown, Calmar, turnover, exposure, and the **Probabilistic** and
**Deflated Sharpe Ratios** (Bailey & López de Prado) that discount a result for
short samples, fat tails, and multiple testing.

## Indicators

| Family | Indicators |
|---|---|
| **[Trend](examples/indicators/01_trend.ipynb)** | SMA, EMA, WMA, ADX/DMI (+DI/−DI), Aroon |
| **[Momentum](examples/indicators/02_momentum.ipynb)** | MACD, RSI, Stochastic, CCI, Williams %R, ROC, Ultimate Oscillator, MFI |
| **[Volatility](examples/indicators/03_volatility.ipynb)** | Bollinger Bands (+bandwidth, %B), ATR |
| **[Volume](examples/indicators/04_volume.ipynb)** | Money Flow Multiplier, OBV, Chaikin Money Flow, Accumulation/Distribution Line |

Each family links to an illustrated reference notebook — definition, motivation, how to
read it, and a chart. See [`examples/indicators/`](examples/indicators/).

Every indicator takes a normalized OHLCV `DataFrame` and returns a `Series` or
`DataFrame` aligned to the input index, with `NaN` warm-up rows.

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
tests/             # point-in-time, bounds, golden-value, normalization, research, backtest, signals, portfolio
examples/
├── indicators/    # illustrated indicator reference (definition, motivation, chart)
├── guide/         # function-by-function API tour (00 overview → 06 portfolio)
├── quickstart.py  # minimal plotted example
└── showcase.py    # one script exercising every layer
```

## Development

```bash
pip install -e ".[dev]"
pytest            # test suite
ruff check src tests
mypy src
```

## Multi-asset portfolios & overfitting checks

Cross-sectional strategies over a universe, plus the diagnostic that keeps you
honest — the Probability of Backtest Overfitting:

```python
from tatk import portfolio, signals

panel  = {t: tatk.data.load_yfinance(t, start="2015-01-01") for t in universe}
prices = signals.price_matrix(panel)
mom    = signals.map_indicator(panel, tatk.roc, period=126)     # 6-month momentum

weights = portfolio.long_short_from_score(mom, quantile=0.3)     # dollar-neutral L/S
result  = portfolio.run_portfolio_backtest(weights, prices, cost=0.0005)
result.summary()          # sharpe, max_drawdown, avg_gross_exposure, turnover, …

# Swept several configs and kept the best? Check it isn't a mirage:
matrix = pd.DataFrame({name: r.returns for name, r in runs.items()})
portfolio.probability_of_backtest_overfitting(matrix, n_splits=10).pbo   # want << 0.5
```

`probability_of_backtest_overfitting` implements CSCV (Bailey, Borwein, López de
Prado & Zhu): it repeatedly splits history into in-/out-of-sample halves and
measures how often the in-sample winner underperforms out-of-sample. PBO near
0.5 means your selection process has no skill.

## Roadmap

**Delivered (v0.1):** installable package, data layer, Wilder-correct core,
migrated indicators, test suite + CI.

**Delivered (v0.2): research & validation harness** — forward-return labels,
Information Coefficient with horizon decay and rolling IC, event studies with
confidence bands and a baseline comparison, quantile-return profiles, and
leakage-aware cross-validation (walk-forward + purged/embargoed K-fold). *This
is the main value over charting tools: does an indicator actually predict?*

**Delivered (v0.3): vectorized backtester** — look-ahead-free, cost/slippage-
aware engine (signals → positions → returns) with a full metrics suite:
Sharpe/Sortino, max drawdown, Calmar, turnover, exposure, and Probabilistic /
Deflated Sharpe Ratios to flag overfitting.

**Delivered (v0.4): signal layer** — crossovers, threshold/regime masks and
boolean combinators, confirmed (no-look-ahead) price/oscillator divergence,
entry/exit → position conversion, and multi-timeframe & multi-asset helpers.

**Delivered (v0.5): portfolio layer** — weight construction (equal-weight,
top-N, dollar-neutral long/short, inverse-volatility, gross normalization),
a multi-asset weighted backtester with costs, and the Probability of Backtest
Overfitting (CSCV).

Planned next, in priority order:

1. **More indicators** — Supertrend, Keltner/Donchian, Ichimoku, VWAP, plus
   statistical features (rolling z-score, Hurst, mean-reversion half-life).
2. **Docs site & PyPI release** — MkDocs API reference + tutorials from the
   notebooks; versioned wheels.
3. **Live/paper adapters** — `ccxt` (crypto) and broker feeds so the same
   indicators and signals run in research and production.

## License

MIT
