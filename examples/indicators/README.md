# Indicator Reference — an illustrated gallery

Four notebooks that explain **what each indicator is, why it exists, and how to read it**,
with a chart for every one. This is the place to build intuition; the
[guide](../guide/) is the place to learn the API.

Every indicator is computed with a single `tatk` call on a normalized OHLCV frame. The
notebooks run on real market data (NVDA, 2020–2023) via `tatk.data.load_yfinance`; each
setup cell shows the offline alternative (`tatk.data.sample_ohlcv`) if you'd rather not
hit the network. They ship **with charts already rendered**, so you can read them straight
on GitHub without running anything.

| # | Notebook | Indicators |
|---|----------|------------|
| 01 | [Trend](01_trend.ipynb) | SMA, EMA, WMA, ADX/DMI, Aroon |
| 02 | [Momentum](02_momentum.ipynb) | MACD, RSI, Stochastic, CCI, Williams %R, ROC, Ultimate Oscillator, MFI |
| 03 | [Volatility](03_volatility.ipynb) | Bollinger Bands (+ bandwidth, %b), ATR |
| 04 | [Volume](04_volume.ipynb) | Money Flow Multiplier, OBV, A/D Line, CMF |

Each indicator section follows the same shape:

- **Definition** — the formula, stated precisely.
- **Motivation** — the problem it was invented to solve, and what it adds over the alternatives.
- **How to read it** — the signals it generates, the thresholds that matter, and the caveats
  that get people hurt.

## Running them

```bash
pip install -e ".[viz]"
jupyter lab examples/indicators/
```

## A note on smoothing

RSI, ATR and ADX use **Wilder's smoothing** ($\alpha = 1/n$), *not* the conventional EMA
($\alpha = 2/(n+1)$). `tatk` gets this right by default — it's the usual reason a hand-rolled
indicator disagrees with a broker's chart. See [01_trend.ipynb](01_trend.ipynb) for the detail.
