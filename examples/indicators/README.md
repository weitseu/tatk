# Indicator reference

Four notebooks that explain each indicator: its formula, why it was invented,
and how people read it, with a chart on real data (NVDA, 2020-2023). They are
committed with their charts, so you can read them on GitHub without running
anything.

| # | Notebook | Indicators |
| --- | --- | --- |
| 01 | [Trend](01_trend.ipynb) | SMA, EMA, WMA, ADX/DMI, Aroon |
| 02 | [Momentum](02_momentum.ipynb) | MACD, RSI, Stochastic, CCI, Williams %R, ROC, Ultimate Oscillator, MFI |
| 03 | [Volatility](03_volatility.ipynb) | Bollinger Bands (with bandwidth and %b), ATR |
| 04 | [Volume](04_volume.ipynb) | Money Flow Multiplier, OBV, A/D Line, CMF |

`realized_volatility` and `drawdown` are shown in the
[guide](../guide/02_indicators.ipynb).

The "how to read it" sections describe common practice, not tested rules. To
check what a reading has been followed by, use `research.event_study`.

A note on smoothing: RSI, ATR and ADX use Wilder's smoothing, $\alpha = 1/n$,
not the usual EMA's $\alpha = 2/(n+1)$. Mixing the two up is the usual reason a
hand-made RSI disagrees with a charting platform. See
[01_trend.ipynb](01_trend.ipynb).

To run them:

```bash
pip install -e ".[data,viz]"
jupyter lab examples/indicators/
```
