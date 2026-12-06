# Changelog

## 0.2.0 (2026-12-06)

Correctness fixes from the first outside review (Codex and Antigravity,
December 2026). Several change numbers, so results from 0.1.0 will not match.
The `v0.1.0` tag keeps the old behaviour.

### Changed values

- **Wilder seeding.** RSI, ATR and ADX seed Wilder's smoothing with the mean of
  the first `period` values, as Wilder (1978) defines it, instead of the first
  observation. Early values change a lot: StockCharts' 15-close RSI(14) example
  now gives 70.46 instead of 50.66. Later values converge.
- **Warm-up masks.** Rows without enough history are `NaN`: RSI from row
  `period`, ATR from `period - 1`, +DI/-DI from `period`, ADX from
  `2 * period - 1`, MACD from `slow - 1` (signal from `slow + signal - 2`), EMA
  from `period - 1`, MFI and the Ultimate Oscillator once the first bar's
  missing prior close has left the window.
- **ADX** computes true range and directional movement over the same rows, and
  gives DX = 0 (not `NaN`) when there is no directional movement.
- **Aroon** counts a tied high or low at its most recent bar (Chande).
- **RSI and MFI** give 50 when there is no movement at all, instead of 100.
- **Bollinger** `%B` is `NaN` on a flat window instead of a float-noise value.
- **OBV and A/D** skip a row with a missing input instead of failing or
  propagating `NaN` forever.
- **Sortino** uses the target downside deviation over all periods (Sortino and
  Price, 1994), not only over losing periods.
- **Max drawdown** starts from initial wealth, so a first-period loss counts, and
  is -100% after ruin.
- **PSR** uses mutually consistent population moments and accepts `risk_free`;
  `performance_summary` passes it through. **DSR** equals PSR with one trial or
  no dispersion across trials, and rejects invalid inputs.
- **Purged K-fold** purges label overlap on both sides of the test fold, then
  applies the embargo.
- **Portfolio backtest** measures each asset's return over its own trading days,
  so on a calendar shared with crypto an equity's Monday return is no longer
  lost to the weekend.
- **Single-asset backtest** stops at ruin: equity stays at 0 instead of
  compounding negative wealth. A missing close no longer erases the move across
  it.

### Changed API

- Short inputs give `NaN` rows instead of raising `ValueError`.
- A `Series` is accepted as the close by every close-only indicator.
- Periods and other integer parameters are validated (`TypeError` for
  non-integers, `ValueError` below the minimum).
- `normalize_ohlcv(df, *, ticker=None, prefer_adjusted=False)`: exact column
  names win over aliases; `Adj Close` is used only without `Close` or on request;
  two-level columns are reduced by level names; time zones are dropped keeping
  the local date; duplicate dates raise; values are cast to float.
- `research.event_study` is rebuilt for base rates. New signature
  `event_study(signal, df, horizons=(1, 5, 10, 20), column="close",
  method="simple", *, min_spacing=1, quantiles=(0.1, 0.5, 0.9), z=1.96,
  hac=True)`. It reports `n`, `mean`, `std`, quantiles, `hit_rate`,
  `baseline`, `baseline_hit_rate`, `excess`, `sem`, `ci_low`, `ci_high`,
  `t_stat`. Standard errors allow for overlapping windows (Newey-West with
  Bartlett weights on bar distance). A missing signal value keeps the bar out
  of the baseline. Zero events give `n = 0` rows instead of raising. The
  default `method` is now `"simple"`; `t_stat` now tests `mean - baseline`.
- `research.forward_return` adds `method="diff"` for yields and spreads, and
  returns `NaN` where a ratio is undefined (non-positive prices).
- `signals.positions_from_signals` treats a missing value as no event; it used
  to treat `NaN` as `True`.
- `run_backtest` and `run_portfolio_backtest` reject negative lags and costs.
- New indicators: `realized_volatility` (annualized, from log returns) and
  `drawdown` (from a trailing or all-time peak).

### Removed

- `signals.divergence` and `signals.pivots`. Pivot-based divergence needs
  `right` bars of confirmation, so it reports late and with many arbitrary
  choices; it did not fit a monitoring tool. Use 0.1.0 if you need it.

### Tooling

- Tests: hand-computed known values, an input-contract suite, reference checks
  from bar 0 including the warm-up mask, point-in-time checks on prefixes as
  short as one bar, and a simulation that checks the event-study band covers
  the true mean under overlap.
- CI runs Python 3.10, 3.12 and 3.14 on Linux plus 3.14 on Windows, and installs
  the built wheel in a clean environment.
- An API snapshot test fails if a public function disappears or changes its
  signature, so a breaking change cannot slip into a patch release.

### Housekeeping

- The repository is renamed from `technical-indicators-toolkit` to `tatk`; the
  old URL redirects.
- Added the MIT LICENSE file that `pyproject.toml` already declared.
- The guide notebooks are committed without output, to keep the history small.
