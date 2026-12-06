"""A small, correct, vectorized backtester.

Design priorities, in order: (1) no look-ahead, (2) honest costs, (3) speed.

**No look-ahead.** A position decided using information up to bar *t* can only
earn the return of bar *t+1* onward. The engine therefore *lags* positions by
``lag`` bars (default 1) before multiplying by returns. This single shift is the
difference between a realistic backtest and one that trades on information it
could not have had.

**Honest costs.** Every change in position incurs a cost proportional to the
traded amount (turnover). Omitting costs is the most common way a backtest
lies -- a high-turnover signal that looks great gross can bleed to death net.

The engine is deliberately single-asset and position-based; a portfolio layer
can sum per-asset results later. Positions are arbitrary floats (0/1 long-only,
-1..1 long/short, or continuous target exposures).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from tatk.backtest import metrics as _metrics
from tatk.core.validation import as_series, check_nonnegative, check_period

__all__ = ["BacktestResult", "run_backtest"]


@dataclass
class BacktestResult:
    """Outputs of a backtest run.

    Attributes
    ----------
    returns : pd.Series
        Net per-period strategy returns (after costs).
    gross_returns : pd.Series
        Strategy returns before costs.
    equity_curve : pd.Series
        Compounded net equity, starting at 1.0.
    positions : pd.Series
        The lagged positions actually held each bar.
    turnover : pd.Series
        ``|position_t - position_{t-1}|`` each bar.
    costs : pd.Series
        Per-bar cost drag.
    """

    returns: pd.Series
    gross_returns: pd.Series
    equity_curve: pd.Series
    positions: pd.Series
    turnover: pd.Series
    costs: pd.Series
    periods_per_year: int = 252

    def summary(self, risk_free: float = 0.0) -> dict[str, float]:
        """Headline performance metrics plus average annualized turnover."""
        stats = _metrics.performance_summary(self.returns, risk_free, self.periods_per_year)
        stats["avg_turnover_annualized"] = float(self.turnover.mean() * self.periods_per_year)
        stats["exposure"] = float((self.positions != 0).mean())
        return stats

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        s = self.summary()
        return (
            f"BacktestResult(sharpe={s['sharpe']:.2f}, "
            f"ann_return={s['ann_return']:.2%}, "
            f"max_dd={s['max_drawdown']:.2%}, "
            f"psr={s['psr']:.2f})"
        )


def run_backtest(
    positions: pd.Series,
    df: pd.DataFrame | None = None,
    *,
    returns: pd.Series | None = None,
    cost: float = 0.0,
    slippage: float = 0.0,
    lag: int = 1,
    column: str = "close",
    periods_per_year: int = 252,
) -> BacktestResult:
    """Run a vectorized, cost-aware, look-ahead-free backtest.

    Parameters
    ----------
    positions : pd.Series
        Target exposure per bar, decided with information available at that bar.
    df : pd.DataFrame, optional
        Normalized OHLCV; used to derive asset returns from ``column`` if
        ``returns`` is not given. A bar with a missing close earns nothing; the
        next bar's return is measured from the last known close.
    returns : pd.Series, optional
        Pre-computed asset (simple) returns. Takes precedence over ``df``.
    cost, slippage : float
        Per-unit-turnover costs in decimal (e.g. ``0.0005`` = 5 bps). They are
        summed; a full round-trip of one unit of exposure costs
        ``2 * (cost + slippage)``.
    lag : int
        Bars to delay position application (>=1 to avoid look-ahead). ``lag=0``
        is allowed only for diagnostics and *does* look ahead -- don't ship it.

    If equity reaches 0 (a leveraged or short position losing 100% or more), the
    account is closed: that bar's net return is set to -100%, and every later bar
    holds no position and returns 0.

    Returns
    -------
    BacktestResult
    """
    lag = check_period(lag, "lag", minimum=0)
    cost_rate = check_nonnegative(cost, "cost") + check_nonnegative(slippage, "slippage")
    if returns is None:
        if df is None:
            raise ValueError("Provide either `returns` or `df`.")
        price = as_series(df, column)
        # Measured from the last known close, so a missing bar does not erase
        # the move across it.
        asset_ret = price.dropna().pct_change().reindex(price.index)
    else:
        asset_ret = returns.astype("float64")

    positions = positions.reindex(asset_ret.index).astype("float64")

    held = positions.shift(lag).fillna(0.0)
    prev_held = held.shift(1).fillna(0.0)
    turnover = (held - prev_held).abs()

    costs = turnover * cost_rate

    gross = (held * asset_ret).fillna(0.0)
    net = (gross - costs).fillna(0.0)
    equity = (1.0 + net).cumprod()

    bust = (equity <= 0).to_numpy()
    if bust.any():
        first = int(bust.argmax())
        after = net.index[first + 1 :]
        net.iloc[first] = -1.0
        for series in (net, gross, costs, held, turnover):
            series.loc[after] = 0.0
        equity = (1.0 + net).cumprod()

    return BacktestResult(
        returns=net.rename("strategy_returns"),
        gross_returns=gross.rename("gross_returns"),
        equity_curve=equity.rename("equity"),
        positions=held.rename("position"),
        turnover=turnover.rename("turnover"),
        costs=costs.rename("costs"),
        periods_per_year=periods_per_year,
    )
