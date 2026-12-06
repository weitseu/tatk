"""Multi-asset (portfolio) vectorized backtester.

Generalizes the single-asset engine to a weights *matrix* (dates x tickers).
Same discipline: weights are lagged one bar (no look-ahead) and rebalancing
trades are charged against turnover.

Cost model note: turnover is measured as the sum of absolute changes in *target*
weights between bars. This is the standard vectorized approximation; it does not
model the intra-bar drift of held weights between rebalances. For typical daily
rebalancing and modest costs the difference is negligible; document it if you
push to very high turnover.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from tatk.backtest import metrics as _metrics
from tatk.core.validation import check_nonnegative, check_period

__all__ = ["PortfolioResult", "run_portfolio_backtest"]


@dataclass
class PortfolioResult:
    """Outputs of a portfolio backtest."""

    returns: pd.Series
    gross_returns: pd.Series
    equity_curve: pd.Series
    weights: pd.DataFrame
    turnover: pd.Series
    costs: pd.Series
    asset_contributions: pd.DataFrame
    periods_per_year: int = 252

    def summary(self, risk_free: float = 0.0) -> dict[str, float]:
        stats = _metrics.performance_summary(self.returns, risk_free, self.periods_per_year)
        stats["avg_turnover_annualized"] = float(self.turnover.mean() * self.periods_per_year)
        stats["avg_gross_exposure"] = float(self.weights.abs().sum(axis=1).mean())
        stats["n_assets"] = int(self.weights.shape[1])
        return stats

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        s = self.summary()
        return (
            f"PortfolioResult(n_assets={s['n_assets']}, sharpe={s['sharpe']:.2f}, "
            f"ann_return={s['ann_return']:.2%}, max_dd={s['max_drawdown']:.2%})"
        )


def run_portfolio_backtest(
    weights: pd.DataFrame,
    prices: pd.DataFrame | None = None,
    *,
    returns: pd.DataFrame | None = None,
    cost: float = 0.0,
    slippage: float = 0.0,
    lag: int = 1,
    periods_per_year: int = 252,
) -> PortfolioResult:
    """Backtest a target-weight matrix across a universe.

    Parameters
    ----------
    weights : pd.DataFrame
        Target weights (dates x tickers), decided using data available at each
        bar. Any exposure convention is accepted (long-only, dollar-neutral, …).
    prices : pd.DataFrame, optional
        Wide close prices (dates x tickers); asset returns are derived from these
        if ``returns`` is not supplied. Each column's return is taken over its own
        trading days, so on a union calendar (crypto trades on weekends, equities
        do not) an equity's Monday return is measured from Friday's close.
    returns : pd.DataFrame, optional
        Precomputed per-asset simple returns. Takes precedence over ``prices``.
    cost, slippage : float
        Per-unit-turnover costs in decimal (summed).
    lag : int
        Bars to delay weight application (>=1 to avoid look-ahead).
    """
    lag = check_period(lag, "lag", minimum=0)
    cost_rate = check_nonnegative(cost, "cost") + check_nonnegative(slippage, "slippage")
    if returns is None:
        if prices is None:
            raise ValueError("Provide either `returns` or `prices`.")
        returns = prices.apply(lambda col: col.dropna().pct_change().reindex(col.index))

    # Align to the common asset set and date grid.
    assets = returns.columns.intersection(weights.columns)
    if len(assets) == 0:
        raise ValueError("weights and returns share no common tickers.")
    returns = returns[assets]
    weights = weights.reindex(index=returns.index, columns=assets).fillna(0.0)

    held = weights.shift(lag).fillna(0.0)
    contributions = held * returns
    gross = contributions.sum(axis=1)

    turnover = (held - held.shift(1).fillna(0.0)).abs().sum(axis=1)
    costs = turnover * cost_rate
    net = (gross - costs).fillna(0.0)
    equity = (1.0 + net).cumprod()

    return PortfolioResult(
        returns=net.rename("portfolio_returns"),
        gross_returns=gross.rename("gross_returns"),
        equity_curve=equity.rename("equity"),
        weights=held,
        turnover=turnover.rename("turnover"),
        costs=costs.rename("costs"),
        asset_contributions=contributions.fillna(0.0),
        periods_per_year=periods_per_year,
    )
