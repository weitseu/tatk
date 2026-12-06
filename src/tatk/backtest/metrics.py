"""Performance and risk metrics for a strategy return series.

All functions take a *per-period* return Series (e.g. daily strategy returns) and
annualize with ``periods_per_year`` (252 for daily bars). The overfitting-aware
statistics -- Probabilistic and Deflated Sharpe Ratios (Bailey & López de Prado)
-- are what separate an honest research result from a data-mined mirage: they
discount a Sharpe for short samples, non-normal returns, and multiple testing.

Implemented with only numpy and the stdlib (``statistics.NormalDist``), so no
SciPy dependency is required.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

__all__ = [
    "annualized_return",
    "annualized_volatility",
    "sharpe_ratio",
    "sortino_ratio",
    "max_drawdown",
    "calmar_ratio",
    "hit_rate",
    "probabilistic_sharpe_ratio",
    "deflated_sharpe_ratio",
    "performance_summary",
]

_EULER_MASCHERONI = 0.5772156649015329
# Std below this is treated as zero (guards against float residue on constant
# series, e.g. np.std([0.001]*n) ~ 1e-19 rather than exactly 0).
_STD_EPS = 1e-15


def _clean(returns: pd.Series) -> np.ndarray:
    return np.asarray(returns, dtype="float64")[~np.isnan(np.asarray(returns, dtype="float64"))]


_STD_NORMAL = NormalDist()


def _norm_cdf(x: float) -> float:
    return _STD_NORMAL.cdf(x)


def _norm_ppf(p: float) -> float:
    """Inverse standard-normal CDF; ``NaN`` outside (0, 1)."""
    if not 0.0 < p < 1.0:
        return math.nan
    return _STD_NORMAL.inv_cdf(p)


def annualized_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Geometric (CAGR-style) annualized return."""
    r = _clean(returns)
    if r.size == 0:
        return math.nan
    growth = np.prod(1.0 + r)
    if growth <= 0:
        return -1.0
    return float(growth ** (periods_per_year / r.size) - 1.0)


def annualized_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    r = _clean(returns)
    if r.size < 2:
        return math.nan
    return float(np.std(r, ddof=1) * math.sqrt(periods_per_year))


def sharpe_ratio(
    returns: pd.Series, risk_free: float = 0.0, periods_per_year: int = 252
) -> float:
    """Annualized Sharpe. ``risk_free`` is an annual rate."""
    r = _clean(returns)
    if r.size < 2:
        return math.nan
    excess = r - risk_free / periods_per_year
    sd = np.std(excess, ddof=1)
    if sd <= _STD_EPS:
        return math.nan
    return float(np.mean(excess) / sd * math.sqrt(periods_per_year))


def sortino_ratio(
    returns: pd.Series, risk_free: float = 0.0, periods_per_year: int = 252
) -> float:
    """Annualized Sortino ratio with the target downside deviation.

    ``TDD = sqrt(mean(min(0, r - target)^2))`` over *all* periods, with the target
    equal to the per-period risk-free rate (Sortino and Price, 1994). Averaging
    only over the losing periods instead would overstate downside risk whenever
    losses are rare. With no shortfall at all the ratio is ``inf`` if the mean
    excess return is positive and ``NaN`` otherwise.
    """
    r = _clean(returns)
    if r.size < 2:
        return math.nan
    excess = r - risk_free / periods_per_year
    tdd = math.sqrt(float(np.mean(np.minimum(excess, 0.0) ** 2)))
    mean = float(np.mean(excess))
    if tdd <= _STD_EPS:
        return math.inf if mean > 0 else math.nan
    return mean / tdd * math.sqrt(periods_per_year)


def max_drawdown(returns: pd.Series) -> float:
    """Maximum peak-to-trough drawdown of the compounded equity curve (<= 0).

    Equity starts at 1 before the first return, so a loss on the first period
    counts as a drawdown. Once equity reaches 0 (a return of -100% or worse) the
    drawdown is -1 and stays there.
    """
    r = _clean(returns)
    if r.size == 0:
        return math.nan
    equity = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    if (equity <= 0).any():
        return -1.0
    peak = np.maximum.accumulate(equity)
    return float((equity / peak - 1.0).min())


def calmar_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Annualized return divided by the absolute max drawdown."""
    mdd = max_drawdown(returns)
    if mdd == 0 or math.isnan(mdd):
        return math.nan
    return annualized_return(returns, periods_per_year) / abs(mdd)


def hit_rate(returns: pd.Series) -> float:
    """Fraction of non-zero periods with a positive return."""
    r = _clean(returns)
    active = r[r != 0]
    if active.size == 0:
        return math.nan
    return float((active > 0).mean())


def probabilistic_sharpe_ratio(
    returns: pd.Series,
    benchmark_sr: float = 0.0,
    periods_per_year: int = 252,
    risk_free: float = 0.0,
) -> float:
    """Probability that the true Sharpe exceeds ``benchmark_sr`` (both annualized).

    Bailey and López de Prado (2012):

    ``PSR = Phi((SR - SR*) * sqrt(n - 1) / sqrt(1 - g3 * SR + (g4 - 1) / 4 * SR^2))``

    with ``SR`` the per-period Sharpe of excess returns, ``g3`` the skewness and
    ``g4`` the (non-excess) kurtosis. All three use population moments
    (``ddof=0``) so that they are mutually consistent; :func:`sharpe_ratio` uses
    ``ddof=1``, which differs by a factor ``sqrt((n - 1) / n)``.

    A high in-sample Sharpe on a short, fat-tailed series can still give a low
    PSR, meaning "not trustworthy yet".

    Bailey, D. H. and López de Prado, M. (2012). The Sharpe ratio efficient
    frontier. *Journal of Risk* 15(2), 3-44.
    """
    r = _clean(returns)
    n = r.size
    if n < 3:
        return math.nan
    excess = r - risk_free / periods_per_year
    sd = float(np.std(excess, ddof=0))
    if sd <= _STD_EPS:
        return math.nan
    sr = float(np.mean(excess)) / sd
    bench = benchmark_sr / math.sqrt(periods_per_year)
    z = (excess - excess.mean()) / sd
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4))  # non-excess (normal = 3)
    var_term = 1 - skew * sr + (kurt - 1) / 4 * sr**2
    if var_term <= 0:
        return math.nan
    stat = (sr - bench) * math.sqrt(n - 1) / math.sqrt(var_term)
    return float(_norm_cdf(stat))


def deflated_sharpe_ratio(
    returns: pd.Series,
    n_trials: int,
    sr_trials_std: float,
    periods_per_year: int = 252,
    risk_free: float = 0.0,
) -> float:
    """Deflated Sharpe Ratio: PSR against a multiple-testing-adjusted benchmark.

    When you tried ``n_trials`` configurations and kept the best, the expected
    maximum Sharpe under the null is above 0. DSR sets the PSR benchmark to

    ``SR0 = sd * ((1 - gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N e)))``

    where ``sd`` is the standard deviation of the annualized Sharpe across the
    trials and ``gamma`` the Euler-Mascheroni constant (Bailey and López de Prado,
    2014). With one trial, or no dispersion across trials, there is no
    selection and ``SR0 = 0``, so DSR equals PSR. DSR below 0.95 on your "best"
    strategy is a red flag.

    Bailey, D. H. and López de Prado, M. (2014). The deflated Sharpe ratio:
    correcting for selection bias, backtest overfitting and non-normality.
    *Journal of Portfolio Management* 40(5), 94-107.
    """
    if isinstance(n_trials, bool) or int(n_trials) != n_trials or n_trials < 1:
        raise ValueError(f"n_trials must be an integer >= 1, got {n_trials!r}.")
    if not sr_trials_std >= 0 or math.isinf(sr_trials_std):
        raise ValueError(f"sr_trials_std must be finite and >= 0, got {sr_trials_std!r}.")
    if n_trials == 1 or sr_trials_std == 0:
        expected_max_sr = 0.0
    else:
        e1 = _norm_ppf(1 - 1.0 / n_trials)
        e2 = _norm_ppf(1 - 1.0 / (n_trials * math.e))
        expected_max_sr = sr_trials_std * (
            (1 - _EULER_MASCHERONI) * e1 + _EULER_MASCHERONI * e2
        )
    return probabilistic_sharpe_ratio(returns, expected_max_sr, periods_per_year, risk_free)


def performance_summary(
    returns: pd.Series, risk_free: float = 0.0, periods_per_year: int = 252
) -> dict[str, float]:
    """One-call dashboard of the headline metrics."""
    r = _clean(returns)
    return {
        "total_return": float(np.prod(1.0 + r) - 1.0) if r.size else math.nan,
        "ann_return": annualized_return(returns, periods_per_year),
        "ann_volatility": annualized_volatility(returns, periods_per_year),
        "sharpe": sharpe_ratio(returns, risk_free, periods_per_year),
        "sortino": sortino_ratio(returns, risk_free, periods_per_year),
        "max_drawdown": max_drawdown(returns),
        "calmar": calmar_ratio(returns, periods_per_year),
        "hit_rate": hit_rate(returns),
        "psr": probabilistic_sharpe_ratio(returns, 0.0, periods_per_year, risk_free),
        "n_periods": int(r.size),
    }
