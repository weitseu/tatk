"""Performance and risk metrics for a strategy return series.

All functions take a *per-period* return Series (e.g. daily strategy returns) and
annualize with ``periods_per_year`` (252 for daily bars). The overfitting-aware
statistics -- Probabilistic and Deflated Sharpe Ratios (Bailey & López de Prado)
-- are what separate an honest research result from a data-mined mirage: they
discount a Sharpe for short samples, non-normal returns, and multiple testing.

Implemented with only numpy + the stdlib (normal CDF via ``math.erf``, inverse
normal via an Acklam approximation), so no SciPy dependency is required.
"""

from __future__ import annotations

import math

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


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Inverse standard-normal CDF (Acklam's rational approximation).

    Max relative error ~1.15e-9 over (0, 1). Adequate for the DSR benchmark.
    """
    if not 0.0 < p < 1.0:
        return math.nan
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
           (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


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
    """Annualized Sortino (downside-deviation denominator)."""
    r = _clean(returns)
    if r.size < 2:
        return math.nan
    excess = r - risk_free / periods_per_year
    downside = excess[excess < 0]
    if downside.size == 0:
        return math.inf
    dd = math.sqrt(np.mean(downside ** 2))
    if dd == 0:
        return math.nan
    return float(np.mean(excess) / dd * math.sqrt(periods_per_year))


def max_drawdown(returns: pd.Series) -> float:
    """Maximum peak-to-trough drawdown of the compounded equity curve (<= 0)."""
    r = _clean(returns)
    if r.size == 0:
        return math.nan
    equity = np.cumprod(1.0 + r)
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
    returns: pd.Series, benchmark_sr: float = 0.0, periods_per_year: int = 252
) -> float:
    """Probability the true Sharpe exceeds ``benchmark_sr`` (annualized).

    Corrects the observed Sharpe for sample length, skewness and kurtosis
    (Bailey & López de Prado, 2012). A high in-sample Sharpe on a short, fat-
    tailed series can still yield a low PSR -- i.e. "not trustworthy yet".
    """
    r = _clean(returns)
    n = r.size
    if n < 3:
        return math.nan
    sr_per = sharpe_ratio(returns, 0.0, periods_per_year) / math.sqrt(periods_per_year)
    bench_per = benchmark_sr / math.sqrt(periods_per_year)
    sd = np.std(r, ddof=1)
    if sd <= _STD_EPS:
        return math.nan
    z = (r - r.mean()) / sd
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))  # non-excess (normal = 3)
    denom = math.sqrt(max(1e-12, 1 - skew * sr_per + (kurt - 1) / 4 * sr_per ** 2))
    stat = (sr_per - bench_per) * math.sqrt(n - 1) / denom
    return float(_norm_cdf(stat))


def deflated_sharpe_ratio(
    returns: pd.Series,
    n_trials: int,
    sr_trials_std: float,
    periods_per_year: int = 252,
) -> float:
    """Deflated Sharpe Ratio: PSR against a multiple-testing-adjusted benchmark.

    When you tried ``n_trials`` configurations and kept the best, the expected
    maximum Sharpe under the null is > 0. DSR sets the PSR benchmark to that
    expected maximum, using the standard deviation of the (annualized) Sharpe
    across the trials. DSR < 0.95 on your "best" strategy is a red flag.
    """
    if n_trials < 1 or sr_trials_std <= 0:
        return math.nan
    e1 = _norm_ppf(1 - 1.0 / n_trials)
    e2 = _norm_ppf(1 - 1.0 / (n_trials * math.e))
    expected_max_sr = sr_trials_std * ((1 - _EULER_MASCHERONI) * e1 + _EULER_MASCHERONI * e2)
    return probabilistic_sharpe_ratio(returns, expected_max_sr, periods_per_year)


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
        "psr": probabilistic_sharpe_ratio(returns, 0.0, periods_per_year),
        "n_periods": int(r.size),
    }
