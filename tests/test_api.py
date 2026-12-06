"""API snapshot: the public names and their parameters.

Other projects pin tatk (``~=0.2.0``) and call these functions. This test fails
when a public function disappears, gains or loses a parameter, or changes a
default. That is allowed only in a minor release (0.2 -> 0.3): update the
snapshot below and record the change in CHANGELOG.md. Type hints are ignored,
so tightening an annotation does not trip it.
"""

from __future__ import annotations

import inspect

import pytest

import tatk
from tatk import backtest, data, portfolio, research, signals

MODULES = {
    "tatk": tatk,
    "research": research,
    "signals": signals,
    "backtest": backtest,
    "portfolio": portfolio,
    "data": data,
}

SNAPSHOT = {
    # tatk
    "tatk.normalize_ohlcv": "(df, *, ticker=None, prefer_adjusted=False)",
    "tatk.sma": "(df, period=20, column='close')",
    "tatk.ema": "(df, period=12, column='close')",
    "tatk.wma": "(df, period=20, column='close')",
    "tatk.adx": "(df, period=14)",
    "tatk.aroon": "(df, period=14)",
    "tatk.macd": "(df, fast_period=12, slow_period=26, signal_period=9, column='close')",
    "tatk.rsi": "(df, period=14, column='close', wilder=True)",
    "tatk.stochastic": "(df, k_period=14, d_period=3)",
    "tatk.cci": "(df, period=20)",
    "tatk.williams_r": "(df, period=14)",
    "tatk.roc": "(df, period=12, column='close')",
    "tatk.ultimate_oscillator": "(df, periods=(7, 14, 28), weights=(4.0, 2.0, 1.0))",
    "tatk.mfi": "(df, period=14)",
    "tatk.bollinger_bands": "(df, period=20, std_dev=2.0, column='close')",
    "tatk.atr": "(df, period=14, wilder=True)",
    "tatk.realized_volatility": "(df, period=20, periods_per_year=252, column='close')",
    "tatk.drawdown": "(df, window=252, column='close')",
    "tatk.obv": "(df)",
    "tatk.cmf": "(df, period=21)",
    "tatk.ad_line": "(df)",
    "tatk.money_flow_multiplier": "(df)",
    # research
    "research.event_study": "(signal, df, horizons=(1, 5, 10, 20), column='close', method='simple', *, min_spacing=1, quantiles=(0.1, 0.5, 0.9), z=1.96, hac=True)",
    "research.forward_return": "(df, horizon=1, column='close', method='log')",
    "research.ic_decay": "(feature, df, horizons=(1, 2, 3, 5, 10, 20), method='spearman', column='close', return_method='log')",
    "research.information_coefficient": "(feature, forward, method='spearman')",
    "research.purged_kfold": "(n_samples, n_splits=5, embargo=0, label_horizon=0)",
    "research.quantile_returns": "(feature, df, horizon=5, q=5, column='close', method='log')",
    "research.rolling_ic": "(feature, forward, window=63, method='spearman')",
    "research.walk_forward_splits": "(n_samples, train_size, test_size, step=None, expanding=False, gap=0)",
    # signals
    "signals.crossover": "(a, b)",
    "signals.crossunder": "(a, b)",
    "signals.crossover_signal": "(a, b)",
    "signals.cross_above_level": "(series, level)",
    "signals.cross_below_level": "(series, level)",
    "signals.above": "(series, level)",
    "signals.below": "(series, level)",
    "signals.between": "(series, low, high)",
    "signals.rising": "(series, periods=1)",
    "signals.falling": "(series, periods=1)",
    "signals.regime": "(series, level, comparison='>')",
    "signals.all_of": "(*signals)",
    "signals.any_of": "(*signals)",
    "signals.positions_from_signals": "(entries, exits, short_entries=None, short_exits=None)",
    "signals.multi_timeframe": "(df, rule, indicator, **kwargs)",
    "signals.resample_ohlcv": "(df, rule)",
    "signals.map_indicator": "(panel, indicator, **kwargs)",
    "signals.cross_sectional_rank": "(matrix, pct=True)",
    "signals.price_matrix": "(panel, column='close')",
    # backtest
    "backtest.run_backtest": "(positions, df=None, *, returns=None, cost=0.0, slippage=0.0, lag=1, column='close', periods_per_year=252)",
    "backtest.annualized_return": "(returns, periods_per_year=252)",
    "backtest.annualized_volatility": "(returns, periods_per_year=252)",
    "backtest.calmar_ratio": "(returns, periods_per_year=252)",
    "backtest.deflated_sharpe_ratio": "(returns, n_trials, sr_trials_std, periods_per_year=252, risk_free=0.0)",
    "backtest.hit_rate": "(returns)",
    "backtest.max_drawdown": "(returns)",
    "backtest.performance_summary": "(returns, risk_free=0.0, periods_per_year=252)",
    "backtest.probabilistic_sharpe_ratio": "(returns, benchmark_sr=0.0, periods_per_year=252, risk_free=0.0)",
    "backtest.sharpe_ratio": "(returns, risk_free=0.0, periods_per_year=252)",
    "backtest.sortino_ratio": "(returns, risk_free=0.0, periods_per_year=252)",
    # portfolio
    "portfolio.run_portfolio_backtest": "(weights, prices=None, *, returns=None, cost=0.0, slippage=0.0, lag=1, periods_per_year=252)",
    "portfolio.equal_weight": "(selection)",
    "portfolio.top_n": "(score, n, ascending=False)",
    "portfolio.long_short_from_score": "(score, quantile=0.2)",
    "portfolio.inverse_volatility": "(returns, lookback=20)",
    "portfolio.normalize_weights": "(weights, gross=1.0)",
    "portfolio.probability_of_backtest_overfitting": "(returns_matrix, n_splits=10, metric=None)",
    # data
    "data.load_csv": "(path, *, date_column=None, **kwargs)",
    "data.load_yfinance": "(ticker, *, start=None, end=None, interval='1d', auto_adjust=True, **kwargs)",
    "data.normalize_ohlcv": "(df, *, ticker=None, prefer_adjusted=False)",
    "data.sample_ohlcv": "(n=750, seed=42, start='2019-01-02', freq='B', s0=100.0)",
    "data.sample_universe": "(tickers=None, n=750, seed=7, start='2019-01-02', freq='B')",
}

CLASSES = {
    "research.ICResult",
    "backtest.BacktestResult",
    "portfolio.PortfolioResult",
    "portfolio.PBOResult",
}


def _bare_signature(obj) -> str:
    sig = inspect.signature(obj)
    params = [p.replace(annotation=inspect.Parameter.empty) for p in sig.parameters.values()]
    return str(sig.replace(parameters=params, return_annotation=inspect.Signature.empty))


def _public_names() -> set[str]:
    out = set()
    for prefix, module in MODULES.items():
        for name in module.__all__:
            obj = getattr(module, name)
            if inspect.ismodule(obj) or name == "__version__":
                continue
            out.add(f"{prefix}.{name}")
    return out


def test_public_names_match_snapshot():
    assert _public_names() == set(SNAPSHOT) | CLASSES


@pytest.mark.parametrize("qualname", sorted(SNAPSHOT))
def test_signature_matches_snapshot(qualname):
    prefix, name = qualname.split(".", 1)
    assert _bare_signature(getattr(MODULES[prefix], name)) == SNAPSHOT[qualname]


def test_version_matches_package_metadata():
    from importlib.metadata import PackageNotFoundError, version

    try:
        installed = version("tatk")
    except PackageNotFoundError:  # running from a source tree without install
        pytest.skip("tatk is not installed")
    assert tatk.__version__ == installed
