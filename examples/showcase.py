"""End-to-end showcase of the whole toolkit.

Walks every layer in the natural working order:

    data -> indicators -> research -> signals -> backtest -> portfolio (+ PBO)

Run it:

    python examples/showcase.py            # uses live Yahoo data if available
    python examples/showcase.py --offline  # force deterministic synthetic data

Requires ``pip install -e ".[data]"`` for the live path; the offline path needs
only numpy + pandas. Output is console-only (no plots), ASCII-safe.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import tatk
from tatk import backtest, portfolio, research, signals

pd.set_option("display.width", 100)
pd.set_option("display.max_columns", 12)

OFFLINE = "--offline" in sys.argv
UNIVERSE = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "JPM", "XOM", "JNJ", "PG"]


def hdr(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


# --------------------------------------------------------------------------- #
# Synthetic fallback so the script always runs (offline or if a download fails).
# --------------------------------------------------------------------------- #
def synthetic_ohlcv(n: int = 900, seed: int = 7, drift: float = 0.0004) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ret = rng.normal(drift, 0.018, n)
    close = 100 * np.exp(np.cumsum(ret))
    open_ = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(0, 0.008, n)) * close
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    vol = rng.integers(1_000_000, 5_000_000, n).astype(float)
    idx = pd.date_range("2018-01-02", periods=n, freq="B")
    return tatk.normalize_ohlcv(
        pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
            index=idx,
        )
    )


def get_single(ticker: str = "NVDA") -> pd.DataFrame:
    if not OFFLINE:
        try:
            df = tatk.data.load_yfinance(ticker, start="2018-01-01", end="2024-01-01")
            print(f"[data] loaded {ticker} from Yahoo: {len(df)} bars")
            return df
        except Exception as exc:  # network / dependency issue -> fall back
            print(f"[data] live download failed ({exc}); using synthetic data")
    df = synthetic_ohlcv()
    print(f"[data] synthetic OHLCV: {len(df)} bars")
    return df


def get_panel() -> dict[str, pd.DataFrame]:
    panel: dict[str, pd.DataFrame] = {}
    if not OFFLINE:
        try:
            for t in UNIVERSE:
                panel[t] = tatk.data.load_yfinance(t, start="2016-01-01", end="2024-01-01")
            print(f"[data] loaded {len(panel)} tickers from Yahoo")
            return panel
        except Exception as exc:
            print(f"[data] live universe failed ({exc}); using synthetic panel")
            panel = {}
    for i, t in enumerate(UNIVERSE):
        panel[t] = synthetic_ohlcv(seed=100 + i, drift=0.0002 + 0.00005 * i)
    print(f"[data] synthetic panel: {len(panel)} tickers")
    return panel


def main() -> None:
    # ---------------------------------------------------------------- DATA ---
    hdr("1. DATA  (tatk.data / normalize_ohlcv)")
    df = get_single()
    print("columns:", list(df.columns), "| index:", df.index[0].date(), "->", df.index[-1].date())

    # ---------------------------------------------------------- INDICATORS ---
    hdr("2. INDICATORS  (tatk.indicators)")
    ind = pd.DataFrame(
        {
            "close": df["close"],
            "sma20": tatk.sma(df, 20),
            "ema12": tatk.ema(df, 12),
            "rsi14": tatk.rsi(df, 14),
            "atr14": tatk.atr(df, 14),
            "cci20": tatk.cci(df, 20),
            "mfi14": tatk.mfi(df, 14),
            "obv": tatk.obv(df),
        }
    )
    macd = tatk.macd(df)
    bb = tatk.bollinger_bands(df, 20)
    adx = tatk.adx(df, 14)
    print("Latest indicator snapshot:")
    print(ind.tail(3).round(2).to_string())
    print(f"\nMACD hist={macd['histogram'].iloc[-1]:.3f} | "
          f"BB %b={bb['percent_b'].iloc[-1]:.2f} | ADX={adx['adx'].iloc[-1]:.1f} "
          f"(+DI={adx['plus_di'].iloc[-1]:.1f}, -DI={adx['minus_di'].iloc[-1]:.1f})")

    # ------------------------------------------------------------ RESEARCH ---
    hdr("3. RESEARCH  (tatk.research) -- does RSI predict forward returns?")
    rsi = tatk.rsi(df, 14)
    print("Forward-return label (5-bar, tail):")
    print(research.forward_return(df, horizon=5).dropna().tail(3).round(4).to_string())

    print("\nIC decay (Spearman IC vs forward return, by horizon):")
    print(research.ic_decay(rsi, df, horizons=(1, 3, 5, 10, 20)).round(4).to_string())

    print("\nEvent study -- forward returns after RSI < 30 (oversold):")
    print(research.event_study(rsi < 30, df, horizons=(1, 5, 10)).round(5).to_string())

    print("\nQuantile forward (5-bar) returns by RSI bucket (monotonicity check):")
    qr = research.quantile_returns(rsi, df, horizon=5, q=5)
    print(qr.round(5).to_string())

    fwd5 = research.forward_return(df, 5)
    single_ic = research.information_coefficient(rsi, fwd5)
    ric = research.rolling_ic(rsi, fwd5, window=126)
    print(f"\nFull-sample IC={single_ic.ic:.4f} (t={single_ic.t_stat:.2f}, n={single_ic.n}) | "
          f"rolling-IC mean={ric.mean():.4f}")

    print("\nLeakage-aware CV split sizes (walk-forward & purged K-fold):")
    wf = list(research.walk_forward_splits(len(df), train_size=252, test_size=63))
    pk = list(research.purged_kfold(len(df), n_splits=5, embargo=5, label_horizon=5))
    print(f"  walk_forward_splits -> {len(wf)} folds, e.g. train={len(wf[0][0])} test={len(wf[0][1])}")
    print(f"  purged_kfold        -> {len(pk)} folds, e.g. train={len(pk[0][0])} test={len(pk[0][1])}")

    # ------------------------------------------------------------- SIGNALS ---
    hdr("4. SIGNALS  (tatk.signals) -- turn indicators into positions")
    fast, slow = tatk.ema(df, 20), tatk.ema(df, 50)
    entries = signals.crossover(fast, slow)
    exits = signals.crossunder(fast, slow)
    print(f"EMA20/50 crossovers: {int(entries.sum())} up, {int(exits.sum())} down")

    weekly_rsi = signals.multi_timeframe(df, "W", tatk.rsi, period=14)
    regime_ok = signals.regime(weekly_rsi, 50, ">")
    entries_filt = signals.all_of(entries, regime_ok)
    print(f"Weekly-RSI>50 regime active {regime_ok.mean():.0%} of the time; "
          f"filtered entries: {int(entries_filt.sum())}")

    pos_plain = signals.positions_from_signals(entries, exits)
    pos_filt = signals.positions_from_signals(entries_filt, exits)

    div = signals.divergence(df, rsi, left=5, right=5)
    print(f"RSI divergences (confirmed): bullish={int(div['bullish'].sum())}, "
          f"bearish={int(div['bearish'].sum())}")

    # ------------------------------------------------------------ BACKTEST ---
    hdr("5. BACKTEST  (tatk.backtest) -- honest P&L with costs, no look-ahead")
    keys = ["total_return", "ann_return", "sharpe", "sortino",
            "max_drawdown", "calmar", "hit_rate", "exposure",
            "avg_turnover_annualized", "psr"]
    for name, pos in [("EMA 20/50", pos_plain), ("EMA 20/50 + weekly regime", pos_filt)]:
        s = backtest.run_backtest(pos, df, cost=0.0005).summary()
        print(f"\n[{name}]")
        for k in keys:
            print(f"  {k:>26}: {s[k]:.4f}")

    # Overfitting-aware metric directly.
    strat_ret = backtest.run_backtest(pos_filt, df, cost=0.0005).returns
    dsr = backtest.deflated_sharpe_ratio(strat_ret, n_trials=20, sr_trials_std=0.5)
    print(f"\nDeflated Sharpe (assuming 20 trials tried): {dsr:.3f}")

    # ----------------------------------------------------------- PORTFOLIO ---
    hdr("6. PORTFOLIO  (tatk.portfolio) -- multi-asset + overfitting check")
    panel = get_panel()
    prices = signals.price_matrix(panel)

    # Cross-sectional momentum, swept over lookback = several "configs".
    config_returns = {}
    print("\nCross-sectional momentum long/short (dollar-neutral), by lookback:")
    for lb in (21, 63, 126, 189, 252):
        mom = signals.map_indicator(panel, tatk.roc, period=lb)
        weights = portfolio.long_short_from_score(mom, quantile=0.3)
        res = portfolio.run_portfolio_backtest(weights, prices, cost=0.0005)
        s = res.summary()
        config_returns[f"mom_{lb}"] = res.returns
        print(f"  mom_{lb:>3}: sharpe={s['sharpe']:.2f}  ann={s['ann_return']:.2%}  "
              f"maxDD={s['max_drawdown']:.2%}  grossExp={s['avg_gross_exposure']:.2f}")

    # Other weight schemes on the momentum score.
    latest_mom = signals.map_indicator(panel, tatk.roc, period=126)
    top = portfolio.top_n(latest_mom, n=3)
    eqw = portfolio.equal_weight(top)
    ivw = portfolio.inverse_volatility(prices.pct_change(), lookback=20)
    print(f"\nEqual-weight top-3 momentum: avg names held = {top.sum(axis=1).mean():.1f}")
    print(f"Inverse-vol weights (last row):\n{ivw.iloc[-1].round(3).to_string()}")

    # PBO across the swept configs.
    matrix = pd.DataFrame(config_returns)
    pbo = portfolio.probability_of_backtest_overfitting(matrix, n_splits=10)
    best = matrix.mean().div(matrix.std()).idxmax()
    print(f"\nBest config in-sample: {best}")
    print(f"PBO = {pbo.pbo:.3f} across {pbo.n_combinations} splits "
          f"(near 0.5 => selection likely overfit; low => robust)")

    hdr("DONE -- every layer exercised: "
        "data / indicators / research / signals / backtest / portfolio")


if __name__ == "__main__":
    main()
