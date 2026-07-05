"""Quickstart: load data, compute a few indicators, plot.

Run: python examples/quickstart.py  (requires: pip install tatk[data,viz])

The original per-indicator notebooks still live in this repo as reference; this
script shows the packaged API they migrated into.
"""

from __future__ import annotations

import tatk


def main() -> None:
    # Normalized OHLCV (lower-case columns, MultiIndex flattened) in one call.
    df = tatk.data.load_yfinance("NVDA", start="2024-01-01")

    rsi = tatk.rsi(df, period=14)
    macd = tatk.macd(df)
    bb = tatk.bollinger_bands(df, period=20, std_dev=2.0)
    adx = tatk.adx(df, period=14)

    latest = {
        "close": df["close"].iloc[-1],
        "rsi14": rsi.iloc[-1],
        "macd_hist": macd["histogram"].iloc[-1],
        "bb_percent_b": bb["percent_b"].iloc[-1],
        "adx": adx["adx"].iloc[-1],
    }
    print("Latest readings:")
    for k, v in latest.items():
        print(f"  {k:>14}: {v:.4f}")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(install matplotlib for the plot: pip install tatk[viz])")
        return

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    ax1.plot(df.index, df["close"], color="black", label="Close")
    ax1.plot(bb.index, bb["upper"], color="tab:blue", lw=0.9, alpha=0.7)
    ax1.plot(bb.index, bb["middle"], color="tab:orange", lw=0.9, label="BB middle")
    ax1.plot(bb.index, bb["lower"], color="tab:blue", lw=0.9, alpha=0.7)
    ax1.fill_between(bb.index, bb["lower"], bb["upper"], color="tab:blue", alpha=0.07)
    ax1.set_title("NVDA — price with Bollinger Bands")
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.3)

    ax2.plot(rsi.index, rsi, color="tab:purple", label="RSI(14)")
    ax2.axhline(70, color="red", ls="--", lw=0.8)
    ax2.axhline(30, color="green", ls="--", lw=0.8)
    ax2.set_ylim(0, 100)
    ax2.legend(loc="upper left")
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
