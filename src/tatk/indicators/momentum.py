"""Momentum oscillators: MACD, RSI, Stochastic, CCI, Williams %R, ROC, UO, MFI."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tatk.core.smoothing import ema as _ema
from tatk.core.smoothing import safe_divide, sma, wilder_ema
from tatk.core.validation import as_series, require_columns, require_length

__all__ = [
    "macd",
    "rsi",
    "stochastic",
    "cci",
    "williams_r",
    "roc",
    "ultimate_oscillator",
    "mfi",
]


def macd(
    df: pd.DataFrame,
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9,
    column: str = "close",
) -> pd.DataFrame:
    """Moving Average Convergence Divergence.

    Returns ``macd``, ``signal``, ``histogram``. ``macd > signal`` is bullish.
    """
    require_length(df, slow_period + signal_period)
    price = as_series(df, column)
    macd_line = _ema(price, fast_period) - _ema(price, slow_period)
    signal = _ema(macd_line, signal_period)
    return pd.DataFrame(
        {"macd": macd_line, "signal": signal, "histogram": macd_line - signal},
        index=df.index,
    )


def rsi(df: pd.DataFrame, period: int = 14, column: str = "close", wilder: bool = True) -> pd.Series:
    """Relative Strength Index in [0, 100].

    ``wilder=True`` (default) uses Wilder's smoothing of average gain/loss, which
    matches his original definition and standard platforms. ``wilder=False`` uses
    a simple rolling mean (the "Cutler's RSI" variant used in the original
    notebook). The two differ materially, especially early in the series.

    A flat market (zero average loss) yields RSI = 100 by convention.
    """
    require_length(df, period + 1)
    delta = as_series(df, column).diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    if wilder:
        avg_gain = wilder_ema(gain, period)
        avg_loss = wilder_ema(loss, period)
    else:
        avg_gain = gain.rolling(window=period).mean()
        avg_loss = loss.rolling(window=period).mean()

    rs = safe_divide(avg_gain, avg_loss)
    rsi_line = 100 - (100 / (1 + rs))
    # avg_loss == 0 -> rs is NaN -> define RSI = 100 (pure upward move).
    rsi_line = rsi_line.where(avg_loss != 0, 100.0)
    return rsi_line.rename(f"rsi_{period}")


def stochastic(df: pd.DataFrame, k_period: int = 14, d_period: int = 3) -> pd.DataFrame:
    """Stochastic Oscillator (%K, %D), both in [0, 100]."""
    require_columns(df, ["high", "low", "close"])
    require_length(df, k_period + d_period)
    high = as_series(df, "high")
    low = as_series(df, "low")
    close = as_series(df, "close")

    low_min = low.rolling(window=k_period).min()
    high_max = high.rolling(window=k_period).max()
    percent_k = 100 * safe_divide(close - low_min, high_max - low_min)
    percent_d = sma(percent_k, d_period)
    return pd.DataFrame({"percent_k": percent_k, "percent_d": percent_d}, index=df.index)


def cci(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """Commodity Channel Index. ``>+100`` overbought, ``<-100`` oversold.

    Uses Lambert's original mean-absolute-deviation, in which every deviation in
    the window is measured against *that window's* mean::

        MAD_t = (1/n) * sum_{i in window} |TP_i - SMA_t(TP)|

    This is not the same as taking a rolling mean of ``|TP - SMA|`` (which would
    measure each point against its own trailing SMA) -- that variant disagrees
    with the standard CCI often enough to flip the +/-100 signal.
    """
    require_columns(df, ["high", "low", "close"])
    require_length(df, period)
    tp = (as_series(df, "high") + as_series(df, "low") + as_series(df, "close")) / 3
    sma_tp = sma(tp, period)
    mad = tp.rolling(window=period).apply(
        lambda w: np.abs(w - w.mean()).mean(), raw=True
    )
    return safe_divide(tp - sma_tp, 0.015 * mad).rename(f"cci_{period}")


def williams_r(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Williams %R in [-100, 0]. ``>-20`` overbought, ``<-80`` oversold."""
    require_columns(df, ["high", "low", "close"])
    require_length(df, period)
    high = as_series(df, "high")
    low = as_series(df, "low")
    close = as_series(df, "close")
    high_max = high.rolling(window=period).max()
    low_min = low.rolling(window=period).min()
    return (safe_divide(high_max - close, high_max - low_min) * -100).rename(f"williams_r_{period}")


def roc(df: pd.DataFrame, period: int = 12, column: str = "close") -> pd.Series:
    """Rate of Change (percent) over ``period`` bars."""
    require_length(df, period + 1)
    price = as_series(df, column)
    return (safe_divide(price - price.shift(period), price.shift(period)) * 100).rename(
        f"roc_{period}"
    )


def ultimate_oscillator(
    df: pd.DataFrame,
    periods: tuple[int, int, int] = (7, 14, 28),
    weights: tuple[float, float, float] = (4.0, 2.0, 1.0),
) -> pd.Series:
    """Ultimate Oscillator (Larry Williams) in [0, 100]."""
    require_columns(df, ["high", "low", "close"])
    if len(periods) != 3 or len(weights) != 3:
        raise ValueError("periods and weights must each have length 3.")
    require_length(df, max(periods) + 1)

    high = as_series(df, "high")
    low = as_series(df, "low")
    close = as_series(df, "close")
    prev_close = close.shift(1)

    bp = close - pd.concat([low, prev_close], axis=1).min(axis=1)
    tr = pd.concat([high, prev_close], axis=1).max(axis=1) - pd.concat(
        [low, prev_close], axis=1
    ).min(axis=1)

    averages = [safe_divide(bp.rolling(p).sum(), tr.rolling(p).sum()) for p in periods]
    total_weight = sum(weights)
    weighted = sum(avg * w for avg, w in zip(averages, weights, strict=True))
    return (100 * weighted / total_weight).rename("ultimate_oscillator")


def mfi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Money Flow Index in [0, 100] -- a volume-weighted RSI."""
    require_columns(df, ["high", "low", "close", "volume"])
    require_length(df, period + 1)
    tp = (as_series(df, "high") + as_series(df, "low") + as_series(df, "close")) / 3
    raw_money_flow = tp * as_series(df, "volume")
    tp_diff = tp.diff()

    pos_mf = raw_money_flow.where(tp_diff > 0, 0.0).rolling(window=period).sum()
    neg_mf = raw_money_flow.where(tp_diff < 0, 0.0).rolling(window=period).sum()
    money_ratio = safe_divide(pos_mf, neg_mf)
    mfi_line = 100 - (100 / (1 + money_ratio))
    mfi_line = mfi_line.where(neg_mf != 0, 100.0)
    return mfi_line.rename(f"mfi_{period}")
