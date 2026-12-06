"""Momentum oscillators: MACD, RSI, Stochastic, CCI, Williams %R, ROC, UO, MFI.

Each accepts a normalized OHLCV frame, or a Series read as the close, and returns
values on the input index. Rows without enough history are ``NaN``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from tatk.core.smoothing import ema_unmasked, safe_divide, sma, wilder_ema
from tatk.core.validation import Frame, as_frame, as_series, check_period, require_columns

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


def _ratio_oscillator(up: pd.Series, down: pd.Series) -> pd.Series:
    """``100 - 100 / (1 + up / down)`` with the zero cases made explicit.

    ``down == 0`` and ``up > 0`` gives 100 (only gains). Both zero gives 50: no
    movement carries no direction, and reporting 100 would read as overbought.
    """
    out = 100 - 100 / (1 + safe_divide(up, down))
    out = out.mask((down == 0) & (up > 0), 100.0)
    out = out.mask((down == 0) & (up == 0), 50.0)
    return out.where(up.notna() & down.notna())


def macd(
    df: Frame,
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9,
    column: str = "close",
) -> pd.DataFrame:
    """Moving Average Convergence Divergence (Appel).

    Returns ``macd``, ``signal``, ``histogram``. ``macd > signal`` is bullish. The
    EMAs are seeded on the first value; ``macd`` is shown from row
    ``slow_period - 1`` and ``signal``/``histogram`` from row
    ``slow_period + signal_period - 2``.
    """
    fast_period = check_period(fast_period, "fast_period")
    slow_period = check_period(slow_period, "slow_period")
    signal_period = check_period(signal_period, "signal_period")
    frame = as_frame(df)
    price = as_series(frame, column)
    macd_raw = ema_unmasked(price, fast_period) - ema_unmasked(price, slow_period)
    signal_raw = ema_unmasked(macd_raw, signal_period)

    count = price.notna().cumsum()
    macd_line = macd_raw.where(count >= slow_period)
    signal = signal_raw.where(count >= slow_period + signal_period - 1)
    return pd.DataFrame(
        {"macd": macd_line, "signal": signal, "histogram": macd_line - signal},
        index=frame.index,
    )


def rsi(df: Frame, period: int = 14, column: str = "close", wilder: bool = True) -> pd.Series:
    """Relative Strength Index in [0, 100].

    ``wilder=True`` (default) is Wilder's RSI: average gain and loss are seeded
    with the mean of the first ``period`` changes and then smoothed with
    ``alpha = 1 / period``. The first value is on row ``period``. ``wilder=False``
    uses a simple rolling mean (Cutler's RSI).

    Only gains gives 100; no change at all gives 50. A missing close removes the
    two changes that touch it; those rows are ``NaN``.
    """
    period = check_period(period)
    delta = as_series(df, column).diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    if wilder:
        avg_gain = wilder_ema(gain, period)
        avg_loss = wilder_ema(loss, period)
    else:
        avg_gain = gain.rolling(window=period, min_periods=period).mean()
        avg_loss = loss.rolling(window=period, min_periods=period).mean()

    return _ratio_oscillator(avg_gain, avg_loss).rename(f"rsi_{period}")


def stochastic(df: Frame, k_period: int = 14, d_period: int = 3) -> pd.DataFrame:
    """Stochastic Oscillator (Lane): fast %K and its ``d_period`` SMA %D, in [0, 100].

    A window whose high equals its low gives ``NaN``.
    """
    k_period = check_period(k_period, "k_period")
    d_period = check_period(d_period, "d_period")
    frame = as_frame(df)
    require_columns(frame, ["high", "low", "close"])
    high = as_series(frame, "high")
    low = as_series(frame, "low")
    close = as_series(frame, "close")

    low_min = low.rolling(window=k_period).min()
    high_max = high.rolling(window=k_period).max()
    percent_k = 100 * safe_divide(close - low_min, high_max - low_min)
    percent_d = sma(percent_k, d_period)
    return pd.DataFrame({"percent_k": percent_k, "percent_d": percent_d}, index=frame.index)


def cci(df: Frame, period: int = 20) -> pd.Series:
    """Commodity Channel Index (Lambert, 1980). ``>+100`` overbought, ``<-100`` oversold.

    Uses Lambert's mean absolute deviation, in which every deviation in the window
    is measured against *that window's* mean::

        MAD_t = (1/n) * sum_{i in window} |TP_i - SMA_t(TP)|

    This is not a rolling mean of ``|TP - SMA|``, which measures each point
    against its own trailing SMA and flips the +/-100 signal often enough to matter.
    """
    period = check_period(period)
    frame = as_frame(df)
    require_columns(frame, ["high", "low", "close"])
    tp = (as_series(frame, "high") + as_series(frame, "low") + as_series(frame, "close")) / 3
    values = tp.to_numpy()
    mean = np.full(len(values), np.nan)
    mad = np.full(len(values), np.nan)
    if len(values) >= period:
        windows = sliding_window_view(values, period)
        window_mean = windows.mean(axis=1)
        mean[period - 1 :] = window_mean
        mad[period - 1 :] = np.abs(windows - window_mean[:, None]).mean(axis=1)
    mean_s = pd.Series(mean, index=tp.index)
    mad_s = pd.Series(mad, index=tp.index)
    return safe_divide(tp - mean_s, 0.015 * mad_s).rename(f"cci_{period}")


def williams_r(df: Frame, period: int = 14) -> pd.Series:
    """Williams %R in [-100, 0]. ``>-20`` overbought, ``<-80`` oversold."""
    period = check_period(period)
    frame = as_frame(df)
    require_columns(frame, ["high", "low", "close"])
    high = as_series(frame, "high")
    low = as_series(frame, "low")
    close = as_series(frame, "close")
    high_max = high.rolling(window=period).max()
    low_min = low.rolling(window=period).min()
    return (safe_divide(high_max - close, high_max - low_min) * -100).rename(
        f"williams_r_{period}"
    )


def roc(df: Frame, period: int = 12, column: str = "close") -> pd.Series:
    """Rate of Change (percent) over ``period`` bars.

    Meant for positive prices. For yields, spreads or other series that can be zero
    or negative, use a difference instead (``research.forward_return(...,
    method="diff")`` or ``series.diff(period)``).
    """
    period = check_period(period)
    price = as_series(df, column)
    base = price.shift(period)
    return (safe_divide(price - base, base) * 100).rename(f"roc_{period}")


def ultimate_oscillator(
    df: Frame,
    periods: tuple[int, int, int] = (7, 14, 28),
    weights: tuple[float, float, float] = (4.0, 2.0, 1.0),
) -> pd.Series:
    """Ultimate Oscillator (Larry Williams) in [0, 100].

    Buying pressure and true range need the prior close, so the first bar has
    neither and the first value is on row ``max(periods)``.
    """
    if len(periods) != 3 or len(weights) != 3:
        raise ValueError("periods and weights must each have length 3.")
    periods = tuple(check_period(p, "periods") for p in periods)  # type: ignore[assignment]
    frame = as_frame(df)
    require_columns(frame, ["high", "low", "close"])

    high = as_series(frame, "high")
    low = as_series(frame, "low")
    close = as_series(frame, "close")
    prev_close = close.shift(1)

    true_low = pd.concat([low, prev_close], axis=1).min(axis=1, skipna=False)
    true_high = pd.concat([high, prev_close], axis=1).max(axis=1, skipna=False)
    bp = close - true_low
    tr = true_high - true_low

    averages = [safe_divide(bp.rolling(p).sum(), tr.rolling(p).sum()) for p in periods]
    total_weight = sum(weights)
    weighted = sum(avg * w for avg, w in zip(averages, weights, strict=True))
    return (100 * weighted / total_weight).rename("ultimate_oscillator")


def mfi(df: Frame, period: int = 14) -> pd.Series:
    """Money Flow Index in [0, 100] (Quong and Soudack, 1989): a volume-weighted RSI.

    A flow is positive or negative by the change in typical price from the prior
    bar, so the first bar has no flow and the first value is on row ``period``.
    Only positive flow gives 100; no flow at all (flat prices or zero volume)
    gives 50.
    """
    period = check_period(period)
    frame = as_frame(df)
    require_columns(frame, ["high", "low", "close", "volume"])
    tp = (as_series(frame, "high") + as_series(frame, "low") + as_series(frame, "close")) / 3
    raw_money_flow = tp * as_series(frame, "volume")
    tp_diff = tp.diff()
    known = tp_diff.notna() & raw_money_flow.notna()

    pos_mf = raw_money_flow.where(tp_diff > 0, 0.0).where(known).rolling(window=period).sum()
    neg_mf = raw_money_flow.where(tp_diff < 0, 0.0).where(known).rolling(window=period).sum()
    return _ratio_oscillator(pos_mf, neg_mf).rename(f"mfi_{period}")
