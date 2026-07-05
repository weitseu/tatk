"""Multi-timeframe support: compute an indicator on a higher timeframe and align
it back to the base bars without leaking the future.

The alignment rule: a higher-timeframe (HTF) bar is labelled at its **close**
time and forward-filled onto base bars only from that close onward. So a weekly
value becomes visible on the base (daily) bar where the week closes, never
before -- preserving the point-in-time guarantee across timeframes.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from tatk.core.validation import require_columns

__all__ = ["resample_ohlcv", "multi_timeframe"]

_AGG = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "volume": "sum",
}


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Aggregate OHLCV to a coarser ``rule`` (e.g. ``"W"``, ``"ME"``, ``"h"``).

    Bars are right-closed and right-labelled, so each row's index is the bar's
    close timestamp -- the moment its data is fully known.
    """
    agg = {col: how for col, how in _AGG.items() if col in df.columns}
    if not agg:
        raise ValueError("No OHLCV columns to resample.")
    return df.resample(rule, label="right", closed="right").agg(agg).dropna(how="all")


def multi_timeframe(
    df: pd.DataFrame,
    rule: str,
    indicator: Callable[..., pd.Series | pd.DataFrame],
    **kwargs,
) -> pd.Series | pd.DataFrame:
    """Compute ``indicator`` on the ``rule`` timeframe, aligned to ``df.index``.

    Example -- weekly RSI on a daily frame::

        weekly_rsi = multi_timeframe(df, "W", tatk.rsi, period=14)

    The HTF indicator is forward-filled onto the base index from each HTF close,
    so ``weekly_rsi[t]`` reflects only weeks that had closed by bar ``t``.
    """
    require_columns(df, ["close"])
    htf = resample_ohlcv(df, rule)
    computed = indicator(htf, **kwargs)
    # Reindex onto the base grid; ffill from each HTF close time forward.
    aligned = computed.reindex(df.index.union(computed.index)).ffill().reindex(df.index)
    if isinstance(aligned, pd.Series):
        return aligned.rename(f"{getattr(computed, 'name', 'htf')}_{rule}")
    return aligned
