"""Convert discrete entry/exit signals into a held-position series.

Turns event booleans ("enter here", "exit here") into a continuous position that
persists between events -- the missing glue between a signal and the backtester,
which otherwise everyone re-implements (usually with a look-ahead bug).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["positions_from_signals"]


def _as_bool(signal: pd.Series, index: pd.Index) -> pd.Series:
    """Align to ``index``; a missing or unknown value is "no event"."""
    return signal.reindex(index).astype("boolean").fillna(False).astype(bool)


def positions_from_signals(
    entries: pd.Series,
    exits: pd.Series,
    short_entries: pd.Series | None = None,
    short_exits: pd.Series | None = None,
) -> pd.Series:
    """Build a stepwise position from long/short entry and exit events.

    The position is +1 from a long entry until a long exit, -1 from a short entry
    until a short exit, and 0 otherwise, carried forward between events. On a bar
    with conflicting events, entries take precedence over exits.

    The result is point-in-time (only forward-fills past events) and is intended
    to be passed straight to ``backtest.run_backtest``, which applies the trading
    lag. Returns a float Series in ``{-1, 0, +1}`` aligned to ``entries.index``.
    A missing value (``NaN``/``NA``) in any input is treated as no event.
    """
    idx = entries.index
    entries = _as_bool(entries, idx)
    exits = _as_bool(exits, idx)

    pos = pd.Series(np.nan, index=idx, dtype="float64")
    # Order matters: later assignments win on the same bar.
    if short_exits is not None:
        pos[_as_bool(short_exits, idx)] = 0.0
    pos[exits] = 0.0
    if short_entries is not None:
        pos[_as_bool(short_entries, idx)] = -1.0
    pos[entries] = 1.0

    return pos.ffill().fillna(0.0).rename("position")
