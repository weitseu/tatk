"""Input validation and OHLCV normalization.

The canonical data contract for the whole toolkit is a :class:`pandas.DataFrame`
indexed by a ``DatetimeIndex`` with **lower-case** columns drawn from
``{"open", "high", "low", "close", "volume"}``. Every indicator consumes this
contract, so all provider- and casing-specific messiness is handled here once.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

OHLCV = ("open", "high", "low", "close", "volume")

# Common aliases seen from providers, mapped to the canonical name.
_ALIASES = {
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "adj close": "close",
    "adj_close": "close",
    "adjclose": "close",
    "volume": "volume",
    "vol": "volume",
}


def normalize_ohlcv(df: pd.DataFrame, *, ticker: str | None = None) -> pd.DataFrame:
    """Return a copy of ``df`` conforming to the canonical OHLCV contract.

    Handles the two things that repeatedly break naive indicator code:

    1. **yfinance MultiIndex columns.** ``yf.download`` returns columns like
       ``("Close", "NVDA")``. We flatten those, optionally selecting ``ticker``.
    2. **Column casing / aliases.** ``Close`` -> ``close``, ``Adj Close`` ->
       ``close`` (only if a plain ``close`` is absent), etc.

    The returned frame keeps only recognized OHLCV columns, sorted into canonical
    order, with a sorted ``DatetimeIndex`` where possible. This removes the need
    for the ``.values.flatten()`` hacks that appeared in the original notebooks.
    """
    out = df.copy()

    # 1. Flatten MultiIndex columns (yfinance single- or multi-ticker downloads).
    if isinstance(out.columns, pd.MultiIndex):
        levels_are_fields = any(
            str(v).lower() in _ALIASES for v in out.columns.get_level_values(0)
        )
        field_level = 0 if levels_are_fields else 1
        other_level = 1 - field_level
        if ticker is not None:
            mask = out.columns.get_level_values(other_level) == ticker
            if not mask.any():
                raise ValueError(f"ticker {ticker!r} not found in columns {list(out.columns)}")
            out = out.loc[:, mask]
        out.columns = out.columns.get_level_values(field_level)

    # 2. Normalize casing / aliases.
    renamed: dict[str, str] = {}
    for col in out.columns:
        key = str(col).strip().lower()
        if key in _ALIASES:
            canonical = _ALIASES[key]
            # Don't let "Adj Close" clobber an existing real "Close".
            if canonical == "close" and key != "close" and "close" in renamed.values():
                continue
            renamed[col] = canonical
    out = out.rename(columns=renamed)

    # Drop duplicate columns produced by aliasing, keep the first.
    out = out.loc[:, ~out.columns.duplicated()]

    # Keep only recognized columns, in canonical order.
    keep = [c for c in OHLCV if c in out.columns]
    out = out[keep]

    if isinstance(out.index, pd.DatetimeIndex) and not out.index.is_monotonic_increasing:
        out = out.sort_index()

    return out


def require_columns(df: pd.DataFrame, columns: Iterable[str]) -> None:
    """Raise :class:`ValueError` if any of ``columns`` is missing from ``df``."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"DataFrame missing required column(s): {missing}. "
            f"Available: {list(df.columns)}. "
            "Did you forget to call tatk.data.normalize_ohlcv()?"
        )


def require_length(df: pd.DataFrame, minimum: int) -> None:
    """Raise :class:`ValueError` if ``df`` has fewer than ``minimum`` rows."""
    if len(df) < minimum:
        raise ValueError(f"DataFrame must have at least {minimum} rows, got {len(df)}.")


def as_series(df: pd.DataFrame, column: str) -> pd.Series:
    """Return a 1-D float Series for ``column``, validating its presence.

    Guards against the MultiIndex/2-D-column artifacts that otherwise silently
    turn a "Series" into a one-column DataFrame and break arithmetic broadcasting.
    """
    require_columns(df, [column])
    s = df[column]
    if isinstance(s, pd.DataFrame):  # duplicate columns after a bad normalize
        s = s.iloc[:, 0]
    return s.astype("float64")
