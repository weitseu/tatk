"""Input validation and OHLCV normalization.

The data contract for the whole toolkit is a :class:`pandas.DataFrame` with
**lower-case** columns drawn from ``{"open", "high", "low", "close", "volume"}``,
float values, and a sorted index without duplicates. A date index is a naive
``DatetimeIndex`` in exchange-local time. A close-only frame is valid; so is a
plain :class:`pandas.Series`, which is read as the close.

Every indicator accepts this contract. Provider- and casing-specific messiness is
handled here once, and anything ambiguous raises instead of being guessed.
"""

from __future__ import annotations

import numbers
from collections.abc import Iterable
from typing import TypeAlias

import pandas as pd

OHLCV = ("open", "high", "low", "close", "volume")

# Provider spellings that mean a canonical field without being its exact name.
# They are used only when the canonical column itself is absent (or, for the
# adjusted close, when the caller asks for it).
_ALIASES = {
    "adj close": "close",
    "adj_close": "close",
    "adjclose": "close",
    "vol": "volume",
}
_ADJUSTED = {"adj close", "adj_close", "adjclose"}
_KNOWN = set(OHLCV) | set(_ALIASES)

Frame: TypeAlias = pd.DataFrame | pd.Series


def _key(label: object) -> str:
    return str(label).strip().lower()


def _select_ticker(df: pd.DataFrame, ticker: str | None) -> pd.DataFrame:
    """Reduce two-level (field, ticker) columns to the fields of one ticker."""
    columns = df.columns
    if columns.nlevels != 2:
        raise ValueError(f"Expected at most two column levels, got {columns.nlevels}.")

    names = [_key(n) if n is not None else None for n in columns.names]
    # yfinance names its levels ("Price", "Ticker"); trust names when present.
    if "price" in names:
        field_level = names.index("price")
    elif "ticker" in names:
        field_level = 1 - names.index("ticker")
    else:
        fits = [
            all(_key(v) in _KNOWN for v in columns.get_level_values(level).unique())
            for level in (0, 1)
        ]
        if fits == [True, False]:
            field_level = 0
        elif fits == [False, True]:
            field_level = 1
        elif fits == [True, True] and ticker is not None:
            # A ticker such as "LOW" looks like a field; the ticker decides.
            in_level = [
                any(_key(v) == _key(ticker) for v in columns.get_level_values(level))
                for level in (0, 1)
            ]
            if in_level == [False, True]:
                field_level = 0
            elif in_level == [True, False]:
                field_level = 1
            else:
                raise ValueError("Cannot tell which column level holds the fields.")
        else:
            raise ValueError(
                "Cannot tell which column level holds the OHLCV fields; "
                "name the levels or pass a single-level frame."
            )

    ticker_level = 1 - field_level
    tickers = list(columns.get_level_values(ticker_level).unique())
    if ticker is None:
        if len(tickers) != 1:
            raise ValueError(
                f"Columns hold {len(tickers)} tickers {tickers}; pass ticker= to choose one."
            )
        chosen = tickers[0]
    else:
        matches = [t for t in tickers if _key(t) == _key(ticker)]
        if not matches:
            raise ValueError(f"ticker {ticker!r} not found; columns hold {tickers}.")
        chosen = matches[0]

    mask = columns.get_level_values(ticker_level) == chosen
    out = df.loc[:, mask]
    out.columns = out.columns.get_level_values(field_level)
    return out


def _normalize_index(index: pd.Index) -> pd.Index:
    if isinstance(index, pd.DatetimeIndex):
        out = index
    elif index.dtype == object or pd.api.types.is_string_dtype(index.dtype):
        try:
            out = pd.DatetimeIndex(pd.to_datetime(index))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Index values are not dates: {exc}") from exc
    else:
        # A positional (integer) index is allowed: tests and synthetic data use it.
        out = index
    if isinstance(out, pd.DatetimeIndex) and out.tz is not None:
        # Daily bars are read in exchange-local time: keep the wall-clock date.
        out = out.tz_localize(None)
    return out


def normalize_ohlcv(
    df: Frame,
    *,
    ticker: str | None = None,
    prefer_adjusted: bool = False,
) -> pd.DataFrame:
    """Return a copy of ``df`` that meets the OHLCV contract.

    - **Series.** A Series becomes a close-only frame.
    - **Two-level columns** (for example from ``yf.download``) are reduced to one
      ticker. Level names are used when present. With several tickers, ``ticker``
      is required; it matches case-insensitively.
    - **Column names.** Exact names (any casing) win over aliases. ``Adj Close``
      becomes ``close`` only when there is no ``Close``, or when
      ``prefer_adjusted=True``. Mixing an adjusted close with unadjusted highs and
      lows breaks range-based indicators, so the default keeps the raw close.
    - **Index.** String dates are parsed; time zones are dropped, keeping local
      wall-clock time; rows are sorted. Duplicate index values raise.
    - **Values** are cast to float.

    Raises :class:`ValueError` when the input is ambiguous or holds no OHLCV column.
    """
    if isinstance(df, pd.Series):
        df = df.rename("close").to_frame()
    out = df.copy()

    if isinstance(out.columns, pd.MultiIndex):
        out = _select_ticker(out, ticker)

    exact: dict[str, object] = {}
    aliased: dict[str, list[tuple[str, object]]] = {}
    for col in out.columns:
        key = _key(col)
        if key in OHLCV:
            if key in exact:
                raise ValueError(f"Two columns map to {key!r}: {exact[key]!r} and {col!r}.")
            exact[key] = col
        elif key in _ALIASES:
            aliased.setdefault(_ALIASES[key], []).append((key, col))

    chosen = dict(exact)
    for field, candidates in aliased.items():
        if len(candidates) > 1:
            raise ValueError(f"Several columns could be {field!r}: {[c for _, c in candidates]}.")
        key, col = candidates[0]
        if field not in chosen or (prefer_adjusted and key in _ADJUSTED):
            chosen[field] = col

    keep = [f for f in OHLCV if f in chosen]
    if not keep:
        raise ValueError(f"No OHLCV columns found in {list(out.columns)}.")
    result = pd.DataFrame(
        {f: pd.to_numeric(out[chosen[f]], errors="raise").astype("float64") for f in keep},
        index=out.index,
    )

    result.index = _normalize_index(result.index)
    if not result.index.is_monotonic_increasing:
        result = result.sort_index(kind="stable")
    if result.index.has_duplicates:
        dupes = result.index[result.index.duplicated()].unique()[:5]
        raise ValueError(f"Duplicate index values, for example {list(dupes)}.")
    return result


def as_frame(df: Frame) -> pd.DataFrame:
    """Accept a DataFrame, or a Series read as the close, and return a DataFrame."""
    if isinstance(df, pd.Series):
        return df.rename("close").to_frame()
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a DataFrame or Series, got {type(df).__name__}.")
    return df


def require_columns(df: Frame, columns: Iterable[str]) -> None:
    """Raise :class:`ValueError` if any of ``columns`` is missing from ``df``."""
    frame = as_frame(df)
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(
            f"Input is missing required column(s): {missing}. "
            f"Available: {list(frame.columns)}. "
            "A close-only series cannot feed indicators that need highs, lows or volume."
        )


def require_length(df: Frame, minimum: int) -> None:
    """Raise :class:`ValueError` if ``df`` has fewer than ``minimum`` rows.

    Indicators no longer call this: a short input gives ``NaN`` rows instead.
    """
    if len(df) < minimum:
        raise ValueError(f"Input must have at least {minimum} rows, got {len(df)}.")


def check_period(value: object, name: str = "period", minimum: int = 1) -> int:
    """Return ``value`` as an int, or raise if it is not an integer >= ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {value!r}.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return int(value)


def check_nonnegative(value: float, name: str) -> float:
    """Return ``value`` as a float, or raise if it is negative or not finite."""
    out = float(value)
    if not out >= 0.0 or out == float("inf"):
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}.")
    return out


def as_series(df: Frame, column: str) -> pd.Series:
    """Return a 1-D float Series for ``column``, validating its presence.

    A Series input is taken as the close and returned for ``column="close"``.
    """
    frame = as_frame(df)
    require_columns(frame, [column])
    s = frame[column]
    if isinstance(s, pd.DataFrame):
        raise ValueError(f"Column {column!r} is duplicated; normalize the input first.")
    return s.astype("float64")
