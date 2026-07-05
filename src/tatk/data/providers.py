"""Concrete data providers. Each returns a normalized OHLCV DataFrame."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from tatk.core.validation import normalize_ohlcv


def load_yfinance(
    ticker: str,
    *,
    start: str | None = None,
    end: str | None = None,
    interval: str = "1d",
    auto_adjust: bool = True,
    **kwargs,
) -> pd.DataFrame:
    """Download OHLCV for ``ticker`` from Yahoo Finance, normalized.

    Requires the optional ``yfinance`` dependency (``pip install tatk[data]``).
    The result has lower-case OHLCV columns regardless of the MultiIndex layout
    yfinance happens to return for a single ticker.
    """
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - trivial guard
        raise ImportError(
            "load_yfinance requires the 'yfinance' package. Install with: pip install tatk[data]"
        ) from exc

    raw = yf.download(
        ticker,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=auto_adjust,
        progress=False,
        **kwargs,
    )
    if raw is None or raw.empty:
        raise ValueError(f"No data returned for ticker {ticker!r}.")
    return normalize_ohlcv(raw, ticker=ticker)


def load_csv(path: str | Path, *, date_column: str | None = None, **kwargs) -> pd.DataFrame:
    """Load OHLCV from a CSV file and normalize it.

    If ``date_column`` is given it is parsed and set as the index; otherwise the
    first column is assumed to be the date index.
    """
    if date_column is not None:
        df = pd.read_csv(path, parse_dates=[date_column], **kwargs).set_index(date_column)
    else:
        df = pd.read_csv(path, index_col=0, parse_dates=True, **kwargs)
    return normalize_ohlcv(df)
