"""Data access layer.

Decouples indicators from any single data source. Everything ultimately returns
a normalized OHLCV frame (see :func:`tatk.core.normalize_ohlcv`) so the rest of
the toolkit never sees provider-specific quirks.
"""

from __future__ import annotations

from tatk.core.validation import normalize_ohlcv
from tatk.data.providers import load_csv, load_yfinance
from tatk.data.samples import sample_ohlcv, sample_universe

__all__ = [
    "load_csv",
    "load_yfinance",
    "normalize_ohlcv",
    "sample_ohlcv",
    "sample_universe",
]
