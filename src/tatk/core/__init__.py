"""Core numerical primitives and validation used by all indicators."""

from __future__ import annotations

from tatk.core.smoothing import (
    ema,
    ema_unmasked,
    safe_divide,
    sma,
    true_range,
    wilder_ema,
    wma,
)
from tatk.core.validation import (
    OHLCV,
    Frame,
    as_frame,
    as_series,
    check_nonnegative,
    check_period,
    normalize_ohlcv,
    require_columns,
    require_length,
)

__all__ = [
    "OHLCV",
    "Frame",
    "as_frame",
    "as_series",
    "check_nonnegative",
    "check_period",
    "ema",
    "ema_unmasked",
    "normalize_ohlcv",
    "require_columns",
    "require_length",
    "safe_divide",
    "sma",
    "true_range",
    "wilder_ema",
    "wma",
]
