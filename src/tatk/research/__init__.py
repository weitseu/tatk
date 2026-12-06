"""Research & validation harness.

Tools to answer the question a charting app never does: *does this indicator
actually predict anything?* -- via forward-return labels, the Information
Coefficient (and its decay across horizons), event studies with confidence
bands, and leakage-aware cross-validation.

>>> import tatk
>>> from tatk import research
>>> df = tatk.data.load_yfinance("NVDA", start="2020-01-01")
>>> rsi = tatk.rsi(df, 14)
>>> research.ic_decay(rsi, df, horizons=(1, 5, 10))          # IC by horizon
>>> research.event_study((rsi < 30).where(rsi.notna()), df, min_spacing=20)  # base rates
"""

from __future__ import annotations

from tatk.research.cv import purged_kfold, walk_forward_splits
from tatk.research.events import event_study
from tatk.research.ic import (
    ICResult,
    ic_decay,
    information_coefficient,
    rolling_ic,
)
from tatk.research.labeling import forward_return, quantile_returns

__all__ = [
    "ICResult",
    "event_study",
    "forward_return",
    "ic_decay",
    "information_coefficient",
    "purged_kfold",
    "quantile_returns",
    "rolling_ic",
    "walk_forward_splits",
]
