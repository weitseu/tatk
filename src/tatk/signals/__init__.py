"""Signal layer: turn indicators into tradable signals and positions.

Crossovers, threshold/regime masks, boolean combinators, price/oscillator
divergence (confirmed, no look-ahead), entry/exit -> position conversion, plus
multi-timeframe and multi-asset helpers.

>>> import tatk
>>> from tatk import signals
>>> df = tatk.data.load_yfinance("AAPL", start="2020-01-01")
>>> fast, slow = tatk.ema(df, 20), tatk.ema(df, 50)
>>> entries = signals.crossover(fast, slow)
>>> exits = signals.crossunder(fast, slow)
>>> positions = signals.positions_from_signals(entries, exits)
"""

from __future__ import annotations

from tatk.signals.crossovers import (
    cross_above_level,
    cross_below_level,
    crossover,
    crossover_signal,
    crossunder,
)
from tatk.signals.divergence import divergence, pivots
from tatk.signals.state import positions_from_signals
from tatk.signals.threshold import (
    above,
    all_of,
    any_of,
    below,
    between,
    falling,
    regime,
    rising,
)
from tatk.signals.timeframe import multi_timeframe, resample_ohlcv
from tatk.signals.universe import cross_sectional_rank, map_indicator, price_matrix

__all__ = [
    # crossovers
    "crossover",
    "crossunder",
    "crossover_signal",
    "cross_above_level",
    "cross_below_level",
    # threshold / regime / combinators
    "above",
    "below",
    "between",
    "rising",
    "falling",
    "regime",
    "all_of",
    "any_of",
    # divergence
    "divergence",
    "pivots",
    # state
    "positions_from_signals",
    # multi-timeframe / universe
    "multi_timeframe",
    "resample_ohlcv",
    "map_indicator",
    "cross_sectional_rank",
    "price_matrix",
]
