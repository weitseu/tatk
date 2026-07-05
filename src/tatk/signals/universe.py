"""Multi-asset helpers: apply an indicator across a universe and rank
cross-sectionally.

A "panel" here is a ``dict[str, DataFrame]`` mapping ticker -> normalized OHLCV.
These helpers turn per-asset indicators into a wide DataFrame (dates x tickers)
suitable for cross-sectional / relative-strength strategies.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

__all__ = ["map_indicator", "cross_sectional_rank", "price_matrix"]


def price_matrix(panel: dict[str, pd.DataFrame], column: str = "close") -> pd.DataFrame:
    """Extract a wide price matrix (dates x tickers) from a panel.

    Convenience for feeding the portfolio backtester, which wants aligned prices
    or returns across the universe.
    """
    return pd.DataFrame({ticker: df[column] for ticker, df in panel.items()})


def map_indicator(
    panel: dict[str, pd.DataFrame],
    indicator: Callable[..., pd.Series],
    **kwargs,
) -> pd.DataFrame:
    """Apply a Series-returning ``indicator`` to each asset in ``panel``.

    Returns a wide DataFrame with one column per ticker, outer-joined on the
    union of dates. Example -- a 14-day RSI matrix across a universe::

        rsi_matrix = map_indicator(panel, tatk.rsi, period=14)
    """
    columns = {}
    for ticker, df in panel.items():
        result = indicator(df, **kwargs)
        if not isinstance(result, pd.Series):
            raise TypeError(
                f"map_indicator expects a Series-returning indicator; "
                f"{getattr(indicator, '__name__', indicator)} returned {type(result)}"
            )
        columns[ticker] = result
    return pd.DataFrame(columns)


def cross_sectional_rank(matrix: pd.DataFrame, pct: bool = True) -> pd.DataFrame:
    """Rank each row (date) across assets.

    With ``pct=True`` ranks are normalized to (0, 1], directly usable as
    cross-sectional weights or as a relative-strength score. Ranking is done per
    date and therefore introduces no look-ahead across time.
    """
    return matrix.rank(axis=1, pct=pct)
