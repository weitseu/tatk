"""Point-in-time (no look-ahead) invariants.

The defining property that makes an indicator safe for backtesting: the value at
bar *t* must depend only on bars <= t. Equivalently, appending future bars must
never change any already-computed value. We assert that for every indicator,
including on prefixes shorter than the warm-up, where the result must be all
``NaN`` rather than an error or a value that later changes.
"""

from __future__ import annotations

import pandas as pd
import pytest


@pytest.mark.parametrize("split", [1, 2, 15, 29, 60, 100, 180, 250])
def test_no_lookahead(all_indicators, ohlcv, split):
    prefix = ohlcv.iloc[:split]
    for name, fn in all_indicators.items():
        full = fn(ohlcv)
        part = fn(prefix)
        # Compare the overlapping region; it must be identical (NaNs aligned too).
        full_head = full.iloc[:split]
        pd.testing.assert_frame_equal(
            pd.DataFrame(part), pd.DataFrame(full_head), check_dtype=False,
            obj=f"{name} changed past values when future bars were appended",
        )


def test_index_alignment(all_indicators, ohlcv):
    for name, fn in all_indicators.items():
        out = fn(ohlcv)
        assert len(out) == len(ohlcv), f"{name} changed row count"
        assert out.index.equals(ohlcv.index), f"{name} did not preserve the index"
