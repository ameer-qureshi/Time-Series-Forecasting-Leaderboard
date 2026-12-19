"""Rolling-origin backtest: the single protocol every model is evaluated under."""

from dataclasses import dataclass
from typing import Iterator

import pandas as pd


@dataclass
class Window:
    index: int            # 0 = earliest test window
    train: pd.DataFrame   # per series, everything before this window's test block
    test: pd.DataFrame    # per series, the next `horizon` steps


def rolling_origin(df: pd.DataFrame, horizon: int, n_windows: int) -> Iterator[Window]:
    """Cut the last n_windows * horizon steps of every series into consecutive test blocks.

    The cutoff moves forward by `horizon` each window, so test blocks never overlap, and window k trains on
    everything before its own block (including earlier test blocks, as a real forecaster would).
    Cutoffs are counted per series from its last observation, so series that end on different dates (M4) work too.
    """
    df = df.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    steps_from_end = df.groupby("unique_id").cumcount(ascending=False)  # 0 = last observation

    for k in range(n_windows):
        block_end = (n_windows - k) * horizon  # test block = steps_from_end in [block_end - horizon, block_end)
        in_test = (steps_from_end < block_end) & (steps_from_end >= block_end - horizon)
        in_train = steps_from_end >= block_end
        yield Window(k, df[in_train].reset_index(drop=True), df[in_test].reset_index(drop=True))
