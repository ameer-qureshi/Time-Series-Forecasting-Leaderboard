import pandas as pd

from fleader.metrics import Q_COLS
from fleader.models.base import clip_at_zero


def test_negatives_become_zero_and_the_rest_is_unchanged():
    fc = pd.DataFrame({"unique_id": "s", "ds": [1, 2], "mean": [-3.0, 5.0]})
    for i, col in enumerate(Q_COLS):
        fc[col] = [-10.0 + i, 1.0 + i]
    out = clip_at_zero(fc)
    assert (out[["mean", *Q_COLS]] >= 0).all().all()
    assert out.loc[1, ["mean", *Q_COLS]].tolist() == fc.loc[1, ["mean", *Q_COLS]].tolist()
    assert out.loc[0, "q0.9"] == 0.0 and out.loc[0, "mean"] == 0.0
    assert fc.loc[0, "mean"] == -3.0  # the input is not modified
