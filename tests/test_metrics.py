import numpy as np
import pandas as pd
import pytest

from fleader.metrics import Q_COLS, evaluate


def make_forecast(ids_ds, mean, spread=0.0):
    fc = ids_ds.copy()
    fc["mean"] = mean
    for i, col in enumerate(Q_COLS):  # symmetric quantiles around the mean
        fc[col] = np.asarray(mean, dtype=float) + (i - 4) * spread
    return fc


def test_mase_matches_hand_calculation():
    # train 1,3,2,4 with season 2: seasonal diffs |2-1|, |4-3| -> scale 1.0
    train = pd.DataFrame({"unique_id": "s", "ds": [1, 2, 3, 4], "y": [1.0, 3.0, 2.0, 4.0]})
    test = pd.DataFrame({"unique_id": "s", "ds": [5, 6], "y": [3.0, 5.0]})
    fc = make_forecast(test[["unique_id", "ds"]], mean=[2.0, 5.0])  # abs errors 1 and 0 -> mean 0.5
    row = evaluate(train, test, fc, season_length=2).iloc[0]
    assert row["mase"] == pytest.approx(0.5)


def test_rmsse_matches_hand_calculation():
    # one-step diffs 2,-1,2 -> mean square 3.0; squared errors 1,0 -> mean 0.5; sqrt(0.5/3)
    train = pd.DataFrame({"unique_id": "s", "ds": [1, 2, 3, 4], "y": [1.0, 3.0, 2.0, 4.0]})
    test = pd.DataFrame({"unique_id": "s", "ds": [5, 6], "y": [3.0, 5.0]})
    fc = make_forecast(test[["unique_id", "ds"]], mean=[2.0, 5.0])
    row = evaluate(train, test, fc, season_length=2).iloc[0]
    assert row["rmsse"] == pytest.approx(np.sqrt(0.5 / 3.0))


def test_perfect_forecast_scores_zero_and_is_covered():
    train = pd.DataFrame({"unique_id": "s", "ds": [1, 2, 3, 4], "y": [1.0, 3.0, 2.0, 4.0]})
    test = pd.DataFrame({"unique_id": "s", "ds": [5, 6], "y": [3.0, 5.0]})
    fc = make_forecast(test[["unique_id", "ds"]], mean=[3.0, 5.0], spread=0.5)
    row = evaluate(train, test, fc, season_length=2).iloc[0]
    assert row["mase"] == 0 and row["smape"] == 0 and row["coverage80"] == 1


def test_flat_history_gives_nan_not_infinity():
    # all-zero training history (e.g. an M5 product that never sold): scaled scores are undefined
    train = pd.DataFrame({"unique_id": "s", "ds": [1, 2, 3, 4], "y": [0.0] * 4})
    test = pd.DataFrame({"unique_id": "s", "ds": [5, 6], "y": [0.0, 1.0]})
    fc = make_forecast(test[["unique_id", "ds"]], mean=[0.0, 0.0])
    row = evaluate(train, test, fc, season_length=2).iloc[0]
    assert np.isnan(row["mase"]) and np.isnan(row["sql"])


def test_missing_forecast_rows_raise():
    train = pd.DataFrame({"unique_id": "s", "ds": [1, 2, 3, 4], "y": [1.0, 3.0, 2.0, 4.0]})
    test = pd.DataFrame({"unique_id": "s", "ds": [5, 6], "y": [3.0, 5.0]})
    fc = make_forecast(test[["unique_id", "ds"]].iloc[:1], mean=[3.0])
    with pytest.raises(ValueError):
        evaluate(train, test, fc, season_length=2)
