import pandas as pd
import pytest

from fleader.protocol import rolling_origin


@pytest.fixture
def toy():
    # two series of different length that end at different time steps, like M4
    a = pd.DataFrame({"unique_id": "a", "ds": range(1, 21), "y": range(20)})
    b = pd.DataFrame({"unique_id": "b", "ds": range(5, 17), "y": range(12)})
    return pd.concat([b, a]).sample(frac=1, random_state=0)  # shuffled on purpose


def test_no_training_data_at_or_after_cutoff(toy):
    for w in rolling_origin(toy, horizon=3, n_windows=2):
        last_train = w.train.groupby("unique_id")["ds"].max()
        first_test = w.test.groupby("unique_id")["ds"].min()
        assert (last_train < first_test).all()


def test_each_window_tests_exactly_horizon_steps_right_after_training(toy):
    for w in rolling_origin(toy, horizon=3, n_windows=2):
        assert (w.test.groupby("unique_id").size() == 3).all()
        last_train = w.train.groupby("unique_id")["ds"].max()
        first_test = w.test.groupby("unique_id")["ds"].min()
        assert (first_test == last_train + 1).all()


def test_windows_are_consecutive_and_cover_the_end(toy):
    windows = list(rolling_origin(toy, horizon=3, n_windows=2))
    a_tests = [w.test.query("unique_id == 'a'")["ds"].tolist() for w in windows]
    assert a_tests == [[15, 16, 17], [18, 19, 20]]
    b_tests = [w.test.query("unique_id == 'b'")["ds"].tolist() for w in windows]
    assert b_tests == [[11, 12, 13], [14, 15, 16]]


def test_later_window_trains_on_earlier_test_block(toy):
    first, second = rolling_origin(toy, horizon=3, n_windows=2)
    assert set(first.test.query("unique_id == 'a'")["ds"]) <= set(second.train.query("unique_id == 'a'")["ds"])
