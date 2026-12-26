# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for temporal train test splitter."""

import numpy as np
import pandas as pd
import pytest

from sktime.datasets import load_airline
from sktime.datatypes._utilities import get_cutoff
from sktime.forecasting.tests._config import TEST_OOS_FHS, VALID_INDEX_FH_COMBINATIONS
from sktime.split import (
    ForecastingHorizonSplitter,
    TemporalTrainTestSplitter,
    temporal_train_test_split,
)
from sktime.tests.test_switch import run_test_for_class
from sktime.utils._testing.forecasting import _make_fh
from sktime.utils._testing.series import _make_series


def _check_train_test_split_y(fh, split):
    assert len(split) == 2

    train, test = split
    assert isinstance(train, pd.Series)
    assert isinstance(test, pd.Series)
    assert set(train.index).isdisjoint(test.index)
    for test_timepoint in test.index:
        assert np.all(train.index < test_timepoint)
    assert len(test) == len(fh)
    assert len(train) > 0

    cutoff = train.index[-1]
    np.testing.assert_array_equal(test.index, fh.to_absolute(cutoff).to_numpy())


@pytest.mark.skipif(
    not run_test_for_class([TemporalTrainTestSplitter, temporal_train_test_split]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "index_type, fh_type, is_relative", VALID_INDEX_FH_COMBINATIONS
)
@pytest.mark.parametrize("values", TEST_OOS_FHS)
def test_split_by_fh(index_type, fh_type, is_relative, values):
    """Test temporal_train_test_split."""
    if fh_type == "timedelta":
        pytest.skip(
            "ForecastingHorizon with timedelta values "
            "is currently experimental and not supported everywhere"
        )
    y = _make_series(20, index_type=index_type)
    cutoff = get_cutoff(y.iloc[:10], return_index=True)
    fh = _make_fh(cutoff, values, fh_type, is_relative)
    split = temporal_train_test_split(y, fh=fh)
    _check_train_test_split_y(fh, split)


@pytest.mark.skipif(
    not run_test_for_class([TemporalTrainTestSplitter, temporal_train_test_split]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_temporal_train_test_split_float_only_y():
    """Test temporal_train_test_split expected output on float size inputs."""
    y = load_airline()

    # only test_size
    y_train, y_test = temporal_train_test_split(y, test_size=0.2)
    assert isinstance(y_train, pd.Series)
    assert isinstance(y_test, pd.Series)
    assert len(y_train) == 115
    assert len(y_test) == 29
    assert (y[:115] == y_train).all()
    assert (y[-29:] == y_test).all()

    # only train_size
    y_train, y_test = temporal_train_test_split(y, train_size=0.8)
    assert isinstance(y_train, pd.Series)
    assert isinstance(y_test, pd.Series)
    assert len(y_train) == 115
    assert len(y_test) == 29
    assert (y[:115] == y_train).all()
    assert (y[-29:] == y_test).all()

    # both train and test size
    y_train, y_test = temporal_train_test_split(y, train_size=0.3, test_size=0.2)
    assert isinstance(y_train, pd.Series)
    assert isinstance(y_test, pd.Series)
    assert len(y_train) == 43
    assert len(y_test) == 29
    assert (y[:43] == y_train).all()
    assert (y[43 : (43 + 29)] == y_test).all()


@pytest.mark.skipif(
    not run_test_for_class(
        [
            ForecastingHorizonSplitter,
            TemporalTrainTestSplitter,
            temporal_train_test_split,
        ]
    ),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_temporal_train_test_split_int_only_y():
    """Test temporal_train_test_split expected output on float size inputs."""
    y = load_airline()

    # only test_size
    y_train, y_test = temporal_train_test_split(y, test_size=29)
    assert isinstance(y_train, pd.Series)
    assert isinstance(y_test, pd.Series)
    assert len(y_train) == 115
    assert len(y_test) == 29
    assert (y[:115] == y_train).all()
    assert (y[-29:] == y_test).all()

    # only train_size
    y_train, y_test = temporal_train_test_split(y, train_size=115)
    assert isinstance(y_train, pd.Series)
    assert isinstance(y_test, pd.Series)
    assert len(y_train) == 115
    assert len(y_test) == 29
    assert (y[:115] == y_train).all()
    assert (y[-29:] == y_test).all()

    # both train and test size
    y_train, y_test = temporal_train_test_split(y, train_size=43, test_size=29)
    assert isinstance(y_train, pd.Series)
    assert isinstance(y_test, pd.Series)
    assert len(y_train) == 43
    assert len(y_test) == 29
    assert (y[:43] == y_train).all()
    assert (y[43 : (43 + 29)] == y_test).all()


@pytest.mark.skipif(
    not run_test_for_class([TemporalTrainTestSplitter, temporal_train_test_split]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_temporal_train_test_split_end_anchor_zero_size():
    """A zero test_size or train_size at anchor="end" must not invert the split.

    -0 == 0 in Python, so all_ix[:-test_size] and all_ix[-train_size:]
    took every element instead of none when test_size or train_size was 0.
    """
    y = load_airline()
    len_y = len(y)

    # test_size=0: everything goes to train, nothing to test.
    y_train, y_test = temporal_train_test_split(
        y, test_size=0, train_size=len_y, anchor="end"
    )
    assert len(y_test) == 0
    assert len(y_train) == len_y
    assert (y == y_train).all()

    # train_size=0: everything goes to test, nothing to train. test_size is
    # deliberately smaller than len_y here: with test_size=len_y the train
    # region is already empty before the train_size=0 guard is applied, so
    # that case alone cannot tell a correct guard from a missing one.
    y_train, y_test = temporal_train_test_split(
        y, test_size=3, train_size=0, anchor="end"
    )
    assert len(y_train) == 0
    assert len(y_test) == 3
    assert (y[-3:] == y_test).all()


def test_temporal_train_test_split_end_anchor_both_zero_with_exogenous_x():
    """test_size=0 and train_size=0 together at anchor="end" must empty every output.

    Before the fix, a one-row series with both sizes 0 put the row in the
    test set instead of leaving all four outputs empty; X must follow y
    (SameLocSplitter), keeping its columns on an empty frame.
    """
    y = pd.Series(
        [1.0], index=pd.period_range("2020-01", periods=1, freq="M"), name="y"
    )
    X = pd.DataFrame({"exog": [10.0]}, index=y.index)

    y_train, y_test, X_train, X_test = temporal_train_test_split(
        y, X, train_size=0, test_size=0, anchor="end"
    )

    assert len(y_train) == 0 and y_train.name == "y"
    assert len(y_test) == 0 and y_test.name == "y"
    assert len(X_train) == 0 and list(X_train.columns) == ["exog"]
    assert len(X_test) == 0 and list(X_test.columns) == ["exog"]


@pytest.mark.skipif(
    not run_test_for_class([TemporalTrainTestSplitter, temporal_train_test_split]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_temporal_train_test_split_hierarchical():
    """Test correctness of temporal_train_test_split for hierarchical data.

    Failure case is bug #5107.
    """
    from sktime.utils._testing.hierarchical import _make_hierarchical

    y = _make_hierarchical()
    y_train, y_test = temporal_train_test_split(y, test_size=0.2)

    # y has 12 time indices per series, the same indices for all series
    # so 9 indices should be in train and 3 in test
    # the failure case in 5107 would ignore the hierarchical structure and just
    # put the last 20 indices of the hierarchical data frame in test
    assert len(y_train.index.get_level_values(-1).unique()) == 9
    assert len(y_test.index.get_level_values(-1).unique()) == 3
