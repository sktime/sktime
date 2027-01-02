# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for expanding sliding window splitter."""

import numpy as np
import pandas as pd
import pytest

from sktime.forecasting.base import ForecastingHorizon
from sktime.split import ExpandingSlidingWindowSplitter
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(ExpandingSlidingWindowSplitter),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_expanding_sliding_window_splitter_integer():
    """Test ExpandingSlidingWindowSplitter with integer windows."""
    y = np.arange(10)
    cv = ExpandingSlidingWindowSplitter(
        fh=[1, 2],
        step_length=3,
        initial_window=1,
        max_expanding_window_length=5,
    )

    splits = [(train.tolist(), test.tolist()) for train, test in cv.split(y)]
    assert splits == [
        ([0], [1, 2]),
        ([0, 1, 2, 3], [4, 5]),
        ([2, 3, 4, 5, 6], [7, 8]),
    ]


@pytest.mark.skipif(
    not run_test_for_class(ExpandingSlidingWindowSplitter),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("max_length", [2, 3, 5])
def test_expanding_sliding_window_splitter_timedelta(max_length):
    """Test timedelta windows with a finite ``max_expanding_window_length``.

    The training windows should be those of the unlimited splitter,
    cut to their last ``max_expanding_window_length`` time points.
    The test windows should be unchanged.
    """
    index = pd.date_range("2020-01-01", periods=10, freq="D")
    y = pd.Series(np.arange(10), index=index)
    fh = ForecastingHorizon(pd.to_timedelta([1], unit="D"), is_relative=True)
    params = {
        "fh": fh,
        "initial_window": pd.Timedelta(days=2),
        "step_length": pd.Timedelta(days=1),
    }

    cv_unlimited = ExpandingSlidingWindowSplitter(**params)
    cv = ExpandingSlidingWindowSplitter(
        **params, max_expanding_window_length=max_length
    )

    expected = [(train[-max_length:], test) for train, test in cv_unlimited.split(y)]
    splits = list(cv.split(y))

    # the unlimited training windows grow beyond max_length, so the cap is exercised
    assert max(len(train) for train, _ in cv_unlimited.split(y)) > max_length

    assert len(splits) == len(expected)
    for (train, test), (expected_train, expected_test) in zip(splits, expected):
        np.testing.assert_array_equal(train, expected_train)
        np.testing.assert_array_equal(test, expected_test)
