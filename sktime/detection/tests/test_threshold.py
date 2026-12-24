"""Tests for ThresholdDetector."""

import pandas as pd
import pytest

from sktime.detection.naive import ThresholdDetector
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(ThresholdDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "params, expected",
    [
        # default lower is -upper
        ({"upper": 1}, [pd.Interval(1, 3, "left"), pd.Interval(4, 6, "left")]),
        # explicitly passed lower must be used, also if different from -upper
        (
            {"upper": 1, "lower": -1},
            [pd.Interval(1, 3, "left"), pd.Interval(4, 6, "left")],
        ),
        (
            {"upper": 1, "lower": -0.2},
            [
                pd.Interval(1, 3, "left"),
                pd.Interval(4, 6, "left"),
                pd.Interval(7, 8, "left"),
            ],
        ),
        ({"upper": None, "lower": -1}, [pd.Interval(1, 3, "left")]),
        # None removes the respective bound
        ({"upper": 1, "lower": None}, [pd.Interval(4, 6, "left")]),
        ({"upper": None}, []),
        ({"upper": None, "lower": None}, []),
    ],
)
def test_threshold_detector_bounds(params, expected):
    """Test that ThresholdDetector applies both the upper and the lower bound.

    Failure case: a ``lower`` bound passed explicitly was ignored,
    so that only values above ``upper`` were detected.
    """
    X = pd.Series([0, -5, -5, 0, 5, 5, 0, -0.5, 0])

    y_pred = ThresholdDetector(**params).fit_predict(X)

    assert y_pred["ilocs"].tolist() == expected


@pytest.mark.skipif(
    not run_test_for_class(ThresholdDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_threshold_detector_lower_points():
    """Test that an explicit lower bound is used in mode="points"."""
    X = pd.Series([0, -5, -5, -5, 0, 5, 5, 5, 0])

    y_pred = ThresholdDetector(upper=1, lower=-2, mode="points").fit_predict(X)

    assert y_pred["ilocs"].tolist() == [2, 6]
