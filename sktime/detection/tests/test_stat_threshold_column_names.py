"""Regression tests for StatThresholdAnomaliser."""

import pandas as pd
import pytest

from sktime.detection.moving_window import MovingWindow
from sktime.detection.stat_threshold import StatThresholdAnomaliser


@pytest.mark.parametrize("column", ["sensor", "labels"])
@pytest.mark.parametrize("datetime_index", [False, True])
def test_segment_detection(column, datetime_index):
    "Test anomaly intervals with different column names and indices."
    X = pd.DataFrame({column: [0.0] * 40 + [10.0] * 20 + [0.0] * 40})
    if datetime_index:
        X.index = pd.date_range("2026-01-01", periods=len(X))
    detector = StatThresholdAnomaliser(MovingWindow(bandwidth=5))
    assert list(detector.fit_predict(X)["ilocs"]) == [
        pd.Interval(40, 60, closed="left")
    ]


@pytest.mark.parametrize("value", [0.0, 10.0])
def test_no_changepoints(value):
    "Test constant series without changepoints."
    X = pd.DataFrame({"labels": [value] * 100})
    detector = StatThresholdAnomaliser(MovingWindow(bandwidth=5))
    expected = [] if value == 0 else [pd.Interval(0, 100, closed="left")]
    assert list(detector.fit_predict(X)["ilocs"]) == expected
