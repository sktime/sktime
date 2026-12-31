"""Regression tests for StatThresholdAnomaliser."""

import numpy as np
import pandas as pd
import pytest

from sktime.detection._formatters import format_changepoints, format_segments
from sktime.detection.base import BaseDetector
from sktime.detection.clasp import ClaSPSegmentation
from sktime.detection.moving_window import MovingWindow
from sktime.detection.stat_threshold import StatThresholdAnomaliser
from sktime.tests.test_switch import run_test_for_class


class _SeriesOnlyChangeDetector(BaseDetector):
    """Test detector requiring ``pd.Series`` input via ``X_inner_mtype``."""

    _tags = {
        "task": "change_point_detection",
        "learning_type": "unsupervised",
        "capability:multivariate": False,
        "fit_is_empty": True,
        "X_inner_mtype": "pd.Series",
    }

    def __init__(self, changepoints=(60, 40)):
        self.changepoints = changepoints
        super().__init__()

    def _fit(self, X, y=None):
        return self

    def _predict(self, X):
        assert isinstance(X, pd.Series)
        return format_changepoints(np.array(self.changepoints, dtype=int))


class _DummySegmentationDetector(BaseDetector):
    """Test detector returning segment intervals directly."""

    _tags = {
        "task": "segmentation",
        "learning_type": "unsupervised",
        "capability:multivariate": False,
        "fit_is_empty": True,
    }

    def __init__(self, segments=((0, 40), (40, 60), (60, 100))):
        self.segments = segments
        super().__init__()

    def _fit(self, X, y=None):
        return self

    def _predict(self, X):
        if not self.segments:
            return format_segments(np.array([]), np.array([]))
        starts = np.array([s for s, _ in self.segments], dtype=int)
        ends = np.array([e for _, e in self.segments], dtype=int)
        return format_segments(starts, ends)


class _DummyLabelSegmentationDetector(BaseDetector):
    """Test detector returning dense numeric segment labels like GGS."""

    _tags = {
        "task": "segmentation",
        "learning_type": "unsupervised",
        "capability:multivariate": False,
        "fit_is_empty": True,
    }

    def __init__(self, labels=()):
        self.labels = labels
        super().__init__()

    def _fit(self, X, y=None):
        return self

    def _predict(self, X):
        return np.array(self.labels, dtype=np.int32)


@pytest.mark.parametrize("column", ["sensor", "labels"])
@pytest.mark.parametrize("datetime_index", [False, True])
def test_segment_detection(column, datetime_index):
    """Test anomaly intervals with different column names and indices."""
    X = pd.DataFrame({column: [0.0] * 40 + [10.0] * 20 + [0.0] * 40})
    if datetime_index:
        X.index = pd.date_range("2026-01-01", periods=len(X))
    detector = StatThresholdAnomaliser(MovingWindow(bandwidth=5))
    assert list(detector.fit_predict(X)["ilocs"]) == [
        pd.Interval(40, 60, closed="left")
    ]


@pytest.mark.parametrize("value", [0.0, 10.0])
def test_no_changepoints(value):
    """Test constant series without changepoints."""
    X = pd.DataFrame({"labels": [value] * 100})
    detector = StatThresholdAnomaliser(MovingWindow(bandwidth=5))
    expected = [] if value == 0 else [pd.Interval(0, 100, closed="left")]
    assert list(detector.fit_predict(X)["ilocs"]) == expected


@pytest.mark.parametrize("column", ["sensor", "labels"])
@pytest.mark.parametrize("datetime_index", [False, True])
def test_series_inner_mtype_and_unsorted_changepoints(column, datetime_index):
    """Test input conversion is preserved and changepoints are normalized."""
    X = pd.DataFrame({column: [0.0] * 40 + [10.0] * 20 + [0.0] * 40})
    if datetime_index:
        X.index = pd.date_range("2026-01-01", periods=len(X))
    detector = StatThresholdAnomaliser(
        _SeriesOnlyChangeDetector(changepoints=(0, 60, 40, 40, 100))
    )
    assert list(detector.fit_predict(X)["ilocs"]) == [
        pd.Interval(40, 60, closed="left")
    ]


def test_empty_input():
    """Test empty input returns no anomaly segments without warnings."""
    X = pd.DataFrame({"labels": pd.Series([], dtype="float64")})
    detector = StatThresholdAnomaliser(_SeriesOnlyChangeDetector(changepoints=()))
    assert list(detector.fit_predict(X)["ilocs"]) == []


@pytest.mark.parametrize(
    "segments, value, expected",
    [
        (((0, 40), (40, 60), (60, 100)), None, [pd.Interval(40, 60, closed="left")]),
        ((), 0.0, []),
        ((), 10.0, [pd.Interval(0, 100, closed="left")]),
        # Gaps before, between, and after predicted intervals are evaluated.
        (((40, 60),), None, [pd.Interval(40, 60, closed="left")]),
        (((0, 40), (60, 100)), None, [pd.Interval(40, 60, closed="left")]),
        # Unsorted intervals with a gap between them.
        (((60, 100), (0, 40)), None, [pd.Interval(40, 60, closed="left")]),
    ],
)
def test_segmentation_detector_output(segments, value, expected):
    """Test segmentation interval outputs including gaps and empty results."""
    if value is None:
        values = [0.0] * 40 + [10.0] * 20 + [0.0] * 40
    else:
        values = [value] * 100
    X = pd.DataFrame({"labels": values})
    detector = StatThresholdAnomaliser(_DummySegmentationDetector(segments=segments))
    assert list(detector.fit_predict(X)["ilocs"]) == expected


def test_segmentation_detector_leading_and_overlapping_intervals():
    """Test leading gap and overlapping intervals in segmentation output."""
    X = pd.DataFrame({"labels": [10.0] * 40 + [30.0] * 60})
    detector = StatThresholdAnomaliser(
        _DummySegmentationDetector(segments=((40, 100),)),
        stat_lower=20.0,
        stat_upper=40.0,
    )
    assert list(detector.fit_predict(X)["ilocs"]) == [
        pd.Interval(0, 40, closed="left")
    ]

    X_ov = pd.DataFrame({"labels": [10.0] * 50 + [0.0] * 50})
    ov_detector = StatThresholdAnomaliser(
        _DummySegmentationDetector(segments=((0, 50), (30, 80))),
        stat_lower=-1.0,
        stat_upper=1.0,
    )
    assert list(ov_detector.fit_predict(X_ov)["ilocs"]) == [
        pd.Interval(0, 50, closed="left"),
        pd.Interval(30, 80, closed="left"),
    ]


@pytest.mark.parametrize(
    "labels, expected",
    [
        ([0] * 40 + [1] * 20 + [0] * 40, [pd.Interval(40, 60, closed="left")]),
        ([0] * 100, []),
    ],
)
def test_segmentation_detector_dense_labels(labels, expected):
    """Test dense numeric segmentation labels split on label transitions."""
    values = [0.0] * 40 + [10.0] * 20 + [0.0] * 40
    if len(set(labels)) == 1:
        values = [0.0] * 100
    X = pd.DataFrame({"labels": values})
    detector = StatThresholdAnomaliser(_DummyLabelSegmentationDetector(labels=labels))
    assert list(detector.fit_predict(X)["ilocs"]) == expected


@pytest.mark.skipif(
    not run_test_for_class([StatThresholdAnomaliser, ClaSPSegmentation]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("column", ["sensor", "labels"])
def test_clasp_series_conversion(column):
    """Test ClaSPSegmentation receives Series input during recursive splits."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame({column: rng.standard_normal(100)})
    X.iloc[40:60] += 10.0
    detector = StatThresholdAnomaliser(
        ClaSPSegmentation(period_length=5, n_cps=2),
        stat_lower=-2.0,
        stat_upper=2.0,
    )
    result = detector.fit_predict(X)
    assert isinstance(result, pd.DataFrame)
    assert "ilocs" in result.columns
    assert all(isinstance(seg, pd.Interval) for seg in result["ilocs"])
