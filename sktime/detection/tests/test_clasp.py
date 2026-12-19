"""Simple ClaSP test."""

__author__ = ["patrickzib"]
__all__ = []

import numpy as np
import pytest

from sktime.datasets import load_gun_point_segmentation
from sktime.detection.clasp import ClaSPSegmentation, _segmentation
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(ClaSPSegmentation),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_clasp_sparse():
    """Test ClaSP sparse segmentation.

    Check if the predicted change points match.
    """
    # load the test dataset
    ts, period_size, cps = load_gun_point_segmentation()

    # compute a ClaSP segmentation
    clasp = ClaSPSegmentation(period_size, n_cps=1)
    clasp.fit(ts)
    found_cps = clasp.predict(ts)
    scores = clasp.predict_scores(ts)

    assert len(found_cps) == 1 and found_cps.ilocs[0] == 893
    assert len(scores) == 1 and scores.iloc[0, 0] > 0.74


@pytest.mark.skipif(
    not run_test_for_class(ClaSPSegmentation),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_clasp_dense():
    """Tests ClaSP dense segmentation.

    Check if the predicted segmentation matches.
    """
    # load the test dataset
    ts, period_size, cps = load_gun_point_segmentation()

    # compute a ClaSP segmentation
    clasp = ClaSPSegmentation(period_size, n_cps=1)
    clasp.fit(ts)
    changepoint_indicator = clasp.transform(ts)

    profile = clasp.predict_scores(ts)  # noqa: F841

    assert len(changepoint_indicator) == len(ts)
    # no longer true because predict_scores is always sparse
    # assert np.argmax(profile) == 893


@pytest.mark.skipif(
    not run_test_for_class(ClaSPSegmentation),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_clasp_predict_segments():
    """Tests predict_segments for ClaSP.

    Check the output is the correct data type.
    """
    # load the test dataset
    ts, period_size, cps = load_gun_point_segmentation()

    # compute a ClaSP segmentation
    clasp = ClaSPSegmentation(period_size, n_cps=1)
    clasp.fit(ts)

    segments = clasp.predict_segments(ts)

    assert len(segments) == 2  # With one change point there should be 2 two segments
    assert segments.values[-1][0].left == 893


@pytest.mark.skipif(
    not run_test_for_class(ClaSPSegmentation),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    ("global_peak", "expected_lengths"),
    [(7, [10, 7]), (6, [10])],
)
def test_clasp_recursive_segmentation_minimum_segment_length(
    global_peak, expected_lengths
):
    """Test minimum segment length for recursive ClaSP profiles."""

    class ClaspTransformer:
        window_length = 5

        def __init__(self):
            self.segment_lengths = []

        def transform(self, X):
            segment_length = len(X)
            self.segment_lengths.append(segment_length)
            profile = np.zeros(segment_length)
            if segment_length == 10:
                profile[global_peak] = 1
            return profile

    clasp = ClaspTransformer()
    _segmentation(np.arange(10), clasp, n_change_points=2)

    assert clasp.segment_lengths == expected_lengths


@pytest.mark.skipif(
    not run_test_for_class(ClaSPSegmentation),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_clasp_recursive_segmentation_skips_local_index_zero():
    """Test that a recursive candidate at its segment boundary is skipped."""

    class ClaspTransformer:
        window_length = 5

        def transform(self, X):
            if len(X) == 10:
                profile = np.zeros(10)
                profile[7] = 1
                return profile
            return np.array([1.0, 0.0, 0.0])

    change_points, _, scores = _segmentation(
        np.arange(10), ClaspTransformer(), n_change_points=2
    )

    assert change_points.tolist() == [7]
    assert np.isfinite(scores).all()


@pytest.mark.skipif(
    not run_test_for_class(ClaSPSegmentation),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_clasp_recursive_segmentation_skips_nonfinite_score():
    """Test that a recursive candidate with a non-finite score is skipped."""

    class ClaspTransformer:
        window_length = 5

        def transform(self, X):
            if len(X) == 10:
                profile = np.zeros(10)
                profile[7] = 1
                return profile
            return np.array([0.0, np.nan, 0.0])

    change_points, _, scores = _segmentation(
        np.arange(10), ClaspTransformer(), n_change_points=2
    )

    assert change_points.tolist() == [7]
    assert np.isfinite(scores).all()


@pytest.mark.skipif(
    not run_test_for_class(ClaSPSegmentation),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_clasp_recursive_segmentation_with_short_segments():
    """Test recursive ClaSP segmentation with short segments end to end."""
    X = np.sin(np.arange(400) / 3)
    clasp = ClaSPSegmentation(period_length=10, n_cps=200, exclusion_radius=0.0001)
    change_points = clasp.fit_predict(X)

    assert len(change_points) > 0
    assert change_points.ilocs.is_unique
    assert change_points.ilocs.gt(0).all()
    assert change_points.ilocs.lt(len(X)).all()
    assert np.isfinite(clasp.scores).all()
