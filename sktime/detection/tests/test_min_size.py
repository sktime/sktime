# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for scorers where the minimum interval size depends on the data."""

import numpy as np
import pytest

from sktime.detection._anomaly_scores._from_cost import LocalAnomalyScore, Saving
from sktime.detection._change_scores._from_cost import ChangeScore
from sktime.detection._change_scores._multivariate_gaussian_score import (
    MultivariateGaussianScore,
)
from sktime.detection._compose import PenalisedScore
from sktime.detection.capa import CAPA
from sktime.detection.circular_binseg import CircularBinarySegmentation
from sktime.detection.costs import (
    GaussianCost,
    L2Cost,
    LinearRegressionCost,
    MultivariateGaussianCost,
    MultivariateTCost,
)
from sktime.detection.moving_window import (
    MovingWindow,
    _transform_multiple_moving_window,
)
from sktime.detection.seeded_binseg import SeededBinarySegmentation
from sktime.tests.test_switch import run_test_module_changed

pytestmark = pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)


@pytest.mark.parametrize(
    "scorer, expected",
    [
        (L2Cost(), 1),
        (GaussianCost(), 2),
        (MultivariateGaussianCost(), 5),
        (MultivariateTCost(), 5),
        (MultivariateGaussianScore(), 5),
        (LinearRegressionCost(), 3),
        (LinearRegressionCost(covariate_cols=[1, 3]), 2),
        (LinearRegressionCost(covariate_cols=[]), 1),
    ],
)
def test_get_min_size(scorer, expected):
    """Test the minimum interval size for data with 4 variables."""
    assert scorer.get_min_size(4) == expected


def test_get_min_size_of_composite_scorers():
    """Test that composite scorers use the minimum size of the wrapped scorer."""
    cost = MultivariateGaussianCost()
    baseline_cost = MultivariateGaussianCost(param=(0.0, 1.0))

    assert ChangeScore(cost).get_min_size(4) == 5
    assert LocalAnomalyScore(cost).get_min_size(4) == 5
    assert Saving(baseline_cost).get_min_size(4) == 5
    assert PenalisedScore(ChangeScore(cost)).get_min_size(4) == 5


@pytest.mark.parametrize("p", [1, 3, 6])
@pytest.mark.parametrize(
    "cost", [MultivariateGaussianCost(), MultivariateTCost(fixed_dof=5)]
)
def test_costs_are_finite_at_min_size(cost, p):
    """Test that the smallest valid interval can be evaluated."""
    X = np.random.default_rng(0).normal(size=(30, p))
    min_size = cost.get_min_size(p)
    assert np.isfinite(cost.evaluate(X, [[0, min_size]])).all()


def _make_data(kind, start, end, p=3, n=60):
    """Make a series where the rows from start to end differ from the others."""
    X = np.random.default_rng(42).normal(size=(n, p))
    if kind == "mean":
        X[start:end] += 8
    else:
        # the first column is a linear function of the others, with other coefficients
        # between start and end
        X[:, 0] = 0.1 * X[:, 0] + X[:, 1:].sum(axis=1)
        X[start:end, 0] += 8 * X[start:end, 1]
    return X


COSTS = [
    (MultivariateGaussianCost(), "mean"),
    (MultivariateTCost(fixed_dof=5), "mean"),
    (LinearRegressionCost(), "regression"),
]


@pytest.mark.parametrize("cost, kind", COSTS)
@pytest.mark.parametrize("detector", [SeededBinarySegmentation, MovingWindow])
def test_change_point_detectors(detector, cost, kind):
    """Test that a change point is found with costs that have no fixed min_size."""
    X = _make_data(kind, start=30, end=60)
    change_points = detector(change_score=cost).fit_predict(X)["ilocs"]
    # the noise can move the best split by a row
    assert (change_points - 30).abs().min() <= 1


@pytest.mark.parametrize("detector", [SeededBinarySegmentation, MovingWindow])
def test_change_point_detectors_multivariate_gaussian_score(detector):
    """Test that a change score without a fixed min_size can be used."""
    X = _make_data("mean", start=30, end=60)
    score = MultivariateGaussianScore(apply_bartlett_correction=False)
    change_points = detector(change_score=score).fit_predict(X)["ilocs"]
    assert 30 in change_points.to_list()


@pytest.mark.parametrize("cost, kind", COSTS)
def test_circular_binary_segmentation(cost, kind):
    """Test that a segment is found with costs that have no fixed min_size."""
    X = _make_data(kind, start=25, end=35)
    detector = CircularBinarySegmentation(cost, max_interval_length=40)
    segments = detector.fit_predict(X)["ilocs"]
    assert [(s.left, s.right) for s in segments] == [(25, 35)]


def test_circular_binary_segmentation_raises_min_segment_length():
    """Test that segments are at least as long as the scorer needs."""
    X = _make_data("mean", start=25, end=38, p=6)
    detector = CircularBinarySegmentation(
        MultivariateGaussianCost(), min_segment_length=2, max_interval_length=40
    )
    segments = detector.fit_predict(X)["ilocs"]
    assert (25, 38) in [(s.left, s.right) for s in segments]
    assert all(s.length >= 7 for s in segments)


@pytest.mark.parametrize(
    "cost, kind",
    [
        (MultivariateGaussianCost(param=(0.0, 1.0)), "mean"),
        (MultivariateTCost(param=(0.0, 1.0), fixed_dof=5), "mean"),
        (LinearRegressionCost(param=[1.0, 1.0]), "regression"),
    ],
)
def test_capa(cost, kind):
    """Test that a segment is found with savings that have no fixed min_size."""
    X = _make_data(kind, start=25, end=35)
    # a high point_penalty, so that the segment isn't split into point anomalies
    detector = CAPA(segment_saving=cost, segment_penalty=50.0, point_penalty=1e6)
    segments = detector.fit_predict(X)["ilocs"]
    assert (25, 35) in [(s.left, s.right) for s in segments]


def test_linear_regression_cost_negative_response_col():
    """Test that a negative response column isn't also used as a predictor."""
    X = np.random.default_rng(0).normal(size=(30, 3))
    intervals = [[0, 15], [10, 30]]
    expected = LinearRegressionCost(response_col=2).evaluate(X, intervals)
    actual = LinearRegressionCost(response_col=-1).evaluate(X, intervals)
    np.testing.assert_allclose(actual, expected)
    assert (actual > 1).all()


@pytest.mark.parametrize("bandwidth", [5, [5, 10]])
def test_moving_window_raises_if_bandwidth_is_too_small(bandwidth):
    """Test that all bandwidths must be as large as the scorer needs."""
    X = _make_data("mean", start=30, end=60, p=5)
    detector = MovingWindow(MultivariateGaussianCost(), bandwidth=bandwidth)
    with pytest.raises(ValueError, match="bandwidth must be at least 6"):
        detector.fit_predict(X)


@pytest.mark.parametrize("bandwidth", [6, [6, 10]])
def test_moving_window_smallest_bandwidth(bandwidth):
    """Test that a bandwidth equal to the minimum interval size can be used."""
    X = _make_data("mean", start=30, end=60, p=5)
    detector = MovingWindow(MultivariateGaussianCost(), bandwidth=bandwidth)
    assert "ilocs" in detector.fit_predict(X).columns

    scores = _transform_multiple_moving_window(
        detector._penalised_score, X, detector._bandwidth
    )
    # a split at row k needs 6 rows before it, and the 6 rows k, ..., k + 5 after it
    assert np.isfinite(scores[6:-5]).all()


def test_circular_binary_segmentation_max_interval_length():
    """Test that max_interval_length must fit three segments."""
    # with 6 columns, the minimum interval size is 7
    X = _make_data("mean", start=25, end=32, p=6)
    kwargs = {"min_segment_length": 2, "penalty": 1.0}
    cost = MultivariateGaussianCost()

    detector = CircularBinarySegmentation(cost, max_interval_length=20, **kwargs)
    with pytest.raises(ValueError, match="max_interval_length must be at least 21"):
        detector.fit_predict(X)

    detector = CircularBinarySegmentation(cost, max_interval_length=21, **kwargs)
    assert len(detector.fit_predict(X)) > 0

    with pytest.raises(ValueError, match="max_interval_length must be at least 15"):
        CircularBinarySegmentation(min_segment_length=5, max_interval_length=14)
