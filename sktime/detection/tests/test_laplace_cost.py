"""Tests for LaplaceCost."""

import numpy as np
import pytest

from sktime.detection.costs import LaplaceCost
from sktime.detection.moving_window import MovingWindow
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(LaplaceCost),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
def test_laplace_cost_finite_on_constant_column(dtype):
    """Constant columns give a finite cost, and do not affect other columns."""
    varying = np.arange(10, dtype=dtype).reshape(-1, 1)
    X = np.hstack([np.full_like(varying, 3), varying])
    cuts = np.array([[0, 10], [2, 7]])

    costs = LaplaceCost().evaluate(X, cuts)

    assert np.isfinite(costs).all()
    np.testing.assert_allclose(costs[:, [1]], LaplaceCost().evaluate(varying, cuts))


@pytest.mark.skipif(
    not run_test_for_class([LaplaceCost, MovingWindow]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_laplace_cost_detects_change_after_constant_segment():
    """A change point after a constant segment is detected."""
    noise = np.random.default_rng(0).laplace(5, 1, 40)
    X = np.concatenate([np.zeros(40), noise]).reshape(-1, 1)

    change_points = MovingWindow(LaplaceCost()).fit(X).predict(X)

    assert change_points.to_numpy().ravel().tolist() == [40]
