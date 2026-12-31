"""Regression tests for scalar callable reductions of distance matrices."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from sktime.dists_kernels.algebra import CombinedDistance
from sktime.dists_kernels.dummy import ConstantPwTrafoPanel


def _range(values):
    """Accept one vector of component distances and return a scalar."""
    assert values.shape == (3,)
    return max(values) - min(values)


@pytest.mark.parametrize("cross_distance", [False, True])
@pytest.mark.parametrize(
    "operation, expected", [(_range, 7), (lambda v: v[0] - v[1], -2)]
)
def test_combined_distance_scalar_callable(operation, expected, cross_distance):
    """A custom operation receives a one-dimensional component vector."""
    X = np.zeros((2, 1, 4))
    X2 = np.zeros((3, 1, 4)) if cross_distance else None
    components = [ConstantPwTrafoPanel(c) for c in [2, 4, 9]]
    result = CombinedDistance(components, operation=operation).transform(X, X2)
    assert_allclose(result, np.full((2, 3 if cross_distance else 2), expected))


@pytest.mark.parametrize(
    "operation, expected",
    [
        (None, 5),
        ("mean", 5),
        ("+", 15),
        ("*", 72),
        ("min", 2),
        ("max", 9),
        (np.add, 15),
        (np.mean, 5),
    ],
)
def test_combined_distance_existing_reductions(operation, expected):
    """Existing aliases and ufunc reductions retain their numerical behavior."""
    X = np.zeros((2, 1, 4))
    components = [ConstantPwTrafoPanel(c) for c in [2, 4, 9]]
    result = CombinedDistance(components, operation=operation).transform(X)
    assert_allclose(result, np.full((2, 2), expected))
