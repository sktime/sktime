"""Tests for the deletion costs of the TWE distance.

Deleting x[i] costs the distance between the consecutive points x[i - 1] and x[i]
(plus nu + lambda), and likewise for y. See Marteau (2009), "Time Warp Edit
Distance with Stiffness Adjustment for Time Series Matching".
"""

import numpy as np
import pytest
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.dists_kernels._numba_distances import twe_distance
from sktime.tests.test_switch import run_test_module_changed


def _twe_reference(x, y, lmbda=1.0, nu=0.001):
    """Unconstrained TWE with time stamps 0, 1, 2, ... and a 0 padded at the start."""
    x = np.concatenate([[0.0], x])
    y = np.concatenate([[0.0], y])
    n, m = len(x), len(y)
    cost = np.full((n, m), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, n):
        for j in range(1, m):
            del_x = cost[i - 1, j] + abs(x[i - 1] - x[i]) + nu + lmbda
            del_y = cost[i, j - 1] + abs(y[j - 1] - y[j]) + nu + lmbda
            match = (
                cost[i - 1, j - 1]
                + abs(x[i] - y[j])
                + abs(x[i - 1] - y[j - 1])
                + nu * 2 * abs(i - j)
            )
            cost[i, j] = min(del_x, del_y, match)
    return cost[-1, -1]


_skip = pytest.mark.skipif(
    not _check_soft_dependencies("numba", severity="none")
    or not run_test_module_changed("sktime.dists_kernels._numba_distances"),
    reason="skip test if required soft dependency not available",
)


@_skip
@pytest.mark.parametrize("lengths", [(8, 8), (10, 3), (3, 10), (12, 7)])
def test_twe_matches_reference(lengths):
    """Unconstrained TWE agrees with a direct implementation of the recursion."""
    rng = np.random.default_rng(sum(lengths))
    x = rng.normal(size=lengths[0])
    y = rng.normal(size=lengths[1])
    np.testing.assert_allclose(twe_distance(x, y), _twe_reference(x, y))


@_skip
@pytest.mark.parametrize("lengths", [(8, 8), (10, 3), (12, 7)])
def test_twe_symmetric(lengths):
    """TWE is symmetric, also for series of different length."""
    rng = np.random.default_rng(sum(lengths))
    x = rng.normal(size=lengths[0])
    y = rng.normal(size=lengths[1])
    np.testing.assert_allclose(twe_distance(x, y), twe_distance(y, x))
