# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for MultivariateTCost with fixed parameters."""

import numpy as np
import pytest
from scipy.stats import multivariate_t

from sktime.detection.costs import MultivariateTCost
from sktime.tests.test_switch import run_test_for_class


def _make_params(p):
    """Return a mean vector and a non-diagonal positive definite scale matrix."""
    mean = np.linspace(-1.0, 1.0, p)
    scale = 0.5 * np.eye(p) + 0.3 * np.ones((p, p))
    return mean, scale


def _expected_costs(X, cuts, mean, scale, dof):
    """Sum scipy log-densities separately over each interval."""
    dist = multivariate_t(loc=mean, shape=scale, df=dof)
    costs = [-2.0 * np.sum(dist.logpdf(X[start:end])) for start, end in cuts]
    return np.array(costs).reshape(-1, 1)


@pytest.mark.skipif(
    not run_test_for_class(MultivariateTCost),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("p", [1, 2, 5])
@pytest.mark.parametrize("dof", [1.5, 5.0, 30.0])
def test_fixed_param_cost_matches_scipy(p, dof):
    """Fixed parameter costs equal interval sums of the scipy log-density."""
    n = 60
    X = np.random.default_rng(42).standard_t(df=4, size=(n, p))
    mean, scale = _make_params(p)
    # all intervals, in shuffled order: overlapping, nested, single sample, full
    cuts = np.array([[i, j] for i in range(n) for j in range(i + 1, n + 1)])
    cuts = np.random.default_rng(0).permutation(cuts)

    cost = MultivariateTCost(param=(mean, scale), fixed_dof=dof)
    costs = cost.evaluate(X, cuts)

    assert costs.shape == (len(cuts), 1)
    np.testing.assert_allclose(
        costs, _expected_costs(X, cuts, mean, scale, dof), rtol=1e-9, atol=1e-9
    )


@pytest.mark.skipif(
    not run_test_for_class(MultivariateTCost),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_fixed_param_cost_intervals_away_from_boundaries():
    """Costs are correct if the intervals cover only the middle of the data."""
    X = np.random.default_rng(42).standard_t(df=4, size=(100, 3))
    mean, scale = _make_params(3)
    cuts = np.array([[70, 80], [40, 45], [44, 71]])

    cost = MultivariateTCost(param=(mean, scale), fixed_dof=5.0)

    np.testing.assert_allclose(
        cost.evaluate(X, cuts), _expected_costs(X, cuts, mean, scale, 5.0), rtol=1e-9
    )


@pytest.mark.skipif(
    not run_test_for_class(MultivariateTCost),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_fixed_param_cost_intervals_far_apart():
    """Costs are correct if intervals are separated by gaps, in any order."""
    X = np.random.default_rng(42).standard_t(df=4, size=(500, 3))
    mean, scale = _make_params(3)
    cuts = np.array([[490, 500], [0, 10], [5, 12], [200, 201]])

    cost = MultivariateTCost(param=(mean, scale), fixed_dof=5.0)

    np.testing.assert_allclose(
        cost.evaluate(X, cuts), _expected_costs(X, cuts, mean, scale, 5.0), rtol=1e-9
    )


@pytest.mark.skipif(
    not run_test_for_class(MultivariateTCost),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("dtype", ["uint32", "uint64"])
@pytest.mark.parametrize("cuts", [[[490, 500], [0, 10]], [[0, 30], [10, 40]]])
def test_fixed_param_cost_unsigned_cuts(cuts, dtype):
    """Unsigned cuts are supported, for intervals far apart and overlapping."""
    X = np.random.default_rng(42).standard_t(df=4, size=(500, 3))
    mean, scale = _make_params(3)
    cuts = np.array(cuts, dtype=dtype)

    cost = MultivariateTCost(param=(mean, scale), fixed_dof=5.0)

    np.testing.assert_allclose(
        cost.evaluate(X, cuts), _expected_costs(X, cuts, mean, scale, 5.0), rtol=1e-9
    )


@pytest.mark.skipif(
    not run_test_for_class(MultivariateTCost),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("value", [np.nan, np.inf, 1e200])
def test_fixed_param_cost_non_finite_stays_local(value):
    """Non-finite contributions only affect the intervals which contain them."""
    X = np.random.default_rng(42).standard_t(df=4, size=(30, 1))
    X[10] = value
    # the first four intervals do not contain sample 10, the last two do
    cuts = np.array([[0, 10], [11, 30], [11, 12], [5, 9], [0, 30], [10, 11]])
    mean, scale = np.zeros(1), np.eye(1)

    cost = MultivariateTCost(param=(mean, scale), fixed_dof=5.0)
    with np.errstate(over="ignore", invalid="ignore"):
        costs = cost.evaluate(X, cuts)

    expected = _expected_costs(X, cuts[:4], mean, scale, 5.0)
    np.testing.assert_allclose(costs[:4], expected, rtol=1e-9)
    assert not np.any(np.isfinite(costs[4:]))
