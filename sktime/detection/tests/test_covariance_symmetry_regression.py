# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Regression tests for fixed covariance symmetry validation."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal, multivariate_t

from sktime.detection._utils import check_cov
from sktime.detection.costs import MultivariateGaussianCost, MultivariateTCost


@pytest.mark.parametrize(
    "cov", [np.array([[1.0, 100.0], [0.0, 1.0]]), np.array([[2.0, 0.0], [10.0, 3.0]])]
)
@pytest.mark.parametrize("cost_class", [MultivariateGaussianCost, MultivariateTCost])
def test_nonsymmetric_positive_eigenvalue_covariance_is_rejected(cov, cost_class):
    """Positive eigenvalues alone do not make a valid covariance matrix."""
    kwargs = {"fixed_dof": 5.0} if cost_class is MultivariateTCost else {}
    cost = cost_class(param=(np.zeros(2), cov), **kwargs)
    with pytest.raises(ValueError, match="symmetric"):
        cost.evaluate(np.ones((3, 2)), [[0, 3]])


@pytest.mark.parametrize("cost_class", [MultivariateGaussianCost, MultivariateTCost])
@pytest.mark.parametrize(
    "cov", [np.array([[2.0, 0.5], [0.5, 1.0]]), np.eye(2, dtype=int), 2.0]
)
def test_symmetric_fixed_cost_matches_scipy(cost_class, cov):
    """Valid scalar and matrix covariances retain their likelihood values."""
    X = np.random.default_rng(17).normal(size=(10, 2))
    matrix = cov * np.eye(2) if np.isscalar(cov) else cov
    kwargs = {"fixed_dof": 5.0} if cost_class is MultivariateTCost else {}
    distribution = (
        multivariate_t(loc=np.zeros(2), shape=matrix, df=5.0)
        if cost_class is MultivariateTCost
        else multivariate_normal(cov=matrix)
    )
    expected = [
        [-2 * distribution.logpdf(X[start:end]).sum()]
        for start, end in [(0, 4), (4, 10)]
    ]
    np.testing.assert_allclose(
        cost_class(param=(np.zeros(2), cov), **kwargs).evaluate(X, [[0, 4], [4, 10]]),
        expected,
    )


def test_covariance_symmetry_tolerates_roundoff():
    """Numerical noise in symmetric estimates does not cause rejection."""
    cov = np.array([[2.0, 0.5 + 1e-12], [0.5, 1.0]])
    np.testing.assert_array_equal(check_cov(cov, np.ones((5, 2))), cov)


def test_symmetric_indefinite_covariance_still_rejected():
    """Symmetry is required in addition to positive definiteness."""
    with pytest.raises(ValueError, match="positive definite"):
        check_cov(np.array([[1.0, 2.0], [2.0, 1.0]]), np.ones((5, 2)))
