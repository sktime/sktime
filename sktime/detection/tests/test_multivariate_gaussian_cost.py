# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for MultivariateGaussianCost."""

import numpy as np
import pytest

from sktime.detection.costs import MultivariateGaussianCost
from sktime.detection.costs._multivariate_gaussian_cost import (
    _gaussian_ll_at_fixed_params,
    _gaussian_ll_at_mle_params,
)
from sktime.tests.test_switch import run_test_module_changed


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
@pytest.mark.parametrize("n_cols", [1, 4])
@pytest.mark.parametrize("offset", [0.0, 1e5])
def test_multivariate_gaussian_cost_optim_parity(n_cols, offset):
    """Batched prefix-sum MLE cost matches interval-by-interval reference."""
    rng = np.random.default_rng(42 + n_cols)
    X = rng.normal(loc=offset, scale=2.0, size=(300, n_cols))
    starts = np.arange(0, 220, 11)
    ends = starts + np.linspace(12, 80, len(starts), dtype=int)
    cuts = np.column_stack([starts, ends])

    got = MultivariateGaussianCost().evaluate(X, cuts)
    expected = np.array([[-2.0 * _gaussian_ll_at_mle_params(X, s, e)] for s, e in cuts])
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
@pytest.mark.parametrize("n_cols", [1, 4])
def test_multivariate_gaussian_cost_fixed_parity(n_cols):
    """Prefix-sum fixed-parameter cost matches interval-by-interval reference."""
    rng = np.random.default_rng(100 + n_cols)
    X = rng.normal(size=(250, n_cols))
    mean = rng.normal(size=n_cols)
    a = rng.normal(size=(n_cols, n_cols))
    cov = a @ a.T + np.eye(n_cols)
    inv_cov = np.linalg.inv(cov)
    _, log_det_cov = np.linalg.slogdet(cov)

    starts = np.arange(0, 200, 10)
    ends = starts + 35
    cuts = np.column_stack([starts, ends])

    got = MultivariateGaussianCost(param=(mean, cov)).evaluate(X, cuts)
    expected = np.array(
        [
            [-2.0 * _gaussian_ll_at_fixed_params(X, s, e, mean, log_det_cov, inv_cov)]
            for s, e in cuts
        ]
    )
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
def test_multivariate_gaussian_cost_singular_segments_raise():
    """Constant or collinear segments raise RuntimeError even with large offsets."""
    rng = np.random.default_rng(7)
    X = rng.normal(loc=1e4, size=(120, 2))
    # Constant segment inside a shifted series where prefix cancellation could occur.
    X[40:70] = 1e4
    cuts = np.column_stack([np.arange(0, 80, 10), np.arange(30, 110, 10)])

    cost = MultivariateGaussianCost()
    with pytest.raises(RuntimeError, match="not positive definite"):
        cost.evaluate(X, cuts)

    # Collinear segment with distinct values.
    X_collinear = rng.normal(size=(120, 2))
    X_collinear[50:80, 1] = 2.0 * X_collinear[50:80, 0]
    with pytest.raises(RuntimeError, match="not positive definite"):
        cost.evaluate(X_collinear, cuts)
