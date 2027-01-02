# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for the MultivariateTCost cost function."""

import warnings

import numpy as np
import pytest

from sktime.detection.costs import MultivariateTCost
from sktime.tests.test_switch import run_test_module_changed


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
@pytest.mark.parametrize("threshold", [-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, np.inf, np.nan])
def test_multivariate_t_cost_invalid_infinite_dof_threshold(threshold):
    """Test invalid infinite_dof_threshold values raise ValueError."""
    with pytest.raises(ValueError, match="infinite_dof_threshold"):
        MultivariateTCost(infinite_dof_threshold=threshold)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
def test_multivariate_t_cost_valid_infinite_dof_threshold():
    """Test valid infinite_dof_threshold strictly above 4.0 evaluates cleanly."""
    rng = np.random.default_rng(42)
    X = rng.standard_normal((30, 2))
    cuts = np.array([[0, 15], [15, 30], [0, 30]])

    cost = MultivariateTCost(infinite_dof_threshold=4.5)
    result = cost.evaluate(X, cuts)
    assert result.shape == (3, 1)
    assert np.all(np.isfinite(result))


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
@pytest.mark.parametrize("fixed_dof", [None, 3.0])
def test_multivariate_t_cost_constant_data(fixed_dof):
    """Test constant data raises RuntimeError without empty-slice warnings."""
    X = np.ones((20, 2))
    cuts = np.array([[0, 10], [10, 20]])
    cost = MultivariateTCost(fixed_dof=fixed_dof)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        with pytest.raises(RuntimeError, match="not positive definite"):
            cost.evaluate(X, cuts)

    assert not caught


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
def test_multivariate_t_cost_small_scale_data():
    """Test small-scale data with sq_norms <= 1e-6 evaluates without warnings."""
    rng = np.random.default_rng(42)
    X = 1e-4 * rng.standard_normal((20, 2))
    cuts = np.array([[0, 10], [10, 20]])
    cost = MultivariateTCost(fixed_dof=3.0)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        result = cost.evaluate(X, cuts)

    assert not caught
    assert result.shape == (2, 1)
    assert np.all(np.isfinite(result))
