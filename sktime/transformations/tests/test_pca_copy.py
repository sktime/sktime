"""Regression tests for PCA fitting that may overwrite its working buffer."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from sktime.transformations.pca import PCATransformer


@pytest.mark.parametrize("svd_solver", ["full", "randomized", "arpack"])
@pytest.mark.parametrize("whiten", [False, True])
@pytest.mark.parametrize("n_components", [1, 2])
def test_fit_transform_copy_false(svd_solver, whiten, n_components):
    """The memory option does not change the fitted projection's values."""
    X = np.random.default_rng(42).normal(size=(8, 2, 5)) + 20
    params = {
        "n_components": n_components,
        "svd_solver": svd_solver,
        "whiten": whiten,
        "random_state": 0,
    }
    expected = PCATransformer(copy=True, **params).fit_transform(X.copy())
    actual = PCATransformer(copy=False, **params).fit_transform(X.copy())
    assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
    assert actual.shape == X.shape


@pytest.mark.parametrize("svd_solver", ["full", "randomized"])
def test_copy_false_does_not_corrupt_pipeline_input(svd_solver):
    """Fitting must leave the data used by the following transform intact."""
    X = np.arange(24, dtype=float).reshape(4, 2, 3) + 10
    original = X.copy()
    PCATransformer(n_components=1, copy=False, svd_solver=svd_solver).fit(X)
    assert_allclose(X, original)
