"""Tests for converting distances to kernels."""

import numpy as np
import pytest

from sktime.dists_kernels import FlatDist, ScipyDist
from sktime.dists_kernels.dist_to_kern import KernelFromDist


@pytest.mark.parametrize("return_matrix", [False, True], ids=["vector", "matrix"])
def test_kernel_from_dist_accepts_callable_diagonal(return_matrix):
    """One diagonal value per sample gives an n-by-m cross-kernel."""
    X = np.array([[[1.0]], [[2.0]]])
    X2 = np.array([[[3.0]], [[4.0]], [[5.0]]])

    def dist_diag(panel):
        values = panel[:, 0, 0]
        return np.diag(values) if return_matrix else values

    kernel = KernelFromDist(FlatDist(ScipyDist()), dist_diag=dist_diag)

    # For one-point series, x² + y² - (x - y)²/2 equals (x + y)²/2.
    np.testing.assert_allclose(
        kernel.transform(X, X2),
        [[8.0, 12.5, 18.0], [12.5, 18.0, 24.5]],
    )
    np.testing.assert_allclose(kernel.transform(X), [[2.0, 4.5], [4.5, 8.0]])
