"""Regression tests for the signature moment transformer."""

import numpy as np
import pytest

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.signature import SignatureMoments


@pytest.mark.skipif(
    not run_test_for_class(SignatureMoments),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("dtype", [np.int16, np.float32, np.float64])
@pytest.mark.parametrize("n_timepoints", [1, 4])
def test_degree_three_matches_eager_products(dtype, n_timepoints):
    """The degree-three features retain the original triangular selection."""
    X = np.array([[2, -3], [0, 5], [-4, 1], [3, -2]], dtype=dtype)[:n_timepoints]
    result = SignatureMoments(degree=3, use_index=False).fit_transform(X)

    for i, j, k in np.ndindex(2, 2, 2):
        products = X[:, i, None, None] * X[None, :, j, None] * X[None, None, :, k]
        total, count = 0, 0
        for start, matrix in enumerate(products):
            positions = np.triu_indices(n_timepoints - start)
            values = matrix[start:][positions]
            total += values.sum()
            count += values.size
        np.testing.assert_equal(result[f"[{i}][{j}][{k}]"].iloc[0], total / count)
