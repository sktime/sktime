"""Tests for unequal length input to euclidean and squared distances."""

import numpy as np
import pytest

from sktime.dists_kernels._numba_distances._distance import distance
from sktime.utils.dependencies import _check_soft_dependencies


@pytest.mark.skipif(
    not _check_soft_dependencies("numba", severity="none"),
    reason="skip test if required soft dependency not available",
)
@pytest.mark.parametrize("metric", ["euclidean", "squared"])
def test_unequal_length_raises(metric):
    x = np.ones((1, 8))
    y = np.ones((1, 6))

    for a, b in [(x, y), (y, x)]:
        with pytest.raises(ValueError, match="same shape"):
            distance(a, b, metric=metric)
