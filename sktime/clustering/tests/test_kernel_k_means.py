"""Tests for time series kernel kmeans."""

import numpy as np
import pytest

from sktime.clustering.kernel_k_means import TimeSeriesKernelKMeans
from sktime.datasets import load_basic_motions
from sktime.datatypes import convert_to
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(TimeSeriesKernelKMeans),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_kernel_k_means():
    """Test that kernel k-means gives the same results as direct use of tslearn."""
    from tslearn.clustering import KernelKMeans

    X_train, _ = load_basic_motions(split="train")
    X_test, _ = load_basic_motions(split="test")

    kernel_kmeans = TimeSeriesKernelKMeans(random_state=1, n_clusters=3, n_init=2)
    kernel_kmeans.fit(X_train)
    test_shape_result = kernel_kmeans.predict(X_test)
    score = kernel_kmeans.score(X_test)
    proba = kernel_kmeans.predict_proba(X_test)

    # tslearn expects (instance, time, dimension)
    X_train_tslearn = convert_to(X_train, "numpy3D").transpose(0, 2, 1)
    X_test_tslearn = convert_to(X_test, "numpy3D").transpose(0, 2, 1)
    expected = KernelKMeans(random_state=1, n_clusters=3, n_init=2)
    expected.fit(X_train_tslearn)

    assert np.array_equal(test_shape_result, expected.predict(X_test_tslearn))
    np.testing.assert_almost_equal(score, expected.inertia_)
    assert kernel_kmeans.n_iter_ == expected.n_iter_
    assert np.array_equal(kernel_kmeans.labels_, expected.labels_)
    assert proba.shape == (40, 3)

    for val in proba:
        assert np.count_nonzero(val == 1.0) == 1
