"""Tests for the tslearn adapter."""

import numpy as np
import pytest

from sktime.clustering.k_means import TimeSeriesKMeansTslearn
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(TimeSeriesKMeansTslearn),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("n_dims", [1, 2])
def test_tslearn_adapter_axis_order(n_dims):
    """Test that tslearn receives data as (instance, time, dimension)."""
    from tslearn.clustering import TimeSeriesKMeans

    X = np.random.default_rng(0).normal(size=(12, n_dims, 15)).cumsum(axis=2)
    X_tslearn = X.transpose(0, 2, 1)

    est = TimeSeriesKMeansTslearn(
        n_clusters=2, metric="dtw", random_state=0, max_iter=5
    )
    est.fit(X)
    expected = TimeSeriesKMeans(**est.get_params()).fit(X_tslearn)

    assert est.cluster_centers_.shape == (2, 15, n_dims)
    np.testing.assert_allclose(est.inertia_, expected.inertia_)
    np.testing.assert_array_equal(est.predict(X), expected.predict(X_tslearn))
