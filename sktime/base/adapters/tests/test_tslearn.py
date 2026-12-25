"""Tests for the tslearn adapter."""

import numpy as np
import pytest
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.clustering.k_means import TimeSeriesKMeansTslearn
from sktime.clustering.utils.plotting._plot_partitions import plot_cluster_algorithm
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


@pytest.mark.skipif(
    not run_test_for_class(TimeSeriesKMeansTslearn)
    or not _check_soft_dependencies("matplotlib", severity="none"),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_plot_cluster_algorithm_tslearn_centers():
    """Test that the plot shows the whole center of each cluster."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X = np.random.default_rng(0).normal(size=(12, 1, 15)).cumsum(axis=2)
    est = TimeSeriesKMeansTslearn(n_clusters=2, random_state=0, max_iter=5).fit(X)

    plot_cluster_algorithm(est, X, 2)
    plotted = [ax.lines[-1].get_ydata() for ax in plt.gcf().axes]
    plt.close("all")

    np.testing.assert_allclose(plotted, est.cluster_centers_[:, :, 0])
