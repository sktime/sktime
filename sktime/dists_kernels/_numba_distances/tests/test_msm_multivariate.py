# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for dependent multivariate Move-Split-Merge (MSM)."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.classification.distance_based import KNeighborsTimeSeriesClassifier
from sktime.datasets import load_basic_motions
from sktime.dists_kernels._numba_distances import (
    distance_alignment_path_factory,
    distance_factory,
    msm_alignment_path,
    msm_distance,
    pairwise_distance,
)
from sktime.dists_kernels.edit_dist import EditDist
from sktime.tests.test_switch import run_test_module_changed

pytestmark = pytest.mark.skipif(
    not _check_soft_dependencies("numba", severity="none")
    or not run_test_module_changed("sktime.dists_kernels._numba_distances"),
    reason="Requires numba and changes to the distance module",
)


@pytest.mark.parametrize(
    "point,extra",
    [([2, 1], 0), ([2, 2], 0), ([1, 3], np.sqrt(10)), ([3, 3], np.sqrt(10))],
)
def test_split_merge_cost(point, extra):
    """The closed ball with diameter [(0, 0), (4, 0)] has radius two."""
    x = np.array([[0, 0], point]).T
    y = np.array([[4, 0], [4, 0]]).T
    # The first move costs 4**2. The next point incurs c, plus the distance
    # to the nearer endpoint only if outside the ball (Algorithm 1).
    _, _, costs = msm_alignment_path(x, y, c=0.5, return_cost_matrix=True)
    assert costs[1, 0] == pytest.approx(16 + 0.5 + extra)
    _, _, reverse = msm_alignment_path(y, x, c=0.5, return_cost_matrix=True)
    assert_allclose(reverse, costs.T)


def test_alignment_includes_edit_costs():
    """The cheapest predecessor alone would give the wrong diagonal path."""
    x = np.array([[0, 3], [0, 4]])
    y = np.array([[0, 0], [0, 1]])
    path, distance, costs = msm_alignment_path(x, y, c=0.25, return_cost_matrix=True)
    # A direct move costs 18. A merge and a split cost 5.25 + 0.25.
    assert_allclose(costs, [[0, 1.25], [5.25, 5.5]])
    assert path == [(0, 0), (1, 0), (1, 1)]
    assert distance == msm_distance(x, y, c=0.25) == 5.5
    assert msm_alignment_path(x, y, c=0.25) == (path, distance)
    assert msm_distance(x, y, c=0.25, window=0.0) == 18


def test_msm_unequal_lengths():
    """Each duplicate costs one split shared by both channels."""
    x = np.array([[1.0, 3.0], [2.0, 4.0]])
    y = x[:, [0, 0, 1, 1, 1]]
    expected = [(0, 0), (0, 1), (1, 2), (1, 3), (1, 4)]
    assert msm_alignment_path(x, y) == (expected, 3)
    assert msm_alignment_path(y, x) == ([(j, i) for i, j in expected], 3)
    assert distance_factory(x, y, metric="msm")(x, y) == 3
    align = distance_alignment_path_factory(x, y, metric="msm")
    assert align(x, y) == (expected, 3)


@pytest.mark.parametrize("blocked", ["start", "middle", "end"])
def test_no_feasible_path(blocked):
    """Unreachable cells stay infinite and have no alignment."""
    x = np.arange(6.0).reshape(2, 3)
    bounds = np.zeros((3, 3))
    if blocked == "middle":
        bounds[1, :] = np.inf
    else:
        i = 0 if blocked == "start" else 2
        bounds[i, i] = np.inf
    assert msm_distance(x, x, bounding_matrix=bounds) == np.inf
    assert msm_alignment_path(x, x, bounding_matrix=bounds) == ([], np.inf)


@pytest.mark.parametrize("func", [msm_distance, msm_alignment_path])
def test_invalid_msm_inputs(func):
    """Check dimensions before indexing channels or bounds in numba."""
    x = np.ones((2, 3))
    with pytest.raises(ValueError, match="same number of"):
        func(x, np.ones((3, 3)))
    with pytest.raises(ValueError, match="bounding_matrix"):
        func(x, x, bounding_matrix=np.zeros((2, 3)))
    with pytest.raises(ValueError, match="bounding_matrix"):
        func(x, x[:, :2], window=0.1)
    with pytest.raises(ValueError, match="non-empty"):
        func(x[:, :0], x)


@pytest.mark.parametrize("c", [-0.5, np.nan, np.inf])
def test_invalid_cost(c):
    """Reject costs that would give negative or undefined distances."""
    X = np.ones((2, 3, 4))
    with pytest.raises(ValueError, match="finite, non-negative"):
        EditDist("msm", c=c)(X)


def test_msm_panel():
    """The panel transformer forwards c and uses all channels, even at length one."""
    X = np.array([[[0], [0]], [[3], [4]]], dtype=np.uint8)
    assert_array_equal(pairwise_distance(X, metric="msm"), [[0, 25], [25, 0]])
    X2 = np.repeat(X, 2, axis=2)
    assert_array_equal(EditDist("msm", c=0.5)(X, X2), [[0.5, 25.5], [25.5, 0.5]])


def test_repeated_msm_queries():
    """Query different costs, shapes and bounds without retaining input data."""
    x = np.array([[1.0, 3.0], [2.0, 4.0]])
    y = x[:, [0, 0, 1]]
    assert msm_distance(x, y, c=0.5) == 0.5
    assert msm_distance(x, y, c=1.0) == 1.0
    assert msm_distance(x[0], y[0], c=0.5) == 0.5
    bounds = np.zeros((2, 3))
    bounds[0, 1] = np.inf
    assert msm_distance(x, y, c=0.5, bounding_matrix=bounds) > 0.5
    assert msm_distance(y, x, c=0.5) == 0.5


def test_msm_basic_motions():
    """Compare with shortest paths using explicit midpoints and Euclidean radii."""
    X, _ = load_basic_motions(return_type="numpy3D")
    actual = [msm_distance(X[0], X[1], c=c) for c in (0.0, 0.1, 1.0)]
    assert_allclose(actual, [54.6755335209, 61.1688279935, 95.8464047437], rtol=1e-10)


def test_msm_neighbors():
    """Only the second channel distinguishes the two class prototypes."""
    X = np.array([[[1, 1, 1], [0, 0, 0]], [[1, 1, 1], [4, 4, 4]]])
    clf = KNeighborsTimeSeriesClassifier(distance="msm").fit(X, np.array([0, 1]))
    assert_array_equal(clf.predict(X[::-1].copy()), [1, 0])
