"""Tests for the cost matrix initialisation of the ERP, EDR and MSM distances.

Cells outside the bounding matrix must never be reachable, and the first row and
column must hold the cost of aligning a prefix of one series with nothing.
"""

import numpy as np
import pytest
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.dists_kernels._numba_distances import (
    edr_alignment_path,
    edr_distance,
    erp_alignment_path,
    erp_distance,
    msm_distance,
)
from sktime.tests.test_switch import run_test_module_changed


def _band(n, m, radius):
    """Bounding matrix in sktime format: 0 inside the band, inf outside."""
    i, j = np.indices((n, m))
    return np.where(np.abs(i - j) <= radius, 0.0, np.inf)


def _erp_reference(x, y, bounding_matrix, g=0.0):
    n, m = len(x), len(y)
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        cost[i, 0] = cost[i - 1, 0] + abs(x[i - 1] - g)
    for j in range(1, m + 1):
        cost[0, j] = cost[0, j - 1] + abs(y[j - 1] - g)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if np.isfinite(bounding_matrix[i - 1, j - 1]):
                cost[i, j] = min(
                    cost[i - 1, j - 1] + abs(x[i - 1] - y[j - 1]),
                    cost[i - 1, j] + abs(x[i - 1] - g),
                    cost[i, j - 1] + abs(y[j - 1] - g),
                )
    return cost[n, m]


def _edr_reference(x, y, bounding_matrix, epsilon):
    n, m = len(x), len(y)
    cost = np.full((n + 1, m + 1), np.inf)
    cost[:, 0] = np.arange(n + 1)
    cost[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if np.isfinite(bounding_matrix[i - 1, j - 1]):
                subcost = 0 if abs(x[i - 1] - y[j - 1]) < epsilon else 1
                cost[i, j] = min(
                    cost[i - 1, j - 1] + subcost,
                    cost[i - 1, j] + 1,
                    cost[i, j - 1] + 1,
                )
    return cost[n, m] / max(n, m)


def _msm_reference(x, y, bounding_matrix, c=1.0):
    def split_merge(new, prev, other):
        if prev <= new <= other or prev >= new >= other:
            return c
        return c + min(abs(new - prev), abs(new - other))

    n, m = len(x), len(y)
    cost = np.full((n, m), np.inf)
    if np.isfinite(bounding_matrix[0, 0]):
        cost[0, 0] = abs(x[0] - y[0])
    for i in range(1, n):
        if np.isfinite(bounding_matrix[i, 0]):
            cost[i, 0] = cost[i - 1, 0] + split_merge(x[i], x[i - 1], y[0])
    for j in range(1, m):
        if np.isfinite(bounding_matrix[0, j]):
            cost[0, j] = cost[0, j - 1] + split_merge(y[j], y[j - 1], x[0])
    for i in range(1, n):
        for j in range(1, m):
            if np.isfinite(bounding_matrix[i, j]):
                cost[i, j] = min(
                    cost[i - 1, j - 1] + abs(x[i] - y[j]),
                    cost[i - 1, j] + split_merge(x[i], x[i - 1], y[j]),
                    cost[i, j - 1] + split_merge(y[j], x[i], y[j - 1]),
                )
    return cost[-1, -1]


_skip = pytest.mark.skipif(
    not _check_soft_dependencies("numba", severity="none")
    or not run_test_module_changed("sktime.dists_kernels._numba_distances"),
    reason="skip test if required soft dependency not available",
)


@_skip
@pytest.mark.parametrize("radius", [0, 1, 3, 20])
@pytest.mark.parametrize("lengths", [(12, 12), (12, 9), (7, 12)])
def test_cost_matrix_matches_reference(radius, lengths):
    """ERP, EDR and MSM agree with a direct implementation, with a bounding band."""
    rng = np.random.default_rng(radius + 10 * lengths[1])
    x = rng.normal(size=lengths[0])
    y = rng.normal(size=lengths[1]) + 0.5
    bm = _band(len(x), len(y), radius)

    np.testing.assert_allclose(
        erp_distance(x, y, bounding_matrix=bm), _erp_reference(x, y, bm)
    )
    np.testing.assert_allclose(
        edr_distance(x, y, bounding_matrix=bm, epsilon=0.5),
        _edr_reference(x, y, bm, 0.5),
    )
    np.testing.assert_allclose(
        msm_distance(x, y, bounding_matrix=bm), _msm_reference(x, y, bm)
    )


@_skip
def test_zero_window_is_lockstep():
    """With window=0 only the diagonal is allowed, so ERP and MSM equal L1."""
    x = np.arange(10.0)
    y = x[::-1].copy()
    l1 = np.abs(x - y).sum()  # 50
    assert erp_distance(x, y, window=0.0) == pytest.approx(l1)
    assert msm_distance(x, y, window=0.0) == pytest.approx(l1)


@_skip
def test_erp_leading_gaps_cost_their_cumulative_sum():
    """Deleting the first point of x costs |x[0] - g|, not the sum over all of x."""
    x = np.array([1.0, 5.0, 5.0])
    y = np.array([5.0, 5.0])
    assert erp_distance(x, y) == pytest.approx(1.0)


@_skip
def test_edr_prefix_is_not_free():
    """Skipping a prefix of x costs one edit per point."""
    x = np.array([9.0, 9.0, 9.0, 1.0, 2.0, 3.0])
    y = np.array([1.0, 2.0, 3.0])
    # 3 deletions, normalised by the longer length
    assert edr_distance(x, y, epsilon=0.5) == pytest.approx(0.5)


def _assert_path_in_matrix(path, n, m):
    assert path[0] == (0, 0)
    assert path[-1] == (n - 1, m - 1)
    for (i0, j0), (i1, j1) in zip(path, path[1:]):
        assert 0 <= i1 < n and 0 <= j1 < m
        assert (i1 - i0, j1 - j0) in {(0, 1), (1, 0), (1, 1)}


@_skip
def test_edr_alignment_path_stays_in_the_matrix():
    """On the first row the path can only move left, never wrap to the last row."""
    x = np.array([0.0, 1.0])
    y = np.array([0.0, 0.0, 0.0, 0.0])
    path, _ = edr_alignment_path(x, y, epsilon=0.5)
    _assert_path_in_matrix(path, 2, 4)


@_skip
def test_erp_alignment_path_stays_in_the_matrix():
    """On the first column the path can only move up, never wrap to the last one."""
    x = np.array([0.0, 1.0])
    y = np.array([1.0, 0.0])
    path, _ = erp_alignment_path(x, y, g=0.0)
    _assert_path_in_matrix(path, 2, 2)


@_skip
def test_msm_excluded_origin_is_unreachable():
    """If the bounding matrix excludes (0, 0), no admissible path exists."""
    x = np.array([1.0, 2.0])
    y = np.array([1.0, 2.0])
    bounding_matrix = np.array([[np.inf, np.inf], [np.inf, 0.0]])
    assert _msm_reference(x, y, bounding_matrix) == np.inf
    assert msm_distance(x, y, bounding_matrix=bounding_matrix) == np.inf
