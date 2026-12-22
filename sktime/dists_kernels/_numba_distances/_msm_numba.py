"""Isolated numba imports for _msm."""

__author__ = ["chrisholder", "jlines", "TonyBagnall"]

import warnings

import numpy as np
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.dists_kernels._numba_distances._distance_alignment_paths import (
    compute_min_return_path,
)
from sktime.dists_kernels._numba_distances._squared_numba import _local_squared_distance
from sktime.utils.numba.njit import njit

if _check_soft_dependencies("numba", severity="none"):
    from numba.core.errors import NumbaWarning

    # Warning occurs when using large time series (i.e. 1000x1000)
    warnings.simplefilter("ignore", category=NumbaWarning)


@njit(fastmath=True, cache=True)
def _cost(_x: float, _y: float, _z: float, _c: float) -> float:
    if (_y <= _x <= _z) or (_y >= _x >= _z):
        return _c
    return _c + min(abs(_x - _y), abs(_x - _z))


@njit(cache=True)
def _univariate_cost_matrix(
    x: np.ndarray,
    y: np.ndarray,
    bounding_matrix: np.ndarray,
    c: float,
) -> np.ndarray:
    """MSM distance compiled to no_python.

    Series should be shape (1, m), where m is the series length.

    Parameters
    ----------
    x: np.ndarray (2d array)
        First time series.
    y: np.ndarray (2d array)
        Second time series.
    bounding_matrix: np.ndarray (2d of size mxn where m is len(x) and n is len(y))
        Bounding matrix where the index in bound finite values (0.) and indexes
        outside bound points are infinite values (non finite).

    Returns
    -------
    np.ndarray (2d of size mxn where m is len(x) and n is len(y))
        MSM cost matrix between x and y.
    """
    x_size = x.shape[1]
    y_size = y.shape[1]
    cost_matrix = np.zeros((x_size, y_size))
    # init the first cell
    if x[0][0] > y[0][0]:
        cost_matrix[0, 0] = x[0][0] - y[0][0]
    else:
        cost_matrix[0, 0] = y[0][0] - x[0][0]
    # init the rest of the first row and column
    for i in range(1, x_size):
        cost = _cost(x[0, i], x[0, i - 1], y[0, 0], c)
        cost_matrix[i][0] = cost_matrix[i - 1][0] + cost
    for i in range(1, y_size):
        cost = _cost(y[0, i], y[0, i - 1], x[0, 0], c)
        cost_matrix[0][i] = cost_matrix[0][i - 1] + cost

    for i in range(1, x_size):
        for j in range(1, y_size):
            if np.isfinite(bounding_matrix[i, j]):
                d1 = cost_matrix[i - 1, j - 1] + np.abs(x[0][i] - y[0][j])
                d2 = cost_matrix[i - 1, j] + _cost(x[0][i], x[0][i - 1], y[0][j], c)
                d3 = cost_matrix[i, j - 1] + _cost(y[0][j], x[0][i], y[0][j - 1], c)
                cost_matrix[i][j] = min(d1, d2, d3)
    for i in range(1, x_size):
        for j in range(1, y_size):
            if np.isfinite(bounding_matrix[i, j]):
                d1 = cost_matrix[i - 1, j - 1] + abs(x[0, i] - y[0, j])
                d2 = cost_matrix[i - 1, j] + _cost(x[0, i], x[0, i - 1], y[0, j], c)
                d3 = cost_matrix[i, j - 1] + _cost(y[0, j], x[0, i], y[0, j - 1], c)
                cost_matrix[i, j] = min(d1, d2, d3)

    return cost_matrix


@njit(cache=True)
def _dependent_cost(point, left, right, c):
    """Split or merge a vector, following Shifaz et al., Algorithm 1."""
    # The ball with diameter [left, right] contains point exactly when
    # (point - left) dot (point - right) <= 0. Avoid allocating a midpoint.
    dot = left_sq = right_sq = 0.0
    for k in range(len(point)):
        a = point[k] - left[k]
        b = point[k] - right[k]
        dot += a * b
        left_sq += a * a
        right_sq += b * b
    if dot <= 0:
        return c
    return c + np.sqrt(min(left_sq, right_sq))


@njit(cache=True)
def _cost_matrix(x, y, bounding_matrix, c, steps=None):
    """Compute MSM costs and optionally record the optimal incoming edits."""
    n, m = x.shape[1], y.shape[1]
    if x.shape[0] != y.shape[0]:
        raise ValueError("MSM requires the same number of channels in both series.")
    if x.shape[0] == 0 or n == 0 or m == 0:
        raise ValueError("MSM requires non-empty time series.")
    if bounding_matrix is not None and bounding_matrix.shape != (n, m):
        raise ValueError("bounding_matrix must match the two series lengths.")
    if x.shape[0] == 1:
        # A broadcast scalar avoids allocating an all-zero matrix for each pair.
        bounds = (
            np.broadcast_to(0.0, (n, m)) if bounding_matrix is None else bounding_matrix
        )
        return _univariate_cost_matrix(x, y, bounds, c)

    # Panel inputs may be integer-valued. Promote before taking differences.
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    costs = np.full((n, m), np.inf)
    for i in range(n):
        for j in range(m):
            if bounding_matrix is not None and not np.isfinite(bounding_matrix[i, j]):
                continue
            if i == 0 and j == 0:
                costs[i, j] = _local_squared_distance(x[:, i], y[:, j])
                continue
            move = split = merge = np.inf
            if i and j:
                move = costs[i - 1, j - 1] + _local_squared_distance(x[:, i], y[:, j])
            if i:
                merge = costs[i - 1, j] + _dependent_cost(
                    x[:, i], x[:, i - 1], y[:, j], c
                )
            if j:
                split = costs[i, j - 1] + _dependent_cost(
                    y[:, j], x[:, i], y[:, j - 1], c
                )
            best = min(move, merge, split)
            costs[i, j] = best
            if steps is not None:
                steps[i, j] = 0 if best == move else (1 if best == merge else 2)
    return costs


@njit(cache=True)
def _alignment(x, y, bounding_matrix, c):
    """Trace the optimal path, including the cost of each edit."""
    if x.shape[0] == 1:
        bounds = bounding_matrix
        if bounds is None:
            bounds = np.broadcast_to(0.0, (x.shape[1], y.shape[1]))
        costs = _cost_matrix(x, y, bounds, c)
        return compute_min_return_path(costs, bounds), costs

    # MSM edits have different local costs. Choosing the cheapest previous
    # cell without its edit cost can give a suboptimal path.
    steps = np.empty((x.shape[1], y.shape[1]), dtype=np.uint8)
    costs = _cost_matrix(x, y, bounding_matrix, c, steps)
    path = []
    if np.isfinite(costs[-1, -1]):
        i, j = x.shape[1] - 1, y.shape[1] - 1
        while i or j:
            path.append((i, j))
            step = steps[i, j]
            if step != 2:
                i -= 1
            if step != 1:
                j -= 1
        path.append((0, 0))
    return path[::-1], costs
