"""Isolated numba imports for _dtw."""

__author__ = ["chrisholder", "TonyBagnall"]

import warnings

import numpy as np
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.utils.numba.njit import njit

if _check_soft_dependencies("numba", severity="none"):
    from numba.core.errors import NumbaWarning

    # Warning occurs when using large time series (i.e. 1000x1000)
    warnings.simplefilter("ignore", category=NumbaWarning)


@njit(cache=True)
def _cost_matrix(
    x: np.ndarray,
    y: np.ndarray,
    bounding_matrix: np.ndarray,
) -> np.ndarray:
    """Dtw distance compiled to no_python.

    Series should be shape (d, m), where d is the number of dimensions, m the series
    length. Series can be different lengths.

    Parameters
    ----------
    x: np.ndarray (2d array of shape dxm1).
        First time series.
    y: np.ndarray (2d array of shape dxm1).
        Second time series.
    bounding_matrix: np.ndarray (2d array of shape m1xm2)
        Bounding matrix where the index in bound finite values (0.) and indexes
        outside bound points are infinite values (non finite).

    Returns
    -------
    cost_matrix: np.ndarray (of shape (n, m) where n is the len(x) and m is len(y))
        The dtw cost matrix.
    """
    dimensions = x.shape[0]
    x_size = x.shape[1]
    y_size = y.shape[1]
    cost_matrix = np.full((x_size + 1, y_size + 1), np.inf)
    cost_matrix[0, 0] = 0.0

    for i in range(x_size):
        for j in range(y_size):
            if np.isfinite(bounding_matrix[i, j]):
                s = 0.0
                for k in range(dimensions):
                    diff = x[k, i] - y[k, j]
                    s += diff * diff
                cost_matrix[i + 1, j + 1] = s + min(
                    cost_matrix[i, j + 1], cost_matrix[i + 1, j], cost_matrix[i, j]
                )

    return cost_matrix[1:, 1:]


@njit(cache=True)
def _dtw_distance(
    x: np.ndarray,
    y: np.ndarray,
    row_start: np.ndarray,
    row_end: np.ndarray,
    bounding_matrix: np.ndarray,
    has_holes: bool,
) -> float:
    """Compute scalar DTW distance using an O(m) L1-resident rolling row buffer."""
    dimensions = x.shape[0]
    x_size = x.shape[1]
    y_size = y.shape[1]
    if x_size == 0 or y_size == 0:
        return 0.0

    row = np.full(y_size + 1, np.inf)
    row[0] = 0.0
    use_bounds = row_start.shape[0] > 0
    if use_bounds and row_start.shape[0] < x_size:
        x_size = row_start.shape[0]

    if dimensions == 1:
        x0 = x[0]
        y0 = y[0]
        if not use_bounds:
            for i in range(x_size):
                xi = x0[i]
                diag = row[0]
                row[0] = np.inf
                left = np.inf
                for j in range(y_size):
                    up = row[j + 1]
                    diff = xi - y0[j]
                    m = diag if diag < up else up
                    if left < m:
                        m = left
                    val = diff * diff + m
                    row[j + 1] = val
                    diag = up
                    left = val
        elif not has_holes:
            prev_j0 = 0
            prev_j1 = y_size + 1
            for i in range(x_size):
                xi = x0[i]
                j0 = row_start[i]
                j1 = row_end[i] if row_end[i] <= y_size else y_size
                if j0 >= j1:
                    s_clr = prev_j0 + 1 if prev_j0 > 0 else 1
                    e_clr = prev_j1 + 1 if prev_j1 <= y_size else y_size + 1
                    for c_idx in range(s_clr, e_clr):
                        row[c_idx] = np.inf
                    row[0] = np.inf
                    prev_j0 = j0
                    prev_j1 = j1
                    continue
                diag = row[j0]
                if j0 > prev_j0:
                    s_clr = prev_j0 + 1 if prev_j0 > 0 else 1
                    for c_idx in range(s_clr, j0 + 1):
                        row[c_idx] = np.inf
                if j1 < prev_j1:
                    s_clr = j1 + 1 if j1 > 0 else 1
                    e_clr = prev_j1 + 1 if prev_j1 <= y_size else y_size + 1
                    for c_idx in range(s_clr, e_clr):
                        row[c_idx] = np.inf
                row[0] = np.inf
                left = np.inf
                for j in range(j0, j1):
                    up = row[j + 1]
                    diff = xi - y0[j]
                    m = diag if diag < up else up
                    if left < m:
                        m = left
                    val = diff * diff + m
                    row[j + 1] = val
                    diag = up
                    left = val
                prev_j0 = j0
                prev_j1 = j1
        else:
            prev_j0 = 0
            prev_j1 = 0
            for i in range(x_size):
                xi = x0[i]
                j0 = row_start[i]
                j1 = row_end[i] if row_end[i] <= y_size else y_size
                prev_up = row[j0] if j0 <= y_size else np.inf
                if j0 >= j1:
                    s_clr = prev_j0 + 1 if prev_j0 > 0 else 1
                    e_clr = prev_j1 + 1 if prev_j1 <= y_size else y_size + 1
                    for c_idx in range(s_clr, e_clr):
                        row[c_idx] = np.inf
                    row[0] = np.inf
                    prev_j0 = y_size + 1
                    prev_j1 = 0
                    continue
                if j0 > prev_j0:
                    s_clr = prev_j0 + 1 if prev_j0 > 0 else 1
                    for c_idx in range(s_clr, j0 + 1):
                        row[c_idx] = np.inf
                if j1 < prev_j1:
                    s_clr = j1 + 1 if j1 > 0 else 1
                    for c_idx in range(s_clr, prev_j1 + 1):
                        row[c_idx] = np.inf
                row[0] = np.inf
                left = np.inf
                for j in range(j0, j1):
                    up = row[j + 1]
                    if np.isfinite(bounding_matrix[i, j]):
                        diag = prev_up
                        diff = xi - y0[j]
                        m = diag if diag < up else up
                        if left < m:
                            m = left
                        val = diff * diff + m
                        row[j + 1] = val
                        left = val
                    else:
                        row[j + 1] = np.inf
                        left = np.inf
                    prev_up = up
                prev_j0 = j0
                prev_j1 = j1
    else:
        if not use_bounds:
            for i in range(x_size):
                diag = row[0]
                row[0] = np.inf
                left = np.inf
                for j in range(y_size):
                    up = row[j + 1]
                    s = 0.0
                    for k in range(dimensions):
                        diff = x[k, i] - y[k, j]
                        s += diff * diff
                    m = diag if diag < up else up
                    if left < m:
                        m = left
                    val = s + m
                    row[j + 1] = val
                    diag = up
                    left = val
        elif not has_holes:
            prev_j0 = 0
            prev_j1 = y_size + 1
            for i in range(x_size):
                j0 = row_start[i]
                j1 = row_end[i] if row_end[i] <= y_size else y_size
                if j0 >= j1:
                    s_clr = prev_j0 + 1 if prev_j0 > 0 else 1
                    e_clr = prev_j1 + 1 if prev_j1 <= y_size else y_size + 1
                    for c_idx in range(s_clr, e_clr):
                        row[c_idx] = np.inf
                    row[0] = np.inf
                    prev_j0 = j0
                    prev_j1 = j1
                    continue
                diag = row[j0]
                if j0 > prev_j0:
                    s_clr = prev_j0 + 1 if prev_j0 > 0 else 1
                    for c_idx in range(s_clr, j0 + 1):
                        row[c_idx] = np.inf
                if j1 < prev_j1:
                    s_clr = j1 + 1 if j1 > 0 else 1
                    e_clr = prev_j1 + 1 if prev_j1 <= y_size else y_size + 1
                    for c_idx in range(s_clr, e_clr):
                        row[c_idx] = np.inf
                row[0] = np.inf
                left = np.inf
                for j in range(j0, j1):
                    up = row[j + 1]
                    s = 0.0
                    for k in range(dimensions):
                        diff = x[k, i] - y[k, j]
                        s += diff * diff
                    m = diag if diag < up else up
                    if left < m:
                        m = left
                    val = s + m
                    row[j + 1] = val
                    diag = up
                    left = val
                prev_j0 = j0
                prev_j1 = j1
        else:
            prev_j0 = 0
            prev_j1 = 0
            for i in range(x_size):
                j0 = row_start[i]
                j1 = row_end[i] if row_end[i] <= y_size else y_size
                prev_up = row[j0] if j0 <= y_size else np.inf
                if j0 >= j1:
                    s_clr = prev_j0 + 1 if prev_j0 > 0 else 1
                    e_clr = prev_j1 + 1 if prev_j1 <= y_size else y_size + 1
                    for c_idx in range(s_clr, e_clr):
                        row[c_idx] = np.inf
                    row[0] = np.inf
                    prev_j0 = y_size + 1
                    prev_j1 = 0
                    continue
                if j0 > prev_j0:
                    s_clr = prev_j0 + 1 if prev_j0 > 0 else 1
                    for c_idx in range(s_clr, j0 + 1):
                        row[c_idx] = np.inf
                if j1 < prev_j1:
                    s_clr = j1 + 1 if j1 > 0 else 1
                    for c_idx in range(s_clr, prev_j1 + 1):
                        row[c_idx] = np.inf
                row[0] = np.inf
                left = np.inf
                for j in range(j0, j1):
                    up = row[j + 1]
                    if np.isfinite(bounding_matrix[i, j]):
                        diag = prev_up
                        s = 0.0
                        for k in range(dimensions):
                            diff = x[k, i] - y[k, j]
                            s += diff * diff
                        m = diag if diag < up else up
                        if left < m:
                            m = left
                        val = s + m
                        row[j + 1] = val
                        left = val
                    else:
                        row[j + 1] = np.inf
                        left = np.inf
                    prev_up = up
                prev_j0 = j0
                prev_j1 = j1

    return row[y_size]


@njit(cache=True)
def _dtw_distance_nobound(x: np.ndarray, y: np.ndarray) -> float:
    """Compute scalar unbounded DTW distance with zero bounding setup overhead."""
    dimensions = x.shape[0]
    x_size = x.shape[1]
    y_size = y.shape[1]
    if x_size == 0 or y_size == 0:
        return 0.0

    row = np.full(y_size + 1, np.inf)
    row[0] = 0.0

    if dimensions == 1:
        x0 = x[0]
        y0 = y[0]
        for i in range(x_size):
            xi = x0[i]
            diag = row[0]
            row[0] = np.inf
            left = np.inf
            for j in range(y_size):
                up = row[j + 1]
                diff = xi - y0[j]
                m = diag if diag < up else up
                if left < m:
                    m = left
                val = diff * diff + m
                row[j + 1] = val
                diag = up
                left = val
    else:
        for i in range(x_size):
            diag = row[0]
            row[0] = np.inf
            left = np.inf
            for j in range(y_size):
                up = row[j + 1]
                s = 0.0
                for k in range(dimensions):
                    diff = x[k, i] - y[k, j]
                    s += diff * diff
                m = diag if diag < up else up
                if left < m:
                    m = left
                val = s + m
                row[j + 1] = val
                diag = up
                left = val

    return row[y_size]
