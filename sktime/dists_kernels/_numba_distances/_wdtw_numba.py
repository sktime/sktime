"""Isolated numba imports for _wdtw."""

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
def _compute_weight_vector(wv_len: int, g: float) -> np.ndarray:
    """Compute logistic WDTW weight vector without Python list construction."""
    weight_vector = np.empty(wv_len, dtype=np.float64)
    half = wv_len / 2.0
    for i in range(wv_len):
        weight_vector[i] = 1.0 / (1.0 + np.exp(-g * (i - half)))
    return weight_vector


@njit(cache=True)
def _wdtw_cost_matrix_with_weights(
    x: np.ndarray,
    y: np.ndarray,
    bounding_matrix: np.ndarray,
    weight_vector: np.ndarray,
) -> np.ndarray:
    """Compute WDTW cost matrix using a precomputed weight vector."""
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
                cost_matrix[i + 1, j + 1] = (
                    min(cost_matrix[i, j + 1], cost_matrix[i + 1, j], cost_matrix[i, j])
                    + weight_vector[abs(i - j)] * s
                )

    return cost_matrix[1:, 1:]


@njit(cache=True)
def _weighted_cost_matrix(
    x: np.ndarray, y: np.ndarray, bounding_matrix: np.ndarray, g: float
):
    """Compute the wdtw cost matrix between two time series.

    Parameters
    ----------
    x: np.ndarray (2d array)
        First time series.
    y: np.ndarray (2d array)
        Second time series.
    bounding_matrix: np.ndarray (2d of size mxn where m is len(x) and n is len(y))
        Bounding matrix where the values in bound are marked by finite values and
        outside bound points are infinite values.
    g: float
        Constant that controls the curvature (slope) of the function; that is, g
        controls the level of penalisation for the points with larger phase difference.

    Returns
    -------
    np.ndarray
        Weighted cost matrix between x and y time series.
    """
    wv_len = max(x.shape[1], y.shape[1])
    weight_vector = _compute_weight_vector(wv_len, g)
    return _wdtw_cost_matrix_with_weights(x, y, bounding_matrix, weight_vector)


@njit(cache=True)
def _wdtw_distance(
    x: np.ndarray,
    y: np.ndarray,
    row_start: np.ndarray,
    row_end: np.ndarray,
    bounding_matrix: np.ndarray,
    has_holes: bool,
    weight_vector: np.ndarray,
) -> float:
    """Compute scalar WDTW distance using an O(m) L1-resident rolling row buffer."""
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
                    diff_ij = i - j
                    if diff_ij < 0:
                        diff_ij = -diff_ij
                    val = diff * diff * weight_vector[diff_ij] + m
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
                    diff_ij = i - j
                    if diff_ij < 0:
                        diff_ij = -diff_ij
                    val = diff * diff * weight_vector[diff_ij] + m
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
                        diff_ij = i - j
                        if diff_ij < 0:
                            diff_ij = -diff_ij
                        val = diff * diff * weight_vector[diff_ij] + m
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
                    diff_ij = i - j
                    if diff_ij < 0:
                        diff_ij = -diff_ij
                    val = s * weight_vector[diff_ij] + m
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
                    diff_ij = i - j
                    if diff_ij < 0:
                        diff_ij = -diff_ij
                    val = s * weight_vector[diff_ij] + m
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
                        diff_ij = i - j
                        if diff_ij < 0:
                            diff_ij = -diff_ij
                        val = s * weight_vector[diff_ij] + m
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
def _wdtw_distance_nobound(
    x: np.ndarray, y: np.ndarray, weight_vector: np.ndarray
) -> float:
    """Compute scalar unbounded WDTW distance with zero bounding setup overhead."""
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
                diff_ij = i - j
                if diff_ij < 0:
                    diff_ij = -diff_ij
                val = diff * diff * weight_vector[diff_ij] + m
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
                diff_ij = i - j
                if diff_ij < 0:
                    diff_ij = -diff_ij
                val = s * weight_vector[diff_ij] + m
                row[j + 1] = val
                diag = up
                left = val

    return row[y_size]
