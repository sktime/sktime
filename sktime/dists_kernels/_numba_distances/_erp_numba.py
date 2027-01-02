"""Isolated numba imports for _erp."""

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
def _erp_cost_matrix(
    x: np.ndarray, y: np.ndarray, bounding_matrix: np.ndarray, g: float
):
    """Compute the erp cost matrix between two time series.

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
        The reference value to penalise gaps ('gap' defined when an alignment to
        the next value (in x) in value can't be found).

    Returns
    -------
    np.ndarray (2d of size mxn where m is len(x) and n is len(y))
        Erp cost matrix between x and y.
    """
    dimensions = x.shape[0]
    x_size = x.shape[1]
    y_size = y.shape[1]
    cost_matrix = np.zeros((x_size + 1, y_size + 1))
    gx_distance = np.zeros(x_size)
    gy_distance = np.zeros(y_size)
    total_gx = 0.0
    for j in range(x_size):
        s = 0.0
        for i in range(dimensions):
            diff = x[i, j] - g
            s += diff * diff
        d = np.sqrt(s)
        gx_distance[j] = d
        total_gx += d
    total_gy = 0.0
    for j in range(y_size):
        s = 0.0
        for i in range(dimensions):
            diff = y[i, j] - g
            s += diff * diff
        d = np.sqrt(s)
        gy_distance[j] = d
        total_gy += d
    cost_matrix[1:, 0] = total_gx
    cost_matrix[0, 1:] = total_gy

    for i in range(1, x_size + 1):
        im1 = i - 1
        gxi = gx_distance[im1]
        for j in range(1, y_size + 1):
            if np.isfinite(bounding_matrix[im1, j - 1]):
                curr_dist = 0.0
                for k in range(dimensions):
                    diff = x[k, im1] - y[k, j - 1]
                    curr_dist += diff * diff
                curr_dist = np.sqrt(curr_dist)
                d1 = cost_matrix[i - 1, j - 1] + curr_dist
                d2 = cost_matrix[i - 1, j] + gxi
                d3 = cost_matrix[i, j - 1] + gy_distance[j - 1]
                m = d1 if d1 < d2 else d2
                cost_matrix[i, j] = d3 if d3 < m else m
    return cost_matrix[1:, 1:]


@njit(cache=True)
def _erp_distance(
    x: np.ndarray,
    y: np.ndarray,
    row_start: np.ndarray,
    row_end: np.ndarray,
    bounding_matrix: np.ndarray,
    has_holes: bool,
    g: float,
) -> float:
    """Compute scalar ERP distance using an O(m) L1-resident rolling row buffer."""
    dimensions = x.shape[0]
    x_size = x.shape[1]
    y_size = y.shape[1]
    if x_size == 0 or y_size == 0:
        return 0.0

    gx_distance = np.empty(x_size, dtype=np.float64)
    gy_distance = np.empty(y_size, dtype=np.float64)
    total_gx = 0.0
    total_gy = 0.0
    if dimensions == 1:
        x0 = x[0]
        y0 = y[0]
        for j in range(x_size):
            d = abs(x0[j] - g)
            gx_distance[j] = d
            total_gx += d
        for j in range(y_size):
            d = abs(y0[j] - g)
            gy_distance[j] = d
            total_gy += d
    else:
        for j in range(x_size):
            s = 0.0
            for k in range(dimensions):
                diff = x[k, j] - g
                s += diff * diff
            d = np.sqrt(s)
            gx_distance[j] = d
            total_gx += d
        for j in range(y_size):
            s = 0.0
            for k in range(dimensions):
                diff = y[k, j] - g
                s += diff * diff
            d = np.sqrt(s)
            gy_distance[j] = d
            total_gy += d

    row = np.zeros(y_size + 1, dtype=np.float64)
    row[1:] = total_gy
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
                gxi = gx_distance[i]
                diag = row[0]
                row[0] = total_gx
                left = total_gx
                for j in range(y_size):
                    up = row[j + 1]
                    d1 = diag + abs(xi - y0[j])
                    d2 = up + gxi
                    d3 = left + gy_distance[j]
                    m = d1 if d1 < d2 else d2
                    if d3 < m:
                        m = d3
                    row[j + 1] = m
                    diag = up
                    left = m
        elif not has_holes:
            prev_j0 = 0
            prev_j1 = y_size + 1
            for i in range(x_size):
                xi = x0[i]
                gxi = gx_distance[i]
                j0 = row_start[i]
                j1 = row_end[i] if row_end[i] <= y_size else y_size
                if j0 >= j1:
                    s_clr = prev_j0 + 1 if prev_j0 > 0 else 1
                    e_clr = prev_j1 + 1 if prev_j1 <= y_size else y_size + 1
                    for c_idx in range(s_clr, e_clr):
                        row[c_idx] = 0.0
                    row[0] = total_gx
                    prev_j0 = j0
                    prev_j1 = j1
                    continue
                diag = row[j0]
                if j0 > prev_j0:
                    s_clr = prev_j0 + 1 if prev_j0 > 0 else 1
                    for c_idx in range(s_clr, j0 + 1):
                        row[c_idx] = 0.0
                if j1 < prev_j1:
                    s_clr = j1 + 1 if j1 > 0 else 1
                    e_clr = prev_j1 + 1 if prev_j1 <= y_size else y_size + 1
                    for c_idx in range(s_clr, e_clr):
                        row[c_idx] = 0.0
                row[0] = total_gx
                left = total_gx if j0 == 0 else 0.0
                for j in range(j0, j1):
                    up = row[j + 1]
                    d1 = diag + abs(xi - y0[j])
                    d2 = up + gxi
                    d3 = left + gy_distance[j]
                    m = d1 if d1 < d2 else d2
                    if d3 < m:
                        m = d3
                    row[j + 1] = m
                    diag = up
                    left = m
                prev_j0 = j0
                prev_j1 = j1
        else:
            for i in range(x_size):
                xi = x0[i]
                gxi = gx_distance[i]
                j0 = row_start[i]
                j1 = row_end[i] if row_end[i] <= y_size else y_size
                if j0 >= j1:
                    row[0] = total_gx
                    row[1:] = 0.0
                    continue
                if j0 > 0:
                    prev_up = row[j0]
                    for c_idx in range(1, j0 + 1):
                        row[c_idx] = 0.0
                    row[0] = total_gx
                    left = 0.0
                else:
                    prev_up = row[0]
                    row[0] = total_gx
                    left = total_gx
                if j1 < y_size:
                    for c_idx in range(j1 + 1, y_size + 1):
                        row[c_idx] = 0.0
                for j in range(j0, j1):
                    up = row[j + 1]
                    if np.isfinite(bounding_matrix[i, j]):
                        d1 = prev_up + abs(xi - y0[j])
                        d2 = up + gxi
                        d3 = left + gy_distance[j]
                        m = d1 if d1 < d2 else d2
                        if d3 < m:
                            m = d3
                        row[j + 1] = m
                        left = m
                    else:
                        row[j + 1] = 0.0
                        left = 0.0
                    prev_up = up
    else:
        if not use_bounds:
            for i in range(x_size):
                gxi = gx_distance[i]
                diag = row[0]
                row[0] = total_gx
                left = total_gx
                for j in range(y_size):
                    up = row[j + 1]
                    s = 0.0
                    for k in range(dimensions):
                        diff = x[k, i] - y[k, j]
                        s += diff * diff
                    d1 = diag + np.sqrt(s)
                    d2 = up + gxi
                    d3 = left + gy_distance[j]
                    m = d1 if d1 < d2 else d2
                    if d3 < m:
                        m = d3
                    row[j + 1] = m
                    diag = up
                    left = m
        elif not has_holes:
            prev_j0 = 0
            prev_j1 = y_size + 1
            for i in range(x_size):
                gxi = gx_distance[i]
                j0 = row_start[i]
                j1 = row_end[i] if row_end[i] <= y_size else y_size
                if j0 >= j1:
                    s_clr = prev_j0 + 1 if prev_j0 > 0 else 1
                    e_clr = prev_j1 + 1 if prev_j1 <= y_size else y_size + 1
                    for c_idx in range(s_clr, e_clr):
                        row[c_idx] = 0.0
                    row[0] = total_gx
                    prev_j0 = j0
                    prev_j1 = j1
                    continue
                diag = row[j0]
                if j0 > prev_j0:
                    s_clr = prev_j0 + 1 if prev_j0 > 0 else 1
                    for c_idx in range(s_clr, j0 + 1):
                        row[c_idx] = 0.0
                if j1 < prev_j1:
                    s_clr = j1 + 1 if j1 > 0 else 1
                    e_clr = prev_j1 + 1 if prev_j1 <= y_size else y_size + 1
                    for c_idx in range(s_clr, e_clr):
                        row[c_idx] = 0.0
                row[0] = total_gx
                left = total_gx if j0 == 0 else 0.0
                for j in range(j0, j1):
                    up = row[j + 1]
                    s = 0.0
                    for k in range(dimensions):
                        diff = x[k, i] - y[k, j]
                        s += diff * diff
                    d1 = diag + np.sqrt(s)
                    d2 = up + gxi
                    d3 = left + gy_distance[j]
                    m = d1 if d1 < d2 else d2
                    if d3 < m:
                        m = d3
                    row[j + 1] = m
                    diag = up
                    left = m
                prev_j0 = j0
                prev_j1 = j1
        else:
            for i in range(x_size):
                gxi = gx_distance[i]
                j0 = row_start[i]
                j1 = row_end[i] if row_end[i] <= y_size else y_size
                if j0 >= j1:
                    row[0] = total_gx
                    row[1:] = 0.0
                    continue
                if j0 > 0:
                    prev_up = row[j0]
                    for c_idx in range(1, j0 + 1):
                        row[c_idx] = 0.0
                    row[0] = total_gx
                    left = 0.0
                else:
                    prev_up = row[0]
                    row[0] = total_gx
                    left = total_gx
                if j1 < y_size:
                    for c_idx in range(j1 + 1, y_size + 1):
                        row[c_idx] = 0.0
                for j in range(j0, j1):
                    up = row[j + 1]
                    if np.isfinite(bounding_matrix[i, j]):
                        s = 0.0
                        for k in range(dimensions):
                            diff = x[k, i] - y[k, j]
                            s += diff * diff
                        d1 = prev_up + np.sqrt(s)
                        d2 = up + gxi
                        d3 = left + gy_distance[j]
                        m = d1 if d1 < d2 else d2
                        if d3 < m:
                            m = d3
                        row[j + 1] = m
                        left = m
                    else:
                        row[j + 1] = 0.0
                        left = 0.0
                    prev_up = up

    return row[y_size]


@njit(cache=True)
def _erp_distance_nobound(x: np.ndarray, y: np.ndarray, g: float) -> float:
    """Compute scalar unbounded ERP distance with zero bounding setup overhead."""
    dimensions = x.shape[0]
    x_size = x.shape[1]
    y_size = y.shape[1]
    if x_size == 0 or y_size == 0:
        return 0.0

    gx_distance = np.empty(x_size, dtype=np.float64)
    gy_distance = np.empty(y_size, dtype=np.float64)
    total_gx = 0.0
    total_gy = 0.0
    if dimensions == 1:
        x0 = x[0]
        y0 = y[0]
        for j in range(x_size):
            d = abs(x0[j] - g)
            gx_distance[j] = d
            total_gx += d
        for j in range(y_size):
            d = abs(y0[j] - g)
            gy_distance[j] = d
            total_gy += d
        row = np.full(y_size + 1, total_gy, dtype=np.float64)
        row[0] = 0.0
        for i in range(x_size):
            xi = x0[i]
            gxi = gx_distance[i]
            diag = row[0]
            row[0] = total_gx
            left = total_gx
            for j in range(y_size):
                up = row[j + 1]
                d1 = diag + abs(xi - y0[j])
                d2 = up + gxi
                d3 = left + gy_distance[j]
                m = d1 if d1 < d2 else d2
                if d3 < m:
                    m = d3
                row[j + 1] = m
                diag = up
                left = m
    else:
        for j in range(x_size):
            s = 0.0
            for k in range(dimensions):
                diff = x[k, j] - g
                s += diff * diff
            d = np.sqrt(s)
            gx_distance[j] = d
            total_gx += d
        for j in range(y_size):
            s = 0.0
            for k in range(dimensions):
                diff = y[k, j] - g
                s += diff * diff
            d = np.sqrt(s)
            gy_distance[j] = d
            total_gy += d
        row = np.full(y_size + 1, total_gy, dtype=np.float64)
        row[0] = 0.0
        for i in range(x_size):
            gxi = gx_distance[i]
            diag = row[0]
            row[0] = total_gx
            left = total_gx
            for j in range(y_size):
                up = row[j + 1]
                s = 0.0
                for k in range(dimensions):
                    diff = x[k, i] - y[k, j]
                    s += diff * diff
                d1 = diag + np.sqrt(s)
                d2 = up + gxi
                d3 = left + gy_distance[j]
                m = d1 if d1 < d2 else d2
                if d3 < m:
                    m = d3
                row[j + 1] = m
                diag = up
                left = m

    return row[y_size]
