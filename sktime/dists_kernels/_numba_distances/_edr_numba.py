"""Isolated numba imports for _edr."""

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
def _edr_cost_matrix(
    x: np.ndarray,
    y: np.ndarray,
    bounding_matrix: np.ndarray,
    epsilon: float,
):
    """Compute the edr cost matrix between two time series.

    Parameters
    ----------
    x: np.ndarray, 2d shape (d (n_dimensions),m (series_length))
        First time series.
    y: np.ndarray, 2d array shape (d, m)
        Second time series.
    bounding_matrix: np.ndarray (2d of size mxn where m is len(x) and n is len(y))
        Bounding matrix where the values in bound are marked by finite values and
        outside bound points are infinite values.
    epsilon : float
        Matching threshold to determine if distance between two subsequences are
        considered similar (similar if distance less than the threshold).

    Returns
    -------
    np.ndarray (2d of size mxn where m is len(x) and n is len(y))
        Edr cost matrix between x and y.
    """
    dimensions = x.shape[0]
    x_size = x.shape[1]
    y_size = y.shape[1]
    cost_matrix = np.zeros((x_size + 1, y_size + 1))
    can_sq = epsilon >= 0.0
    eps_sq = epsilon * epsilon
    eps_tol = 1e-12 * (1.0 if eps_sq < 1.0 else eps_sq)
    for i in range(1, x_size + 1):
        im1 = i - 1
        for j in range(1, y_size + 1):
            if np.isfinite(bounding_matrix[im1, j - 1]):
                curr_dist = 0.0
                for k in range(dimensions):
                    diff = x[k, im1] - y[k, j - 1]
                    curr_dist += diff * diff
                if can_sq:
                    if curr_dist < eps_sq - eps_tol:
                        cost = 0.0
                    elif curr_dist > eps_sq + eps_tol:
                        cost = 1.0
                    else:
                        cost = 0.0 if np.sqrt(curr_dist) < epsilon else 1.0
                else:
                    cost = 0.0 if np.sqrt(curr_dist) < epsilon else 1.0
                cost_matrix[i, j] = min(
                    cost_matrix[i - 1, j - 1] + cost,
                    cost_matrix[i - 1, j] + 1.0,
                    cost_matrix[i, j - 1] + 1.0,
                )
    return cost_matrix[1:, 1:]


@njit(cache=True)
def _arrays_equal_2d(x: np.ndarray, y: np.ndarray) -> bool:
    """Fast early-exit equality check for 2D time series arrays."""
    if x.shape[0] != y.shape[0] or x.shape[1] != y.shape[1]:
        return False
    for k in range(x.shape[0]):
        xk = x[k]
        yk = y[k]
        for i in range(xk.shape[0]):
            if xk[i] != yk[i]:
                return False
    return True


@njit(cache=True)
def _edr_distance(
    x: np.ndarray,
    y: np.ndarray,
    row_start: np.ndarray,
    row_end: np.ndarray,
    bounding_matrix: np.ndarray,
    has_holes: bool,
    epsilon: float,
) -> float:
    """Compute scalar EDR distance using an O(m) L1-resident rolling row buffer."""
    if _arrays_equal_2d(x, y):
        return 0.0
    dimensions = x.shape[0]
    x_size = x.shape[1]
    y_size = y.shape[1]
    if x_size == 0 or y_size == 0:
        return 0.0

    row = np.zeros(y_size + 1, dtype=np.float64)
    use_bounds = row_start.shape[0] > 0
    can_sq = epsilon >= 0.0
    eps_sq = epsilon * epsilon
    eps_tol = 1e-12 * (1.0 if eps_sq < 1.0 else eps_sq)

    if dimensions == 1:
        x0 = x[0]
        y0 = y[0]
        if not use_bounds:
            for i in range(x_size):
                xi = x0[i]
                diag = row[0]
                left = 0.0
                for j in range(y_size):
                    up = row[j + 1]
                    diff = xi - y0[j]
                    dsq = diff * diff
                    if can_sq and dsq < eps_sq - eps_tol:
                        cost = 0.0
                    elif can_sq and dsq > eps_sq + eps_tol:
                        cost = 1.0
                    else:
                        cost = 0.0 if np.sqrt(dsq) < epsilon else 1.0
                    m = diag + cost
                    u1 = up + 1.0
                    l1 = left + 1.0
                    if u1 < m:
                        m = u1
                    if l1 < m:
                        m = l1
                    row[j + 1] = m
                    diag = up
                    left = m
        elif not has_holes:
            use_fast_sq = can_sq and eps_sq > 1e-12
            prev_j0 = 0
            prev_j1 = 0
            for i in range(x_size):
                xi = x0[i]
                j0 = row_start[i]
                j1 = row_end[i] if row_end[i] <= y_size else y_size
                if j0 >= j1:
                    for c_idx in range(prev_j0 + 1, prev_j1 + 1):
                        row[c_idx] = 0.0
                    prev_j0 = y_size + 1
                    prev_j1 = 0
                    continue
                diag = row[j0]
                if j0 > prev_j0:
                    for c_idx in range(prev_j0 + 1, j0 + 1):
                        row[c_idx] = 0.0
                if j1 < prev_j1:
                    for c_idx in range(j1 + 1, prev_j1 + 1):
                        row[c_idx] = 0.0
                left = 0.0
                if use_fast_sq:
                    for j in range(j0, j1):
                        up = row[j + 1]
                        diff = xi - y0[j]
                        dsq = diff * diff
                        u1 = up + 1.0
                        l1 = left + 1.0
                        ul = u1 if u1 < l1 else l1
                        m_match = diag if diag < ul else ul
                        d1_miss = diag + 1.0
                        m_miss = d1_miss if d1_miss < ul else ul
                        val = m_match if dsq < eps_sq else m_miss
                        row[j + 1] = val
                        diag = up
                        left = val
                else:
                    for j in range(j0, j1):
                        up = row[j + 1]
                        diff = xi - y0[j]
                        dsq = diff * diff
                        if can_sq and dsq < eps_sq - eps_tol:
                            cost = 0.0
                        elif can_sq and dsq > eps_sq + eps_tol:
                            cost = 1.0
                        else:
                            cost = 0.0 if np.sqrt(dsq) < epsilon else 1.0
                        m = diag + cost
                        u1 = up + 1.0
                        l1 = left + 1.0
                        if u1 < m:
                            m = u1
                        if l1 < m:
                            m = l1
                        row[j + 1] = m
                        diag = up
                        left = m
                prev_j0 = j0
                prev_j1 = j1
        else:
            for i in range(x_size):
                xi = x0[i]
                j0 = row_start[i]
                j1 = row_end[i] if row_end[i] <= y_size else y_size
                if j0 >= j1:
                    row[1:] = 0.0
                    continue
                if j0 > 0:
                    prev_up = row[j0]
                    for c_idx in range(1, j0 + 1):
                        row[c_idx] = 0.0
                else:
                    prev_up = 0.0
                if j1 < y_size:
                    for c_idx in range(j1 + 1, y_size + 1):
                        row[c_idx] = 0.0
                left = 0.0
                for j in range(j0, j1):
                    up = row[j + 1]
                    if np.isfinite(bounding_matrix[i, j]):
                        diff = xi - y0[j]
                        dsq = diff * diff
                        if can_sq and dsq < eps_sq - eps_tol:
                            cost = 0.0
                        elif can_sq and dsq > eps_sq + eps_tol:
                            cost = 1.0
                        else:
                            cost = 0.0 if np.sqrt(dsq) < epsilon else 1.0
                        m = prev_up + cost
                        u1 = up + 1.0
                        l1 = left + 1.0
                        if u1 < m:
                            m = u1
                        if l1 < m:
                            m = l1
                        row[j + 1] = m
                        left = m
                    else:
                        row[j + 1] = 0.0
                        left = 0.0
                    prev_up = up
    else:
        if not use_bounds:
            for i in range(x_size):
                diag = row[0]
                left = 0.0
                for j in range(y_size):
                    up = row[j + 1]
                    dsq = 0.0
                    for k in range(dimensions):
                        diff = x[k, i] - y[k, j]
                        dsq += diff * diff
                    if can_sq and dsq < eps_sq - eps_tol:
                        cost = 0.0
                    elif can_sq and dsq > eps_sq + eps_tol:
                        cost = 1.0
                    else:
                        cost = 0.0 if np.sqrt(dsq) < epsilon else 1.0
                    m = diag + cost
                    u1 = up + 1.0
                    l1 = left + 1.0
                    if u1 < m:
                        m = u1
                    if l1 < m:
                        m = l1
                    row[j + 1] = m
                    diag = up
                    left = m
        elif not has_holes:
            prev_j0 = 0
            prev_j1 = 0
            for i in range(x_size):
                j0 = row_start[i]
                j1 = row_end[i] if row_end[i] <= y_size else y_size
                if j0 >= j1:
                    for c_idx in range(prev_j0 + 1, prev_j1 + 1):
                        row[c_idx] = 0.0
                    prev_j0 = y_size + 1
                    prev_j1 = 0
                    continue
                diag = row[j0]
                if j0 > prev_j0:
                    for c_idx in range(prev_j0 + 1, j0 + 1):
                        row[c_idx] = 0.0
                if j1 < prev_j1:
                    for c_idx in range(j1 + 1, prev_j1 + 1):
                        row[c_idx] = 0.0
                left = 0.0
                for j in range(j0, j1):
                    up = row[j + 1]
                    dsq = 0.0
                    for k in range(dimensions):
                        diff = x[k, i] - y[k, j]
                        dsq += diff * diff
                    if can_sq and dsq < eps_sq - eps_tol:
                        cost = 0.0
                    elif can_sq and dsq > eps_sq + eps_tol:
                        cost = 1.0
                    else:
                        cost = 0.0 if np.sqrt(dsq) < epsilon else 1.0
                    m = diag + cost
                    u1 = up + 1.0
                    l1 = left + 1.0
                    if u1 < m:
                        m = u1
                    if l1 < m:
                        m = l1
                    row[j + 1] = m
                    diag = up
                    left = m
                prev_j0 = j0
                prev_j1 = j1
        else:
            for i in range(x_size):
                j0 = row_start[i]
                j1 = row_end[i] if row_end[i] <= y_size else y_size
                if j0 >= j1:
                    row[1:] = 0.0
                    continue
                if j0 > 0:
                    prev_up = row[j0]
                    for c_idx in range(1, j0 + 1):
                        row[c_idx] = 0.0
                else:
                    prev_up = 0.0
                if j1 < y_size:
                    for c_idx in range(j1 + 1, y_size + 1):
                        row[c_idx] = 0.0
                left = 0.0
                for j in range(j0, j1):
                    up = row[j + 1]
                    if np.isfinite(bounding_matrix[i, j]):
                        dsq = 0.0
                        for k in range(dimensions):
                            diff = x[k, i] - y[k, j]
                            dsq += diff * diff
                        if can_sq and dsq < eps_sq - eps_tol:
                            cost = 0.0
                        elif can_sq and dsq > eps_sq + eps_tol:
                            cost = 1.0
                        else:
                            cost = 0.0 if np.sqrt(dsq) < epsilon else 1.0
                        m = prev_up + cost
                        u1 = up + 1.0
                        l1 = left + 1.0
                        if u1 < m:
                            m = u1
                        if l1 < m:
                            m = l1
                        row[j + 1] = m
                        left = m
                    else:
                        row[j + 1] = 0.0
                        left = 0.0
                    prev_up = up

    return row[y_size] / float(x_size if x_size > y_size else y_size)


@njit(cache=True)
def _edr_distance_nobound(x: np.ndarray, y: np.ndarray, epsilon: float) -> float:
    """Compute scalar unbounded EDR distance with zero bounding setup overhead."""
    if _arrays_equal_2d(x, y):
        return 0.0
    dimensions = x.shape[0]
    x_size = x.shape[1]
    y_size = y.shape[1]
    if x_size == 0 or y_size == 0:
        return 0.0

    row = np.zeros(y_size + 1, dtype=np.float64)
    can_sq = epsilon >= 0.0
    eps_sq = epsilon * epsilon
    eps_tol = 1e-12 * (1.0 if eps_sq < 1.0 else eps_sq)

    if dimensions == 1:
        x0 = x[0]
        y0 = y[0]
        if can_sq and eps_sq > 1e-12:
            for i in range(x_size):
                xi = x0[i]
                diag = row[0]
                left = 0.0
                for j in range(y_size):
                    up = row[j + 1]
                    diff = xi - y0[j]
                    dsq = diff * diff
                    u1 = up + 1.0
                    l1 = left + 1.0
                    ul = u1 if u1 < l1 else l1
                    m_match = diag if diag < ul else ul
                    d1_miss = diag + 1.0
                    m_miss = d1_miss if d1_miss < ul else ul
                    val = m_match if dsq < eps_sq else m_miss
                    row[j + 1] = val
                    diag = up
                    left = val
        else:
            for i in range(x_size):
                xi = x0[i]
                diag = row[0]
                left = 0.0
                for j in range(y_size):
                    up = row[j + 1]
                    diff = xi - y0[j]
                    dsq = diff * diff
                    if can_sq and dsq < eps_sq - eps_tol:
                        cost = 0.0
                    elif can_sq and dsq > eps_sq + eps_tol:
                        cost = 1.0
                    else:
                        cost = 0.0 if np.sqrt(dsq) < epsilon else 1.0
                    m = diag + cost
                    u1 = up + 1.0
                    l1 = left + 1.0
                    if u1 < m:
                        m = u1
                    if l1 < m:
                        m = l1
                    row[j + 1] = m
                    diag = up
                    left = m
    else:
        for i in range(x_size):
            diag = row[0]
            left = 0.0
            for j in range(y_size):
                up = row[j + 1]
                dsq = 0.0
                for k in range(dimensions):
                    diff = x[k, i] - y[k, j]
                    dsq += diff * diff
                if can_sq and dsq < eps_sq - eps_tol:
                    cost = 0.0
                elif can_sq and dsq > eps_sq + eps_tol:
                    cost = 1.0
                else:
                    cost = 0.0 if np.sqrt(dsq) < epsilon else 1.0
                m = diag + cost
                u1 = up + 1.0
                l1 = left + 1.0
                if u1 < m:
                    m = u1
                if l1 < m:
                    m = l1
                row[j + 1] = m
                diag = up
                left = m

    return row[y_size] / float(x_size if x_size > y_size else y_size)
