"""Isolated numba imports for _msm."""

__author__ = ["chrisholder", "jlines", "TonyBagnall"]

import warnings

import numpy as np
from skbase.utils.dependencies import _check_soft_dependencies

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
def _cost_matrix(
    x: np.ndarray,
    y: np.ndarray,
    bounding_matrix: np.ndarray,
    c: float,
) -> np.ndarray:
    """MSM distance compiled to no_python.

    Series should be shape (1, m), where m the series (m is currently univariate only).
    length.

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
        Msm cost matrix between x and y.
    """
    x_size = x.shape[1]
    y_size = y.shape[1]
    cost_matrix = np.zeros((x_size, y_size))
    x0 = x[0, 0]
    y0 = y[0, 0]
    cost_matrix[0, 0] = x0 - y0 if x0 > y0 else y0 - x0
    for i in range(1, x_size):
        xi = x[0, i]
        xp = x[0, i - 1]
        if (y0 <= xi <= xp) or (y0 >= xi >= xp):
            cost = c
        else:
            a = abs(xi - y0)
            b = abs(xi - xp)
            cost = c + (a if a < b else b)
        cost_matrix[i, 0] = cost_matrix[i - 1, 0] + cost
    for j in range(1, y_size):
        yj = y[0, j]
        yp = y[0, j - 1]
        if (x0 <= yj <= yp) or (x0 >= yj >= yp):
            cost = c
        else:
            a = abs(yj - x0)
            b = abs(yj - yp)
            cost = c + (a if a < b else b)
        cost_matrix[0, j] = cost_matrix[0, j - 1] + cost

    for i in range(1, x_size):
        xi = x[0, i]
        xp = x[0, i - 1]
        for j in range(1, y_size):
            if np.isfinite(bounding_matrix[i, j]):
                yj = y[0, j]
                yp = y[0, j - 1]
                d1 = cost_matrix[i - 1, j - 1] + abs(xi - yj)
                dx1 = xi - yj
                dx2 = xi - xp
                dm2 = abs(dx1)
                b2 = abs(dx2)
                if b2 < dm2:
                    dm2 = b2
                c2 = c if (dx1 * dx2 <= 0.0) else (c + dm2)
                d2 = cost_matrix[i - 1, j] + c2
                dy1 = yj - xi
                dy2 = yj - yp
                dm3 = abs(dy1)
                b3 = abs(dy2)
                if b3 < dm3:
                    dm3 = b3
                c3 = c if (dy1 * dy2 <= 0.0) else (c + dm3)
                d3 = cost_matrix[i, j - 1] + c3
                m = d1 if d1 < d2 else d2
                cost_matrix[i, j] = d3 if d3 < m else m

    return cost_matrix


@njit(cache=True)
def _msm_distance(
    x: np.ndarray,
    y: np.ndarray,
    row_start: np.ndarray,
    row_end: np.ndarray,
    bounding_matrix: np.ndarray,
    has_holes: bool,
    c: float,
) -> float:
    """Compute scalar MSM distance using an O(m) L1-resident rolling row buffer."""
    x_size = x.shape[1]
    y_size = y.shape[1]
    x0 = x[0, 0]
    y0 = y[0, 0]
    row = np.zeros(y_size, dtype=np.float64)
    row[0] = x0 - y0 if x0 > y0 else y0 - x0

    for j in range(1, y_size):
        yj = y[0, j]
        yp = y[0, j - 1]
        if (x0 <= yj <= yp) or (x0 >= yj >= yp):
            cost = c
        else:
            a = abs(yj - x0)
            b = abs(yj - yp)
            cost = c + (a if a < b else b)
        row[j] = row[j - 1] + cost

    col0 = row[0]
    use_bounds = row_start.shape[0] > 0
    y_row = y[0]
    x_row = x[0]
    prev_j0 = 1
    prev_j1 = y_size
    for i in range(1, x_size):
        xi = x_row[i]
        xp = x_row[i - 1]
        dx0 = xi - y0
        dxp = xi - xp
        dm0 = abs(dx0)
        bp0 = abs(dxp)
        if bp0 < dm0:
            dm0 = bp0
        c_col = c if (dx0 * dxp <= 0.0) else (c + dm0)
        col0 = col0 + c_col
        if not use_bounds:
            diag = col0 - c_col
            row[0] = col0
            left = col0
            for j in range(1, y_size):
                yj = y_row[j]
                yp = y_row[j - 1]
                up = row[j]
                dx1 = xi - yj
                d1 = diag + abs(dx1)
                dx2 = xi - xp
                dm2 = abs(dx1)
                b2 = abs(dx2)
                if b2 < dm2:
                    dm2 = b2
                d2 = up + (c if (dx1 * dx2 <= 0.0) else (c + dm2))
                dy1 = yj - xi
                dy2 = yj - yp
                dm3 = abs(dy1)
                b3 = abs(dy2)
                if b3 < dm3:
                    dm3 = b3
                d3 = left + (c if (dy1 * dy2 <= 0.0) else (c + dm3))
                m = d1 if d1 < d2 else d2
                if d3 < m:
                    m = d3
                row[j] = m
                diag = up
                left = m
        elif not has_holes:
            j0 = row_start[i]
            if j0 < 1:
                j0 = 1
            j1 = row_end[i] if row_end[i] <= y_size else y_size
            if j0 >= j1:
                for c_idx in range(prev_j0, prev_j1):
                    row[c_idx] = 0.0
                row[0] = col0
                prev_j0 = j0
                prev_j1 = j1
                continue
            diag = row[j0 - 1]
            if j0 > prev_j0:
                for c_idx in range(prev_j0, j0):
                    row[c_idx] = 0.0
            if j1 < prev_j1:
                for c_idx in range(j1, prev_j1):
                    row[c_idx] = 0.0
            row[0] = col0
            left = col0 if j0 == 1 else 0.0
            for j in range(j0, j1):
                yj = y_row[j]
                yp = y_row[j - 1]
                up = row[j]
                dx1 = xi - yj
                d1 = diag + abs(dx1)
                dx2 = xi - xp
                dm2 = abs(dx1)
                b2 = abs(dx2)
                if b2 < dm2:
                    dm2 = b2
                d2 = up + (c if (dx1 * dx2 <= 0.0) else (c + dm2))
                dy1 = yj - xi
                dy2 = yj - yp
                dm3 = abs(dy1)
                b3 = abs(dy2)
                if b3 < dm3:
                    dm3 = b3
                d3 = left + (c if (dy1 * dy2 <= 0.0) else (c + dm3))
                m = d1 if d1 < d2 else d2
                if d3 < m:
                    m = d3
                row[j] = m
                diag = up
                left = m
            prev_j0 = j0
            prev_j1 = j1
        else:
            j0 = row_start[i]
            if j0 < 1:
                j0 = 1
            j1 = row_end[i] if row_end[i] <= y_size else y_size
            if j0 >= j1:
                for c_idx in range(prev_j0, prev_j1):
                    row[c_idx] = 0.0
                row[0] = col0
                prev_j0 = j0
                prev_j1 = j1
                continue
            prev_up = row[j0 - 1]
            if j0 > prev_j0:
                for c_idx in range(prev_j0, j0):
                    row[c_idx] = 0.0
            if j1 < prev_j1:
                for c_idx in range(j1, prev_j1):
                    row[c_idx] = 0.0
            row[0] = col0
            left = col0 if j0 == 1 else 0.0
            for j in range(j0, j1):
                up = row[j]
                if np.isfinite(bounding_matrix[i, j]):
                    yj = y_row[j]
                    yp = y_row[j - 1]
                    dx1 = xi - yj
                    d1 = prev_up + abs(dx1)
                    dx2 = xi - xp
                    dm2 = abs(dx1)
                    b2 = abs(dx2)
                    if b2 < dm2:
                        dm2 = b2
                    d2 = up + (c if (dx1 * dx2 <= 0.0) else (c + dm2))
                    dy1 = yj - xi
                    dy2 = yj - yp
                    dm3 = abs(dy1)
                    b3 = abs(dy2)
                    if b3 < dm3:
                        dm3 = b3
                    d3 = left + (c if (dy1 * dy2 <= 0.0) else (c + dm3))
                    m = d1 if d1 < d2 else d2
                    if d3 < m:
                        m = d3
                    row[j] = m
                    left = m
                else:
                    row[j] = 0.0
                    left = 0.0
                prev_up = up
            prev_j0 = j0
            prev_j1 = j1

    return row[y_size - 1]


@njit(cache=True)
def _msm_distance_nobound(x: np.ndarray, y: np.ndarray, c: float) -> float:
    """Compute scalar unbounded MSM distance with zero bounding setup overhead."""
    x_size = x.shape[1]
    y_size = y.shape[1]
    x_row = x[0]
    y_row = y[0]
    x0 = x_row[0]
    y0 = y_row[0]

    row = np.zeros(y_size, dtype=np.float64)
    row[0] = x0 - y0 if x0 > y0 else y0 - x0
    for j in range(1, y_size):
        yj = y_row[j]
        yp = y_row[j - 1]
        dy1 = yj - x0
        dy2 = yj - yp
        dm = abs(dy1)
        b = abs(dy2)
        if b < dm:
            dm = b
        cost = c if (dy1 * dy2 <= 0.0) else (c + dm)
        row[j] = row[j - 1] + cost

    col0 = row[0]
    for i in range(1, x_size):
        xi = x_row[i]
        xp = x_row[i - 1]
        dx0 = xi - y0
        dxp = xi - xp
        dm0 = abs(dx0)
        bp0 = abs(dxp)
        if bp0 < dm0:
            dm0 = bp0
        c_col = c if (dx0 * dxp <= 0.0) else (c + dm0)
        diag = col0
        col0 = col0 + c_col
        row[0] = col0
        left = col0
        for j in range(1, y_size):
            yj = y_row[j]
            yp = y_row[j - 1]
            up = row[j]
            dx1 = xi - yj
            d1 = diag + abs(dx1)
            dx2 = xi - xp
            dm2 = abs(dx1)
            b2 = abs(dx2)
            if b2 < dm2:
                dm2 = b2
            d2 = up + (c if (dx1 * dx2 <= 0.0) else (c + dm2))
            dy1 = yj - xi
            dy2 = yj - yp
            dm3 = abs(dy1)
            b3 = abs(dy2)
            if b3 < dm3:
                dm3 = b3
            d3 = left + (c if (dy1 * dy2 <= 0.0) else (c + dm3))
            m = d1 if d1 < d2 else d2
            if d3 < m:
                m = d3
            row[j] = m
            diag = up
            left = m

    return row[y_size - 1]
