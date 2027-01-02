"""Isolated numba imports for _twe."""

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
def pad_ts(x: np.ndarray) -> np.ndarray:
    """Pad the time with a 0.0 at the start.

    Parameters
    ----------
    x: np.ndarray (of shape (d, m))
        A time series.

    Returns
    -------
    np.ndarray
        A padded time series of shape (d, m + 1)
    """
    padded_x = np.zeros((x.shape[0], x.shape[1] + 1))
    zero_arr = np.array([0.0])
    for i in range(x.shape[0]):
        padded_x[i, :] = np.concatenate((zero_arr, x[i, :]))
    return padded_x


@njit(cache=True)
def _twe_cost_matrix(
    x: np.ndarray,
    y: np.ndarray,
    bounding_matrix: np.ndarray,
    lmbda: float,
    nu: float,
    p: int,
) -> np.ndarray:
    """Twe distance compiled to no_python.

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
    lmbda: float
        A constant penalty that punishes the editing efforts. Must be >= 1.0.
    nu: float
        A non-negative constant which characterizes the stiffness of the elastic
        TWE measure. Must be > 0.
    p: int
        Order of the p-norm for local cost.

    Returns
    -------
    cost_matrix: np.ndarray (of shape (n, m) where n is the len(x) and m is len(y))
        The dtw cost matrix.
    """
    x = pad_ts(x)
    y = pad_ts(y)
    x_size = x.shape[1]
    y_size = y.shape[1]
    dimensions = x.shape[0]

    cost_matrix = np.zeros((x_size, y_size))
    cost_matrix[0, 1:] = np.inf
    cost_matrix[1:, 0] = np.inf

    delete_addition = nu + lmbda

    for i in range(1, x_size):
        for j in range(1, y_size):
            if np.isfinite(bounding_matrix[i, j]):
                # Deletion in x
                # Euclidean distance to x[:, i - 1] and y[:, i]
                deletion_x_euclid_dist = 0
                for k in range(dimensions):
                    deletion_x_euclid_dist += (x[k][i - 1] - y[k][i]) ** 2
                deletion_x_euclid_dist = np.sqrt(deletion_x_euclid_dist)

                del_x = cost_matrix[i - 1, j] + deletion_x_euclid_dist + delete_addition

                # Deletion in y
                # Euclidean distance to x[:, j - 1] and y[:, j]
                deletion_y_euclid_dist = 0
                for k in range(dimensions):
                    deletion_y_euclid_dist += (x[k][j - 1] - y[k][j]) ** 2
                deletion_y_euclid_dist = np.sqrt(deletion_y_euclid_dist)

                del_y = cost_matrix[i, j - 1] + deletion_y_euclid_dist + delete_addition

                # Keep data points in both time series
                # Euclidean distance to x[:, i] and y[:, j]
                match_same_euclid_dist = 0
                for k in range(dimensions):
                    match_same_euclid_dist += (x[k][i] - y[k][j]) ** 2
                match_same_euclid_dist = np.sqrt(match_same_euclid_dist)

                # Euclidean distance to x[:, i - 1] and y[:, j - 1]
                match_previous_euclid_dist = 0
                for k in range(dimensions):
                    match_previous_euclid_dist += (x[k][i - 1] - y[k][j - 1]) ** 2
                match_previous_euclid_dist = np.sqrt(match_previous_euclid_dist)

                match = (
                    cost_matrix[i - 1, j - 1]
                    + match_same_euclid_dist
                    + match_previous_euclid_dist
                    + (nu * (2 * abs(i - j)))
                )

                # Choose the operation with the minimal cost and update DP Matrix
                cost_matrix[i, j] = min(del_x, del_y, match)
    return cost_matrix


@njit(cache=True)
def _twe_distance(
    x: np.ndarray,
    y: np.ndarray,
    row_start: np.ndarray,
    row_end: np.ndarray,
    bounding_matrix: np.ndarray,
    has_holes: bool,
    lmbda: float,
    nu: float,
    p: int,
) -> float:
    """Compute scalar TWE distance using an O(m) rolling row without pad_ts copies."""
    dimensions = x.shape[0]
    x_orig = x.shape[1]
    y_orig = y.shape[1]
    x_size = x_orig + 1
    y_size = y_orig + 1

    row = np.full(y_size, np.inf, dtype=np.float64)
    row[0] = 0.0
    delete_addition = nu + lmbda
    two_nu = 2.0 * nu
    use_bounds = row_start.shape[0] > 0
    bm_rows = row_start.shape[0]

    if dimensions == 1:
        x0 = x[0]
        y0 = y[0]
        if not use_bounds:
            for i in range(1, x_size):
                xi = x0[i - 1]
                xim1 = 0.0 if i == 1 else x0[i - 2]
                y_for_del_x = y0[i - 1] if i - 1 < y_orig else 0.0
                del_x_d = abs(xim1 - y_for_del_x)
                diag = row[0]
                row[0] = np.inf
                left = np.inf
                for j in range(1, y_size):
                    up = row[j]
                    yj = y0[j - 1]
                    yjm1 = 0.0 if j == 1 else y0[j - 2]
                    x_for_del_y = (
                        0.0 if j == 1 else (x0[j - 2] if j - 2 < x_orig else 0.0)
                    )
                    del_y_d = abs(x_for_del_y - yj)
                    del_x = up + del_x_d + delete_addition
                    del_y = left + del_y_d + delete_addition
                    diff_ij = i - j
                    if diff_ij < 0:
                        diff_ij = -diff_ij
                    match = diag + abs(xi - yj) + abs(xim1 - yjm1) + (two_nu * diff_ij)
                    m = del_x if del_x < del_y else del_y
                    if match < m:
                        m = match
                    row[j] = m
                    diag = up
                    left = m
        elif not has_holes:
            row[1:] = 0.0
            prev_j0 = 1
            prev_j1 = y_size
            for i in range(1, x_size):
                xi = x0[i - 1]
                xim1 = 0.0 if i == 1 else x0[i - 2]
                y_for_del_x = y0[i - 1] if i - 1 < y_orig else 0.0
                del_x_d = abs(xim1 - y_for_del_x)
                if i < bm_rows:
                    j0 = row_start[i]
                    if j0 < 1:
                        j0 = 1
                    j1 = row_end[i] if row_end[i] <= y_size else y_size
                else:
                    j0 = 1
                    j1 = y_size
                if j0 >= j1:
                    for c_idx in range(prev_j0, prev_j1):
                        row[c_idx] = 0.0
                    row[0] = np.inf
                    prev_j0 = j0
                    prev_j1 = j1
                    continue
                diag = row[j0 - 1]
                row[0] = np.inf
                if j0 > prev_j0:
                    for c_idx in range(prev_j0, j0):
                        row[c_idx] = 0.0
                if j1 < prev_j1:
                    for c_idx in range(j1, prev_j1):
                        row[c_idx] = 0.0
                left = np.inf if j0 == 1 else 0.0
                for j in range(j0, j1):
                    up = np.inf if i == 1 else row[j]
                    yj = y0[j - 1]
                    yjm1 = 0.0 if j == 1 else y0[j - 2]
                    x_for_del_y = (
                        0.0 if j == 1 else (x0[j - 2] if j - 2 < x_orig else 0.0)
                    )
                    del_y_d = abs(x_for_del_y - yj)
                    del_x = up + del_x_d + delete_addition
                    del_y = left + del_y_d + delete_addition
                    diff_ij = i - j
                    if diff_ij < 0:
                        diff_ij = -diff_ij
                    match = diag + abs(xi - yj) + abs(xim1 - yjm1) + (two_nu * diff_ij)
                    m = del_x if del_x < del_y else del_y
                    if match < m:
                        m = match
                    row[j] = m
                    diag = up
                    left = m
                prev_j0 = j0
                prev_j1 = j1
        else:
            for i in range(1, x_size):
                xi = x0[i - 1]
                xim1 = 0.0 if i == 1 else x0[i - 2]
                y_for_del_x = y0[i - 1] if i - 1 < y_orig else 0.0
                del_x_d = abs(xim1 - y_for_del_x)
                if i < bm_rows:
                    j0 = row_start[i]
                    if j0 < 1:
                        j0 = 1
                    j1 = row_end[i] if row_end[i] <= y_size else y_size
                else:
                    j0 = 1
                    j1 = y_size
                if j0 >= j1:
                    row[0] = np.inf
                    row[1:] = 0.0
                    continue
                prev_up = row[j0 - 1]
                if j0 > 1:
                    for c_idx in range(1, j0):
                        row[c_idx] = 0.0
                row[0] = np.inf
                if j1 < y_size:
                    for c_idx in range(j1, y_size):
                        row[c_idx] = 0.0
                left = np.inf if j0 == 1 else 0.0
                for j in range(j0, j1):
                    up = np.inf if i == 1 else row[j]
                    if np.isfinite(bounding_matrix[i, j]):
                        yj = y0[j - 1]
                        yjm1 = 0.0 if j == 1 else y0[j - 2]
                        x_for_del_y = (
                            0.0 if j == 1 else (x0[j - 2] if j - 2 < x_orig else 0.0)
                        )
                        del_y_d = abs(x_for_del_y - yj)
                        del_x = up + del_x_d + delete_addition
                        del_y = left + del_y_d + delete_addition
                        diff_ij = i - j
                        if diff_ij < 0:
                            diff_ij = -diff_ij
                        match = (
                            prev_up
                            + abs(xi - yj)
                            + abs(xim1 - yjm1)
                            + (two_nu * diff_ij)
                        )
                        m = del_x if del_x < del_y else del_y
                        if match < m:
                            m = match
                        row[j] = m
                        left = m
                    else:
                        row[j] = 0.0
                        left = np.inf if j == 1 else 0.0
                    prev_up = up
    else:
        if not use_bounds:
            for i in range(1, x_size):
                diag = row[0]
                row[0] = np.inf
                left = np.inf
                for j in range(1, y_size):
                    up = row[j]
                    del_x_sq = 0.0
                    del_y_sq = 0.0
                    same_sq = 0.0
                    prev_sq = 0.0
                    for k in range(dimensions):
                        xi = x[k, i - 1]
                        xim1 = 0.0 if i == 1 else x[k, i - 2]
                        yj = y[k, j - 1]
                        yjm1 = 0.0 if j == 1 else y[k, j - 2]
                        ydx = y[k, i - 1] if i - 1 < y_orig else 0.0
                        xdy = 0.0 if j == 1 else x[k, j - 2]
                        d = xim1 - ydx
                        del_x_sq += d * d
                        d = xdy - yj
                        del_y_sq += d * d
                        d = xi - yj
                        same_sq += d * d
                        d = xim1 - yjm1
                        prev_sq += d * d
                    del_x = up + np.sqrt(del_x_sq) + delete_addition
                    del_y = left + np.sqrt(del_y_sq) + delete_addition
                    diff_ij = i - j
                    if diff_ij < 0:
                        diff_ij = -diff_ij
                    match = (
                        diag + np.sqrt(same_sq) + np.sqrt(prev_sq) + (two_nu * diff_ij)
                    )
                    m = del_x if del_x < del_y else del_y
                    if match < m:
                        m = match
                    row[j] = m
                    diag = up
                    left = m
        elif not has_holes:
            row[1:] = 0.0
            prev_j0 = 1
            prev_j1 = y_size
            for i in range(1, x_size):
                if i < bm_rows:
                    j0 = row_start[i]
                    if j0 < 1:
                        j0 = 1
                    j1 = row_end[i] if row_end[i] <= y_size else y_size
                else:
                    j0 = 1
                    j1 = y_size
                if j0 >= j1:
                    for c_idx in range(prev_j0, prev_j1):
                        row[c_idx] = 0.0
                    row[0] = np.inf
                    prev_j0 = j0
                    prev_j1 = j1
                    continue
                diag = row[j0 - 1]
                row[0] = np.inf
                if j0 > prev_j0:
                    for c_idx in range(prev_j0, j0):
                        row[c_idx] = 0.0
                if j1 < prev_j1:
                    for c_idx in range(j1, prev_j1):
                        row[c_idx] = 0.0
                left = np.inf if j0 == 1 else 0.0
                for j in range(j0, j1):
                    up = np.inf if i == 1 else row[j]
                    del_x_sq = 0.0
                    del_y_sq = 0.0
                    same_sq = 0.0
                    prev_sq = 0.0
                    for k in range(dimensions):
                        xi = x[k, i - 1]
                        xim1 = 0.0 if i == 1 else x[k, i - 2]
                        yj = y[k, j - 1]
                        yjm1 = 0.0 if j == 1 else y[k, j - 2]
                        ydx = y[k, i - 1] if i - 1 < y_orig else 0.0
                        xdy = 0.0 if j == 1 else x[k, j - 2]
                        d = xim1 - ydx
                        del_x_sq += d * d
                        d = xdy - yj
                        del_y_sq += d * d
                        d = xi - yj
                        same_sq += d * d
                        d = xim1 - yjm1
                        prev_sq += d * d
                    del_x = up + np.sqrt(del_x_sq) + delete_addition
                    del_y = left + np.sqrt(del_y_sq) + delete_addition
                    diff_ij = i - j
                    if diff_ij < 0:
                        diff_ij = -diff_ij
                    match = (
                        diag + np.sqrt(same_sq) + np.sqrt(prev_sq) + (two_nu * diff_ij)
                    )
                    m = del_x if del_x < del_y else del_y
                    if match < m:
                        m = match
                    row[j] = m
                    diag = up
                    left = m
                prev_j0 = j0
                prev_j1 = j1
        else:
            for i in range(1, x_size):
                if i < bm_rows:
                    j0 = row_start[i]
                    if j0 < 1:
                        j0 = 1
                    j1 = row_end[i] if row_end[i] <= y_size else y_size
                else:
                    j0 = 1
                    j1 = y_size
                if j0 >= j1:
                    row[0] = np.inf
                    row[1:] = 0.0
                    continue
                prev_up = row[j0 - 1]
                if j0 > 1:
                    for c_idx in range(1, j0):
                        row[c_idx] = 0.0
                row[0] = np.inf
                if j1 < y_size:
                    for c_idx in range(j1, y_size):
                        row[c_idx] = 0.0
                left = np.inf if j0 == 1 else 0.0
                for j in range(j0, j1):
                    up = np.inf if i == 1 else row[j]
                    if np.isfinite(bounding_matrix[i, j]):
                        del_x_sq = 0.0
                        del_y_sq = 0.0
                        same_sq = 0.0
                        prev_sq = 0.0
                        for k in range(dimensions):
                            xi = x[k, i - 1]
                            xim1 = 0.0 if i == 1 else x[k, i - 2]
                            yj = y[k, j - 1]
                            yjm1 = 0.0 if j == 1 else y[k, j - 2]
                            ydx = y[k, i - 1] if i - 1 < y_orig else 0.0
                            xdy = 0.0 if j == 1 else x[k, j - 2]
                            d = xim1 - ydx
                            del_x_sq += d * d
                            d = xdy - yj
                            del_y_sq += d * d
                            d = xi - yj
                            same_sq += d * d
                            d = xim1 - yjm1
                            prev_sq += d * d
                        del_x = up + np.sqrt(del_x_sq) + delete_addition
                        del_y = left + np.sqrt(del_y_sq) + delete_addition
                        diff_ij = i - j
                        if diff_ij < 0:
                            diff_ij = -diff_ij
                        match = (
                            prev_up
                            + np.sqrt(same_sq)
                            + np.sqrt(prev_sq)
                            + (two_nu * diff_ij)
                        )
                        m = del_x if del_x < del_y else del_y
                        if match < m:
                            m = match
                        row[j] = m
                        left = m
                    else:
                        row[j] = 0.0
                        left = np.inf if j == 1 else 0.0
                    prev_up = up

    return row[y_size - 1]


@njit(cache=True)
def _twe_distance_nobound(
    x: np.ndarray, y: np.ndarray, lmbda: float, nu: float, p: int
) -> float:
    """Compute scalar unbounded TWE distance with zero bounding/pad setup overhead."""
    dimensions = x.shape[0]
    x_orig = x.shape[1]
    y_orig = y.shape[1]
    x_size = x_orig + 1
    y_size = y_orig + 1

    row = np.full(y_size, np.inf, dtype=np.float64)
    row[0] = 0.0
    delete_addition = nu + lmbda
    two_nu = 2.0 * nu

    if dimensions == 1:
        x0 = x[0]
        y0 = y[0]
        for i in range(1, x_size):
            xi = x0[i - 1]
            xim1 = 0.0 if i == 1 else x0[i - 2]
            y_for_del_x = y0[i - 1] if i - 1 < y_orig else 0.0
            del_x_d = abs(xim1 - y_for_del_x)
            diag = row[0]
            row[0] = np.inf
            left = np.inf
            for j in range(1, y_size):
                up = row[j]
                yj = y0[j - 1]
                yjm1 = 0.0 if j == 1 else y0[j - 2]
                x_for_del_y = 0.0 if j == 1 else (x0[j - 2] if j - 2 < x_orig else 0.0)
                del_y_d = abs(x_for_del_y - yj)
                del_x = up + del_x_d + delete_addition
                del_y = left + del_y_d + delete_addition
                diff_ij = i - j
                if diff_ij < 0:
                    diff_ij = -diff_ij
                match = diag + abs(xi - yj) + abs(xim1 - yjm1) + (two_nu * diff_ij)
                m = del_x if del_x < del_y else del_y
                if match < m:
                    m = match
                row[j] = m
                diag = up
                left = m
    else:
        for i in range(1, x_size):
            diag = row[0]
            row[0] = np.inf
            left = np.inf
            for j in range(1, y_size):
                up = row[j]
                del_x_sq = 0.0
                del_y_sq = 0.0
                same_sq = 0.0
                prev_sq = 0.0
                for k in range(dimensions):
                    xi = x[k, i - 1]
                    xim1 = 0.0 if i == 1 else x[k, i - 2]
                    yj = y[k, j - 1]
                    yjm1 = 0.0 if j == 1 else y[k, j - 2]
                    ydx = y[k, i - 1] if i - 1 < y_orig else 0.0
                    xdy = 0.0 if j == 1 else x[k, j - 2]
                    d = xim1 - ydx
                    del_x_sq += d * d
                    d = xdy - yj
                    del_y_sq += d * d
                    d = xi - yj
                    same_sq += d * d
                    d = xim1 - yjm1
                    prev_sq += d * d
                del_x = up + np.sqrt(del_x_sq) + delete_addition
                del_y = left + np.sqrt(del_y_sq) + delete_addition
                diff_ij = i - j
                if diff_ij < 0:
                    diff_ij = -diff_ij
                match = diag + np.sqrt(same_sq) + np.sqrt(prev_sq) + (two_nu * diff_ij)
                m = del_x if del_x < del_y else del_y
                if match < m:
                    m = match
                row[j] = m
                diag = up
                left = m

    return row[y_size - 1]
