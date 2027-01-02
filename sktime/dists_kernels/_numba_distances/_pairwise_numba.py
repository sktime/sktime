"""Isolated parallel numba kernels for pairwise time series distances."""

__author__ = ["chrisholder", "TonyBagnall"]

import math

import numpy as np
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.dists_kernels._numba_distances._ddtw_numba import average_of_slope
from sktime.dists_kernels._numba_distances._dtw_numba import (
    _dtw_distance,
    _dtw_distance_nobound,
)
from sktime.dists_kernels._numba_distances._edr_numba import _edr_distance
from sktime.dists_kernels._numba_distances._erp_numba import (
    _erp_distance,
    _erp_distance_nobound,
)
from sktime.dists_kernels._numba_distances._euclidean_numba import (
    _numba_euclidean_distance,
)
from sktime.dists_kernels._numba_distances._lcss_numba import (
    _lcss_distance,
    _lcss_distance_nobound,
)
from sktime.dists_kernels._numba_distances._msm_numba import (
    _msm_distance,
    _msm_distance_nobound,
)
from sktime.dists_kernels._numba_distances._squared_numba import (
    _numba_squared_distance,
)
from sktime.dists_kernels._numba_distances._twe_numba import (
    _twe_distance,
    _twe_distance_nobound,
)
from sktime.dists_kernels._numba_distances._wdtw_numba import (
    _compute_weight_vector,
    _wdtw_distance,
    _wdtw_distance_nobound,
)
from sktime.utils.numba.njit import njit

if _check_soft_dependencies("numba", severity="none"):
    from numba import prange
else:

    def prange(*args):
        return range(*args)


@njit(cache=True)
def _upper_tri_idx_to_ij(idx: int, n: int):
    """Map linear upper-triangle index in [0, n*(n-1)//2) to (i, j) with i < j."""
    b = 2 * n - 1
    i = int((b - math.sqrt(float(b * b - 8 * idx))) * 0.5)
    while i > 0 and (i * (2 * n - i - 1)) // 2 > idx:
        i -= 1
    while i + 1 < n and ((i + 1) * (2 * n - i - 2)) // 2 <= idx:
        i += 1
    row_start = (i * (2 * n - i - 1)) // 2
    j = i + 1 + (idx - row_start)
    return i, j


@njit(parallel=True)
def _pairwise_callable_asymmetric(x: np.ndarray, y: np.ndarray, distance_callable):
    """Compute asymmetric pairwise distance matrix in parallel."""
    x_size = x.shape[0]
    y_size = y.shape[0]
    out = np.zeros((x_size, y_size), dtype=np.float64)
    total = x_size * y_size
    for idx in prange(total):
        i = idx // y_size
        j = idx % y_size
        out[i, j] = distance_callable(x[i], y[j])
    return out


@njit(parallel=True)
def _pairwise_callable_symmetric(x: np.ndarray, distance_callable):
    """Compute symmetric pairwise distance matrix in parallel over upper triangle."""
    x_size = x.shape[0]
    out = np.zeros((x_size, x_size), dtype=np.float64)
    for i in prange(x_size):
        out[i, i] = distance_callable(x[i], x[i])
    total = (x_size * (x_size - 1)) // 2
    for idx in prange(total):
        i, j = _upper_tri_idx_to_ij(idx, x_size)
        d = distance_callable(x[i], x[j])
        out[i, j] = d
        out[j, i] = d
    return out


@njit(parallel=True, cache=True)
def _pairwise_euclidean(x: np.ndarray, y: np.ndarray, symmetric: bool) -> np.ndarray:
    """Compute parallel pairwise Euclidean distance matrix."""
    x_size = x.shape[0]
    y_size = y.shape[0]
    out = np.zeros((x_size, y_size), dtype=np.float64)
    if symmetric:
        total = (x_size * (x_size - 1)) // 2
        for idx in prange(total):
            i, j = _upper_tri_idx_to_ij(idx, x_size)
            d = _numba_euclidean_distance(x[i], x[j])
            out[i, j] = d
            out[j, i] = d
    else:
        total = x_size * y_size
        for idx in prange(total):
            i = idx // y_size
            j = idx % y_size
            out[i, j] = _numba_euclidean_distance(x[i], y[j])
    return out


@njit(parallel=True, cache=True)
def _pairwise_squared(x: np.ndarray, y: np.ndarray, symmetric: bool) -> np.ndarray:
    """Compute parallel pairwise squared Euclidean distance matrix."""
    x_size = x.shape[0]
    y_size = y.shape[0]
    out = np.zeros((x_size, y_size), dtype=np.float64)
    if symmetric:
        total = (x_size * (x_size - 1)) // 2
        for idx in prange(total):
            i, j = _upper_tri_idx_to_ij(idx, x_size)
            d = _numba_squared_distance(x[i], x[j])
            out[i, j] = d
            out[j, i] = d
    else:
        total = x_size * y_size
        for idx in prange(total):
            i = idx // y_size
            j = idx % y_size
            out[i, j] = _numba_squared_distance(x[i], y[j])
    return out


@njit(parallel=True, cache=True)
def _pairwise_dtw(
    x: np.ndarray,
    y: np.ndarray,
    symmetric: bool,
    row_start: np.ndarray,
    row_end: np.ndarray,
    bounding_matrix: np.ndarray,
    has_holes: bool,
) -> np.ndarray:
    """Compute parallel pairwise DTW distance matrix."""
    x_size = x.shape[0]
    y_size = y.shape[0]
    out = np.zeros((x_size, y_size), dtype=np.float64)
    nobound = row_start.shape[0] == 0
    if symmetric:
        total = (x_size * (x_size - 1)) // 2
        for idx in prange(total):
            i, j = _upper_tri_idx_to_ij(idx, x_size)
            if nobound:
                d = _dtw_distance_nobound(x[i], x[j])
            else:
                d = _dtw_distance(
                    x[i], x[j], row_start, row_end, bounding_matrix, has_holes
                )
            out[i, j] = d
            out[j, i] = d
        if not nobound:
            for i in prange(x_size):
                out[i, i] = _dtw_distance(
                    x[i], x[i], row_start, row_end, bounding_matrix, has_holes
                )
    else:
        total = x_size * y_size
        for idx in prange(total):
            i = idx // y_size
            j = idx % y_size
            if nobound:
                out[i, j] = _dtw_distance_nobound(x[i], y[j])
            else:
                out[i, j] = _dtw_distance(
                    x[i], y[j], row_start, row_end, bounding_matrix, has_holes
                )
    return out


@njit(parallel=True, cache=True, fastmath=True)
def _average_of_slope_batch(x: np.ndarray) -> np.ndarray:
    """Compute average_of_slope derivative across a batch of 3D time series."""
    x_size = x.shape[0]
    dims = x.shape[1]
    t_len = x.shape[2]
    if t_len < 2:
        return np.empty((x_size, dims, 0), dtype=np.float64)
    out_len = t_len - 2
    out = np.empty((x_size, dims, out_len), dtype=np.float64)
    for n in prange(x_size):
        xn = x[n]
        on = out[n]
        for k in range(dims):
            xk = xn[k]
            ok = on[k]
            for t in range(out_len):
                ok[t] = 0.25 * xk[t + 2] + 0.5 * xk[t + 1] - 0.75 * xk[t]
    return out


@njit(parallel=True)
def _apply_derivative_batch(x: np.ndarray, compute_derivative) -> np.ndarray:
    """Apply a custom Numba derivative callable across a batch of 3D time series."""
    x_size = x.shape[0]
    d0 = compute_derivative(x[0])
    if d0.shape[1] == 0:
        return np.empty((x_size, d0.shape[0], 0), dtype=np.float64)
    out = np.empty((x_size, d0.shape[0], d0.shape[1]), dtype=np.float64)
    for i in prange(x_size):
        out[i] = compute_derivative(x[i])
    return out


@njit(parallel=True, cache=True)
def _pairwise_ddtw(
    x: np.ndarray,
    y: np.ndarray,
    symmetric: bool,
    row_start: np.ndarray,
    row_end: np.ndarray,
    bounding_matrix: np.ndarray,
    has_holes: bool,
    use_default_derivative: bool,
    compute_derivative,
) -> np.ndarray:
    """Compute parallel pairwise DDTW distance matrix with precomputed derivatives."""
    x_size = x.shape[0]
    y_size = y.shape[0]
    out = np.zeros((x_size, y_size), dtype=np.float64)
    if x_size == 0 or y_size == 0:
        return out

    deriv_fn = average_of_slope if use_default_derivative else compute_derivative
    d0 = deriv_fn(x[0])
    if d0.shape[1] == 0:
        return out
    dx = np.empty((x_size, d0.shape[0], d0.shape[1]), dtype=np.float64)
    for i in prange(x_size):
        dx[i] = deriv_fn(x[i])

    nobound = row_start.shape[0] == 0
    if symmetric:
        total = (x_size * (x_size - 1)) // 2
        for idx in prange(total):
            i, j = _upper_tri_idx_to_ij(idx, x_size)
            if nobound:
                d = _dtw_distance_nobound(dx[i], dx[j])
            else:
                d = _dtw_distance(
                    dx[i], dx[j], row_start, row_end, bounding_matrix, has_holes
                )
            out[i, j] = d
            out[j, i] = d
        if not nobound:
            for i in prange(x_size):
                out[i, i] = _dtw_distance(
                    dx[i], dx[i], row_start, row_end, bounding_matrix, has_holes
                )
    else:
        d_y0 = deriv_fn(y[0])
        if d_y0.shape[1] == 0:
            return out
        dy = np.empty((y_size, d_y0.shape[0], d_y0.shape[1]), dtype=np.float64)
        for j in prange(y_size):
            dy[j] = deriv_fn(y[j])
        total = x_size * y_size
        for idx in prange(total):
            i = idx // y_size
            j = idx % y_size
            if nobound:
                out[i, j] = _dtw_distance_nobound(dx[i], dy[j])
            else:
                out[i, j] = _dtw_distance(
                    dx[i], dy[j], row_start, row_end, bounding_matrix, has_holes
                )
    return out


@njit(parallel=True, cache=True)
def _pairwise_wdtw(
    x: np.ndarray,
    y: np.ndarray,
    symmetric: bool,
    row_start: np.ndarray,
    row_end: np.ndarray,
    bounding_matrix: np.ndarray,
    has_holes: bool,
    g: float,
) -> np.ndarray:
    """Compute parallel pairwise WDTW distance matrix with precomputed weights."""
    x_size = x.shape[0]
    y_size = y.shape[0]
    out = np.zeros((x_size, y_size), dtype=np.float64)
    if x_size == 0 or y_size == 0:
        return out

    wv_len = max(x.shape[2], y.shape[2])
    weight_vector = _compute_weight_vector(wv_len, g)

    nobound = row_start.shape[0] == 0
    if symmetric:
        total = (x_size * (x_size - 1)) // 2
        for idx in prange(total):
            i, j = _upper_tri_idx_to_ij(idx, x_size)
            if nobound:
                d = _wdtw_distance_nobound(x[i], x[j], weight_vector)
            else:
                d = _wdtw_distance(
                    x[i],
                    x[j],
                    row_start,
                    row_end,
                    bounding_matrix,
                    has_holes,
                    weight_vector,
                )
            out[i, j] = d
            out[j, i] = d
        if not nobound:
            for i in prange(x_size):
                out[i, i] = _wdtw_distance(
                    x[i],
                    x[i],
                    row_start,
                    row_end,
                    bounding_matrix,
                    has_holes,
                    weight_vector,
                )
    else:
        total = x_size * y_size
        for idx in prange(total):
            i = idx // y_size
            j = idx % y_size
            if nobound:
                out[i, j] = _wdtw_distance_nobound(x[i], y[j], weight_vector)
            else:
                out[i, j] = _wdtw_distance(
                    x[i],
                    y[j],
                    row_start,
                    row_end,
                    bounding_matrix,
                    has_holes,
                    weight_vector,
                )
    return out


@njit(parallel=True)
def _pairwise_wddtw(
    x: np.ndarray,
    y: np.ndarray,
    symmetric: bool,
    row_start: np.ndarray,
    row_end: np.ndarray,
    bounding_matrix: np.ndarray,
    has_holes: bool,
    g: float,
    use_default_derivative: bool,
    compute_derivative,
) -> np.ndarray:
    """Compute parallel pairwise WDDTW distance matrix with precomputed derivatives."""
    x_size = x.shape[0]
    y_size = y.shape[0]
    out = np.zeros((x_size, y_size), dtype=np.float64)
    if x_size == 0 or y_size == 0:
        return out

    deriv_fn = average_of_slope if use_default_derivative else compute_derivative
    d0 = deriv_fn(x[0])
    if d0.shape[1] == 0:
        return out
    dx = np.empty((x_size, d0.shape[0], d0.shape[1]), dtype=np.float64)
    for i in prange(x_size):
        dx[i] = deriv_fn(x[i])

    if symmetric:
        dy = dx
    else:
        d_y0 = deriv_fn(y[0])
        if d_y0.shape[1] == 0:
            return out
        dy = np.empty((y_size, d_y0.shape[0], d_y0.shape[1]), dtype=np.float64)
        for j in prange(y_size):
            dy[j] = deriv_fn(y[j])

    wv_len = max(dx.shape[2], dy.shape[2])
    weight_vector = _compute_weight_vector(wv_len, g)
    nobound = row_start.shape[0] == 0

    if symmetric:
        total = (x_size * (x_size - 1)) // 2
        for idx in prange(total):
            i, j = _upper_tri_idx_to_ij(idx, x_size)
            if nobound:
                d = _wdtw_distance_nobound(dx[i], dx[j], weight_vector)
            else:
                d = _wdtw_distance(
                    dx[i],
                    dx[j],
                    row_start,
                    row_end,
                    bounding_matrix,
                    has_holes,
                    weight_vector,
                )
            out[i, j] = d
            out[j, i] = d
        if not nobound:
            for i in prange(x_size):
                out[i, i] = _wdtw_distance(
                    dx[i],
                    dx[i],
                    row_start,
                    row_end,
                    bounding_matrix,
                    has_holes,
                    weight_vector,
                )
    else:
        total = x_size * y_size
        for idx in prange(total):
            i = idx // y_size
            j = idx % y_size
            if nobound:
                out[i, j] = _wdtw_distance_nobound(dx[i], dy[j], weight_vector)
            else:
                out[i, j] = _wdtw_distance(
                    dx[i],
                    dy[j],
                    row_start,
                    row_end,
                    bounding_matrix,
                    has_holes,
                    weight_vector,
                )
    return out


@njit(parallel=True, cache=True)
def _pairwise_msm(
    x: np.ndarray,
    y: np.ndarray,
    symmetric: bool,
    row_start: np.ndarray,
    row_end: np.ndarray,
    bounding_matrix: np.ndarray,
    has_holes: bool,
    c: float,
) -> np.ndarray:
    """Compute parallel pairwise MSM distance matrix."""
    x_size = x.shape[0]
    y_size = y.shape[0]
    out = np.zeros((x_size, y_size), dtype=np.float64)
    nobound = row_start.shape[0] == 0
    if symmetric:
        total = (x_size * (x_size - 1)) // 2
        for idx in prange(total):
            i, j = _upper_tri_idx_to_ij(idx, x_size)
            if nobound:
                d = _msm_distance_nobound(x[i], x[j], c)
            else:
                d = _msm_distance(
                    x[i], x[j], row_start, row_end, bounding_matrix, has_holes, c
                )
            out[i, j] = d
            out[j, i] = d
    else:
        total = x_size * y_size
        for idx in prange(total):
            i = idx // y_size
            j = idx % y_size
            if nobound:
                out[i, j] = _msm_distance_nobound(x[i], y[j], c)
            else:
                out[i, j] = _msm_distance(
                    x[i], y[j], row_start, row_end, bounding_matrix, has_holes, c
                )
    return out


@njit(parallel=True, cache=True)
def _pairwise_edr(
    x: np.ndarray,
    y: np.ndarray,
    symmetric: bool,
    row_start: np.ndarray,
    row_end: np.ndarray,
    bounding_matrix: np.ndarray,
    has_holes: bool,
    epsilon: float,
    use_default_eps: bool,
) -> np.ndarray:
    """Compute parallel pairwise EDR distance matrix with precomputed instance stds."""
    x_size = x.shape[0]
    y_size = y.shape[0]
    out = np.zeros((x_size, y_size), dtype=np.float64)
    if x_size == 0 or y_size == 0:
        return out

    if use_default_eps:
        std_x = np.empty(x_size, dtype=np.float64)
        for i in prange(x_size):
            std_x[i] = np.std(x[i])
        if symmetric:
            total = (x_size * (x_size - 1)) // 2
            for idx in prange(total):
                i, j = _upper_tri_idx_to_ij(idx, x_size)
                eps = (std_x[i] if std_x[i] > std_x[j] else std_x[j]) / 4.0
                d = _edr_distance(
                    x[i], x[j], row_start, row_end, bounding_matrix, has_holes, eps
                )
                out[i, j] = d
                out[j, i] = d
        else:
            std_y = np.empty(y_size, dtype=np.float64)
            for j in prange(y_size):
                std_y[j] = np.std(y[j])
            total = x_size * y_size
            for idx in prange(total):
                i = idx // y_size
                j = idx % y_size
                eps = (std_x[i] if std_x[i] > std_y[j] else std_y[j]) / 4.0
                out[i, j] = _edr_distance(
                    x[i], y[j], row_start, row_end, bounding_matrix, has_holes, eps
                )
    else:
        if symmetric:
            total = (x_size * (x_size - 1)) // 2
            for idx in prange(total):
                i, j = _upper_tri_idx_to_ij(idx, x_size)
                d = _edr_distance(
                    x[i], x[j], row_start, row_end, bounding_matrix, has_holes, epsilon
                )
                out[i, j] = d
                out[j, i] = d
        else:
            total = x_size * y_size
            for idx in prange(total):
                i = idx // y_size
                j = idx % y_size
                out[i, j] = _edr_distance(
                    x[i], y[j], row_start, row_end, bounding_matrix, has_holes, epsilon
                )
    return out


@njit(parallel=True, cache=True)
def _pairwise_lcss(
    x: np.ndarray,
    y: np.ndarray,
    symmetric: bool,
    row_start: np.ndarray,
    row_end: np.ndarray,
    bounding_matrix: np.ndarray,
    has_holes: bool,
    epsilon: float,
) -> np.ndarray:
    """Compute parallel pairwise LCSS distance matrix."""
    x_size = x.shape[0]
    y_size = y.shape[0]
    out = np.zeros((x_size, y_size), dtype=np.float64)
    nobound = row_start.shape[0] == 0
    if symmetric:
        for i in prange(x_size):
            if nobound:
                out[i, i] = _lcss_distance_nobound(x[i], x[i], epsilon)
            else:
                out[i, i] = _lcss_distance(
                    x[i], x[i], row_start, row_end, bounding_matrix, has_holes, epsilon
                )
        total = (x_size * (x_size - 1)) // 2
        for idx in prange(total):
            i, j = _upper_tri_idx_to_ij(idx, x_size)
            if nobound:
                d = _lcss_distance_nobound(x[i], x[j], epsilon)
            else:
                d = _lcss_distance(
                    x[i], x[j], row_start, row_end, bounding_matrix, has_holes, epsilon
                )
            out[i, j] = d
            out[j, i] = d
    else:
        total = x_size * y_size
        for idx in prange(total):
            i = idx // y_size
            j = idx % y_size
            if nobound:
                out[i, j] = _lcss_distance_nobound(x[i], y[j], epsilon)
            else:
                out[i, j] = _lcss_distance(
                    x[i], y[j], row_start, row_end, bounding_matrix, has_holes, epsilon
                )
    return out


@njit(parallel=True, cache=True)
def _pairwise_erp(
    x: np.ndarray,
    y: np.ndarray,
    symmetric: bool,
    row_start: np.ndarray,
    row_end: np.ndarray,
    bounding_matrix: np.ndarray,
    has_holes: bool,
    g: float,
) -> np.ndarray:
    """Compute parallel pairwise ERP distance matrix."""
    x_size = x.shape[0]
    y_size = y.shape[0]
    out = np.zeros((x_size, y_size), dtype=np.float64)
    nobound = row_start.shape[0] == 0
    if symmetric:
        total = (x_size * (x_size - 1)) // 2
        for idx in prange(total):
            i, j = _upper_tri_idx_to_ij(idx, x_size)
            if nobound:
                d = _erp_distance_nobound(x[i], x[j], g)
            else:
                d = _erp_distance(
                    x[i], x[j], row_start, row_end, bounding_matrix, has_holes, g
                )
            out[i, j] = d
            out[j, i] = d
    else:
        total = x_size * y_size
        for idx in prange(total):
            i = idx // y_size
            j = idx % y_size
            if nobound:
                out[i, j] = _erp_distance_nobound(x[i], y[j], g)
            else:
                out[i, j] = _erp_distance(
                    x[i], y[j], row_start, row_end, bounding_matrix, has_holes, g
                )
    return out


@njit(parallel=True, cache=True)
def _pairwise_twe(
    x: np.ndarray,
    y: np.ndarray,
    symmetric: bool,
    row_start: np.ndarray,
    row_end: np.ndarray,
    bounding_matrix: np.ndarray,
    has_holes: bool,
    lmbda: float,
    nu: float,
    p: int,
) -> np.ndarray:
    """Compute parallel pairwise TWE distance matrix."""
    x_size = x.shape[0]
    y_size = y.shape[0]
    out = np.zeros((x_size, y_size), dtype=np.float64)
    nobound = row_start.shape[0] == 0
    if symmetric:
        for i in prange(x_size):
            if nobound:
                out[i, i] = _twe_distance_nobound(x[i], x[i], lmbda, nu, p)
            else:
                out[i, i] = _twe_distance(
                    x[i],
                    x[i],
                    row_start,
                    row_end,
                    bounding_matrix,
                    has_holes,
                    lmbda,
                    nu,
                    p,
                )
        total = (x_size * (x_size - 1)) // 2
        for idx in prange(total):
            i, j = _upper_tri_idx_to_ij(idx, x_size)
            if nobound:
                d = _twe_distance_nobound(x[i], x[j], lmbda, nu, p)
            else:
                d = _twe_distance(
                    x[i],
                    x[j],
                    row_start,
                    row_end,
                    bounding_matrix,
                    has_holes,
                    lmbda,
                    nu,
                    p,
                )
            out[i, j] = d
            out[j, i] = d
    else:
        total = x_size * y_size
        for idx in prange(total):
            i = idx // y_size
            j = idx % y_size
            if nobound:
                out[i, j] = _twe_distance_nobound(x[i], y[j], lmbda, nu, p)
            else:
                out[i, j] = _twe_distance(
                    x[i],
                    y[j],
                    row_start,
                    row_end,
                    bounding_matrix,
                    has_holes,
                    lmbda,
                    nu,
                    p,
                )
    return out
