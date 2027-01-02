__author__ = ["chrisholder", "TonyBagnall"]

from typing import Any

import numpy as np

from sktime.dists_kernels._numba_distances.base import (
    DistanceAlignmentPathCallable,
    DistanceCallable,
    NumbaDistance,
)


class _WddtwDistance(NumbaDistance):
    """Weighted derivative dynamic time warping (wddtw) distance between two series.

    Takes the first order derivative, then applies _weighted_cost_matrix to find WDTW
    distance.
    """

    def _distance_alignment_path_factory(
        self,
        x: np.ndarray,
        y: np.ndarray,
        return_cost_matrix: bool = False,
        window: int = None,
        itakura_max_slope: float = None,
        bounding_matrix: np.ndarray = None,
        compute_derivative=None,
        g: float = 0.0,
        **kwargs: Any,
    ) -> DistanceAlignmentPathCallable:
        """Create a no_python compiled wddtw distance alignment path callable.

        Series should be shape (d, m), where d is the number of dimensions, m the series
        length. Series can be different lengths.

        Parameters
        ----------
        x: np.ndarray (2d array of shape (d,m1)).
            First time series.
        y: np.ndarray (2d array of shape (d,m2)).
            Second time series.
        return_cost_matrix: bool, defaults = False
            Boolean that when true will also return the cost matrix.
        window: int, defaults = None
            Integer that is the radius of the sakoe chiba window (if using Sakoe-Chiba
            lower bounding).
        itakura_max_slope: float, defaults = None
            Gradient of the slope for itakura parallelogram (if using Itakura
            Parallelogram lower bounding).
        bounding_matrix: np.ndarray (2d array of shape (m1,m2)), defaults = None
            Custom bounding matrix to use. If defined then other lower_bounding params
            are ignored. The matrix should be structure so that indexes considered in
            bound should be the value 0. and indexes outside the bounding matrix should
            be infinity.
        compute_derivative: Callable[[np.ndarray], np.ndarray],
                                defaults = average slope difference
            Callable that computes the derivative. If none is provided the average of
            the slope between two points used.
        g: float, defaults = 0.
            Constant that controls the curvature (slope) of the function; that is, g
            controls the level of penalisation for the points with larger phase
            difference.
        kwargs: Any
            Extra kwargs.

        Returns
        -------
        Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, float]]
            No_python compiled wdtw distance path callable.

        Raises
        ------
        ValueError
            If the input time series is not a numpy array.
            If the input time series doesn't have exactly 2 dimensions.
            If the sakoe_chiba_window_radius is not an integer.
            If the itakura_max_slope is not a float or int.
            If the compute derivative callable is not no_python compiled.
            If the value of g is not a float
        """
        from sktime.dists_kernels._numba_distances._distance_alignment_paths import (
            compute_min_return_path,
        )
        from sktime.dists_kernels._numba_distances._numba_utils import (
            is_no_python_compiled_callable,
        )
        from sktime.dists_kernels._numba_distances._wdtw_numba import (
            _weighted_cost_matrix,
        )
        from sktime.dists_kernels._numba_distances.lower_bounding import (
            resolve_bounding_matrix,
        )
        from sktime.utils.numba.njit import njit

        if compute_derivative is None:
            from sktime.dists_kernels._numba_distances._ddtw_numba import (
                average_of_slope,
            )

            compute_derivative = average_of_slope

        _bounding_matrix = resolve_bounding_matrix(
            x, y, window, itakura_max_slope, bounding_matrix
        )

        if not isinstance(g, float):
            raise ValueError(
                f"The value of g must be a float. The current value is {g}"
            )

        if not is_no_python_compiled_callable(compute_derivative):
            raise ValueError(
                f"The derivative callable must be no_python compiled. The name"
                f"of the callable that must be compiled is "
                f"{compute_derivative.__name__}"
            )

        if return_cost_matrix is True:

            @njit(cache=True)
            def numba_wddtw_distance_alignment_path(
                _x: np.ndarray,
                _y: np.ndarray,
            ) -> tuple[list, float, np.ndarray]:
                _x = compute_derivative(_x)
                _y = compute_derivative(_y)
                cost_matrix = _weighted_cost_matrix(_x, _y, _bounding_matrix, g)
                path = compute_min_return_path(cost_matrix, _bounding_matrix)
                return path, cost_matrix[-1, -1], cost_matrix

        else:

            @njit(cache=True)
            def numba_wddtw_distance_alignment_path(
                _x: np.ndarray,
                _y: np.ndarray,
            ) -> tuple[list, float]:
                _x = compute_derivative(_x)
                _y = compute_derivative(_y)
                cost_matrix = _weighted_cost_matrix(_x, _y, _bounding_matrix, g)
                path = compute_min_return_path(cost_matrix, _bounding_matrix)
                return path, cost_matrix[-1, -1]

        return numba_wddtw_distance_alignment_path

    def _distance_factory(
        self,
        x: np.ndarray,
        y: np.ndarray,
        window: int = None,
        itakura_max_slope: float = None,
        bounding_matrix: np.ndarray = None,
        compute_derivative=None,
        g: float = 0.0,
        **kwargs: Any,
    ) -> DistanceCallable:
        """Create a no_python compiled wddtw distance callable.

        Series should be shape (d, m), where d is the number of dimensions, m the series
        length. Series can be different lengths.

        Parameters
        ----------
        x: np.ndarray (2d array of shape (d,m1)).
            First time series.
        y: np.ndarray (2d array of shape (d,m2)).
            Second time series.
        window: int, defaults = None
            Integer that is the radius of the sakoe chiba window (if using Sakoe-Chiba
            lower bounding).
        itakura_max_slope: float, defaults = None
            Gradient of the slope for itakura parallelogram (if using Itakura
            Parallelogram lower bounding).
        bounding_matrix: np.ndarray (2d array of shape (m1,m2)), defaults = None
            Custom bounding matrix to use. If defined then other lower_bounding params
            are ignored. The matrix should be structure so that indexes considered in
            bound should be the value 0. and indexes outside the bounding matrix should
            be infinity.
        compute_derivative: Callable[[np.ndarray], np.ndarray],
                                defaults = average slope difference
            Callable that computes the derivative. If none is provided the average of
            the slope between two points used.
        g: float, defaults = 0.
            Constant that controls the curvature (slope) of the function; that is, g
            controls the level of penalisation for the points with larger phase
            difference.
        kwargs: Any
            Extra kwargs.

        Returns
        -------
        Callable[[np.ndarray, np.ndarray], float]
            No_python compiled wddtw distance callable.

        Raises
        ------
        ValueError
            If the input time series is not a numpy array.
            If the input time series doesn't have exactly 2 dimensions.
            If the sakoe_chiba_window_radius is not an integer.
            If the itakura_max_slope is not a float or int.
            If the compute derivative callable is not no_python compiled.
            If the value of g is not a float
        """
        from sktime.dists_kernels._numba_distances._numba_utils import (
            is_no_python_compiled_callable,
        )
        from sktime.dists_kernels._numba_distances._wdtw_numba import (
            _compute_weight_vector,
            _wdtw_distance,
        )
        from sktime.dists_kernels._numba_distances.lower_bounding import (
            resolve_bounding_spec,
        )
        from sktime.utils.numba.njit import njit

        if compute_derivative is None:
            from sktime.dists_kernels._numba_distances._ddtw_numba import (
                average_of_slope,
            )

            compute_derivative = average_of_slope

        if not isinstance(g, float):
            raise ValueError(
                f"The value of g must be a float. The current value is {g}"
            )

        if not is_no_python_compiled_callable(compute_derivative):
            raise ValueError(
                f"The derivative callable must be no_python compiled. The name"
                f"of the callable that must be compiled is "
                f"{compute_derivative.__name__}"
            )

        _bounding_matrix, _row_start, _row_end, _has_holes = resolve_bounding_spec(
            x, y, window, itakura_max_slope, bounding_matrix
        )
        _g = float(g)

        @njit(cache=True)
        def numba_wddtw_distance(
            _x: np.ndarray,
            _y: np.ndarray,
        ) -> float:
            dx = compute_derivative(_x)
            dy = compute_derivative(_y)
            wv = _compute_weight_vector(max(dx.shape[1], dy.shape[1]), _g)
            return _wdtw_distance(
                dx, dy, _row_start, _row_end, _bounding_matrix, _has_holes, wv
            )

        return numba_wddtw_distance

    def distance(
        self,
        x: np.ndarray,
        y: np.ndarray,
        window: int = None,
        itakura_max_slope: float = None,
        bounding_matrix: np.ndarray = None,
        compute_derivative=None,
        g: float = 0.0,
        **kwargs: Any,
    ) -> float:
        """Compute scalar WDDTW distance directly via precompiled L1 kernel."""
        from sktime.dists_kernels._numba_distances._ddtw_numba import average_of_slope
        from sktime.dists_kernels._numba_distances._numba_utils import (
            is_no_python_compiled_callable,
        )
        from sktime.dists_kernels._numba_distances._wdtw_numba import (
            _compute_weight_vector,
            _wdtw_distance,
        )
        from sktime.dists_kernels._numba_distances.lower_bounding import (
            resolve_bounding_spec,
        )

        if compute_derivative is None:
            compute_derivative = average_of_slope
        if not isinstance(g, float):
            raise ValueError(
                f"The value of g must be a float. The current value is {g}"
            )
        if not is_no_python_compiled_callable(compute_derivative):
            raise ValueError(
                f"The derivative callable must be no_python compiled. The name"
                f"of the callable that must be compiled is "
                f"{compute_derivative.__name__}"
            )

        dx = compute_derivative(x)
        dy = compute_derivative(y)
        if window is None and itakura_max_slope is None and bounding_matrix is None:
            _bm = np.empty((0, 0), dtype=np.float64)
            _rs = np.empty(0, dtype=np.int64)
            _re = np.empty(0, dtype=np.int64)
            _hh = False
        else:
            _bm, _rs, _re, _hh = resolve_bounding_spec(
                x, y, window, itakura_max_slope, bounding_matrix
            )
        wv = _compute_weight_vector(max(dx.shape[1], dy.shape[1]), g)
        return _wdtw_distance(dx, dy, _rs, _re, _bm, _hh, wv)

    def pairwise_distance(
        self,
        x: np.ndarray,
        y: np.ndarray,
        symmetric: bool,
        window: int = None,
        itakura_max_slope: float = None,
        bounding_matrix: np.ndarray = None,
        compute_derivative=None,
        g: float = 0.0,
        **kwargs: Any,
    ) -> np.ndarray:
        """Compute parallel pairwise WDDTW distance matrix via precompiled L1 kernel."""
        from sktime.dists_kernels._numba_distances._ddtw_numba import average_of_slope
        from sktime.dists_kernels._numba_distances._numba_utils import (
            is_no_python_compiled_callable,
        )
        from sktime.dists_kernels._numba_distances._pairwise_numba import (
            _average_of_slope_batch,
            _pairwise_wdtw,
        )
        from sktime.dists_kernels._numba_distances.lower_bounding import (
            resolve_bounding_spec,
        )

        use_default = compute_derivative is None
        if use_default:
            compute_derivative = average_of_slope
        if not isinstance(g, float):
            raise ValueError(
                f"The value of g must be a float. The current value is {g}"
            )
        if not is_no_python_compiled_callable(compute_derivative):
            raise ValueError(
                f"The derivative callable must be no_python compiled. The name"
                f"of the callable that must be compiled is "
                f"{compute_derivative.__name__}"
            )

        if (
            window is not None
            or itakura_max_slope is not None
            or bounding_matrix is not None
        ):
            _bm, _rs, _re, _hh = resolve_bounding_spec(
                x[0], y[0], window, itakura_max_slope, bounding_matrix
            )
        else:
            _bm = np.empty((0, 0), dtype=np.float64)
            _rs = np.empty(0, dtype=np.int64)
            _re = np.empty(0, dtype=np.int64)
            _hh = False

        if use_default:
            dx = _average_of_slope_batch(x)
            if dx.shape[2] == 0:
                return np.zeros((x.shape[0], y.shape[0]), dtype=np.float64)
            dy = dx if symmetric else _average_of_slope_batch(y)
            if dy.shape[2] == 0:
                return np.zeros((x.shape[0], y.shape[0]), dtype=np.float64)
            return _pairwise_wdtw(dx, dy, symmetric, _rs, _re, _bm, _hh, g)

        dx_list = [compute_derivative(x[i]) for i in range(x.shape[0])]
        dy_list = (
            dx_list
            if symmetric
            else [compute_derivative(y[j]) for j in range(y.shape[0])]
        )
        if len(dx_list) == 0 or len(dy_list) == 0:
            return np.zeros((x.shape[0], y.shape[0]), dtype=np.float64)

        first_shape = dx_list[0].shape
        if all(a.shape == first_shape for a in dx_list) and all(
            a.shape == first_shape for a in dy_list
        ):
            if first_shape[1] == 0:
                return np.zeros((x.shape[0], y.shape[0]), dtype=np.float64)
            dx = np.stack(dx_list, axis=0)
            dy = dx if symmetric else np.stack(dy_list, axis=0)
            return _pairwise_wdtw(dx, dy, symmetric, _rs, _re, _bm, _hh, g)

        from sktime.dists_kernels._numba_distances._wdtw_numba import (
            _compute_weight_vector,
            _wdtw_distance,
            _wdtw_distance_nobound,
        )

        nobound = _rs.shape[0] == 0
        nx, ny = x.shape[0], y.shape[0]
        out = np.zeros((nx, ny), dtype=np.float64)
        for i in range(nx):
            dxi = dx_list[i]
            j_start = i if symmetric else 0
            for j in range(j_start, ny):
                dyj = dy_list[j]
                if dxi.shape[1] == 0 or dyj.shape[1] == 0:
                    d = 0.0
                else:
                    wv = _compute_weight_vector(max(dxi.shape[1], dyj.shape[1]), g)
                    if nobound:
                        d = float(_wdtw_distance_nobound(dxi, dyj, wv))
                    elif dxi.shape[1] == _bm.shape[0] and dyj.shape[1] == _bm.shape[1]:
                        d = float(_wdtw_distance(dxi, dyj, _rs, _re, _bm, _hh, wv))
                    else:
                        bm_sub = np.asarray(_bm[: dxi.shape[1], : dyj.shape[1]])
                        rs_sub = np.zeros(dxi.shape[1], dtype=np.int64)
                        re_sub = np.full(dxi.shape[1], dyj.shape[1], dtype=np.int64)
                        d = float(
                            _wdtw_distance(dxi, dyj, rs_sub, re_sub, bm_sub, True, wv)
                        )
                out[i, j] = d
                if symmetric:
                    out[j, i] = d
        return out
