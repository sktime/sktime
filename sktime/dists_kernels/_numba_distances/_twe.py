__author__ = ["chrisholder", "TonyBagnall"]

from typing import Any

import numpy as np

from sktime.dists_kernels._numba_distances.base import DistanceCallable, NumbaDistance


class _TweDistance(NumbaDistance):
    """Time Warp Edit (TWE) distance between two time series.

    The Time Warp Edit (TWE) distance is a distance measure for discrete time series
    matching with time 'elasticity'. In comparison to other distance measures, (e.g.
    DTW (Dynamic Time Warping) or LCS (Longest Common Subsequence Problem)), TWE is a
    metric. Its computational time complexity is O(n^2), but can be drastically reduced
    in some specific situation by using a corridor to reduce the search space. Its
    memory space complexity can be reduced to O(n). It was first proposed in [1].

    References
    ----------
    .. [1] Marteau, P.; F. (2009). "Time Warp Edit Distance with Stiffness Adjustment
    for Time Series Matching". IEEE Transactions on Pattern Analysis and Machine
    Intelligence. 31 (2): 306-318.
    """

    def _distance_alignment_path_factory(
        self,
        x: np.ndarray,
        y: np.ndarray,
        return_cost_matrix: bool = False,
        window: float = None,
        itakura_max_slope: float = None,
        bounding_matrix: np.ndarray = None,
        lmbda: float = 1.0,
        nu: float = 0.001,
        p: int = 2,
        **kwargs: Any,
    ) -> DistanceCallable:
        """Create a no_python compiled twe distance callable.

        Series should be shape (d, m), where d is the number of dimensions, m the series
        length.

        Parameters
        ----------
        x: np.ndarray (2d array of shape (d,m1)).
            First time series.
        y: np.ndarray (2d array of shape (d,m2)).
            Second time series.
        return_cost_matrix: bool, defaults = False
            Boolean that when true will also return the cost matrix.
        window: Float, defaults = None
            Float that is the radius of the sakoe chiba window (if using Sakoe-Chiba
            lower bounding). Must be between 0 and 1.
        itakura_max_slope: float, defaults = None
            Gradient of the slope for itakura parallelogram (if using Itakura
            Parallelogram lower bounding). Must be between 0 and 1.
        bounding_matrix: np.ndarray (2d array of shape (m1,m2)), defaults = None
            Custom bounding matrix to use. If defined then other lower_bounding params
            are ignored. The matrix should be structure so that indexes considered in
            bound should be the value 0. and indexes outside the bounding matrix should
            be infinity.
        lmbda: float, defaults = 1.0
            A constant penalty that punishes the editing efforts. Must be >= 1.0.
        nu: float, defaults = 0.001
            A non-negative constant which characterizes the stiffness of the elastic
            twe measure. Must be > 0.
        p: int, defaults = 2
            Order of the p-norm for local cost.
        kwargs: any
            extra kwargs.

        Returns
        -------
        Callable[[np.ndarray, np.ndarray], float]
            No_python compiled Dtw distance callable.

        Raises
        ------
        ValueError
            If the input time series are not numpy array.
            If the input time series do not have exactly 2 dimensions.
            If the sakoe_chiba_window_radius is not an integer.
            If the itakura_max_slope is not a float or int.
        """
        from sktime.dists_kernels._numba_distances._distance_alignment_paths import (
            compute_twe_return_path,
        )
        from sktime.dists_kernels._numba_distances._twe_numba import _twe_cost_matrix
        from sktime.dists_kernels._numba_distances.lower_bounding import (
            resolve_bounding_matrix,
        )
        from sktime.utils.numba.njit import njit

        if bounding_matrix is None:
            bounding_matrix = np.zeros((x.shape[1] + 1, y.shape[1] + 1))
        _bounding_matrix = resolve_bounding_matrix(
            x, y, window, itakura_max_slope, bounding_matrix
        )
        if return_cost_matrix is True:

            @njit(cache=True)
            def numba_twe_distance_alignment_path(
                _x: np.ndarray,
                _y: np.ndarray,
            ) -> tuple[list, float, np.ndarray]:
                cost_matrix = _twe_cost_matrix(_x, _y, _bounding_matrix, lmbda, nu, p)
                path = compute_twe_return_path(cost_matrix, _bounding_matrix)
                return path, cost_matrix[-1, -1], cost_matrix

        else:

            @njit(cache=True)
            def numba_twe_distance_alignment_path(
                _x: np.ndarray,
                _y: np.ndarray,
            ) -> tuple[list, float]:
                cost_matrix = _twe_cost_matrix(_x, _y, _bounding_matrix, lmbda, nu, p)
                path = compute_twe_return_path(cost_matrix, _bounding_matrix)
                return path, cost_matrix[-1, -1]

        return numba_twe_distance_alignment_path

    def _distance_factory(
        self,
        x: np.ndarray,
        y: np.ndarray,
        window: float = None,
        itakura_max_slope: float = None,
        bounding_matrix: np.ndarray = None,
        lmbda: float = 1.0,
        nu: float = 0.001,
        p: int = 2,
        **kwargs: Any,
    ) -> DistanceCallable:
        """Create a no_python compiled twe distance callable.

        Series should be shape (d, m), where d is the number of dimensions, m the series
        length.

        Parameters
        ----------
        x: np.ndarray (2d array of shape (d,m1)).
            First time series.
        y: np.ndarray (2d array of shape (d,m2)).
            Second time series.
        window: Float, defaults = None
            Float that is the radius of the sakoe chiba window (if using Sakoe-Chiba
            lower bounding). Must be between 0 and 1.
        itakura_max_slope: float, defaults = None
            Gradient of the slope for itakura parallelogram (if using Itakura
            Parallelogram lower bounding). Must be between 0 and 1.
        bounding_matrix: np.ndarray (2d array of shape (m1,m2)), defaults = None
            Custom bounding matrix to use. If defined then other lower_bounding params
            are ignored. The matrix should be structure so that indexes considered in
            bound should be the value 0. and indexes outside the bounding matrix should
            be infinity.
        lmbda: float, defaults = 1.0
            A constant penalty that punishes the editing efforts. Must be >= 1.0.
        nu: float, defaults = 0.001
            A non-negative constant which characterizes the stiffness of the elastic
            twe measure. Must be > 0.
        p: int, defaults = 2
            Order of the p-norm for local cost.
        kwargs: any
            extra kwargs.

        Returns
        -------
        Callable[[np.ndarray, np.ndarray], float]
            No_python compiled Dtw distance callable.

        Raises
        ------
        ValueError
            If the input time series are not numpy array.
            If the input time series do not have exactly 2 dimensions.
            If the sakoe_chiba_window_radius is not an integer.
            If the itakura_max_slope is not a float or int.
        """
        from sktime.dists_kernels._numba_distances._twe_numba import (
            _twe_distance,
            _twe_distance_nobound,
            pad_ts,
        )
        from sktime.dists_kernels._numba_distances.lower_bounding import (
            resolve_bounding_spec,
        )
        from sktime.utils.numba.njit import njit

        _lmbda = float(lmbda)
        _nu = float(nu)
        _p = int(p)

        if (
            window is None and itakura_max_slope is None and bounding_matrix is None
        ) or (
            bounding_matrix is not None
            and bounding_matrix.shape == (x.shape[1], y.shape[1])
            and bool(np.isfinite(bounding_matrix).all())
        ):

            @njit(cache=True)
            def numba_twe_distance(
                _x: np.ndarray,
                _y: np.ndarray,
            ) -> float:
                return _twe_distance_nobound(_x, _y, _lmbda, _nu, _p)

            return numba_twe_distance

        x = pad_ts(x)
        y = pad_ts(y)
        _bounding_matrix, _row_start, _row_end, _has_holes = resolve_bounding_spec(
            x, y, window, itakura_max_slope, bounding_matrix
        )

        @njit(cache=True)
        def numba_twe_distance(
            _x: np.ndarray,
            _y: np.ndarray,
        ) -> float:
            return _twe_distance(
                _x,
                _y,
                _row_start,
                _row_end,
                _bounding_matrix,
                _has_holes,
                _lmbda,
                _nu,
                _p,
            )

        return numba_twe_distance

    def distance(
        self,
        x: np.ndarray,
        y: np.ndarray,
        window: float = None,
        itakura_max_slope: float = None,
        bounding_matrix: np.ndarray = None,
        lmbda: float = 1.0,
        nu: float = 0.001,
        p: int = 2,
        **kwargs: Any,
    ) -> float:
        """Compute scalar TWE distance directly via precompiled L1 kernel."""
        from sktime.dists_kernels._numba_distances._twe_numba import (
            _twe_distance,
            _twe_distance_nobound,
            pad_ts,
        )
        from sktime.dists_kernels._numba_distances.lower_bounding import (
            resolve_bounding_spec,
        )

        if window is None and itakura_max_slope is None and bounding_matrix is None:
            return _twe_distance_nobound(x, y, float(lmbda), float(nu), int(p))

        if (
            bounding_matrix is not None
            and bounding_matrix.shape == (x.shape[1], y.shape[1])
            and bool(np.isfinite(bounding_matrix).all())
        ):
            return _twe_distance_nobound(x, y, float(lmbda), float(nu), int(p))

        _bm, _rs, _re, _hh = resolve_bounding_spec(
            pad_ts(x), pad_ts(y), window, itakura_max_slope, bounding_matrix
        )
        return _twe_distance(x, y, _rs, _re, _bm, _hh, float(lmbda), float(nu), int(p))

    def pairwise_distance(
        self,
        x: np.ndarray,
        y: np.ndarray,
        symmetric: bool,
        window: float = None,
        itakura_max_slope: float = None,
        bounding_matrix: np.ndarray = None,
        lmbda: float = 1.0,
        nu: float = 0.001,
        p: int = 2,
        **kwargs: Any,
    ) -> np.ndarray:
        """Compute parallel pairwise TWE distance matrix via precompiled L1 kernel."""
        from sktime.dists_kernels._numba_distances._pairwise_numba import _pairwise_twe
        from sktime.dists_kernels._numba_distances._twe_numba import pad_ts
        from sktime.dists_kernels._numba_distances.lower_bounding import (
            resolve_bounding_spec,
        )

        if (
            window is not None
            or itakura_max_slope is not None
            or bounding_matrix is not None
        ):
            if (
                bounding_matrix is not None
                and bounding_matrix.shape == (x.shape[2], y.shape[2])
                and bool(np.isfinite(bounding_matrix).all())
            ):
                _bm = np.empty((0, 0), dtype=np.float64)
                _rs = np.empty(0, dtype=np.int64)
                _re = np.empty(0, dtype=np.int64)
                _hh = False
            else:
                _bm, _rs, _re, _hh = resolve_bounding_spec(
                    pad_ts(x[0]),
                    pad_ts(y[0]),
                    window,
                    itakura_max_slope,
                    bounding_matrix,
                )
        else:
            _bm = np.empty((0, 0), dtype=np.float64)
            _rs = np.empty(0, dtype=np.int64)
            _re = np.empty(0, dtype=np.int64)
            _hh = False

        return _pairwise_twe(
            x, y, symmetric, _rs, _re, _bm, _hh, float(lmbda), float(nu), int(p)
        )
