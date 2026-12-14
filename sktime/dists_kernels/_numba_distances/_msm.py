__author__ = ["chrisholder", "jlines", "TonyBagnall"]


from functools import lru_cache
from math import isfinite
from numbers import Real

import numpy as np

from sktime.dists_kernels._numba_distances.base import (
    DistanceAlignmentPathCallable,
    DistanceCallable,
    NumbaDistance,
)


def _msm_bounds(x, y, c, window, itakura_max_slope, bounding_matrix):
    """Validate the MSM inputs and resolve optional alignment constraints."""
    from sktime.dists_kernels._numba_distances.lower_bounding import (
        resolve_bounding_matrix,
    )

    if not isinstance(c, Real) or not isfinite(c) or c < 0:
        raise ValueError("MSM requires a finite, non-negative split/merge cost c.")
    if x.shape[0] != y.shape[0]:
        raise ValueError("MSM requires the same number of channels in both series.")
    if not x.size or not y.size:
        raise ValueError("MSM requires non-empty time series.")
    if bounding_matrix is not None:
        if np.shape(bounding_matrix) != (x.shape[1], y.shape[1]):
            raise ValueError("bounding_matrix must match the two series lengths.")
        return np.asarray(bounding_matrix)
    if window is None and itakura_max_slope is None:
        return None
    if x.shape[1] != y.shape[1]:
        raise ValueError("Use an explicit bounding_matrix for unequal-length series.")
    return resolve_bounding_matrix(x, y, window, itakura_max_slope)


def _make_msm_distance(c, bounds=None):
    """Compile the two-argument callable required by the distance interface."""
    from sktime.dists_kernels._numba_distances._msm_numba import _cost_matrix
    from sktime.utils.numba.njit import njit

    @njit(cache=True)
    def numba_msm_distance(x, y):
        return _cost_matrix(x, y, bounds, c)[-1, -1]

    return numba_msm_distance


# Repeated unconstrained queries can share one compiled dispatcher per cost.
# Keep user-supplied arrays out of the cache.
_unbounded_msm_distance = lru_cache(maxsize=16)(_make_msm_distance)


class _MsmDistance(NumbaDistance):
    r"""Move-split-merge (MSM) distance between two time series.

    (MSM) [1]_ is a distance measure that is conceptually similar to other edit
    distance-based approaches, where similarity is calculated by using a set of
    operations to transform one series into another. Each operation has an
    associated cost, and three operations are defined for MSM: move, split, and merge.
    Move is synonymous with a substitution operation, where one value is replaced by
    another. Split and merge differ from other approaches, as they attempt to add
    context to insertions and deletions. The cost of inserting and deleting values
    depends on the value itself and adjacent values, rather than treating all
    insertions and deletions equally (for example, as in ERP). Therefore, the split
    operation is introduced to insert an identical copy of a value immediately after
    itself, and the merge operation is used to delete a value if it directly follows
    an identical value.

    For multivariate series we use dependent MSM [2]_. All channels share one
    alignment. A move costs the squared Euclidean distance between vectors.
    Splits and merges use the hypersphere test in Algorithm 1.

    References
    ----------
    .. [1] Stefan A., Athitsos V., Das G.: The Move-Split-Merge metric for time
        series. IEEE Transactions on Knowledge and Data Engineering,
        25(6):1425-1438, 2013.
    .. [2] Shifaz et al. Elastic Similarity and Distance Measures for Multivariate
        Time Series, Section 3.5. https://arxiv.org/abs/2102.10231
    """

    def _distance_alignment_path_factory(
        self,
        x: np.ndarray,
        y: np.ndarray,
        return_cost_matrix: bool = False,
        c: float = 1.0,
        window: float = None,
        itakura_max_slope: float = None,
        bounding_matrix: np.ndarray = None,
        **kwargs: dict,
    ) -> DistanceAlignmentPathCallable:
        """Create a no_python compiled MSM distance path callable.

        Series should be shape (d, m), where m is the series length. Series can be
        different lengths.

        Parameters
        ----------
        x: np.ndarray (2d array of shape (d,m1)).
            First time series.
        y: np.ndarray (2d array of shape (d,m2)).
            Second time series.
        return_cost_matrix: bool, defaults = False
            Boolean that when true will also return the cost matrix.
        c: float, default = 1.0
            Cost for split or merge operation.
        window: float, defaults = None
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
        kwargs: any
            extra kwargs.

        Returns
        -------
        Callable[[np.ndarray, np.ndarray], float]
            No_python compiled MSM distance callable.

        Raises
        ------
        ValueError
            If c is negative or non-finite, or channel counts differ.
            If the input time series is not a numpy array.
            If the input time series doesn't have exactly 2 dimensions.
            If the sakoe_chiba_window_radius is not an integer.
            If the itakura_max_slope is not a float or int.
        """
        from sktime.dists_kernels._numba_distances._msm_numba import _alignment
        from sktime.utils.numba.njit import njit

        _bounding_matrix = _msm_bounds(
            x, y, c, window, itakura_max_slope, bounding_matrix
        )
        c = float(c)

        if return_cost_matrix is True:

            @njit(cache=True)
            def numba_msm_distance_alignment_path(
                _x: np.ndarray,
                _y: np.ndarray,
            ) -> tuple[list, float, np.ndarray]:
                path, cost_matrix = _alignment(_x, _y, _bounding_matrix, c)
                return path, cost_matrix[-1, -1], cost_matrix

        else:

            @njit(cache=True)
            def numba_msm_distance_alignment_path(
                _x: np.ndarray,
                _y: np.ndarray,
            ) -> tuple[list, float]:
                path, cost_matrix = _alignment(_x, _y, _bounding_matrix, c)
                return path, cost_matrix[-1, -1]

        return numba_msm_distance_alignment_path

    def _distance_factory(
        self,
        x: np.ndarray,
        y: np.ndarray,
        c: float = 1.0,
        window: float = None,
        itakura_max_slope: float = None,
        bounding_matrix: np.ndarray = None,
        **kwargs: dict,
    ) -> DistanceCallable:
        """Create a no_python compiled MSM distance callable.

        Series should be shape (d, m) where m is the series length. Series can be
        different lengths.

        Parameters
        ----------
        x: np.ndarray (2d array of shape (d,m1)).
            First time series.
        y: np.ndarray (2d array of shape (d,m2)).
            Second time series.
        c: float, default = 1.0
            Cost for split or merge operation.
        window: float, defaults = None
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
        kwargs: any
            extra kwargs.

        Returns
        -------
        Callable[[np.ndarray, np.ndarray], float]
            No_python compiled MSM distance callable.

        Raises
        ------
        ValueError
            If c is negative or non-finite, or channel counts differ.
            If the input time series is not a numpy array.
            If the input time series doesn't have exactly 2 dimensions.
            If the sakoe_chiba_window_radius is not an integer.
            If the itakura_max_slope is not a float or int.
        """
        bounds = _msm_bounds(x, y, c, window, itakura_max_slope, bounding_matrix)
        if bounds is None:
            return _unbounded_msm_distance(float(c))
        return _make_msm_distance(float(c), bounds)
