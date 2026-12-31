# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Weighted chained arc curves for shape-based time series segmentation."""

__author__ = ["JohnsonLiu-2035"]
__all__ = ["WeightedChainedArcCurve"]

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.spatial.distance import cdist

from sktime.transformations.base import BaseTransformer
from sktime.utils.validation import is_float, is_int


class WeightedChainedArcCurve(BaseTransformer):
    """Compute the weighted chained arc curve (WCAC) from ESPRESSO.

    The curve measures how much the links between similar subsequences cross
    each time point. Local minima are candidate segment boundaries [1]_.
    Each column is transformed independently. The output has one value per
    complete window, indexed by its first observation.

    Parameters
    ----------
    window_length : int, default=3
        Number of consecutive observations per subsequence. Must be at least
        three and at most the length of the series.
    distance_threshold : float or None, default=None
        Include a higher-order arc if the cumulative path distance is strictly
        below this value. By default use twice the largest finite nearest
        neighbor distance in the channel. Set to zero for direct arcs only.

    See Also
    --------
    MatrixProfileTransformer : Distance to each window's nearest neighbor.

    Notes
    -----
    For each length-m window, link its start to its nearest neighbor under
    z-normalized Euclidean distance, excluding starts within m/2 samples.
    Constant windows normalize to zero. Ties favor the earliest start.
    Windows without an eligible match contribute no arcs.

    Follow the links until a start repeats, falls in the original exclusion
    zone or reaches the distance threshold. Each directed arc from i to j
    contributes its cumulative distance divided by abs(i - j) to all positions
    between its endpoints, inclusive (equation 1 and algorithms 1 and 2 of
    [1]_). The result is the shape representation before entropy-based
    selection of change points.

    With k windows of length m, the exact neighbor search takes O(k² m) time
    and O(k m) working memory per channel. Distances are evaluated in batches.

    References
    ----------
    .. [1] Deldari, S., Smith, D. V., Sadri, A., and Salim, F. D. (2020).
       ESPRESSO: Entropy and ShaPe awaRe timE-Series SegmentatiOn for
       Processing Heterogeneous Sensor Data. Proc. ACM Interact. Mob.
       Wearable Ubiquitous Technol. 4(3), Article 100.
       https://arxiv.org/abs/2008.03230

    Examples
    --------
    >>> from sktime.datasets import load_airline
    >>> from sktime.transformations.matrix_profile import WeightedChainedArcCurve
    >>> y = load_airline()
    >>> curve = WeightedChainedArcCurve(window_length=12).fit_transform(y)
    >>> curve.index.equals(y.index[:133])
    True
    """

    _tags = {
        "authors": ["JohnsonLiu-2035"],
        "scitype:transform-input": "Series",
        "scitype:transform-output": "Series",
        "scitype:instancewise": True,
        "X_inner_mtype": "pd.DataFrame",
        "fit_is_empty": True,
        "capability:multivariate": True,
        "capability:categorical_in_X": False,
        "capability:missing_values": False,
        "transform-returns-same-time-index": False,
        "tests:specific": ["sktime.transformations.tests.test_wcac"],
    }

    def __init__(self, window_length=3, distance_threshold=None):
        self.window_length = window_length
        self.distance_threshold = distance_threshold
        super().__init__()

    def _transform(self, X, y=None):
        """Compute a weighted arc curve per channel, aligned to window starts."""
        m = self.window_length
        if not is_int(m) or not 3 <= m <= len(X):
            raise ValueError("window_length must be an integer between 3 and len(X).")
        m = int(m)
        threshold = self.distance_threshold
        if threshold is not None:
            finite = is_int(threshold) or (
                is_float(threshold) and np.isfinite(threshold)
            )
            if not finite or threshold < 0:
                raise ValueError("distance_threshold must be finite and non-negative.")

        curves = np.empty((len(X) - m + 1, X.shape[1]))
        for col, (_, series) in enumerate(X.items()):
            if series.hasnans or not np.isfinite(series).all():
                raise ValueError(
                    "WeightedChainedArcCurve requires finite observations."
                )
            # Older pandas versions return object arrays for nullable dtypes.
            dtype = getattr(series.dtype, "numpy_dtype", None)
            profile, neighbors = _nearest_neighbors(series.to_numpy(dtype=dtype), m)
            curves[:, col] = _chain_arcs(profile, neighbors, m, threshold)
        return pd.DataFrame(curves, index=X.index[: len(curves)], columns=X.columns)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        return [{}, {"window_length": 5, "distance_threshold": 2.0}]


def _nearest_neighbors(values, m):
    """Find the closest window and its distance outside each exclusion zone."""
    windows = sliding_window_view(values, m)
    if np.issubdtype(values.dtype, np.integer):
        # Subtract before converting to float so adjacent large integers remain
        # distinct. Unsigned differences from the minimum fit even for int64.
        windows = windows.astype(np.uint64) - windows.min(axis=1, keepdims=True).astype(
            np.uint64
        )
    # Keep the input's exponent range until the values have been normalized.
    windows = windows.astype(np.result_type(windows.dtype, np.float64))

    # Scale by powers of two to avoid overflow, then remove the local offset
    # before centering. Normalize constant windows to the zero vector.
    _, exponents = np.frexp(np.max(np.abs(windows), axis=1, keepdims=True))
    np.ldexp(windows, -exponents, out=windows)
    windows -= windows[:, :1]
    windows -= windows.mean(axis=1, keepdims=True)
    scale = np.sqrt(np.mean(windows**2, axis=1, keepdims=True))
    np.divide(windows, scale, out=windows, where=scale > 0)
    # cdist needs native doubles here. On Windows longdouble compares equal
    # to float64, so astype(copy=False) can retain the longdouble type.
    if windows.dtype.type is not np.float64:
        windows = windows.astype(np.float64)
    constant = scale.ravel() == 0

    n = len(windows)
    profile = np.empty(n)
    neighbors = np.empty(n, dtype=int)
    radius = m // 2
    batch_size = 128
    for start in range(0, n, batch_size):
        batch = windows[start : start + batch_size]
        distances = cdist(batch, windows)
        # All nonconstant windows have norm sqrt(m). Use its exact value
        # for matches to flat windows so rounding cannot break these ties.
        if constant.any():
            distances[:, constant] = np.sqrt(m)
            flat_rows = constant[start : start + batch_size]
            distances[flat_rows] = np.where(constant, 0, np.sqrt(m))
        for i, row in enumerate(distances, start):
            row[max(i - radius, 0) : i + radius + 1] = np.inf
            j = row.argmin()
            profile[i] = row[j]
            neighbors[i] = j if np.isfinite(row[j]) else -1
    return profile, neighbors


def _chain_arcs(profile, neighbors, m, threshold):
    """Accumulate direct and chained arc weights using endpoint differences."""
    if threshold is None:
        threshold = 2 * profile[np.isfinite(profile)].max(initial=0)

    changes = np.zeros(len(profile) + 1)
    for start in range(len(profile)):
        seen = {start}
        current = start
        distance = 0.0
        while True:
            end = neighbors[current]
            if end == -1 or end in seen or abs(start - end) <= m // 2:
                break
            distance += profile[current]
            if current != start and distance >= threshold:
                break
            left, right = sorted((start, end))
            weight = distance / (right - left)
            changes[left] += weight
            changes[right + 1] -= weight
            seen.add(end)
            current = end
    return np.maximum(changes[:-1].cumsum(), 0.0)
