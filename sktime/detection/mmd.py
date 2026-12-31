# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Moving-window change point detection by maximum mean discrepancy."""

__all__ = ["MMDCPD"]
__author__ = ["JohnsonLiu-2035"]

from numbers import Integral, Real

import numpy as np
import pandas as pd

from sktime.detection._formatters import format_changepoints
from sktime.detection._utils import check_data
from sktime.detection.base import BaseDetector
from sktime.detection.moving_window import _get_candidate_changepoints


@np.errstate(over="ignore")  # infinite squared distance gives a zero kernel value
def _moving_mmd_squared(X, window_size, bandwidth):
    """Compute squared empirical MMD for every pair of adjacent full windows."""
    n, w = len(X), window_size
    # For extreme scales even the difference of two finite values can overflow.
    if bandwidth > np.sqrt(np.finfo(float).max):
        X = X / bandwidth
        bandwidth = 1.0

    # Sum 1 - k(x, y) over unordered pairs in each single and double window.
    # Each lag contributes one diagonal of the kernel matrix. Its prefix sums
    # give all window sums without constructing the n by n matrix.
    single = np.zeros(n - w + 1)
    double = np.zeros(n - 2 * w + 1)
    buffer = np.empty_like(X, dtype=float)
    for lag in range(1, 2 * w):
        delta = buffer[:-lag]
        a, b = X[lag:], X[:-lag]
        if X.dtype.kind in "iu":
            # The absolute difference fits in uint64 even for the two signed
            # extremes. Subtract before conversion to preserve unit differences.
            np.subtract(
                np.maximum(a, b),
                np.minimum(a, b),
                dtype=np.uint64,
                casting="unsafe",
                out=delta,
            )
        else:
            np.subtract(a, b, out=delta)
        delta /= bandwidth
        sq_dist = np.einsum("ij,ij->i", delta, delta)
        prefix = np.r_[0.0, np.cumsum(-np.expm1(-0.5 * sq_dist))]
        length = 2 * w - lag
        double += prefix[length:] - prefix[:-length]
        if lag < w:
            length = w - lag
            single += prefix[length:] - prefix[:-length]

    # The double window contains both within-window sums plus the cross sum.
    # The diagonal of 1 - k is zero and each within-window pair occurs twice.
    within = single[:-w] + single[w:]
    difference = double - 2 * within
    # Prefix sums can leave round-off at identical empirical distributions.
    difference[difference <= n * np.finfo(float).eps * double] = 0.0
    return np.clip(2 * difference / w**2, 0.0, 2.0)


class MMDCPD(BaseDetector):
    r"""Detect distribution changes using maximum mean discrepancy (MMD).

    At each split ``t``, compare the ``window_size`` observations immediately
    before ``t`` with the same number starting at ``t``. The score is the
    squared distance between their empirical kernel means [1]_. Comparing
    adjacent windows [2]_ can reveal changes in variance or dependence even
    when the means of all variables stay constant.

    For each contiguous run of scores strictly above ``threshold``, ``predict``
    returns the position of the first maximum. The position is the first
    observation of the right window. ``predict_scores`` returns the score at
    each detected change. ``transform_scores`` returns all scores on the input
    index, with NaN where either window is incomplete.

    Parameters
    ----------
    window_size : int, default=50
        Number of observations in each window. Must be positive. Prediction
        requires at least ``2 * window_size`` observations.
    bandwidth : float or None, default=None
        Positive width of the Gaussian kernel
        :math:`k(x,y)=\exp(-\|x-y\|^2/(2\,\mathrm{bandwidth}^2))`.
        If None, the width is the square root of the number of variables,
        so the exponent uses the mean squared difference across variables.
        Scale variables to comparable units before detection.
    threshold : float, default=0.1
        Cutoff for the squared MMD in the interval [0, 2]. Tune this value
        for the window size and data scale.

    Notes
    -----
    For windows ``A`` and ``B``, the biased empirical squared MMD equals the
    mean of each within-window kernel matrix, including its diagonal, summed
    over both windows, minus twice the mean of the cross-window kernel matrix.
    The scan reuses kernel values across overlapping windows. For ``n`` time
    points, ``p`` variables and window size ``w``, it takes :math:`O(nwp)`
    time and :math:`O(np)` working memory.

    References
    ----------
    .. [1] Gretton, A., Borgwardt, K. M., Rasch, M. J., Schoelkopf, B.,
       and Smola, A. (2012). A kernel two-sample test. JMLR, 13, 723-773.
       https://jmlr.org/papers/v13/gretton12a.html
    .. [2] Cheng, K. C., Miller, E. L., Hughes, M. C., and Aeron, S. (2020).
       On matched filtering for statistical change point detection.
       https://arxiv.org/abs/2006.05539

    Examples
    --------
    >>> import numpy as np
    >>> from sktime.detection.mmd import MMDCPD
    >>> X = np.r_[np.zeros(20), np.ones(20)]
    >>> detector = MMDCPD(window_size=5, bandwidth=1.0)
    >>> detector.fit_predict(X)["ilocs"].tolist()
    [20]

    Compare successive years of monthly passenger counts.

    >>> from sktime.datasets import load_airline
    >>> y = load_airline()
    >>> detector = MMDCPD(window_size=12, bandwidth=50, threshold=0.3)
    >>> detector.fit_predict(y)["ilocs"].tolist()
    [77]
    >>> detector.transform_scores(y).index.equals(y.index)
    True
    """

    _tags = {
        "authors": ["JohnsonLiu-2035"],
        "maintainers": ["JohnsonLiu-2035"],
        "task": "change_point_detection",
        "learning_type": "unsupervised",
        "capability:multivariate": True,
        "fit_is_empty": True,
    }

    def __init__(self, window_size=50, bandwidth=None, threshold=0.1):
        self.window_size = window_size
        self.bandwidth = bandwidth
        self.threshold = threshold
        super().__init__()

    def __post_init__(self):
        """Validate the window size, kernel width and detection threshold."""
        w = self.window_size
        if isinstance(w, bool) or not isinstance(w, Integral) or w < 1:
            raise ValueError("window_size must be a positive integer.")
        width = self.bandwidth
        if width is not None and (
            isinstance(width, bool)
            or not isinstance(width, Real)
            or not 0 < width <= float(np.finfo(float).max)
        ):
            raise ValueError("bandwidth must be a positive finite number or None.")
        if (
            isinstance(self.threshold, bool)
            or not isinstance(self.threshold, Real)
            or not 0 <= self.threshold <= 2
        ):
            raise ValueError("threshold must be a number between 0 and 2.")

    def _transform_scores(self, X):
        """Return a score aligned with the first observation of each right window."""
        w = int(self.window_size)
        X = check_data(X, min_length=2 * w, min_length_name="2 * window_size")
        values = X.to_numpy()
        if values.dtype.kind not in "iu":
            values = values.astype(float, copy=False)
        if not np.isfinite(values).all():
            raise ValueError("MMDCPD requires finite observations.")
        width = (
            np.sqrt(values.shape[1])
            if self.bandwidth is None
            else float(self.bandwidth)
        )
        scores = np.full(len(X), np.nan)
        scores[w : len(X) - w + 1] = _moving_mmd_squared(values, w, width)
        return pd.DataFrame({"scores": scores}, index=X.index)

    def _detect(self, X):
        """Select one maximum per above-threshold interval."""
        scores = self._transform_scores(X)["scores"].to_numpy()
        peaks, _ = _get_candidate_changepoints(scores - self.threshold)
        return np.asarray(peaks, dtype=int), scores

    def _predict(self, X):
        """Return the integer positions of the detected change points."""
        peaks, _ = self._detect(X)
        return format_changepoints(peaks)

    def _predict_scores(self, X):
        """Return the squared MMD at each detected change point."""
        peaks, scores = self._detect(X)
        return pd.DataFrame({"scores": scores[peaks]})

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return small test instances with automatic and explicit bandwidths."""
        return [
            {"window_size": 3},
            {"window_size": 4, "bandwidth": 1.5, "threshold": 0.25},
        ]
