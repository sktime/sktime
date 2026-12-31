# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""One-sided and centered convolution filters."""

__author__ = ["JohnsonLiu-2035"]
__all__ = ["ConvolutionFilter"]

import numpy as np
import pandas as pd

from sktime.transformations.base import BaseTransformer
from sktime.utils.validation import is_int


class ConvolutionFilter(BaseTransformer):
    """Apply a finite impulse response filter to each time series.

    Compute a weighted sum over a sliding window, using the coefficient
    convention of the statsmodels convolution filter [1]_. For example,
    equal weights summing to one give a moving average, while weights
    ``[1, -1]`` with ``nsides=1`` give first differences.

    Parameters
    ----------
    filt : array-like of shape (n_lags,) or (n_lags, n_features)
        Finite real weights, ordered from the newest observation in the
        window to the oldest. A vector or a single column applies the same
        filter to every series. Otherwise, each column of weights applies
        to the corresponding input column by position.
    nsides : {1, 2}, default=2
        With 1, the window ends at the current observation. With 2, the
        window is centered on it. An even centered window uses one more
        future observation than past observations.

    Notes
    -----
    The result retains the input index. Each call to ``transform`` filters
    its input independently, by observation position. Incomplete windows
    and windows containing a missing observation yield NaN. This includes
    every window when the filter is longer than the series.

    For example, the centered filter ``[a, b, c, d]`` gives
    ``a * x[t+2] + b * x[t+1] + c * x[t] + d * x[t-1]``.
    Use ``nsides=1`` for features that depend only on current and past data.

    References
    ----------
    .. [1] statsmodels, ``statsmodels.tsa.filters.filtertools.convolution_filter``.
       https://www.statsmodels.org/stable/generated/statsmodels.tsa.filters.filtertools.convolution_filter.html

    Examples
    --------
    >>> import pandas as pd
    >>> from sktime.transformations.convolution_filter import ConvolutionFilter
    >>> x = pd.Series([2, 4, 10, 8])
    >>> ConvolutionFilter([0.25, 0.5, 0.25]).fit_transform(x).tolist()
    [nan, 5.0, 8.0, nan]
    >>> ConvolutionFilter([1, -1], nsides=1).fit_transform(x).tolist()
    [nan, 2.0, 6.0, -2.0]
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
        "capability:missing_values": True,
        "transform-returns-same-time-index": True,
        "tests:specific": ["sktime.transformations.tests.test_convolution_filter"],
    }

    def __init__(self, filt, nsides=2):
        self.filt = filt
        self.nsides = nsides
        super().__init__()

    def _transform(self, X, y=None):
        """Convolve complete windows and align them to the input index."""
        if not is_int(self.nsides) or self.nsides not in (1, 2):
            raise ValueError("nsides must be 1 or 2.")
        try:
            filt = np.asarray(self.filt)
        except ValueError as exc:
            raise ValueError("filt must be a vector or matrix of weights.") from exc
        if filt.ndim not in (1, 2) or filt.size == 0:
            raise ValueError("filt must be a non-empty vector or matrix of weights.")
        if filt.dtype.kind not in "iuf" or not np.isfinite(filt).all():
            raise ValueError("filt must contain finite real weights.")
        if filt.ndim == 1:
            filt = filt[:, np.newaxis]
        if filt.shape[1] not in (1, X.shape[1]):
            raise ValueError("filt must have one column or as many columns as X.")

        width = len(filt)
        n_windows = len(X) - width + 1
        result = np.full(X.shape, np.nan)
        if n_windows > 0:
            start = width - 1 if self.nsides == 1 else (width - 1) // 2
            weights = np.broadcast_to(filt, (width, X.shape[1]))
            values = X.to_numpy(dtype=float, na_value=np.nan)
            for col in range(X.shape[1]):
                result[start : start + n_windows, col] = np.convolve(
                    values[:, col], weights[:, col], mode="valid"
                )
        return pd.DataFrame(result, index=X.index, columns=X.columns)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        return [{"filt": [0.25, 0.5, 0.25]}, {"filt": [1, -1], "nsides": 1}]
