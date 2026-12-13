"""Multiple-input, single-output linear filter."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

__author__ = ["JohnsonLiu-2035"]
__all__ = ["MISOFilter"]

import numpy as np
import pandas as pd

from sktime.transformations.base import BaseTransformer


def _coefficients(values, name):
    """Coerce an array of finite real coefficients."""
    try:
        array = np.asarray(values)
    except ValueError as exc:
        raise ValueError(f"{name} must be a rectangular array.") from exc
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numeric coefficients.")
    with np.errstate(over="ignore", under="ignore"):
        result = array.astype(float, copy=False)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite coefficients.")
    if np.any((array != 0) & (result == 0)):
        raise ValueError(f"Converting {name} to float caused underflow.")
    return result


class MISOFilter(BaseTransformer):
    r"""Combine current and lagged inputs into one autoregressive output series.

    A multiple-input, single-output (MISO) filter computes a weighted sum of
    input channels at each lag, then filters the sum using past output values.
    For example, two sensors can contribute to one signal with different delays.

    Parameters
    ----------
    ar : array-like of shape (p + 1,), default=(1.0,)
        Coefficients of the output polynomial, starting at lag zero.
        The first coefficient must be nonzero. For example, ``[1, -0.5]``
        adds half the previous output to the combined input.
    ma : array-like of shape (q + 1, n_channels) or (q + 1,), default=(1.0,)
        Input weights. Row zero acts on the current observation, row one on
        the preceding observation, and so on. Columns match the input columns
        by position. A one-dimensional vector applies the same lag weights to
        every channel. The default sums the current inputs.
    initial : array-like of shape (p,), optional, default=None
        Output history immediately before the first observation, most recent
        first. Defaults to zeros. Inputs before the first observation are zero.

    Notes
    -----
    With input :math:`x` and output :math:`y`, the filter solves [1]_

    .. math::

        \sum_{i=0}^{p} a_i y_{t-i}
        = \sum_{j=0}^{q} \sum_{k=1}^{d} b_{jk} x_{t-j,k},

    where :math:`a` is ``ar`, :math:`b` is ``ma`, and :math:`d` is the
    number of input channels. Supply at least one channel of finite real
    values. Lags count rows. Each transform starts from ``initial``
    independently for each instance. The output has the input time index
    and a single column named ``miso`` for DataFrame inputs.

    Coefficients are normalized by ``ar[0]``. The filter raises a
    ``ValueError`` if normalization overflows or rounds a nonzero
    coefficient to zero.

    References
    ----------
    .. [1] statsmodels, `miso_lfilter
       <https://www.statsmodels.org/stable/generated/statsmodels.tsa.filters.filtertools.miso_lfilter.html>`_.

    Examples
    --------
    Add the current reading of the first sensor to the previous reading
    of the second sensor, then carry half the last output forward.

    >>> import pandas as pd
    >>> from sktime.transformations.misofilter import MISOFilter
    >>> X = pd.DataFrame({"first": [2, 4, 8], "second": [3, 5, 7]})
    >>> filt = MISOFilter(ar=[1, -0.5], ma=[[1, 0], [0, 1]])
    >>> filt.fit_transform(X)["miso"].tolist()
    [2.0, 8.0, 17.0]

    Use a common first difference on the sum of both channels.

    >>> MISOFilter(ma=[1, -1]).fit_transform(X)["miso"].tolist()
    [5.0, 4.0, 6.0]
    """

    _tags = {
        "authors": ["JohnsonLiu-2035"],
        "X_inner_mtype": "pd.DataFrame",
        "fit_is_empty": True,
        "capability:multivariate": True,
        "capability:categorical_in_X": False,
        "transform-returns-same-time-index": True,
    }

    def __init__(self, ar=(1.0,), ma=(1.0,), initial=None):
        self.ar = ar
        self.ma = ma
        self.initial = initial
        super().__init__()

    def __post_init__(self):
        """Check the polynomials and normalize their leading output coefficient."""
        ar = _coefficients(self.ar, "ar")
        ma = _coefficients(self.ma, "ma")
        if ar.ndim != 1 or ar.size == 0 or ar[0] == 0:
            raise ValueError("ar must be a vector with a nonzero first coefficient.")
        if ma.ndim not in (1, 2) or ma.size == 0:
            raise ValueError("ma must be a nonempty vector or matrix.")

        with np.errstate(over="ignore", under="ignore"):
            self._ar = ar / ar[0]
            self._ma = ma / ar[0]
        if not np.isfinite(self._ar).all() or not np.isfinite(self._ma).all():
            raise ValueError("Normalizing by ar[0] must give finite coefficients.")
        if np.any((ar != 0) & (self._ar == 0)) or np.any((ma != 0) & (self._ma == 0)):
            raise ValueError("Normalizing by ar[0] caused coefficient underflow.")

        if self.initial is None:
            self._initial = None
        else:
            self._initial = _coefficients(self.initial, "initial")
            if self._initial.shape != (len(ar) - 1,):
                raise ValueError("initial must be a vector of length len(ar) - 1.")

    def _transform(self, X, y=None):
        """Apply the input and output polynomials to one instance."""
        if X.shape[1] == 0:
            raise ValueError("X must have at least one input channel.")
        ma = self._ma
        if ma.ndim == 1:
            ma = np.broadcast_to(ma[:, None], (len(ma), X.shape[1]))
        elif ma.shape[1] != X.shape[1]:
            raise ValueError("ma must have one column per input channel.")

        if any(dtype.kind == "c" for dtype in X.dtypes):
            raise ValueError("X must contain real values.")
        values = X.to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(values).all():
            raise ValueError("X must contain only finite values.")

        n = len(X)
        output = np.zeros(n)
        with np.errstate(over="ignore", invalid="ignore"):
            # Only observed inputs contribute, with zero history before row 0.
            for lag, weights in enumerate(ma[:n]):
                output[lag:] += values[: n - lag] @ weights

            if len(self._ar) > 1 and n:
                from scipy.signal import lfilter, lfiltic

                state = np.zeros(len(self._ar) - 1)
                if self._initial is not None:
                    state = lfiltic([1.0], self._ar, self._initial)
                output, _ = lfilter([1.0], self._ar, output, zi=state)
        if not np.isfinite(output).all():
            raise ValueError("The filter produced non-finite output.")
        return pd.DataFrame({"miso": output}, index=X.index)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return default and recursive filter settings for estimator tests."""
        return [{}, {"ar": (1.0, -0.25), "ma": (1.0, -1.0), "initial": (2.0,)}]
