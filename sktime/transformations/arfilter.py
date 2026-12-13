# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Autoregressive filtering with fitted initial conditions."""

__author__ = ["JohnsonLiu-2035"]
__all__ = ["ARFilter"]

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from sktime.datatypes import update_data
from sktime.transformations.base import BaseTransformer


class ARFilter(BaseTransformer):
    r"""Apply an autoregressive filter to each time series.

    Transform inputs :math:`x_t` into outputs :math:`z_t` by adding a weighted
    sum of previous outputs [1]_.

    .. math::

        z_t = x_t + \sum_{j=1}^p a_j z_{t-j}

    For example, a single coefficient of one computes a cumulative sum.
    The inverse subtracts the same weighted sum to recover the input.

    Parameters
    ----------
    ar_coeff : array-like of shape (p,)
        Finite real coefficients in lag order. The first coefficient
        multiplies the previous output. The same coefficients apply to
        every column. Use stable coefficients for bounded responses to
        bounded inputs.

    Notes
    -----
    ``fit`` filters the training series from an initial state of zero and
    saves the history. ``transform`` and ``inverse_transform`` start from the
    state immediately before the first input timestamp, using only earlier
    training observations. Thus ``fit_transform`` starts from zero, and a
    later block continues from the filtered training values. ``update``
    incorporates new or revised observations into the fitted history.

    Rows within a block are consecutive filter steps, even if the time labels
    have gaps. Supply all intervening steps when inverting a forecast.
    Use a pandas time index to continue across blocks. NumPy inputs have
    a fresh index starting at zero on each call. Inputs must be finite.
    For panels, pass instances in the same order as in ``fit``.

    References
    ----------
    .. [1] statsmodels, ``statsmodels.tsa.filters.filtertools.recursive_filter``.
       https://www.statsmodels.org/stable/generated/statsmodels.tsa.filters.filtertools.recursive_filter.html

    Examples
    --------
    >>> import pandas as pd
    >>> from sktime.transformations.arfilter import ARFilter
    >>> x = pd.Series([4.0, 2.0, 1.0, 0.0])
    >>> ar = ARFilter(ar_coeff=[0.5])
    >>> ar.fit_transform(x.iloc[:2]).tolist()
    [4.0, 4.0]
    >>> z = ar.transform(x.iloc[2:])
    >>> z.tolist()
    [3.0, 1.5]
    >>> ar.inverse_transform(z).tolist()
    [1.0, 0.0]
    """

    _tags = {
        "authors": ["JohnsonLiu-2035"],
        "scitype:transform-input": "Series",
        "scitype:transform-output": "Series",
        "scitype:instancewise": True,
        "X_inner_mtype": "pd.DataFrame",
        "fit_is_empty": False,
        "capability:multivariate": True,
        "capability:categorical_in_X": False,
        "capability:missing_values": False,
        "capability:inverse_transform": True,
        "transform-returns-same-time-index": True,
        "tests:specific": ["sktime.transformations.tests.test_arfilter"],
    }

    def __init__(self, ar_coeff):
        self.ar_coeff = ar_coeff
        super().__init__()

    def _fit(self, X, y=None):
        """Filter the training observations and save the final delay state."""
        try:
            coeff = np.asarray(self.ar_coeff)
        except ValueError as exc:
            raise ValueError("ar_coeff must be a vector of real numbers.") from exc
        if coeff.ndim != 1 or not coeff.size or coeff.dtype.kind not in "iuf":
            raise ValueError("ar_coeff must be a non-empty vector of real numbers.")
        with np.errstate(over="ignore"):
            coeff = coeff.astype(float)
        if not np.isfinite(coeff).all():
            raise ValueError("ar_coeff must contain finite values.")
        self._poly = np.r_[1.0, -coeff]
        self._history = X.copy()
        self._state = self._state_after(X)
        return self

    def _state_after(self, X):
        """Compute the filter state at the end of a training prefix."""
        state = np.zeros((len(self._poly) - 1, X.shape[1]))
        if len(X):
            _, state = self._apply(_values(X), state)
        return state

    def _column_positions(self, X):
        """Match columns to fitted channels, including reordered inputs."""
        positions = self._history.columns.get_indexer(X.columns)
        if len(positions) != self._history.shape[1] or (positions < 0).any():
            raise ValueError("X must have the same columns as in fit.")
        return positions

    def _transform(self, X, y=None):
        """Apply the recursion without changing the fitted state."""
        return self._filter(X, inverse=False)

    def _inverse_transform(self, X, y=None):
        """Remove the autoregressive contribution from the filtered values."""
        return self._filter(X, inverse=True)

    def _filter(self, X, inverse):
        """Use only training observations strictly before the input block."""
        positions = self._column_positions(X)
        if not len(X):
            return X.astype(float)
        end = self._history.index.searchsorted(X.index[0])
        if end == len(self._history):
            state = self._state
        else:
            state = self._state_after(self._history.iloc[:end])
        result, _ = self._apply(_values(X), state[:, positions], inverse)
        return pd.DataFrame(result, index=X.index, columns=X.columns)

    def _apply(self, values, state, inverse=False):
        """Run the filter and guard against overflow in the recurrence."""
        # The inverse subtracts the lag contributions carried by the delays.
        if inverse:
            b, a, state = self._poly, [1.0], -state
        else:
            b, a = [1.0], self._poly
        result, final = lfilter(b, a, values, axis=0, zi=state)
        if not np.isfinite(result).all() or not np.isfinite(final).all():
            raise ValueError("ARFilter overflowed. Check ar_coeff and input scale.")
        return result, final

    def _update(self, X, y=None):
        """Advance the filter on new observations or replay revised history."""
        self._column_positions(X)
        if not len(X):
            return self
        X = X.loc[:, self._history.columns]
        values = _values(X)
        if len(self._history) and X.index[0] <= self._history.index[-1]:
            history = update_data(self._history, X)
            state = self._state_after(history)
        else:
            _, state = self._apply(values, self._state)
            history = pd.concat([self._history, X])
        self._history = history
        self._state = state
        return self

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        return [{"ar_coeff": [0.5]}, {"ar_coeff": [0.7, -0.2]}]


def _values(X):
    """Convert nullable numeric input and reject gaps before filtering."""
    values = X.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError("ARFilter requires finite observations.")
    return values
