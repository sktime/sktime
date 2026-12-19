#!/usr/bin/env python3 -u
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Class to apply bollinger bounds to a time series."""

__author__ = ["ishanpai"]
__all__ = ["Bollinger"]

import numpy as np
import pandas as pd

from sktime.datatypes._utilities import get_cutoff, get_index_for_series, update_data
from sktime.transformations.base import BaseTransformer


class Bollinger(BaseTransformer):
    """Apply Bollinger bands to a time series.

    The transformation works for univariate and multivariate timeseries.

    Parameters
    ----------
    window : int
        The window over which to compute the moving average and the standard deviation.

    k: float, default = 1
        Multiplier to determine how many stds the upper and lower bounds are from the
        moving average.

    memory : str, optional, default = "all"
        How much history from ``fit`` and ``update`` to use in ``transform``.

        * "all" : retain all observations.
        * "latest" : retain only the last ``window`` observations.
        * "none" : compute the bands using only the data passed to ``transform``.

    Examples
    --------
    >>> from sktime.transformations.bollinger import Bollinger
    >>> from sktime.datasets import load_airline
    >>> y = load_airline()
    >>> transformer = Bollinger(window=12, k=1)
    >>> y_transform = transformer.fit_transform(y)
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["ishanpai"],
        # estimator type
        # --------------
        "scitype:transform-input": "Series",
        # what is the scitype of X: Series, or Panel
        "scitype:transform-output": "Series",
        # what scitype is returned: Primitives, Series, Panel
        "scitype:instancewise": False,  # is this an instance-wise transform?
        "X_inner_mtype": ["pd.DataFrame", "pd.Series"],
        # which mtypes do _fit/_predict support for X?
        "y_inner_mtype": "None",  # which mtypes do _fit/_predict support for y?
        "fit_is_empty": False,
        "transform-returns-same-time-index": True,
        "capability:multivariate": True,
        "capability:inverse_transform": False,
        "capability:categorical_in_X": False,
        # Manage the rolling history in _fit and _update according to memory.
        "remember_data": False,
    }

    def __init__(self, window, k=1, memory="all"):
        if window <= 1:
            raise ValueError(f"window must be greater than 1, passed {window}")
        if k <= 0:
            raise ValueError(f"k must be positive, passed {k}")
        self.window = window
        self.k = k
        self.memory = memory

        super().__init__()

    def _fit(self, X, y=None):
        """Fit transformer to X and y.

        private _fit containing the core logic, called from fit

        Parameters
        ----------
        X : pd.Series or pd.DataFrame
            Data to fit transform to
        y : ignored argument for interface compatibility
            Additional data, e.g., labels for transformation

        Returns
        -------
        self: a fitted instance of the estimator
        """
        self._history = None
        return self._update(X)

    def update(self, X, y=None, update_params=True):
        """Record observations according to the configured memory policy.

        Bollinger has no parameters to re-estimate. Even when ``update_params``
        is False, new observations still contribute to future rolling windows.
        NumPy updates append observations. For indexed updates, the incoming
        rows replace the history at the same timestamps, preserving ties.
        """
        # The base conversion would give every array a fresh index starting at 0.
        history = getattr(self, "_history", None)
        if (
            history is not None
            and isinstance(X, np.ndarray)
            and X.ndim in (1, 2)
            and len(X)
        ):
            X = self._index_array_update(X)

        # BaseTransformer skips _update entirely when update_params is False.
        return super().update(X=X, y=y, update_params=True)

    def _index_array_update(self, X):
        """Continue the time index and column labels of the retained observations."""
        history = self._history
        if isinstance(history, pd.Series):
            history = history.to_frame()
        cutoff = self._history_cutoff
        if isinstance(cutoff, (pd.DatetimeIndex, pd.PeriodIndex)):
            if cutoff.freq is None:
                raise ValueError(
                    "Use an indexed update when the time frequency is unknown."
                )
            make_index = (
                pd.period_range if isinstance(cutoff, pd.PeriodIndex) else pd.date_range
            )
            index = make_index(cutoff[0], periods=len(X) + 1, freq=cutoff.freq)[1:]
        else:
            index = get_index_for_series(X, cutoff=int(cutoff[0]) + 1)
        return pd.DataFrame(
            X, index=index.rename(history.index.name), columns=history.columns
        )

    def _update(self, X, y=None):
        """Merge new observations before applying the memory limit."""
        if X is None or X.empty or self.memory not in ("all", "latest"):
            return self

        history = self._with_history(X)
        # Merging can drop the frequency or infer calendar days from weekdays.
        # Let pandas validate the previous calendar against every timestamp.
        if (
            self._history is not None
            and isinstance(self._history_cutoff, pd.DatetimeIndex)
            and self._history_cutoff.freq is not None
            and isinstance(history.index, pd.DatetimeIndex)
            and history.index.freq != self._history_cutoff.freq
        ):
            try:
                history.index = pd.DatetimeIndex(
                    history.index, freq=self._history_cutoff.freq
                )
            except ValueError:
                # A gap or a repeated timestamp can invalidate the calendar.
                pass

        # Inferring a datetime frequency may require more than the retained window.
        self._history_cutoff = get_cutoff(history, return_index=True)
        if self.memory == "latest":
            history = history.iloc[-self.window :]
        self._history = history
        return self

    def _with_history(self, X):
        """Match history to the incoming container to preserve output columns."""
        history = self._history
        if history is None or X.empty:
            return X

        if history.ndim != X.ndim:
            frame = X if isinstance(X, pd.DataFrame) else history
            if frame.shape[1] != 1:
                raise ValueError("A Series can only be combined with a single column.")
            if isinstance(X, pd.Series):
                history = history.iloc[:, 0]
            else:
                history = history.to_frame(name=X.columns[0])

        if history.index.has_duplicates or X.index.has_duplicates:
            # combine_first cannot reindex repeated labels. Replace each matching
            # timestamp as a group and retain the order within each group.
            keep = history.loc[~history.index.isin(X.index)]
            return pd.concat([keep, X]).sort_index(kind="stable")

        return update_data(X=history, X_new=X)

    def _transform(self, X, y=None):
        """Transform X and return a transformed version.

        private _transform containing the core logic, called from transform

        Parameters
        ----------
        X : pd.Series or pd.DataFrame
            Data to be transformed
        y : ignored argument for interface compatibility
            Additional data, e.g., labels for transformation

        Returns
        -------
        Xt : pd.Series or pd.DataFrame, same type as X
            transformed version of X
        """
        X_orig_index = X.index

        X = self._with_history(X)

        Xt = _bollinger_transform(X, self.window, self.k)

        # Each label selects all its rows, so request it only once.
        return Xt.loc[X_orig_index.unique()]

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return ``"default"`` set.
            There are currently no reserved values for transformers.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            ``MyClass(**params)`` or ``MyClass(**params[i])`` creates a valid test
            instance.
            ``create_test_instance`` uses the first (or only) dictionary in ``params``
        """
        return [{"window": 12, "k": 1}, {"window": 2, "k": 1.2}]


def _bollinger_transform(df: pd.Series, window: int, k: float) -> pd.DataFrame:
    df_ma = df.rolling(window=window).mean()
    df_std = df.rolling(window=window).std()
    df_upper = df_ma + k * df_std
    df_lower = df_ma - k * df_std

    df_transformed = pd.concat(
        [df_ma, df_upper, df_lower], keys=("moving_average", "upper", "lower"), axis=1
    )

    return df_transformed
