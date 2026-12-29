# !/usr/bin/env python3 -u
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Implements TrendForecaster."""

__author__ = ["tensorflow-as-tf", "mloning", "aiwalter", "fkiraly"]
__all__ = ["TrendForecaster"]

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LinearRegression

from sktime.forecasting.base import BaseForecaster
from sktime.forecasting.trend._util import (
    _get_X_numpy_int_from_pandas,
    _trend_time_origin,
)


class TrendForecaster(BaseForecaster):
    r"""Trend based forecasts of time series data, regressing values on index.

    Uses an ``sklearn`` regressor specified by the ``regressor`` parameter
    to perform regression on time series values against their corresponding indices,
    providing trend-based forecasts:

    In ``fit``, for input time series :math:`(v_i, t_i), i = 1, \dots, T`,
    where :math:`v_i` are values and :math:`t_i` are time stamps,
    fits an ``sklearn`` model :math:`v_i = f(t_i) + \epsilon_i`, where :math:`f` is
    the model fitted when ``regressor.fit`` is passed ``X`` = vector of :math:`t_i`,
    and ``y`` = vector of :math:`v_i`.

    In ``predict``, for a new time point :math:`t_*`, predicts :math:`f(t_*)`,
    where :math:`f` is the function as fitted above in ``fit``.

    Default for ``regressor`` is linear regression = ``sklearn`` ``LinearRegression``,
    with default parameters.

    If time stamps are ``pd.DatetimeIndex``, fitted coefficients are in units
    of per days (to the power of the respective degree).
    If time stamps are ``pd.PeriodIndex``,
    coefficients are in units of (full) periods (to the power of the respective degree).

    Parameters
    ----------
    regressor : estimator object, default = None
        Define the regression model type. If not set, will default to
         sklearn.linear_model.LinearRegression

    Attributes
    ----------
    regressor_ : sklearn regressor estimator object
        The fitted regressor object. Clone of ``regressor``.

    Examples
    --------
    >>> from sktime.datasets import load_airline
    >>> from sktime.forecasting.trend import TrendForecaster
    >>> y = load_airline()
    >>> forecaster = TrendForecaster()
    >>> forecaster.fit(y)
    TrendForecaster(...)
    >>> y_pred = forecaster.predict(fh=3)
    """

    _tags = {
        "category": ["statistical"],
        "authors": ["tensorflow-as-tf", "mloning", "aiwalter", "fkiraly"],
        "maintainers": ["tensorflow-as-tf"],
        "capability:exogenous": False,
        "requires-fh-in-fit": False,
        "capability:missing_values": False,
        "y_inner_mtype": "pd.DataFrame",
        # CI and test flags
        # -----------------
        "tests:core": True,  # should tests be triggered by framework changes?
    }

    def __init__(self, regressor=None):
        # for default regressor, set fit_intercept=True
        self.regressor = regressor
        super().__init__()

    def _fit(self, y, X, fh):
        """Fit to training data.

        Parameters
        ----------
        y : pd.Series
            Target time series with which to fit the forecaster.
        X : pd.DataFrame, default=None
            Exogenous variables are ignored
        fh : int, list or np.array, optional (default=None)
            The forecasters horizon with the steps ahead to predict.

        Returns
        -------
        self : returns an instance of self.
        """
        self._cur_y = y
        if self.regressor is None:
            self.regressor_ = LinearRegression(fit_intercept=True)
        else:
            self.regressor_ = clone(self.regressor)

        # we regress index on series values
        # the sklearn X is obtained from the index of y
        # the sklearn y can be taken as the y seen here
        # Time is shifted to the first training stamp. See _trend_time_origin.
        X_absolute = _get_X_numpy_int_from_pandas(y.index)
        self._trend_origin_ = _trend_time_origin(X_absolute)
        X_sklearn = X_absolute - self._trend_origin_

        # fit regressor
        self.regressor_.fit(X_sklearn, y.iloc[:, 0])
        return self

    def update(self, y, X=None, update_params=True):
        """Update cutoff value and, optionally, fitted parameters.

        Overrides ``BaseForecaster.update`` so raw ``np.ndarray`` batches are
        appended after the existing index instead of being treated as index
        ``0..len(y)-1`` revisions.
        """
        if (
            isinstance(y, np.ndarray)
            and y.size > 0
            and self.is_fitted
            and not self._is_vectorized
        ):
            cur_y = getattr(self, "_cur_y", None)
            if (
                cur_y is not None
                and cur_y.shape[1] == 1
                and (y.ndim == 1 or (y.ndim == 2 and y.shape[1] == 1))
                and pd.api.types.is_integer_dtype(cur_y.index)
            ):
                step = (
                    cur_y.index.step
                    if isinstance(cur_y.index, pd.RangeIndex)
                    else 1
                )
                start = int(cur_y.index[-1]) + step
                index = pd.RangeIndex(
                    start=start, stop=start + len(y) * step, step=step
                )
                from sktime.datatypes import check_is_scitype

                valid, _, orig_metadata = check_is_scitype(
                    y, scitype="Series", return_metadata=[]
                )
                y_df = pd.DataFrame(y, index=index, columns=cur_y.columns)
                result = super().update(y=y_df, X=X, update_params=update_params)
                if valid:
                    self._y_metadata = orig_metadata
                    self._y_mtype_last_seen = orig_metadata["mtype"]
                return result
        return super().update(y=y, X=X, update_params=update_params)

    def _update(self, y, X=None, update_params=True):
        """Update cutoff value and, optionally, fitted parameters.

        Parameters
        ----------
        y : pd.DataFrame
            Target time series with which to update the forecaster.
        X : pd.DataFrame, default=None
            Exogenous variables are ignored.
        update_params : bool, default=True
            Whether model parameters should be updated.

        Returns
        -------
        self : returns an instance of self.
        """
        from sktime.datatypes import update_data

        if (
            y.shape[1] == 1
            and self._cur_y.shape[1] == 1
            and y.columns[0] != self._cur_y.columns[0]
        ):
            y = y.copy()
            y.columns = self._cur_y.columns

        self._cur_y = update_data(self._cur_y, y)
        if update_params:
            self._fit(y=self._cur_y, X=X, fh=self._fh)
            self._set_cutoff_from_y(self._cur_y)
        return self

    def _predict(self, fh=None, X=None):
        """Make forecasts for the given forecast horizon.

        Parameters
        ----------
        fh : int, list or np.array
            The forecast horizon with the steps ahead to predict
        X : pd.DataFrame, default=None
            Exogenous variables (ignored)

        Returns
        -------
        y_pred : pd.Series
            Point predictions for the forecast
        """
        # use relative fh as time index to predict
        fh = self.fh.to_absolute_index(self.cutoff)
        origin = getattr(self, "_trend_origin_", 0.0)
        X_sklearn = _get_X_numpy_int_from_pandas(fh) - origin
        y_pred_sklearn = self.regressor_.predict(X_sklearn)
        cols = self._get_varnames()
        y_pred = pd.DataFrame(y_pred_sklearn, index=fh, columns=cols)
        return y_pred

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return ``"default"`` set.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            ``MyClass(**params)`` or ``MyClass(**params[i])`` creates a valid test
            instance.
            ``create_test_instance`` uses the first (or only) dictionary in ``params``
        """
        from sklearn.ensemble import RandomForestRegressor

        params_list = [{}, {"regressor": RandomForestRegressor()}]

        return params_list
