# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Implements EnbPIForecaster."""

import numpy as np
import pandas as pd
from skbase.utils.dependencies import _check_soft_dependencies
from sklearn.base import clone
from sklearn.utils import check_random_state

from sktime.forecasting.base import BaseForecaster
from sktime.forecasting.naive import NaiveForecaster

__all__ = ["EnbPIForecaster"]
__author__ = ["benheid"]


def _build_forward_index(cur_index, n):
    """Build a length-``n`` forward index continuing after ``cur_index[-1]``."""
    if isinstance(cur_index, pd.RangeIndex):
        step = cur_index.step
        start = cur_index[-1] + step
        return pd.RangeIndex(
            start=start, stop=start + n * step, step=step, name=cur_index.name
        )
    if isinstance(cur_index, pd.DatetimeIndex):
        freq = cur_index.freq or pd.infer_freq(cur_index)
        if freq is None:
            raise ValueError(
                "Cannot infer frequency for DatetimeIndex when updating "
                "EnbPIForecaster with indexless NumPy data."
            )
        new_index = pd.date_range(
            start=cur_index[-1], periods=n + 1, freq=freq, name=cur_index.name
        )[1:]
        if new_index.dtype != cur_index.dtype and hasattr(new_index, "as_unit"):
            new_index = new_index.as_unit(cur_index.unit)
        return new_index
    if isinstance(cur_index, pd.PeriodIndex):
        return pd.period_range(
            start=cur_index[-1] + 1, periods=n, freq=cur_index.freq, name=cur_index.name
        )
    if pd.api.types.is_integer_dtype(cur_index.dtype):
        start = cur_index[-1] + 1
        return pd.Index(
            range(start, start + n), dtype=cur_index.dtype, name=cur_index.name
        )
    raise ValueError(
        f"Cannot align indexless NumPy update with index type "
        f"{type(cur_index).__name__}."
    )


def _is_zero_based_int_index(index):
    """Return True if ``index`` is equivalent to ``pd.RangeIndex(len(index))``."""
    if isinstance(index, pd.RangeIndex):
        return index.start == 0 and index.step == 1
    return (
        len(index) > 0
        and pd.api.types.is_integer_dtype(index.dtype)
        and index.equals(pd.RangeIndex(len(index)))
    )


class EnbPIForecaster(BaseForecaster):
    """
    Ensemble Bootstrap Prediction Interval Forecaster.

    The forecaster combines sktime forecasters, with tsbootstrap bootstrappers
    and the EnbPI algorithm [1] implemented in fortuna using the
    tutorial from this blogpost [2].

    The forecaster is similar to the the bagging forecaster and performs
    internally the following steps.

    For training:

    1. Uses a bootstrap transformer to generate bootstrap samples
        and returning the corresponding indices of the original time
        series. Note that the bootstrap transformer must be able to
        return indices of the original time series as an additional column.
        I.e., the ``bootstrap_transformer`` must have the
        ``capability:bootstrap_indices`` tag, and its parameter
        ``return_indices`` must be set to True.
    2. Fit a forecaster on the first n - max(fh) values of each
        bootstrap sample
    3. Uses each forecaster to predict the last max(fh) values of each
        bootstrap sample

    For Prediction:

    1. Average the predictions of each fitted forecaster using the
        aggregation function

    For Probabilistic Forecasting:

    1. Calculate the point forecast by average the prediction of each
        fitted forecaster using the aggregation function
    2. Passes the indices of the bootstrapped samples, the predictions
        from the fit call, the point prediction of the test set, and
        the desired error rate to the EnbPI algorithm to calculate the
        prediction intervals.
        For more information on the EnbPI algorithm, see the references
        and the documentation of the EnbPI class in aws-fortuna.

    Parameters
    ----------
    forecaster : estimator
        The base forecaster to fit to each bootstrap sample.
    bootstrap_transformer : tsbootstrap.BootstrapTransformer
        The transformer to fit to the target series to generate bootstrap samples.
        This transformer must be able to return the indices of the original
        time series as an additional column. I.e., the ``bootstrap_transformer``
        must have the
        ``capability:bootstrap_indices`` tag, and its parameter
        ``return_indices`` must be set to True.
    random_state : int, RandomState instance or None, default=None
        Random state for reproducibility.
    aggregation_function : str, default="mean"
        The aggregation function to use for combining the predictions of the
        fitted forecasters. Either "mean" or "median".

    Examples
    --------
    >>> import numpy as np
    >>> from tsbootstrap import MovingBlockBootstrap
    >>> from sktime.forecasting.enbpi import EnbPIForecaster
    >>> from sktime.forecasting.naive import NaiveForecaster
    >>> from sktime.datasets import load_airline
    >>> from sktime.transformations.difference import Differencer
    >>> from sktime.transformations.detrend import Deseasonalizer
    >>> from sktime.forecasting.base import ForecastingHorizon
    >>> y = load_airline()
    >>> forecaster = Differencer(lags=[1]) * Deseasonalizer(sp=12) * EnbPIForecaster(
    ...    forecaster=NaiveForecaster(sp=12),
    ...    bootstrap_transformer=MovingBlockBootstrap(n_bootstraps=10))
    >>> fh = ForecastingHorizon(np.arange(1, 13))
    >>> forecaster.fit(y, fh=fh)
    TransformedTargetForecaster(...)
    >>> res = forecaster.predict()
    >>> res_int = forecaster.predict_interval(coverage=[0.5])

    References
    ----------
    .. [1] Chen Xu & Yao Xie (2021). Conformal Prediction Interval for Dynamic
    Time-Series.
    .. [2] Valeriy Manokhin, PhD, MBA, CQF. Demystifying EnbPI: Mastering Conformal
    Prediction Forecasting
    """

    _tags = {
        "category": ["composition"],
        "authors": ["benheid"],
        "python_dependencies": ["tsbootstrap>=0.1.0"],
        "capability:multivariate": False,  # which y are fine? False/True
        "capability:exogenous": True,  # does estimator ignore the exogenous X?
        "capability:missing_values": False,  # can estimator handle missing data?
        "y_inner_mtype": "pd.DataFrame",
        # which types do _fit, _predict, assume for y?
        "X_inner_mtype": "pd.DataFrame",
        # which types do _fit, _predict, assume for X?
        "X-y-must-have-same-index": True,  # can estimator handle different X/y index?
        "requires-fh-in-fit": True,  # like AutoETS overwritten if forecaster not None
        "enforce_index_type": None,  # like AutoETS overwritten if forecaster not None
        "capability:insample": False,  # can the estimator make in-sample predictions?
        "capability:pred_int": True,  # can the estimator produce prediction intervals?
        "capability:pred_int:insample": False,  # ... for in-sample horizons?
        "capability:update": True,  # can estimator update its parameters with new data?
        "tests:skip_all": True,  # skip all tests temporarily, issue tracked in #10083
    }

    def __init__(
        self,
        forecaster=None,
        bootstrap_transformer=None,
        random_state=None,
        aggregation_function="mean",
    ):
        self.forecaster = forecaster
        self.forecaster_ = (
            forecaster.clone() if forecaster is not None else NaiveForecaster()
        )
        self.bootstrap_transformer = bootstrap_transformer
        self.random_state = random_state
        self.aggregation_function = aggregation_function
        if self.aggregation_function == "mean":
            self._aggregation_function = np.mean
        elif self.aggregation_function == "median":
            self._aggregation_function = np.median
        else:
            raise ValueError(
                f"Aggregation function {self.aggregation_function} not supported. "
                f"Please choose either 'mean' or 'median'."
            )

        super().__init__()

        if bootstrap_transformer.get_tag("object_type") == "bootstrap":
            from sktime.transformations.bootstrap import TSBootstrapAdapter

            self.bootstrap_transformer_ = TSBootstrapAdapter(
                bootstrap_transformer, return_indices=True
            )
        else:
            self.bootstrap_transformer_ = bootstrap_transformer

        if self.bootstrap_transformer is None:
            from sktime.transformations.bootstrap import MovingBlockBootstrapTransformer

            mbb = MovingBlockBootstrapTransformer(return_indices=True)
            self.bootstrap_transformer_ = mbb

        bs_capable = self.bootstrap_transformer_.get_tag(
            "capability:bootstrap_index", False, raise_error=False
        )
        if not bs_capable or not self.bootstrap_transformer_.return_indices:
            raise ValueError(
                "Error in EnbPIForecaster: "
                "The bootstrap_transformer needs to be able to "
                "return bootstrap indices, i.e., it must have the tag "
                "'capability:bootstrap_index' and the parameter "
                "'return_indices' must be set to True."
            )

    def _fit(self, X, y, fh=None):
        self._cur_y = y
        self._calib_y = y.copy()
        self._cur_X = X
        self._fh = fh
        self._y_ix_names = y.index.names

        # random state handling passed into input estimators
        self.random_state_ = check_random_state(self.random_state)

        # fit/transform the transformer to obtain bootstrap samples
        bs_ts_index = self.bootstrap_transformer_.fit_transform(y)

        self.indexes = bs_ts_index["resampled_index"].values.reshape((-1, len(y)))
        bootstrapped_ts = bs_ts_index[y.columns]

        self.forecasters = []
        self._preds = []
        # Fit Models per Bootstrap Sample
        for bs_index in bootstrapped_ts.index.get_level_values(0).unique():
            bs_ts = bootstrapped_ts.loc[bs_index]
            bs_df = pd.DataFrame(bs_ts, index=y.index)
            forecaster = clone(self.forecaster_)
            forecaster.fit(y=bs_df, fh=fh, X=X)
            self.forecasters.append(forecaster)
            prediction = forecaster.predict(fh=y.index, X=X)
            self._preds.append(prediction)

        return self

    def _check_X_y(self, X=None, y=None, y_inner_mtype=None, multivariate=None):
        self._X_is_ndarray = isinstance(X, np.ndarray)
        return super()._check_X_y(
            X=X, y=y, y_inner_mtype=y_inner_mtype, multivariate=multivariate
        )

    def _get_pred_X(self, X):
        if X is None:
            return self._cur_X
        if self._cur_X is None:
            return X
        return X.combine_first(self._cur_X)

    def _predict(self, X, fh=None):
        # Calculate Prediction Intervals using Bootstrap Samples
        X_pred = self._get_pred_X(X)
        preds = [forecaster.predict(fh=fh, X=X_pred) for forecaster in self.forecasters]

        return pd.DataFrame(
            self._aggregation_function(np.stack(preds, axis=0), axis=0),
            index=list(fh.to_absolute(self.cutoff)),
            columns=self._get_varnames(),
        )

    def _predict_interval(self, fh, X, coverage):
        from sktime.libs._aws_fortuna_enbpi.enbpi import EnbPI

        X_pred = self._get_pred_X(X)
        preds = []
        for forecaster in self.forecasters:
            preds.append(forecaster.predict(fh=fh, X=X_pred).values)

        train_targets = self._calib_y.copy()
        train_targets.index = pd.RangeIndex(len(train_targets))
        intervals = []
        for cov in coverage:
            conformal_intervals = EnbPI(self.aggregation_function).conformal_interval(
                bootstrap_indices=self.indexes,
                bootstrap_train_preds=np.stack(self._preds),
                bootstrap_test_preds=np.stack(preds),
                train_targets=train_targets.values,
                error=1 - cov,
            )
            intervals.append(conformal_intervals.reshape(-1, 2))

        cols = self._get_columns(method="predict_interval", coverage=coverage)
        fh_absolute_idx = fh.to_absolute_index(self.cutoff)
        pred_int = pd.DataFrame(
            np.concatenate(intervals, axis=1), index=fh_absolute_idx, columns=cols
        )
        return pred_int

    def _update(self, y, X=None, update_params=True):
        """Update cutoff value and, optionally, fitted parameters.

        Parameters
        ----------
        y : pd.Series, pd.DataFrame, or np.array
            Target time series to which to fit the forecaster.
        X : pd.DataFrame, optional (default=None)
            Exogeneous data
        update_params : bool, optional (default=True)
            whether model parameters should be updated

        Returns
        -------
        self : reference to self
        """
        from sktime.datatypes import update_data

        is_indexless = getattr(self, "_y_mtype_last_seen", None) == "np.ndarray"
        X_is_ndarray = getattr(self, "_X_is_ndarray", False)
        if is_indexless and len(self._cur_y) > 0:
            y_orig_index = y.index
            new_index = _build_forward_index(self._cur_y.index, len(y))
            y = y.copy()
            y.index = new_index
            if y.shape[1] == self._cur_y.shape[1]:
                y.columns = self._cur_y.columns
            if X is not None:
                if X.index.equals(y_orig_index):
                    X = X.copy()
                    X.index = new_index
                elif _is_zero_based_int_index(X.index):
                    X = X.copy()
                    X.index = _build_forward_index(self._cur_y.index, len(X))
                if (
                    X_is_ndarray
                    and self._cur_X is not None
                    and X.shape[1] == self._cur_X.shape[1]
                    and _is_zero_based_int_index(X.columns)
                    and not X.columns.equals(self._cur_X.columns)
                ):
                    X = X.copy()
                    X.columns = self._cur_X.columns

        new_cur_y = update_data(self._cur_y, y)
        if X is not None:
            new_cur_X = update_data(self._cur_X, X) if self._cur_X is not None else X
        else:
            new_cur_X = self._cur_X

        if is_indexless and self.get_config()["remember_data"]:
            self._y = new_cur_y.copy()
            if X is not None:
                self._X = new_cur_X.copy()

        if update_params:
            self._cur_y = new_cur_y
            self._cur_X = new_cur_X
            self.fit(y=self._cur_y, X=self._cur_X, fh=self._fh)
        else:
            self._set_cutoff_from_y(new_cur_y)
            self._cur_y = new_cur_y
            self._cur_X = new_cur_X
            for forecaster in self.forecasters:
                cutoff = forecaster.cutoff
                if cutoff is None:
                    y_new = y
                else:
                    cutoff_val = cutoff[0] if isinstance(cutoff, pd.Index) else cutoff
                    y_new = y.loc[y.index > cutoff_val]
                if len(y_new) > 0:
                    X_new = X.loc[X.index.isin(y_new.index)] if X is not None else None
                    forecaster.update(y=y_new, X=X_new, update_params=False)
        return self

    @classmethod
    def get_test_params(cls):
        """Return testing parameter settings for the estimator.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            ``MyClass(**params)`` or ``MyClass(**params[i])`` creates a valid test
            instance.
            ``create_test_instance`` uses the first (or only) dictionary in ``params``
        """
        from sktime.transformations.bootstrap import MovingBlockBootstrapTransformer

        params = [
            {
                "bootstrap_transformer": MovingBlockBootstrapTransformer(
                    return_indices=True
                ),
            }
        ]
        if _check_soft_dependencies("tsbootstrap", severity="none"):
            from tsbootstrap import BlockBootstrap

            params.append(
                {
                    "forecaster": NaiveForecaster(),
                    "bootstrap_transformer": BlockBootstrap(),
                }
            )

        return params
