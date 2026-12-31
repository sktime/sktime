"""
Implements a residual boosting forecaster.

Which is an easy way to turn a forecaster without exogenous capability into one with.
"""

# copyright: sktime developers, BSD-3-Clause

__all__ = ["ResidualBoostingForecaster"]
__author__ = ["Sanchay117", "felipeangelimvieira"]

import pandas as pd
from skbase.utils.dependencies import _check_soft_dependencies
from sklearn.base import clone

from sktime.datatypes import update_data
from sktime.forecasting.base import BaseForecaster, ForecastingHorizon


class ResidualBoostingForecaster(BaseForecaster):
    """Residual boosting forecast fitting one forecaster on residuals of another.

    Residual boosting can be used for:

    * improving forecasts from one forecaster with another, by using either
      as ``base_forecaster`` or ``residual_forecaster``
    * adding exogenous capability to a forecaster, by using it as
      ``residual_forecaster``, and fitting it
      on the residuals of an exogenous capable ``base_forecaster``
    * adding probabilistic forecasting capability to a forecaster,
      by using it as ``base_forecaster``,
      and adding probability forecasts from a probabilistic forecaster
      used as ``residual_forecaster``

    In ``fit``: fits ``base_forecaster`` to ``y`` and ``X``,
    computes in-sample residuals, and fits ``residual_forecaster``
    to the residuals and ``X``. A separate copy of ``base_forecaster``
    is fitted for the requested horizon. Pass ``fh`` to ``fit`` if either
    component requires it.

    In ``predict``, it predicts with both ``base_forecaster``
    and ``residual_forecaster``, and returns the sum of the two.

    An update with ``update_params=True`` refits on all observations seen so
    far, recomputing the in-sample residuals. With ``update_params=False``,
    the base forecaster receives the new observations and the residual
    forecaster receives their errors, keeping fitted parameters fixed.
    If the base fixes its horizon at fit, the booster trains a step-zero
    copy for these updates. Components retain their own pooling settings.
    For panels, a common in-sample horizon can include dates without a
    target for a particular series. Only for these unused prediction rows,
    the booster carries forward the series' previous predictors (or uses its
    first row before the series starts). Only observed targets create errors.

    Probabilistic forecasts are obtained by shifting quantiles of the residuals
    forecast by ``residual_forecaster`` by the point forecast of the
    ``base_forecaster``. This requires ``residual_forecaster`` to support
    probabilistic forecasts, but not ``base_forecaster``.

    Parameters
    ----------
    base_forecaster : sktime forecaster
        Point-forecast model that may ignore X.
    residual_forecaster : sktime forecaster
        Model trained on the base model's in-sample residuals.

    Example
    -------
    >>> from sktime.datasets import load_longley
    >>> from sktime.forecasting.residual_booster import ResidualBoostingForecaster
    >>> from sktime.forecasting.naive import NaiveForecaster
    >>> from sktime.forecasting.compose import make_reduction
    >>> from sklearn.linear_model import LinearRegression
    >>> y, X = load_longley()
    >>> fh = 3
    >>> base = NaiveForecaster(strategy="last")
    >>> resid = make_reduction(
    ...     estimator=LinearRegression(),
    ...     strategy="recursive",
    ...     window_length=3,
    ... )
    >>> booster = ResidualBoostingForecaster(base, resid).fit(y, X=X, fh=fh)
    >>> y_pred = booster.predict(fh, X=X)
    """

    _tags = {
        "category": ["composition"],
        "authors": ["Sanchay117", "felipeangelimvieira"],
        "capability:pred_int": True,
        "capability:exogenous": True,
        "capability:missing_values": False,
        "fit_is_empty": False,
        "requires-fh-in-fit": False,
        "capability:categorical_in_X": False,
        "X_inner_mtype": ["pd.DataFrame", "pd-multiindex", "pd_multiindex_hier"],
        "y_inner_mtype": ["pd.DataFrame", "pd-multiindex", "pd_multiindex_hier"],
    }

    def __init__(self, base_forecaster, residual_forecaster):
        self.base_forecaster = base_forecaster
        self.residual_forecaster = residual_forecaster
        super().__init__()

    def __dynamic_tags__(self):
        """Dynamic tag setter logic for setting tag values condition on parameters.

        This method should be used for setting dynamic tags only.
        """
        exog = self.base_forecaster.get_tag(
            "capability:exogenous"
        ) or self.residual_forecaster.get_tag("capability:exogenous")

        miss = self.base_forecaster.get_tag(
            "capability:missing_values"
        ) and self.residual_forecaster.get_tag("capability:missing_values")

        pred_int = self.residual_forecaster.get_tag("capability:pred_int")

        requires_fh = self.base_forecaster.get_tag(
            "requires-fh-in-fit"
        ) or self.residual_forecaster.get_tag("requires-fh-in-fit")

        in_sample = self.base_forecaster.get_tag(
            "capability:insample"
        ) and self.residual_forecaster.get_tag("capability:insample")

        cat = self.base_forecaster.get_tag(
            "capability:categorical_in_X"
        ) and self.residual_forecaster.get_tag("capability:categorical_in_X")

        pred_int_insample = self.residual_forecaster.get_tag(
            "capability:pred_int:insample"
        )

        self.set_tags(
            **{
                "capability:exogenous": exog,
                "capability:missing_values": miss,
                "capability:insample": in_sample,
                "capability:pred_int:insample": pred_int_insample,
                "capability:pred_int": pred_int,
                "requires-fh-in-fit": requires_fh,
                "capability:categorical_in_X": cat,
            }
        )

    def _fit(self, y, X=None, fh=None):
        """Fit the historical base, the future base and the residual model."""
        if isinstance(y.index, pd.MultiIndex):
            self._instances = y.index.droplevel(-1).unique()
            X = self._align_panel(X)
        self._cur_y = y
        self._cur_X = X

        # A horizon-dependent base must be fitted on the same dates it predicts.
        time_idx = y.index.get_level_values(-1).unique()
        insample_fh = ForecastingHorizon(time_idx, is_relative=False)
        self.base_insample_ = clone(self.base_forecaster).fit(y, X, insample_fh)
        X_pred = self._align_panel(X, time_idx)
        insample_preds = self.base_insample_.predict(fh=insample_fh, X=X_pred)

        # The union of panel dates may include unobserved times for an instance.
        residuals = y - insample_preds.reindex(y.index)

        if self.base_forecaster.get_tag("requires-fh-in-fit"):
            # Rolling the full training horizon forward would require predictors
            # at unobserved dates if an update skips time steps.
            self.base_update_ = clone(self.base_forecaster).fit(y, X, fh=[0])

        self.base_future_ = clone(self.base_forecaster).fit(y, X, fh)
        self.residual_forecaster_ = clone(self.residual_forecaster).fit(
            residuals, X, fh
        )
        return self

    def _align_panel(self, frame, times=None):
        """Keep fitted group order and optionally cover the calibration horizon."""
        if frame is None or not isinstance(frame.index, pd.MultiIndex):
            return frame

        # Vectorization matches fitted models and panel groups by position.
        if times is None:
            groups = frame.index.droplevel(-1)
            if groups.unique().equals(self._instances):
                return frame
            order = self._instances.get_indexer(groups).argsort(kind="stable")
            return frame.iloc[order]

        # Panel forecasts use a common horizon, even where a series has no
        # target. Supply context for these discarded predictions only. Never
        # add rows to the data used for fitting or updating either component.
        levels = list(range(frame.index.nlevels - 1))
        parts = []
        for instance in self._instances:
            part = frame.xs(instance, level=levels if len(levels) > 1 else 0)
            index = part.index.union(times)
            if len(index) > len(part):
                positions = part.index.get_indexer(index, method="pad").clip(min=0)
                part = part.iloc[positions].set_axis(index)
            parts.append(part)
        return pd.concat(parts, keys=self._instances, names=frame.index.names)

    def _predict_step_zero(self, y, history):
        """Predict each new timestamp with the fixed-horizon base at step zero."""
        levels = list(range(y.index.nlevels - 1))
        if levels:
            # Keep the pooled cutoff at the current step, even if other
            # instances already have later observations in their histories.
            first = y.index.get_level_values(-1).min()
            past = history.loc[history.index.get_level_values(-1) <= first]
            last = pd.concat([history, past]).groupby(level=levels).tail(1)
            if self._cur_X is not None:
                # Some instances already have observations beyond the first
                # timestamp in the incoming batch.
                known = self._cur_X.index.isin(history.index)

        predictions = []
        for time, rows in y.groupby(level=-1):
            current = rows
            if levels:
                # Vectorized models need all fitted instances at every step.
                # Keep the last observed row for instances missing this timestamp.
                last = pd.concat([last, rows]).groupby(level=levels).tail(1)
                current = self._align_panel(last)
            X_seen = self._cur_X
            X_rows = None
            if X_seen is not None:
                observed = X_seen.index.get_level_values(-1) <= time
                if levels:
                    observed |= known
                X_seen = X_seen.loc[observed]
                X_rows = X_seen.loc[current.index]
            self.base_update_.update(y=current, X=X_rows, update_params=False)
            X_pred = self._align_panel(X_seen, pd.Index([time]))
            pred = self.base_update_.predict(X=X_pred)
            predictions.append(pred.reindex(rows.index))
        return pd.concat(predictions)

    def _update(self, y, X=None, update_params=True):
        """Recompute the full residual series on refit, else update with new errors."""
        y = self._align_panel(y)
        X = self._align_panel(X)
        if X is not None and self._cur_X is not None:
            X = X.loc[:, self._cur_X.columns]
        history = self._cur_y
        self._cur_y = update_data(history, y)
        self._cur_X = update_data(self._cur_X, X)
        if update_params:
            # Combining panels can drop the datetime frequency on pandas 1.x.
            # The refitted components need it to convert absolute horizons.
            idx = self._cur_y.index
            if isinstance(idx, pd.MultiIndex):
                times = idx.levels[-1]
                if isinstance(times, pd.DatetimeIndex) and times.freq is None:
                    times = pd.DatetimeIndex(times, freq="infer")
                    self._cur_y.index = idx.set_levels(times, level=-1)
            return self._fit(self._cur_y, self._cur_X, self._fh)

        if self.base_forecaster.get_tag("requires-fh-in-fit"):
            preds = self._predict_step_zero(y, history)
        else:
            self.base_insample_.update(y=y, X=X, update_params=False)
            times = y.index.get_level_values(-1).unique()
            fh = ForecastingHorizon(times, is_relative=False)
            X_pred = self._align_panel(self._cur_X, times)
            preds = self.base_insample_.predict(fh=fh, X=X_pred)

        residuals = y - preds.reindex(y.index)
        self.base_future_.update(y=y, X=X, update_params=False)
        self.residual_forecaster_.update(y=residuals, X=X, update_params=False)
        return self

    def _predict(self, fh=None, X=None):
        """
        Forecast = base forecast + residual forecast.

        1. Use the future base model to obtain a prediction y_pred_base
        2. Use residual_forecaster clone to obtain a prediction y_pred_resid
        3. Return y_pred_base + y_pred_resid
        """
        X = self._align_panel(X)
        y_base = self.base_future_.predict(fh=fh, X=X)
        y_resid = self.residual_forecaster_.predict(fh=fh, X=X)
        return y_base + y_resid

    def _predict_interval(self, fh, X=None, coverage=0.9):
        """Combine prediction intervals from base and residual models."""
        X = self._align_panel(X)
        i_base = self.base_future_.predict(fh=fh, X=X)
        i_res = self.residual_forecaster_.predict_interval(
            fh=fh, X=X, coverage=coverage
        )
        return self._add_det_to_proba(i_res, i_base)

    def _predict_quantiles(self, fh, X=None, alpha=None):
        """Combine arbitrary quantile forecasts."""
        X = self._align_panel(X)
        q_base = self.base_future_.predict(fh=fh, X=X)
        q_res = self.residual_forecaster_.predict_quantiles(fh=fh, X=X, alpha=alpha)
        return self._add_det_to_proba(q_res, q_base)

    def _predict_var(self, fh, X=None, cov=False):
        """Combine predictive variances (or full covariances)."""
        X = self._align_panel(X)
        v_res = self.residual_forecaster_.predict_var(fh=fh, X=X, cov=cov)
        return v_res

    def _predict_proba(self, fh, X=None, marginal=True):
        """Combine full distribution forecasts from base & residual models."""
        if not _check_soft_dependencies("skpro", severity="none"):
            from sktime.utils.warnings import warn

            warn(
                "ResidualBoostingForecaster.predict_proba: optional "
                "dependency 'skpro' not found. "
                "Falling back to the default normal approximation via BaseForecaster. "
                "Install 'skpro' to enable exact shifted-distribution composition.",
                category=UserWarning,
                obj=self,
            )
            return super()._predict_proba(fh=fh, X=X, marginal=marginal)

        from skpro.distributions import MeanScale

        X = self._align_panel(X)
        y_base = self.base_future_.predict(fh=fh, X=X)
        p_res = self.residual_forecaster_.predict_proba(fh=fh, X=X, marginal=marginal)

        return MeanScale(
            d=p_res, mu=y_base, sigma=1, index=p_res.index, columns=p_res.columns
        )

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """
        Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return.

        Returns
        -------
        params : dict or list of dict
            Parameters to create test instances of the estimator.
        """
        from sklearn.linear_model import LinearRegression

        from sktime.forecasting.compose import YfromX
        from sktime.forecasting.naive import NaiveForecaster

        params1 = {
            "base_forecaster": NaiveForecaster(strategy="last"),
            "residual_forecaster": NaiveForecaster(strategy="mean"),
        }

        params2 = {
            "base_forecaster": YfromX(
                estimator=LinearRegression(),
                pooling="local",
            ),
            "residual_forecaster": NaiveForecaster(strategy="mean"),
        }

        return [params1, params2]
