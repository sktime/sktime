#!/usr/bin/env python3 -u
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Overlay DX metric for visual alignment quality assessment.

The overlay_dx metric measures "visual alignment" quality by computing
the percentage of predictions that fall within a tolerance threshold
of the true values across a range of tolerance values.
"""

import numpy as np
import pandas as pd

from sktime.performance_metrics.forecasting._base import BaseForecastingErrorMetric


class OverlayDX(BaseForecastingErrorMetric):
    r"""Overlay DX: tolerance-sweep visual alignment metric.

    The overlay_dx metric measures visual alignment quality between predictions
    and actual values by computing the percentage of predictions within tolerance
    across a range of tolerance thresholds.

    This provides an interpretable "alignment quality" metric that is more robust
    than traditional point metrics like MAE or RMSE, as it considers how well
    predictions align with actual values across different tolerance levels.

    The metric computes:
    For each tolerance threshold t in the range [min_percentage, max_percentage]:
        - Calculate the percentage of predictions where |y_true - y_pred| <= t
        - Return the area under this curve (AUC) normalized by the range

    Parameters
    ----------
    multioutput : {'uniform_average', 'raw_values'}, or array-like of shape \
            (n_outputs,), default='uniform_average'
        Defines aggregating of multiple output values.
        Array-like value defines weights used to average errors.

        * 'raw_values' : Returns a full set of errors in case of multioutput input.
        * 'uniform_average' : Errors of all outputs are averaged with uniform weight.

    multilevel : {'uniform_average', 'uniform_average_time', 'raw_values'}
        How to aggregate the metric for hierarchical data (with levels).

        * If ``'uniform_average'`` (default),
          errors are mean-averaged across levels.
        * If ``'uniform_average_time'``,
          metric is applied to all data, ignoring level index.
        * If ``'raw_values'``,
          does not average errors across levels, hierarchy is retained.

    sample_weight : array-like of shape (n_samples,), default=None
        Sample weights for computing weighted average.

    max_percentage : float, default=100.0
        Maximum tolerance threshold as a percentage of the value range.

    min_percentage : float, default=0.1
        Minimum tolerance threshold as a percentage of the value range.

    step : float, default=0.1
        Step size for tolerance threshold sweep.

    by_index : bool, default=False
        Controls averaging over time points in direct call to metric object.

        * If ``False`` (default),
          direct call to the metric object averages over time points,
          equivalent to a call of the ``evaluate`` method.
        * If ``True``, direct call to the metric object evaluates the metric at each
          time point, equivalent to a call of the ``evaluate_by_index`` method.

    Attributes
    ----------
    name : str
        Name of the metric = "OverlayDX"

    greater_is_better : bool
        True, since higher overlay_dx indicates better visual alignment.

    Examples
    --------
    >>> import numpy as np
    >>> from sktime.performance_metrics.forecasting import OverlayDX
    >>> y_true = np.array([3, -0.5, 2, 7, 2])
    >>> y_pred = np.array([2.5, 0.0, 2, 8, 1.25])
    >>> overlay_dx = OverlayDX()
    >>> overlay_dx(y_true, y_pred)  # doctest: +SKIP
    >>> # Returns a score between 0 and 100, higher is better

    References
    ----------
    Inspired by visual alignment metrics used in time series analysis.
    See: https://github.com/Smile-SA/overlay_dx
    """

    _tags = {
        "object_type": ["metric_forecasting", "metric"],
        "scitype:y_pred": "pred",
        "requires-y-train": False,
        "requires-y-pred-benchmark": False,
        "capability:multivariate": True,
        "lower_is_better": False,  # Higher is better for this metric
        "inner_implements_multilevel": False,
        "reserved_params": ["multioutput", "multilevel", "by_index"],
    }

    def __init__(
        self,
        multioutput="uniform_average",
        multilevel="uniform_average",
        sample_weight=None,
        max_percentage=100.0,
        min_percentage=0.1,
        step=0.1,
        by_index=False,
    ):
        self.sample_weight = sample_weight
        self.max_percentage = max_percentage
        self.min_percentage = min_percentage
        self.step = step
        self.name = "OverlayDX"
        self.greater_is_better = True

        super().__init__(
            multioutput=multioutput,
            multilevel=multilevel,
            by_index=by_index,
        )

    def _build_thresholds(self):
        if not (self.min_percentage < self.max_percentage):
            raise ValueError(
                f"min_percentage ({self.min_percentage}) must be strictly less "
                f"than max_percentage ({self.max_percentage})."
            )
        if self.step <= 0:
            raise ValueError(f"step ({self.step}) must be positive.")

        thresholds = np.arange(
            self.min_percentage,
            self.max_percentage,
            self.step,
            dtype=float,
        )
        if len(thresholds) == 0 or thresholds[-1] < float(self.max_percentage):
            thresholds = np.append(thresholds, float(self.max_percentage))
        return thresholds

    def _resolve_sample_weight_kwargs(self, **kwargs):
        resolved_kwargs = dict(kwargs)
        if (
            resolved_kwargs.get("sample_weight") is None
            and self.sample_weight is not None
        ):
            resolved_kwargs["sample_weight"] = self.sample_weight
        return resolved_kwargs

    def _compute_per_point_scores(self, y_true_np, y_pred_np):
        y_true_arr = np.asarray(y_true_np, dtype=float)
        y_pred_arr = np.asarray(y_pred_np, dtype=float)
        if np.isnan(y_true_arr).any() or np.isnan(y_pred_arr).any():
            raise ValueError(
                "OverlayDX does not support NaN values in y_true or y_pred."
            )

        was_1d = y_true_arr.ndim == 1
        if was_1d:
            y_true_arr = y_true_arr.reshape(-1, 1)
            y_pred_arr = y_pred_arr.reshape(-1, 1)

        abs_errors = np.abs(y_true_arr - y_pred_arr)
        value_ranges = np.maximum(np.ptp(y_true_arr, axis=0), 1e-10)
        thresholds = self._build_thresholds()

        interval_width = float(self.max_percentage - self.min_percentage)
        aucs = np.zeros(y_true_arr.shape, dtype=float)
        prev_pct = float(thresholds[0])
        prev_tol = (prev_pct / 100.0) * value_ranges
        prev_within = 100.0 * (abs_errors <= prev_tol)
        for next_pct in thresholds[1:]:
            next_pct_f = float(next_pct)
            next_tol = (next_pct_f / 100.0) * value_ranges
            next_within = 100.0 * (abs_errors <= next_tol)
            aucs += 0.5 * (prev_within + next_within) * (next_pct_f - prev_pct)
            prev_pct = next_pct_f
            prev_within = next_within

        per_point_scores = aucs / interval_width
        return per_point_scores

    def _evaluate_by_index(self, y_true, y_pred, **kwargs):
        """Return the metric evaluated at each time point.

        Parameters
        ----------
        y_true : pandas.DataFrame
            Ground truth (correct) target values.

        y_pred : pandas.DataFrame
            Predicted values to evaluate.

        Returns
        -------
        loss : pd.Series or pd.DataFrame
            Calculated metric, by time point.
        """
        multioutput = self.multioutput
        resolved_kwargs = self._resolve_sample_weight_kwargs(**kwargs)
        per_point = self._compute_per_point_scores(
            y_true.values if hasattr(y_true, "values") else y_true,
            y_pred.values if hasattr(y_pred, "values") else y_pred,
        )
        if isinstance(y_true, pd.DataFrame):
            quality_score = pd.DataFrame(
                per_point, index=y_true.index, columns=y_true.columns
            )
        elif isinstance(y_true, pd.Series):
            quality_score = pd.Series(
                per_point[:, 0], index=y_true.index, name=y_true.name
            )
        else:
            quality_score = pd.DataFrame(per_point)

        quality_score = self._get_weighted_df(quality_score, **resolved_kwargs)

        if not isinstance(multioutput, str):
            weights = np.asarray(multioutput, dtype=float)
            total = weights.sum()
            if total == 0:
                raise ValueError("Weights sum to zero, cannot normalize.")
            multioutput = weights / total

        return self._handle_multioutput(quality_score, multioutput)

    def _evaluate(self, y_true, y_pred, **kwargs):
        """Evaluate the metric.

        Parameters
        ----------
        y_true : pandas.DataFrame
            Ground truth (correct) target values.

        y_pred : pandas.DataFrame
            Predicted values to evaluate.

        Returns
        -------
        loss : float or pd.Series
            Calculated metric value.
        """
        y_true_raw = y_true.values if hasattr(y_true, "values") else y_true
        y_pred_raw = y_pred.values if hasattr(y_pred, "values") else y_pred
        per_point = self._compute_per_point_scores(y_true_raw, y_pred_raw)
        n_outputs = per_point.shape[1]

        resolved_kwargs = self._resolve_sample_weight_kwargs(**kwargs)
        sample_weight = self._set_sample_weight_on_kwargs(**resolved_kwargs)
        if sample_weight is not None:
            scores = np.average(per_point, axis=0, weights=sample_weight)
        else:
            scores = np.mean(per_point, axis=0)

        if isinstance(self.multioutput, str):
            if self.multioutput == "raw_values":
                if n_outputs == 1:
                    return scores[0]
                return pd.Series(
                    scores,
                    index=y_true.columns if hasattr(y_true, "columns") else None,
                )
            if self.multioutput == "uniform_average":
                return np.mean(scores)
            raise ValueError(f"Unsupported multioutput value: {self.multioutput}")

        weights = np.asarray(self.multioutput, dtype=float)
        return np.average(scores, weights=weights)


def overlay_dx_score(
    y_true,
    y_pred,
    sample_weight=None,
    multioutput="uniform_average",
    max_percentage=100.0,
    min_percentage=0.1,
    step=0.1,
):
    """Overlay DX score - tolerance-sweep visual alignment metric.

    Functional interface to the OverlayDX metric class.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,) or (n_samples, n_outputs)
        Ground truth (correct) target values.

    y_pred : array-like of shape (n_samples,) or (n_samples, n_outputs)
        Estimated target values.

    sample_weight : array-like of shape (n_samples,), default=None
        Sample weights.

    multioutput : {'raw_values', 'uniform_average'} or array-like
        Defines aggregating of multiple output values.

    max_percentage : float, default=100.0
        Maximum tolerance threshold as percentage.

    min_percentage : float, default=0.1
        Minimum tolerance threshold as percentage.

    step : float, default=0.1
        Step size for tolerance sweep.

    Returns
    -------
    score : float or ndarray of floats
        Overlay DX score. Higher is better.

    Examples
    --------
    >>> import numpy as np
    >>> from sktime.performance_metrics.forecasting import overlay_dx_score
    >>> y_true = np.array([3, -0.5, 2, 7, 2])
    >>> y_pred = np.array([2.5, 0.0, 2, 8, 1.25])
    >>> overlay_dx_score(y_true, y_pred)  # doctest: +SKIP
    """
    if not isinstance(y_true, (pd.Series, pd.DataFrame, np.ndarray)):
        y_true = np.asarray(y_true)
    if not isinstance(y_pred, (pd.Series, pd.DataFrame, np.ndarray)):
        y_pred = np.asarray(y_pred)

    metric = OverlayDX(
        multioutput=multioutput,
        sample_weight=sample_weight,
        max_percentage=max_percentage,
        min_percentage=min_percentage,
        step=step,
    )
    return metric(y_true, y_pred, sample_weight=sample_weight)
