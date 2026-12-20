#!/usr/bin/env python3 -u
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Metrics classes to assess performance on forecasting task.

Classes named as ``*Score`` return a value to maximize: the higher the better.
Classes named as ``*Error`` or ``*Loss`` return a value to minimize:
the lower the better.
"""

from sktime.performance_metrics.forecasting._base import (
    BaseForecastingErrorMetricFunc,
)
from sktime.performance_metrics.forecasting._functions import (
    mean_absolute_error,
    relative_loss,
)


class RelativeLoss(BaseForecastingErrorMetricFunc):
    r"""Calculate relative loss of forecast versus benchmark forecast.

    Applies a forecasting performance metric to a set of forecasts and
    benchmark forecasts and reports the ratio of the metric from the
    forecasts to the metric from the benchmark forecasts. Relative loss
    output is non-negative floating point. Lower is better, and the best
    possible value is 0.0.

    For a univariate, non-hierarchical sample of true values
    :math:`y_1, \dots, y_n`, predicted values
    :math:`\widehat{y}_1, \dots, \widehat{y}_n`, and benchmark predictions
    :math:`\widehat{y}_1^{\text{bench}}, \dots, \widehat{y}_n^{\text{bench}}`
    (in :math:`\mathbb{R}`), at time indices :math:`t_1, \dots, t_n`,
    given a base loss function :math:`L` (``relative_loss_function``),
    ``evaluate`` or call returns the Relative Loss:

    .. math::
        \text{RelL} = \frac{
            L(y, \widehat{y})
        }{
            \max\left(L(y, \widehat{y}^{\text{bench}}), \epsilon\right)
        }

    where :math:`\epsilon` is machine epsilon
    (``np.finfo(np.float64).eps``), used in the denominator to avoid
    division by zero when the benchmark loss is zero (returning a large
    value instead of ``inf``).

    When ``relative_loss_function=mean_absolute_error`` (the default),
    this yields the Relative Mean Absolute Error (RelMAE):

    .. math::
        \text{RelMAE} = \frac{
            \frac{1}{n} \sum_{i=1}^n |y_i - \widehat{y}_i|
        }{
            \max\left(
                \frac{1}{n} \sum_{i=1}^n
                |y_i - \widehat{y}_i^{\text{bench}}|,
                \epsilon
            \right)
        }

    ``multioutput`` and ``multilevel`` control averaging across variables
    and hierarchy indices, see below.

    ``evaluate_by_index`` returns, at each time index :math:`t_i`, the
    jackknife pseudo-value
    :math:`n \cdot \text{RelL} - (n - 1) \cdot \text{RelL}_{(-i)}`,
    where :math:`\text{RelL}` is the relative loss over all :math:`n`
    time points and :math:`\text{RelL}_{(-i)}` is the relative loss
    evaluated with time index :math:`t_i` omitted from :math:`y`,
    :math:`\widehat{y}`, and :math:`\widehat{y}^{\text{bench}}`.

    This class allows the calculation of scale-free relative loss metrics.
    Unlike mean absolute scaled error (MASE), the metric is scaled
    relative to a defined loss function on a benchmark forecast method
    (``y_pred_benchmark``) instead of the in-sample training data. Like
    MASE, metrics created using this class can be used to compare
    forecast methods on a single series and across multiple series.

    This is useful when a scale-free comparison is beneficial, such as
    when the training data used to generate predictions is unavailable
    (e.g., comparing third-party forecasts or surveys of professional
    forecasters).

    Only metrics that do not require ``y_train`` are currently supported.

    Parameters
    ----------
    relative_loss_function : callable, default=mean_absolute_error
        Function used to calculate the numerator and denominator losses.
        Must follow the ``sktime`` forecasting performance metric function
        signature ``func(y_true, y_pred, horizon_weight=None, multioutput=..., **kwargs)``.
        Metrics requiring ``y_train`` or ``y_pred_benchmark`` are not
        supported.

    multioutput : 'uniform_average' (default), 1D array-like, or 'raw_values'
        Whether and how to aggregate metric for multivariate (multioutput)
        data.

        * If ``'uniform_average'`` (default),
          errors of all outputs are averaged with uniform weight.
        * If 1D array-like, errors are averaged across variables,
          with values used as averaging weights (same order).
        * If ``'raw_values'``,
          does not average across variables (outputs), per-variable errors
          are returned.

    multilevel : {'raw_values', 'uniform_average', 'uniform_average_time'}
        How to aggregate the metric for hierarchical data (with levels).

        * If ``'uniform_average'`` (default),
          errors are mean-averaged across levels.
        * If ``'uniform_average_time'``,
          metric is applied to all data, ignoring level index.
        * If ``'raw_values'``,
          does not average errors across levels, hierarchy is retained.

    by_index : bool, default=False
        Controls averaging over time points in direct call to metric object.

        * If ``False`` (default),
          direct call to the metric object averages over time points,
          equivalent to a call of the ``evaluate`` method.
        * If ``True``, direct call to the metric object evaluates the metric
          at each time point, equivalent to a call of the
          ``evaluate_by_index`` method.

    See Also
    --------
    MeanAbsoluteScaledError
    MedianAbsoluteScaledError
    MeanAbsoluteError
    MeanSquaredError

    References
    ----------
    Hyndman, R. J and Koehler, A. B. (2006). "Another look at measures of
    forecast accuracy", International Journal of Forecasting, Volume 22,
    Issue 4.

    Examples
    --------
    >>> import numpy as np
    >>> from sktime.performance_metrics.forecasting import RelativeLoss
    >>> from sktime.performance_metrics.forecasting import mean_squared_error
    >>> y_true = np.array([3, -0.5, 2, 7, 2])
    >>> y_pred = np.array([2.5, 0.0, 2, 8, 1.25])
    >>> y_pred_benchmark = y_pred*1.1
    >>> relative_mae = RelativeLoss()
    >>> relative_mae(y_true, y_pred, y_pred_benchmark=y_pred_benchmark)
    np.float64(0.8148148148148147)
    >>> relative_mse = RelativeLoss(relative_loss_function=mean_squared_error)
    >>> relative_mse(y_true, y_pred, y_pred_benchmark=y_pred_benchmark)
    np.float64(0.5178095088655261)
    >>> y_true = np.array([[0.5, 1], [-1, 1], [7, -6]])
    >>> y_pred = np.array([[0, 2], [-1, 2], [8, -5]])
    >>> y_pred_benchmark = y_pred*1.1
    >>> relative_mae = RelativeLoss()
    >>> relative_mae(y_true, y_pred, y_pred_benchmark=y_pred_benchmark)
    np.float64(0.8490566037735847)
    >>> relative_mae = RelativeLoss(multioutput='raw_values')
    >>> relative_mae(y_true, y_pred, y_pred_benchmark=y_pred_benchmark)
    array([0.625     , 1.03448276])
    >>> relative_mae = RelativeLoss(multioutput=[0.3, 0.7])
    >>> relative_mae(y_true, y_pred, y_pred_benchmark=y_pred_benchmark)
    np.float64(0.927272727272727)
    """

    _tags = {
        "requires-y-train": False,
        "requires-y-pred-benchmark": True,
        "capability:multivariate": True,
        "tests:skip_by_name": ["test_doctest_examples"],
    }

    func = relative_loss

    def __init__(
        self,
        multioutput="uniform_average",
        multilevel="uniform_average",
        relative_loss_function=mean_absolute_error,
        by_index=False,
    ):
        self.relative_loss_function = relative_loss_function
        super().__init__(
            multioutput=multioutput,
            multilevel=multilevel,
            by_index=by_index,
        )

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Retrieve test parameters."""
        from sktime.performance_metrics.forecasting import mean_squared_error

        params1 = {}
        params2 = {"relative_loss_function": mean_squared_error}
        return [params1, params2]
