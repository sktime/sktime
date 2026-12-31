# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Mean Squared Logarithmic Error (MSLE)."""

__author__ = ["alphaleporus"]

import numpy as np
import pandas as pd

from sktime.performance_metrics.forecasting._base import BaseForecastingErrorMetric
from sktime.performance_metrics.forecasting._functions import mean_squared_log_error


class MeanSquaredLogError(BaseForecastingErrorMetric):
    r"""Mean Squared Logarithmic Error (MSLE) or Root Mean Squared Log Error (RMSLE).

    MSLE measures the mean squared difference between the logarithms of
    non-negative true and predicted values. Before applying the logarithm,
    negative values in both inputs are clipped to zero.

    For a univariate, non-hierarchical sample of true values
    :math:`y_1, \dots, y_n` and predicted values
    :math:`\widehat{y}_1, \dots, \widehat{y}_n`, define

    .. math::
        \ell_i =
        \left[
        \log(1 + \max(0, y_i))
        -
        \log(1 + \max(0, \widehat{y}_i))
        \right]^2.

    With ``square_root=False``, ``evaluate`` or a direct call with
    ``by_index=False`` returns

    .. math::
        \text{MSLE} = \frac{1}{n}\sum_{i=1}^{n}\ell_i.

    If ``square_root=True``, the metric returns the root mean squared
    logarithmic error:

    .. math::
        \text{RMSLE} = \sqrt{\text{MSLE}}.

    Lower values indicate better forecasts. A value of zero indicates that
    the clipped true and predicted values are equal at every time point.

    ``evaluate_by_index`` returns the individual squared logarithmic errors
    :math:`\ell_i` when ``square_root=False``. When ``square_root=True``,
    it returns jackknife pseudo-values of RMSLE:

    .. math::
        p_i = n \cdot \text{RMSLE}
        - (n-1)\sqrt{
        \frac{1}{n-1}\sum_{j \ne i}\ell_j
        }.

    These pseudo-values are not simply the square root of each individual
    squared logarithmic error.

    Parameters
    ----------
    multioutput : 'uniform_average' (default), 1D array-like, or 'raw_values'
        Whether and how to aggregate metric values across variables.

        * If ``'uniform_average'``, values are averaged uniformly.
        * If 1D array-like, values are averaged using the supplied weights,
          in variable order.
        * If ``'raw_values'``, values are returned separately for each variable.

    multilevel : {'raw_values', 'uniform_average', 'uniform_average_time'}
        How to aggregate metric values for hierarchical data.

        * If ``'uniform_average'``, values are averaged across hierarchy levels.
        * If ``'uniform_average_time'``, the metric is applied across all data,
          ignoring the hierarchy level index.
        * If ``'raw_values'``, hierarchy levels are retained without averaging.

    square_root : bool, default=False
        Whether to return the square root of MSLE (RMSLE) instead of MSLE.

    by_index : bool, default=False
        Controls whether a direct call returns an aggregate value or
        per-time-point values, equivalent to ``evaluate_by_index``.

    Examples
    --------
    >>> import numpy as np
    >>> from sktime.performance_metrics.forecasting import MeanSquaredLogError
    >>> y_true = np.array([1.0, 2.0, 3.0])
    >>> y_pred = np.array([1.0, 2.0, 4.0])
    >>> msle = MeanSquaredLogError()
    >>> round(float(msle(y_true, y_pred)), 3)
    0.017
    """

    func = mean_squared_log_error

    def __init__(
        self,
        multioutput="uniform_average",
        multilevel="uniform_average",
        square_root=False,
        by_index=False,
    ):
        self.square_root = square_root
        super().__init__(
            multioutput=multioutput,
            multilevel=multilevel,
            by_index=by_index,
        )

    def _squared_log_error(self, y_true, y_pred):
        """Return the squared log error at each time point, as a pd.DataFrame."""
        y_true_np = np.asanyarray(y_true)
        y_pred_np = np.asanyarray(y_pred)

        y_true_np = np.maximum(y_true_np, 0)
        y_pred_np = np.maximum(y_pred_np, 0)

        y_true_log = np.log1p(y_true_np)
        y_pred_log = np.log1p(y_pred_np)

        squared_log_error = np.square(y_true_log - y_pred_log)

        return pd.DataFrame(
            squared_log_error, index=y_true.index, columns=y_true.columns
        )

    def _evaluate(self, y_true, y_pred, **kwargs):
        """Evaluate the desired metric on given inputs."""
        squared_log_error = self._squared_log_error(y_true, y_pred)
        squared_log_error = self._get_weighted_df(squared_log_error, **kwargs)
        msle = squared_log_error.mean()

        if self.square_root:
            msle = msle.pow(0.5)

        return self._handle_multioutput(msle, self.multioutput)

    def _evaluate_by_index(self, y_true, y_pred, **kwargs):
        """Return the metric evaluated at each time point.

        If ``square_root`` is True, returns the jackknife pseudo-values of RMSLE.
        """
        squared_log_error = self._squared_log_error(y_true, y_pred)

        if self.square_root:
            n = squared_log_error.shape[0]
            rmsle = squared_log_error.mean(axis=0).pow(0.5)
            sle_sum = squared_log_error.sum(axis=0)
            msle_jackknife = (sle_sum - squared_log_error) / (n - 1)
            rmsle_jackknife = msle_jackknife.pow(0.5)
            pseudo_values = n * rmsle - (n - 1) * rmsle_jackknife
        else:
            pseudo_values = squared_log_error

        pseudo_values = self._get_weighted_df(pseudo_values, **kwargs)

        return self._handle_multioutput(pseudo_values, self.multioutput)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        params1 = {}
        params2 = {"square_root": True}
        return [params1, params2]
