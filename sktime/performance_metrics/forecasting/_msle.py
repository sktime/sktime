# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Mean Squared Logarithmic Error (MSLE)."""

__author__ = ["alphaleporus"]

import numpy as np
import pandas as pd

from sktime.performance_metrics.forecasting._base import BaseForecastingErrorMetric
from sktime.performance_metrics.forecasting._functions import mean_squared_log_error


class MeanSquaredLogError(BaseForecastingErrorMetric):
    r"""Mean Squared Logarithmic Error (MSLE) or Root Mean Squared Log Error (RMSLE).

    MSLE is the Mean Squared Error calculated in logarithmic space.
    It is useful when targets have exponential growth (e.g., population, sales)
    or when we care more about relative errors than absolute errors.

    .. math::
        \text{MSLE} = \frac{1}{n} \sum_{i=1}^{n} (\log(1 + y_i) - \log(1 + \hat{y}_i))^2

    If ``square_root`` is True, calculates RMSLE:

    .. math::
        \text{RMSLE} = \sqrt{\text{MSLE}}

    Parameters
    ----------
    multioutput : {'raw_values', 'uniform_average'}, default='uniform_average'
        Defines aggregating of multiple output values.
    multilevel : {'raw_values', 'uniform_average'}, default='uniform_average'
        Defines aggregating of multiple hierarchical levels.
    square_root : bool, default=False
        Whether to take the square root of the mean squared log error.
        If True, returns Root Mean Squared Log Error (RMSLE).
    by_index : bool, default=False
        If True, return the metric value at each time point.
        If False, return the aggregate metric value.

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

        n = squared_log_error.shape[0]
        if self.square_root and n == 1:
            # There is no leave-one-out sample. Use the full score per output.
            weighted = self._get_weighted_df(squared_log_error, **kwargs)
            return self._handle_multioutput(weighted.pow(0.5), self.multioutput)

        if self.square_root:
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
