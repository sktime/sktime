# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Mean Squared Logarithmic Error (MSLE)."""

__author__ = ["alphaleporus"]

import numpy as np
import pandas as pd

from sktime.performance_metrics.forecasting._base import BaseForecastingErrorMetric
from sktime.performance_metrics.forecasting._functions import mean_squared_log_error


class MeanSquaredLogError(BaseForecastingErrorMetric):
    r"""Mean Squared Logarithmic Error (MSLE) or Root Mean Squared Log Error (RMSLE).

    Aggregate MSLE and RMSLE scores are non-negative floating point numbers
    (assuming non-negative ``sample_weight`` and custom ``multioutput``
    weights); lower values are better, and the lowest possible value is 0.0.
    Per-index RMSLE jackknife pseudo-values (``evaluate_by_index`` or
    ``by_index=True`` with ``square_root=True``) can be negative.

    MSLE is the Mean Squared Error calculated in logarithmic space.
    It is useful when targets have exponential growth (e.g., population, sales)
    or when we care more about relative errors than absolute errors.

    For a univariate, non-hierarchical sample
    of true values :math:`y_1, \dots, y_n` and
    predicted values :math:`\widehat{y}_1, \dots, \widehat{y}_n`
    (in :math:`\mathbb{R}`), at time indices :math:`t_1, \dots, t_n`,
    values are first clipped to be non-negative:
    :math:`\tilde{y}_i = \max(y_i, 0)` and
    :math:`\tilde{\widehat{y}}_i = \max(\widehat{y}_i, 0)`.

    ``evaluate`` or call returns:

    * if ``square_root`` is False, the Mean Squared Logarithmic Error,
      :math:`\frac{1}{n}\sum_{i=1}^n w_i \left(\log(1 + \tilde{y}_i) - \log(1 + \tilde{\widehat{y}}_i)\right)^2`
    * if ``square_root`` is True, the Root Mean Squared Logarithmic Error,
      :math:`\sqrt{\frac{1}{n}\sum_{i=1}^n w_i \left(\log(1 + \tilde{y}_i) - \log(1 + \tilde{\widehat{y}}_i)\right)^2}`

    where :math:`w_1, \dots, w_n` are the optional ``sample_weight`` values
    (defaulting to :math:`w_i = 1` when ``sample_weight`` is ``None``).
    Note that ``sample_weight`` values are not normalized: the weighted sum is
    divided by the number of time points :math:`n`, not by
    :math:`\sum_{i=1}^n w_i`.

    ``multioutput`` and ``multilevel`` control aggregation across variables and
    hierarchy indices, see below. If ``square_root`` is True, aggregation
    across outputs (``multioutput``) and averaging across levels for
    ``multilevel="uniform_average"`` are performed after taking the square
    root (i.e., over per-output and per-level RMSLE values), whereas
    ``multilevel="uniform_average_time"`` pools weighted squared log errors
    across all levels and time points before taking the square root. When
    ``multilevel="uniform_average_time"`` and ``sample_weight`` is provided,
    one weight per pooled row (across all levels and time points) is required,
    rather than one weight per time point in each series.

    ``evaluate_by_index`` returns, at a time index :math:`t_i`:

    * if ``square_root`` is False, the weighted squared logarithmic error at
      that time index,
      :math:`w_i \left(\log(1 + \tilde{y}_i) - \log(1 + \tilde{\widehat{y}}_i)\right)^2`,
      for all time indices :math:`t_1, \dots, t_n` in the input.
    * if ``square_root`` is True, the weighted jackknife pseudo-value of the
      unweighted RMSLE at that time index,
      :math:`w_i \left(n \cdot \bar{\varepsilon} - (n - 1) \cdot \varepsilon_i\right)`,
      where :math:`\bar{\varepsilon}` is the unweighted RMSLE over all time
      indices, and :math:`\varepsilon_i` is the unweighted RMSLE with the
      :math:`i`-th time index removed, i.e., using values
      :math:`y_1, \dots, y_{i-1}, y_{i+1}, \dots, y_n` and
      :math:`\widehat{y}_1, \dots, \widehat{y}_{i-1}, \widehat{y}_{i+1}, \dots, \widehat{y}_n`.
      Note that ``sample_weight`` :math:`w_i` multiplies the unweighted
      pseudo-value rather than weighting inside the RMSLE jackknife.

    Parameters
    ----------
    multioutput : 'uniform_average' (default), 1D array-like, or 'raw_values'
        Whether and how to aggregate metric for multivariate (multioutput) data.

        * If ``'uniform_average'`` (default),
          errors of all outputs are averaged with uniform weight.
        * If 1D array-like, errors are combined across variables as a weighted
          sum using the provided weights (same order, not normalized; pass
          weights summing to 1 for a weighted average).
        * If ``'raw_values'``,
          does not average across variables (outputs), per-variable errors are returned.

    multilevel : {'raw_values', 'uniform_average', 'uniform_average_time'}
        How to aggregate the metric for hierarchical data (with levels).

        * If ``'uniform_average'`` (default),
          errors are mean-averaged across levels.
        * If ``'uniform_average_time'``,
          metric is applied to all data, ignoring level index (when
          ``sample_weight`` is provided, it must contain one weight per pooled
          row across all levels and time points).
        * If ``'raw_values'``,
          does not average errors across levels, hierarchy is retained.

    square_root : bool, default=False
        Whether to take the square root of the mean squared log error.
        If True, returns Root Mean Squared Logarithmic Error (RMSLE).

    by_index : bool, default=False
        Controls averaging over time points in direct call to metric object.

        * If ``False`` (default),
          direct call to the metric object averages over time points,
          equivalent to a call of the ``evaluate`` method.
        * If ``True``, direct call to the metric object evaluates the metric at each
          time point, equivalent to a call of the ``evaluate_by_index`` method.

    See Also
    --------
    MeanSquaredError
    MeanAbsoluteError
    MedianSquaredError

    Examples
    --------
    >>> import numpy as np
    >>> from sktime.performance_metrics.forecasting import MeanSquaredLogError
    >>> y_true = np.array([1.0, 2.0, 3.0])
    >>> y_pred = np.array([1.0, 2.0, 4.0])
    >>> msle = MeanSquaredLogError()
    >>> round(float(msle(y_true, y_pred)), 3)
    0.017
    >>> rmsle = MeanSquaredLogError(square_root=True)
    >>> round(float(rmsle(y_true, y_pred)), 3)
    0.129
    >>> msle_by_idx = MeanSquaredLogError(by_index=True)
    >>> np.round(msle_by_idx(y_true, y_pred), 4).tolist()
    [0.0, 0.0, 0.0498]
    >>> y_true = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])
    >>> y_pred = np.array([[1.0, 3.0], [2.0, 3.0], [4.0, 4.0]])
    >>> msle_raw = MeanSquaredLogError(multioutput="raw_values")
    >>> np.round(msle_raw(y_true, y_pred), 4).tolist()
    [0.0166, 0.0276]
    >>> rmsle_raw = MeanSquaredLogError(multioutput="raw_values", square_root=True)
    >>> np.round(rmsle_raw(y_true, y_pred), 4).tolist()
    [0.1288, 0.1661]
    """  # noqa: E501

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
