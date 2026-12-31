# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Mean Arctangent Absolute Percentage Error (MAAPE)."""

__author__ = ["alphaleporus"]

import numpy as np

from sktime.performance_metrics.forecasting._base import BaseForecastingErrorMetric
from sktime.performance_metrics.forecasting._common import _percentage_error


def mean_arctangent_absolute_percentage_error(
    y_true,
    y_pred,
    horizon_weight=None,
    multioutput="uniform_average",
    relative_to="y_true",
    eps=None,
    sample_weight=None,
    **kwargs,
):
    """Mean Arctangent Absolute Percentage Error (MAAPE).

    MAAPE is a modification of MAPE that handles division by zero by applying arctan.
    It is bounded between 0 and pi/2.

    Parameters
    ----------
    y_true : pd.Series, pd.DataFrame or np.array of shape (fh,) or (fh, n_outputs)
        Ground truth (correct) target values.
    y_pred : pd.Series, pd.DataFrame or np.array of shape (fh,) or (fh, n_outputs)
        Estimated target values.
    horizon_weight : array-like of shape (fh,), default=None
        Forecast horizon weights.
    multioutput : {'raw_values', 'uniform_average'}, default='uniform_average'
        Defines aggregating of multiple output values.
    relative_to : {"y_true", "y_pred"}, default="y_true"
        Determines the denominator of the percentage error.
    eps : float, default=None
        Numerical epsilon used in denominator to avoid division by zero.
    sample_weight : array-like of shape (fh,), default=None
        Synonym for horizon_weight, used for compatibility with sklearn interface.

    Returns
    -------
    loss : float or ndarray of floats
        The computed metric value.
    """
    # Use _percentage_error from common utils to get the element-wise APE
    ape = _percentage_error(
        y_true=y_true,
        y_pred=y_pred,
        symmetric=False,
        relative_to=relative_to,
        eps=eps,
    )

    # MAAPE Logic: arctan(abs(APE))
    maape_values = np.arctan(np.abs(ape))

    # Handle Weights: Prefer horizon_weight, fallback to sample_weight
    weights = horizon_weight if horizon_weight is not None else sample_weight

    # Average across time (axis 0)
    if weights is not None:
        output_errors = np.average(maape_values, axis=0, weights=weights)
    else:
        output_errors = np.mean(maape_values, axis=0)

    # Safe Check: Handle string vs array for multioutput
    if isinstance(multioutput, str):
        if multioutput == "raw_values":
            return np.atleast_1d(output_errors)
        if multioutput == "uniform_average":
            return np.average(output_errors, weights=None)

    return np.average(output_errors, weights=multioutput)


class MeanArctangentAbsolutePercentageError(BaseForecastingErrorMetric):
    r"""Mean Arctangent Absolute Percentage Error (MAAPE).

    MAAPE [1]_ applies the arctangent function to absolute percentage errors
    so that the loss remains finite and bounded even when denominator values
    are zero or close to zero. Output is non-negative floating point in
    radians; lower is better, with minimum ``0.0`` (attained for perfect
    predictions).

    For a univariate, non-hierarchical, unweighted sample
    (``sample_weight=None``) of actual values :math:`y_1, \dots, y_n` and
    predicted values :math:`\widehat{y}_1, \dots, \widehat{y}_n` (in
    :math:`\mathbb{R}`) at time indices :math:`t_1, \dots, t_n`, let the
    denominator target :math:`d_i` be selected by ``relative_to`` as

    .. math::

        d_i = \begin{cases}
            y_i, & \text{if } \text{relative_to} = \text{"y_true"}, \\
            \widehat{y}_i, & \text{if } \text{relative_to} = \text{"y_pred"}.
        \end{cases}

    With epsilon protection :math:`\max(|d_i|, \varepsilon)` (where
    :math:`\varepsilon > 0` is ``eps``, defaulting to
    ``np.finfo(np.float64).eps`` when ``eps=None``), the pointwise arctangent
    absolute percentage error at time index :math:`t_i` is

    .. math::

        \text{AAPE}_i = \arctan\left(
            \frac{|y_i - \widehat{y}_i|}{\max(|d_i|, \varepsilon)}
        \right)

    ``evaluate`` or a direct call (with ``by_index=False``) returns the
    arithmetic mean of the pointwise errors:

    .. math::

        \text{MAAPE} = \frac{1}{n} \sum_{i=1}^{n} \text{AAPE}_i

    (The time indices :math:`t_1, \dots, t_n` are not used.)

    ``evaluate_by_index`` (or a direct call with ``by_index=True``) returns,
    at each time index :math:`t_i`, the pointwise error :math:`\text{AAPE}_i`
    directly rather than jackknife pseudo-values.

    ``multioutput`` and ``multilevel`` control aggregation across variables
    and hierarchy levels; see ``Parameters`` below.

    For finite inputs with :math:`\varepsilon > 0`, since
    :math:`\arctan(x) \in [0, \pi/2)` for :math:`x \ge 0`, each pointwise
    error lies in :math:`[0, \pi/2)` (bounded above by
    :math:`\pi/2 \approx 1.5708`, which can be reached in float64 for very
    large ratios). For unweighted evaluation (and uniform-average or raw
    aggregation across variables and levels), the aggregate MAAPE is likewise
    bounded in :math:`[0, \pi/2]`. For zero-valued observations:

    * If :math:`y_i = \widehat{y}_i = 0`, the numerator is ``0`` and the
      protected denominator is :math:`\varepsilon`, giving
      :math:`\text{AAPE}_i = \arctan(0) = 0.0`.
    * If :math:`d_i = 0` and :math:`y_i \ne \widehat{y}_i`, then
      :math:`\text{AAPE}_i = \arctan(|y_i - \widehat{y}_i| / \varepsilon)`,
      which approaches :math:`\pi/2` under the default machine epsilon for
      moderate errors and is smaller for larger custom ``eps``.
    * If the non-denominator value is zero while :math:`|d_i| \ge \varepsilon`,
      the ratio is ``1`` and :math:`\text{AAPE}_i = \arctan(1) = \pi/4`
      (approx. ``0.7854``).

    Parameters
    ----------
    multioutput : 'uniform_average' (default), 1D array-like, or 'raw_values'
        Whether and how to aggregate metric for multivariate (multioutput) data.

        * If ``'uniform_average'`` (default),
          errors of all outputs are averaged with uniform weight.
        * If 1D array-like of length equal to the number of outputs,
          per-output errors are combined via a dot product with the given
          weights in the same order (a weighted average when weights sum to 1).
        * If ``'raw_values'``,
          does not aggregate across variables (outputs); per-variable errors
          are returned.

    multilevel : {'raw_values', 'uniform_average', 'uniform_average_time'}
        How to aggregate the metric for panel or hierarchical data (with levels).

        * If ``'uniform_average'`` (default),
          errors are mean-averaged across levels.
        * If ``'uniform_average_time'``,
          metric is applied to all data, ignoring the level index.
        * If ``'raw_values'``,
          does not average errors across levels; hierarchy is retained.

    relative_to : {"y_true", "y_pred"}, default="y_true"
        Determines the denominator of the percentage error.

        * If ``"y_true"`` (default), uses the actual values :math:`y_i`.
        * If ``"y_pred"``, uses the predicted values :math:`\widehat{y}_i`.

    eps : float, default=None
        Numerical epsilon used in the denominator to avoid division by zero.
        Denominator magnitudes smaller than ``eps`` are replaced by ``eps``
        via :math:`\max(|d_i|, \varepsilon)`.
        If ``None``, defaults to ``np.finfo(np.float64).eps``.

    by_index : bool, default=False
        Controls aggregation over time points in direct calls to the metric
        object.

        * If ``False`` (default), direct call aggregates over time points,
          equivalent to calling ``evaluate``.
        * If ``True``, direct call evaluates the metric at each time point,
          equivalent to calling ``evaluate_by_index``.

    See Also
    --------
    MeanAbsolutePercentageError
    MedianAbsolutePercentageError
    mean_arctangent_absolute_percentage_error

    References
    ----------
    .. [1] Kim, S., & Kim, H. (2016). "A new metric of absolute percentage error
       for intermittent demand forecasts". International Journal of Forecasting,
       32(3), 669-679. https://doi.org/10.1016/j.ijforecast.2015.12.003

    Examples
    --------
    >>> import numpy as np
    >>> from sktime.performance_metrics.forecasting import (
    ...     MeanArctangentAbsolutePercentageError,
    ... )
    >>> y_true = np.array([1.0, 2.0, 3.0])
    >>> y_pred = np.array([1.0, 2.0, 4.0])
    >>> maape = MeanArctangentAbsolutePercentageError()
    >>> round(float(maape(y_true, y_pred)), 3)
    0.107
    >>> [round(float(v), 3) for v in maape.evaluate_by_index(y_true, y_pred)]
    [0.0, 0.0, 0.322]
    >>> maape_pred = MeanArctangentAbsolutePercentageError(relative_to="y_pred")
    >>> round(float(maape_pred(y_true, y_pred)), 3)
    0.082
    """

    func = mean_arctangent_absolute_percentage_error

    def __init__(
        self,
        multioutput="uniform_average",
        multilevel="uniform_average",
        relative_to="y_true",
        eps=None,
        by_index=False,
    ):
        self.relative_to = relative_to
        self.eps = eps
        super().__init__(
            multioutput=multioutput,
            multilevel=multilevel,
            by_index=by_index,
        )

    def _evaluate_by_index(self, y_true, y_pred, **kwargs):
        """Return the metric evaluated at each time point."""
        # 1. Calculate element-wise APE using standard sktime util
        ape = _percentage_error(
            y_true=y_true,
            y_pred=y_pred,
            symmetric=False,
            relative_to=self.relative_to,
            eps=self.eps,
        )

        # 2. Apply MAAPE logic: arctan(|APE|)
        maape_values = np.arctan(np.abs(ape))

        # 3. Handle weighting (Base class helper)
        maape_values = self._get_weighted_df(maape_values, **kwargs)

        # 4. Handle multioutput formatting (Base class helper)
        return self._handle_multioutput(maape_values, self.multioutput)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        params1 = {}
        params2 = {"relative_to": "y_pred", "multioutput": "raw_values"}
        return [params1, params2]
