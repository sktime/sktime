#!/usr/bin/env python3 -u
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Metrics classes to assess performance on forecasting task.

Classes named as ``*Score`` return a value to maximize: the higher the better.
Classes named as ``*Error`` or ``*Loss`` return a value to minimize:
the lower the better.
"""

from sktime.performance_metrics.forecasting._base import BaseForecastingErrorMetricFunc
from sktime.performance_metrics.forecasting._functions import (
    median_squared_percentage_error,
)


class MedianSquaredPercentageError(BaseForecastingErrorMetricFunc):
    r"""Median squared percentage error (MdSPE), or RMdSPE, or symmetric versions.

    If ``square_root`` is False then calculates MdSPE and if ``square_root`` is True
    then calculates root median squared percentage error (RMdSPE). If ``symmetric``
    is True then calculates sMdSPE or sRMdSPE. Output is non-negative floating
    point. The best value is 0.0.

    For a univariate, non-hierarchical sample
    of true values :math:`y_1, \dots, y_n` and
    predicted values :math:`\widehat{y}_1, \dots, \widehat{y}_n`,
    at time indices :math:`t_1, \dots, t_n`,
    ``evaluate`` or call returns the Median Squared Percentage Error,

    .. math::

        \mathrm{MdSPE}
        = \mathrm{median}_{i=1,\dots,n}
          \left(
            \left(
              \frac{|y_i - \widehat{y}_i|}{\max(|y_i|, \epsilon)}
            \right)^2
          \right).

    (the time indices are not used)
    
     The formula above applies when no ``sample_weight`` is passed. If
    ``sample_weight`` is passed to ``evaluate``, the unweighted median is
    replaced by a weighted median (weighted percentile) of the squared
    percentage errors, so the result can differ from the formula above.

    If ``relative_to='y_pred'``, the denominator is :math:`|\widehat{y}_i|`
    instead of :math:`|y_i|`, and the same clamp is applied.

    If ``symmetric`` is True then calculates the symmetric Median Squared
    Percentage Error (sMdSPE),

    .. math::

        \mathrm{sMdSPE}
        = \mathrm{median}_{i=1,\dots,n}
          \left(
            \left(
              \frac{2 |y_i - \widehat{y}_i|}
                   {\max(|y_i| + |\widehat{y}_i|, \epsilon)}
            \right)^2
          \right).

    If ``square_root`` is True, the corresponding root versions are returned,
    :math:`\mathrm{RMdSPE} = \sqrt{\mathrm{MdSPE}}` and
    :math:`\mathrm{sRMdSPE} = \sqrt{\mathrm{sMdSPE}}`.

    To avoid division by zero, the denominator of each term is replaced by
    ``np.finfo(np.float64).eps`` if it is smaller than that value.

    MdSPE is measured in squared percentage error relative to the test data.
    RMdSPE is measured in percentage error relative to the test data.
    Because the calculation takes the square rather than absolute value of
    the percentage forecast error, large errors are penalized more than
    MAPE, sMAPE, MdAPE or sMdAPE.

    Taking the median instead of the mean of the squared percentage errors also
    makes this metric more robust to error outliers since the median tends
    to be a more robust measure of central tendency in the presence of outliers.

    There is no limit on how large the error can be, particularly when ``y_true``
    values are close to zero. In such cases the function returns a large value
    instead of ``inf``.

    ``multioutput`` and ``multilevel`` control averaging across variables and
    hierarchy indices, see below.

    ``evaluate_by_index`` is inherited from the base class, which uses jackknife
    pseudo-values. At time index :math:`t_i` it returns
    :math:`n \cdot L - (n-1) \cdot L_{-i}`,
    where :math:`L` is the full-sample MdSPE / RMdSPE / sMdSPE / sRMdSPE value
    and :math:`L_{-i}` is the same metric with the :math:`i`-th observation
    removed.

    Note that jackknife pseudo-values are intended for differentiable statistics.
    For a median-based metric they can be negative, and their mean does not
    generally equal the ``evaluate`` value. In particular,
    :class:`MedianAbsolutePercentageError` instead overrides
    ``evaluate_by_index`` to return pointwise absolute percentage errors.

    Parameters
    ----------
    symmetric : bool, default = False
        Whether to calculate the symmetric version of the percentage metric

    relative_to : {"y_true", "y_pred"}, default="y_true"
        Determines the denominator of the percentage error.

        * If ``"y_true"``, the denominator is the true values,
        * If ``"y_pred"``, the denominator is the predicted values.

    square_root : bool, default = False
        Whether to take the square root of the metric

    eps : float, default=None
        Numerical epsilon intended for the denominator clamp.
        Currently this value is not forwarded to the underlying function, which
        always clamps the denominator to ``np.finfo(np.float64).eps``.

    multioutput : 'uniform_average' (default), 1D array-like, or 'raw_values'
        Whether and how to aggregate metric for multivariate (multioutput) data.

        * If ``'uniform_average'`` (default),
          errors of all outputs are averaged with uniform weight.
        * If 1D array-like, errors are averaged across variables,
          with values used as averaging weights (same order).
        * If ``'raw_values'``,
          does not average across variables (outputs), per-variable errors are returned.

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
        * If ``True``, direct call to the metric object evaluates the metric at each
          time point, equivalent to a call of the ``evaluate_by_index`` method.

    See Also
    --------
    MeanAbsolutePercentageError
    MedianAbsolutePercentageError
    MeanSquaredPercentageError

    References
    ----------
    Hyndman, R. J and Koehler, A. B. (2006). "Another look at measures of
    forecast accuracy", International Journal of Forecasting, Volume 22, Issue 4.

    Examples
    --------
    >>> import numpy as np
    >>> from sktime.performance_metrics.forecasting import (
    ...     MedianSquaredPercentageError,
    ... )
    >>> y_true = np.array([3, -0.5, 2, 7, 2])
    >>> y_pred = np.array([2.5, 0.0, 2, 8, 1.25])
    >>> mdspe = MedianSquaredPercentageError(symmetric=False)
    >>> mdspe(y_true, y_pred)
    np.float64(0.027777777777777776)
    >>> rmdspe = MedianSquaredPercentageError(square_root=True, symmetric=False)
    >>> rmdspe(y_true, y_pred)
    np.float64(0.16666666666666666)
    >>> y_true = np.array([[0.5, 1], [-1, 1], [7, -6]])
    >>> y_pred = np.array([[0, 2], [-1, 2], [8, -5]])
    >>> mdspe(y_true, y_pred)
    np.float64(0.5102040816326531)
    >>> rmdspe(y_true, y_pred)
    np.float64(0.5714285714285714)
    >>> mdspe = MedianSquaredPercentageError(multioutput='raw_values', symmetric=False)
    >>> mdspe(y_true, y_pred)
    array([0.02040816, 1.        ])
    >>> rmdspe = MedianSquaredPercentageError(
    ...     multioutput='raw_values', symmetric=False, square_root=True
    ... )
    >>> rmdspe(y_true, y_pred)
    array([0.14285714, 1.        ])
    >>> mdspe = MedianSquaredPercentageError(multioutput=[0.3, 0.7], symmetric=False)
    >>> mdspe(y_true, y_pred)
    np.float64(0.7061224489795918)
    >>> rmdspe = MedianSquaredPercentageError(
    ...     multioutput=[0.3, 0.7], symmetric=False, square_root=True
    ... )
    >>> rmdspe(y_true, y_pred)
    np.float64(0.7428571428571428)
    """

    _tags = {
        "tests:skip_by_name": ["test_doctest_examples"],
    }

    func = median_squared_percentage_error

    def __init__(
        self,
        multioutput="uniform_average",
        multilevel="uniform_average",
        symmetric=False,
        square_root=False,
        by_index=False,
        relative_to="y_true",
        eps=None,
    ):
        self.symmetric = symmetric
        self.square_root = square_root
        self.relative_to = relative_to
        self.eps = eps
        super().__init__(
            multioutput=multioutput,
            multilevel=multilevel,
            by_index=by_index,
        )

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
        params1 = {}
        params2 = {"symmetric": True, "square_root": True}
        params3 = {"relative_to": "y_pred"}
        return [params1, params2, params3]
