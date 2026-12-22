#!/usr/bin/env python3 -u
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Metrics classes to assess performance on forecasting task.

Classes named as ``*Score`` return a value to maximize: the higher the better.
Classes named as ``*Error`` or ``*Loss`` return a value to minimize:
the lower the better.
"""

import numpy as np
import pandas as pd

from sktime.performance_metrics.forecasting._base import BaseForecastingErrorMetricFunc
from sktime.performance_metrics.forecasting._common import _relative_error
from sktime.performance_metrics.forecasting._functions import (
    EPS,
    geometric_mean_relative_squared_error,
)
from sktime.utils.sklearn import _check_reg_targets


def _leave_one_out_sum(values):
    """Sum of ``values`` with each row left out, in O(n).

    ``values`` is a 2D array with one row per time point. The returned array has
    the same shape and its ``t``-th row is the sum over all rows except ``t``.

    The remaining sum is accumulated from prefix and suffix sums instead of as
    ``total - values[t]``. The two are equal in exact arithmetic, but the
    subtraction loses the remaining rows entirely whenever ``values[t]`` is much
    larger than their total, which silently produces zero totals.

    Parameters
    ----------
    values : np.ndarray of shape (n, k)
        Values to sum over the first axis, ``k`` may be 1.

    Returns
    -------
    np.ndarray of shape (n, k)
        Leave-one-out sums.
    """
    values = np.asarray(values, dtype="float64")
    n = values.shape[0]
    if n < 2:
        # with a single row there is no remaining sum to form
        return values

    # signed values can overflow in the running sums even when every
    # leave-one-out total is finite, e.g. [8e307, 8e307, -8e307, -8e307] adds
    # the two positive entries first and gives an infinite partial sum.
    # scaling each column by an exact power of two bounds the running sums by
    # n in magnitude, and scaling the result back is exact again.
    exponent = _power_of_two_exponent(values)
    scaled = np.ldexp(values, -exponent)
    prefix = np.cumsum(scaled, axis=0)
    suffix = np.cumsum(scaled[::-1], axis=0)[::-1]
    # sum before row t is prefix[t - 1] for t > 0 and zero for t = 0,
    # sum after row t is suffix[t + 1] for t < n - 1 and zero for t = n - 1
    prefix_shifted = np.concatenate(
        [np.zeros((1, values.shape[1])), prefix[:-1]], axis=0
    )
    suffix_shifted = np.concatenate(
        [suffix[1:], np.zeros((1, values.shape[1]))], axis=0
    )
    return np.ldexp(prefix_shifted + suffix_shifted, exponent)


def _power_of_two_exponent(values):
    """Per-column power of two exponent that maps the largest value below one.

    Parameters
    ----------
    values : np.ndarray of shape (n, k)
        Values to scale, ``k`` may be 1.

    Returns
    -------
    np.ndarray of shape (1, k) of int
        Exponents per column, zero where the column is all zeros.
    """
    peak = np.max(np.abs(values), axis=0, keepdims=True)
    usable = np.isfinite(peak) & (peak > 0.0)
    peak = np.where(usable, peak, 1.0)
    # frexp gives x = m * 2**e with 0.5 <= m < 1, so scaling by 2**e is exact
    # and never overflows, unlike 2**ceil(log2(peak)), which is not
    # representable for peaks above about 9e307
    _, exponent = np.frexp(peak)
    return exponent.astype(np.int64)


class GeometricMeanRelativeSquaredError(BaseForecastingErrorMetricFunc):
    """Geometric mean relative squared error (GMRSE).

    If ``square_root`` is False then calculates GMRSE and if ``square_root`` is True
    then calculates root geometric mean relative squared error (RGMRSE).

    In relative error metrics, relative errors are first calculated by
    scaling (dividing) the individual forecast errors by the error calculated
    using a benchmark method at the same index position. If the error of the
    benchmark method is zero then a large value is returned.

    GMRSE applies geometric mean squared error (GMSE) to the resulting relative
    errors. RGMRSE applies root geometric mean squared error (RGMSE) to the
    resulting relative errors.

    Parameters
    ----------
    square_root : bool, default = False
        Whether to take the square root of the metric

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
    MeanRelativeAbsoluteError
    MedianRelativeAbsoluteError
    GeometricMeanRelativeAbsoluteError

    References
    ----------
    Hyndman, R. J and Koehler, A. B. (2006). "Another look at measures of
    forecast accuracy", International Journal of Forecasting, Volume 22, Issue 4.

    Examples
    --------
    >>> import numpy as np
    >>> from sktime.performance_metrics.forecasting import \
    GeometricMeanRelativeSquaredError
    >>> y_true = np.array([3, -0.5, 2, 7, 2])
    >>> y_pred = np.array([2.5, 0.0, 2, 8, 1.25])
    >>> y_pred_benchmark = y_pred*1.1
    >>> gmrse = GeometricMeanRelativeSquaredError()
    >>> gmrse(y_true, y_pred, y_pred_benchmark=y_pred_benchmark)
    np.float64(0.0008303544925949156)
    >>> y_true = np.array([[0.5, 1], [-1, 1], [7, -6]])
    >>> y_pred = np.array([[0, 2], [-1, 2], [8, -5]])
    >>> y_pred_benchmark = y_pred*1.1
    >>> gmrse(y_true, y_pred, y_pred_benchmark=y_pred_benchmark)
    np.float64(0.622419372049448)
    >>> gmrse = GeometricMeanRelativeSquaredError(multioutput='raw_values')
    >>> gmrse(y_true, y_pred, y_pred_benchmark=y_pred_benchmark)
    array([4.09227746e-06, 1.24483465e+00])
    >>> gmrse = GeometricMeanRelativeSquaredError(multioutput=[0.3, 0.7])
    >>> gmrse(y_true, y_pred, y_pred_benchmark=y_pred_benchmark)
    np.float64(0.8713854839582426)
    """

    _tags = {
        "requires-y-train": False,
        "requires-y-pred-benchmark": True,
        "capability:multivariate": True,
        "tests:skip_by_name": ["test_doctest_examples"],
    }

    func = geometric_mean_relative_squared_error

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

    def _evaluate_by_index(self, y_true, y_pred, **kwargs):
        """Return the metric evaluated at each time point.

        private _evaluate_by_index containing core logic, called from
        evaluate_by_index

        The jackknife pseudo-values are computed in closed form, instead of
        re-evaluating the metric n times, i.e., in O(n) rather than O(n^2).

        Writing e_t = (y_t - y_hat_t) / (y_t - y_hat^b_t) for the relative
        error at time point t, the metric is the geometric mean of the
        squared relative errors, f = exp((1/n) * sum_t log(e_t^2)), so that
        dropping time point t gives
        f_{-t} = exp((1/(n-1)) * (sum_s log(e_s^2) - log(e_t^2))),
        and the pseudo-value at t is n * f - (n-1) * f_{-t}.

        For square_root=True the metric is the square root of the above,
        and the same relation is applied to the square root directly.

        Parameters
        ----------
        y_true : pandas.DataFrame with RangeIndex, integer index, or DatetimeIndex
            Ground truth (correct) target values.
            Time series in sktime pd.DataFrame format for Series type.

        y_pred : pandas.DataFrame with RangeIndex, integer index, or DatetimeIndex
            Predicted values to evaluate.
            Time series in sktime pd.DataFrame format for Series type.

        kwargs : dict
            must contain y_pred_benchmark, benchmark predictions.

        Returns
        -------
        loss : pd.Series or pd.DataFrame
            Calculated metric, by time point (jackknife pseudo-values).

            * pd.Series if self.multioutput="uniform_average" or array-like;
              index is equal to index of y_true;
              entry at index i is metric at time i, averaged over variables.
            * pd.DataFrame if self.multioutput="raw_values";
              index and columns equal to those of y_true;
              i,j-th entry is metric at time i, at variable j.
        """
        # a per-call setting overrides the estimator setting, as it does in
        # ``evaluate``, where the keyword is forwarded to the functional metric
        multioutput = kwargs.pop("multioutput", self.multioutput)
        square_root = kwargs.pop("square_root", self.square_root)

        y_pred_benchmark = kwargs.pop("y_pred_benchmark", None)
        if y_pred_benchmark is None:
            msg = (
                "GeometricMeanRelativeSquaredError requires y_pred_benchmark. "
                "Pass y_pred_benchmark as a keyword argument when calling "
                "the metric."
            )
            raise ValueError(msg)

        # validate the inputs as the functional metric does, e.g. reject
        # non-finite values, which the output mean would otherwise drop
        _, y_true_checked, y_pred_checked, _ = _check_reg_targets(
            y_true, y_pred, multioutput
        )
        _, _, y_benchmark_checked, _ = _check_reg_targets(
            y_true, y_pred_benchmark, multioutput
        )

        relative_errors = _relative_error(
            y_true_checked, y_pred_checked, y_benchmark_checked
        )
        squared = np.square(np.asarray(relative_errors, dtype="float64"))
        squared = np.where(squared == 0.0, EPS, squared)

        log_squared = np.log(squared)
        n = squared.shape[0]
        expon = 0.5 if square_root else 1.0

        horizon_weight = kwargs.get("horizon_weight", None)
        if horizon_weight is None:
            weighted_log = log_squared
            weight_sum = n
            # uniform weights, one per time point and variable
            weight_loo = np.full((n, 1), n - 1, dtype="float64")
        else:
            weight = np.asarray(horizon_weight, dtype="float64").reshape(-1, 1)
            if weight.shape[0] != n:
                msg = (
                    "horizon_weight must have the same length as y_true, "
                    f"found {weight.shape[0]} and {n}."
                )
                raise ValueError(msg)
            weighted_log = weight * log_squared
            weight_sum = weight.sum()
            if not np.isfinite(weight_sum) or weight_sum == 0.0:
                msg = (
                    "horizon_weight must sum to a non-zero finite value, "
                    f"found a total of {weight_sum}."
                )
                raise ValueError(msg)
            if n > 1:
                # leave-one-out totals are formed from prefix and suffix sums
                # rather than as weight_sum - weight, which cancels exactly when
                # the remaining weights are much smaller than the omitted one
                weight_loo = _leave_one_out_sum(weight)

        if n == 1:
            # jackknife is not defined for a single time point,
            # the metric value itself is returned
            metric_value = np.exp(expon * weighted_log.sum(axis=0) / weight_sum)
            # keep the row dimension as the DataFrame constructor below
            # requires (1, n_variables) rather than (n_variables,)
            raw_values = np.reshape(metric_value, (1, -1))
        else:
            log_sum = weighted_log.sum(axis=0)
            value_all = np.exp(expon * log_sum / weight_sum)
            # leave-one-out sums of the weighted logs, again as prefix and
            # suffix sums so that small remaining weights are not lost
            log_loo = _leave_one_out_sum(weighted_log)
            if np.any(weight_loo == 0.0):
                # a time point is the only one carrying weight, so the metric
                # without it is undefined; the jackknife cannot be formed
                msg = (
                    "leave-one-out evaluation is undefined because a single time "
                    "point carries all of the horizon_weight; pass weights that "
                    "are non-zero at no fewer than two time points."
                )
                raise ValueError(msg)
            # weight_loo has one column, so broadcast it explicitly over the
            # variables of value_all which has one row
            value_loo = np.exp(expon * log_loo / weight_loo.reshape(-1, 1))
            # n * b - (n - 1) * a is written as b + (n - 1) * (b - a), which
            # keeps the result finite when b is large and b - a is small,
            # e.g. b = 1e308, a = 2.5e307
            raw_values = value_all + (n - 1) * (value_all - value_loo)

        if isinstance(y_true, pd.DataFrame):
            pseudo_values = pd.DataFrame(
                raw_values, index=y_true.index, columns=y_true.columns
            )
        else:
            pseudo_values = pd.DataFrame(raw_values)

        pseudo_values = self._get_weighted_df(pseudo_values, **kwargs)

        if isinstance(multioutput, str):
            return self._handle_multioutput(pseudo_values, multioutput)

        # array-like multioutput weights are normalized, as ``np.average`` does
        # in the functional metric, so that the by-index path agrees with
        # ``evaluate`` for the same weights
        weights = np.asarray(multioutput, dtype="float64")
        weight_sum = np.sum(weights)
        if not np.isfinite(weight_sum):
            msg = "Weights sum to non-finite number"
            raise ValueError(msg)
        if weight_sum == 0.0:
            msg = "Weights sum to zero, can't be normalized"
            raise ZeroDivisionError(msg)
        # normalize the weights first, so that the dot product does not
        # overflow on large weights whose normalized values are representable
        normalized = weights / weight_sum
        if np.all(np.isfinite(normalized)):
            return pseudo_values.dot(normalized)
        return pseudo_values.dot(weights) / weight_sum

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
        params2 = {"square_root": True}
        return [params1, params2]
