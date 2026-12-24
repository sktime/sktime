#!/usr/bin/env python3 -u
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Normalized mean squared error (NMSE) metric."""

__author__ = ["michaelellis003"]

import numpy as np

from sktime.performance_metrics.forecasting._base import BaseForecastingErrorMetric


def _strided_leave_one_out_sums(data):
    """Match the sequential addition order of a row-major frame."""
    prefix = np.empty_like(data)
    prefix[0] = 0
    np.cumsum(data[:-1], out=prefix[1:])
    # Group additions by the spacing of the running sum. Within a group,
    # adding a value translates the accumulator by a fixed number of
    # representable steps, except for ties, which round to even.
    sums = prefix.copy()
    # Handle transitions explicitly, including the adjacent steps where
    # the omitted value can change which side of a power of two we land on.
    edges = np.flatnonzero(np.diff(np.frexp(prefix)[1])) + 1
    # The final deletion sum may cross a boundary beyond the last prefix.
    edges = np.r_[1, edges, len(data) - 1]
    cuts = np.unique(np.clip(edges[:, None] + np.arange(-1, 3), 0, len(data)))
    for start, stop in zip(cuts[:-1], cuts[1:]):
        if stop == start + 1:
            sums[:start] += data[start]
            continue
        step = abs(np.spacing(prefix[start]))
        units = data[start:stop] / step
        rounded = np.rint(units)
        # Each omission starts consuming the suffix just after its index.
        suffix = np.cumsum(rounded[::-1], dtype=np.float64)[::-1]
        targets = sums[: stop - 1]
        positions = np.maximum(np.arange(1, stop) - start, 0)
        ties = abs(units - rounded) == 0.5
        if ties.any():
            # After the first tie both parities become even. Use the
            # actual rounded path starting at the first tie for the rest.
            tail = np.cumsum(np.r_[prefix[start - 1], data[start:stop]])
            indices = np.where(ties, np.arange(len(units)), len(units))
            first = np.minimum.accumulate(indices[::-1])[::-1][positions]
            before = suffix[positions] - np.r_[suffix, 0][first]
            targets += before * step
            mask = first < len(units)
            k = first[mask]
            targets[mask] += data[start + k]
            targets[mask] += tail[-1] - tail[k + 1]
        else:
            targets += suffix[positions] * step
    return sums


def _leave_one_out_sums(data):
    """Sum each one-row deletion in NumPy's pairwise reduction order.

    Splitting the reduced sequence at k requires overlapping input blocks.
    Deleting before k leaves the right block unchanged, and deleting after
    k leaves the left unchanged. At k itself both choices agree.
    """
    cache = {}

    def reduce_block(block):
        size = len(block) - 1
        # Reuse repeated blocks, retaining only one example of each size.
        if size in cache:
            previous, sums = cache[size]
            if np.array_equal(block, previous):
                return sums

        # NumPy's pairwise sum splits on an eight-element boundary above
        # 128. Only materialize subsets inside these bounded leaves.
        if size <= 128:
            cols = np.arange(size)
            indices = cols + (cols >= np.arange(size + 1)[:, None])
            sums = block[indices].sum(axis=1)
        else:
            k = (size // 2) // 8 * 8
            left = reduce_block(block[: k + 1])
            right = reduce_block(block[k:])
            sums = np.concatenate((left[:-1] + right[0], left[-1] + right))
        cache[size] = block, sums
        return sums

    return reduce_block(data)


class MSEnormalizedBySD(BaseForecastingErrorMetric):
    r"""Normalized mean squared error (NMSE).

    NMSE normalizes the root mean squared error by the standard deviation
    of the true values, making it location-scale invariant. Output is
    non-negative floating point, lower is better, with 0.0 indicating
    a perfect forecast.

    For a univariate, non-hierarchical sample
    of true values :math:`y_1, \dots, y_n` and
    predicted values :math:`\widehat{y}_1, \dots, \widehat{y}_n`,
    ``evaluate`` or call returns

    .. math::
        \text{NMSE} = \sqrt{
        \frac{\sum_{i=1}^{n}(y_i - \widehat{y}_i)^2}
        {\sum_{i=1}^{n}(y_i - \bar{y})^2}
        }

    where :math:`\bar{y} = \frac{1}{n}\sum_{i=1}^n y_i`.

    Note that the squared NMSE equals one minus the coefficient of
    determination: :math:`\text{NMSE}^2 = 1 - R^2`. A model no better than
    predicting the mean yields :math:`\text{NMSE} = 1`.

    If the variance of the true values is zero (constant series),
    the denominator is clamped to ``eps`` to avoid division by zero.

    ``multioutput`` and ``multilevel`` control averaging across variables and
    hierarchy indices, see below.

    ``evaluate_by_index`` returns jackknife pseudo-values of the NMSE,
    at each time index :math:`t_i`, computed as
    :math:`n \cdot \text{NMSE} - (n-1) \cdot \text{NMSE}_{-i}`,
    where :math:`\text{NMSE}_{-i}` is the NMSE with the i-th observation removed.

    Parameters
    ----------
    eps : float, default=None
        Numerical epsilon used in denominator to avoid division by zero.
        Values smaller than eps are replaced by eps.
        If None, defaults to np.finfo(np.float64).eps

    multioutput : 'uniform_average' (default), 1D array-like, or 'raw_values'
        Whether and how to aggregate metric for multivariate (multioutput) data.

        * If ``'uniform_average'`` (default),
          errors of all outputs are averaged with uniform weight.
        * If 1D array-like, errors are averaged across variables,
          with values used as averaging weights (same order).
        * If ``'raw_values'``,
          does not average across variables (outputs), per-variable errors are
          returned.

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
        * If ``True``, direct call to the metric object evaluates the metric at
          each time point, equivalent to a call of the ``evaluate_by_index``
          method.

    See Also
    --------
    MeanSquaredError
    RMSEnormalizedByIQR

    References
    ----------
    Chen, Z. and Yang, Y. (2004). "Assessing Forecast Accuracy Measures",
    Preprint 2004-10, Iowa State University.

    Examples
    --------
    >>> import numpy as np
    >>> from sktime.performance_metrics.forecasting import MSEnormalizedBySD
    >>> y_true = np.array([3, -0.5, 2, 7, 2])
    >>> y_pred = np.array([2.5, 0.0, 2, 8, 1.25])
    >>> nmse = MSEnormalizedBySD()
    >>> nmse(y_true, y_pred)
    np.float64(0.2630806138733395)
    """

    _tags = {
        "authors": ["michaelellis003"],
        "maintainers": ["michaelellis003"],
        "tests:skip_by_name": ["test_doctest_examples"],
    }

    def __init__(
        self,
        multioutput="uniform_average",
        multilevel="uniform_average",
        by_index=False,
        eps=None,
    ):
        self.eps = eps
        super().__init__(
            multioutput=multioutput,
            multilevel=multilevel,
            by_index=by_index,
        )

    def _evaluate(self, y_true, y_pred, **kwargs):
        """Evaluate the desired metric on given inputs.

        private _evaluate containing core logic, called from evaluate

        Parameters
        ----------
        y_true : pandas.DataFrame
            Ground truth (correct) target values.

        y_pred : pandas.DataFrame
            Predicted values to evaluate.

        Returns
        -------
        loss : float or np.ndarray
            Calculated metric, possibly averaged by variable.
        """
        multioutput = self.multioutput

        eps = self.eps
        if eps is None:
            eps = np.finfo(np.float64).eps

        raw_values = (y_true - y_pred) ** 2
        raw_values = self._get_weighted_df(raw_values, **kwargs)
        mse = raw_values.mean()

        y_var = ((y_true - y_true.mean()) ** 2).mean()
        y_var = np.maximum(y_var, eps)

        nmse = (mse / y_var).pow(0.5)

        return self._handle_multioutput(nmse, multioutput)

    def _evaluate_by_index(self, y_true, y_pred, **kwargs):
        """Return the metric evaluated at each time point.

        private _evaluate_by_index containing core logic, called from
        evaluate_by_index

        Uses jackknife pseudo-values since NMSE is not a simple mean
        of per-index terms.

        Parameters
        ----------
        y_true : pandas.DataFrame
            Ground truth (correct) target values.

        y_pred : pandas.DataFrame
            Predicted values to evaluate.

        Returns
        -------
        loss : pd.Series or pd.DataFrame
            Calculated metric, by time point (jackknife pseudo-values).
        """
        multioutput = self.multioutput

        eps = self.eps
        if eps is None:
            eps = np.finfo(np.float64).eps

        n = y_true.shape[0]
        sqe = (y_true - y_pred) ** 2
        sqe = self._get_weighted_df(sqe, **kwargs)

        mse = sqe.mean(axis=0)
        mean = y_true.mean()
        centered = y_true - mean
        y_dev = centered**2
        y_var = np.maximum(y_dev.mean(), eps)
        nmse = (mse / y_var).pow(0.5)

        mse_jack = (sqe.sum(axis=0) - sqe) / (n - 1)
        # Subtract the squared mean of the remaining centered values.
        offset = (centered.sum(axis=0) - centered) / (n - 1)
        mean_sq = (y_dev.sum(axis=0) - y_dev) / (n - 1)
        y_var_jack = mean_sq - offset**2

        if n > 1:
            rows = np.arange(n)
            # Taking rows can change the layout of a sliced frame.
            reduced = y_true.take(rows[1:])
            for j in range(y_true.shape[1]):
                values = y_true.iloc[:, j]
                # Use the same centre as "centered". A Series reduction can
                # round differently, but preserves the column's precision.
                col_mean = mean.iloc[j]
                dtype = np.asarray(values.mean()).dtype
                strided = not reduced.iloc[:, j].to_numpy().flags.c_contiguous
                threshold = np.sqrt(np.finfo(dtype).eps) * abs(col_mean)
                if np.sqrt(y_dev.iloc[:, j].mean()) <= threshold:
                    delta = offset.iloc[:, j].to_numpy()
                    data = values.to_numpy(dtype=dtype)
                    # Integer-valued floats within the exact summation
                    # range need no special handling for reduction order.
                    if np.max(np.abs(data)) <= 2 / (n * np.finfo(dtype).eps) and np.all(
                        data == np.trunc(data)
                    ):
                        remaining = (data.sum() - data) / (n - 1)
                    elif strided:
                        remaining = _strided_leave_one_out_sums(data) / (n - 1)
                    else:
                        remaining = _leave_one_out_sums(data) / (n - 1)
                    # Variance about a rounded mean increases by the squared
                    # distance from the unrounded mean.
                    y_var_jack.iloc[:, j] += (remaining - col_mean - delta) ** 2
                    # For float32, shifting an already rounded sum of squares
                    # can lose precision. When all deletions share a mean,
                    # reduce the squared deviations in the original order once.
                    if y_dev.iloc[:, j].dtype == np.float32 and np.all(
                        remaining == remaining[0]
                    ):
                        squared = (data - remaining[0]) ** 2
                        reduce_sums = (
                            _strided_leave_one_out_sums
                            if strided
                            else _leave_one_out_sums
                        )
                        y_var_jack.iloc[:, j] = reduce_sums(squared) / (n - 1)

                # Subtracting a dominant term can erase the remainder.
                # Recompute only one exclusion per sum and output.
                i = y_dev.iloc[:, j].argmax()
                subset = values.iloc[rows != i]
                if strided:
                    subset_mean = subset.to_numpy(dtype=dtype).cumsum()[-1] / (n - 1)
                else:
                    subset_mean = subset.mean()
                deviations = subset.astype(centered.iloc[:, j].dtype) - subset_mean
                squared = deviations**2
                if strided:
                    y_var_jack.iat[i, j] = squared.to_numpy().cumsum()[-1] / (n - 1)
                else:
                    y_var_jack.iat[i, j] = squared.mean()
                i = sqe.iloc[:, j].argmax()
                mse_jack.iat[i, j] = sqe.iloc[rows != i, j].mean()

        y_var_jack = np.maximum(y_var_jack, eps)
        nmse_jack = (mse_jack / y_var_jack).pow(0.5)

        pseudo_values = n * nmse - (n - 1) * nmse_jack

        return self._handle_multioutput(pseudo_values, multioutput)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If
            no special parameters are defined for a value, will return
            ``"default"`` set.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class
            Each dict are parameters to construct an "interesting" test
            instance, i.e., ``MyClass(**params)`` or ``MyClass(**params[i])``
            creates a valid test instance.
            ``create_test_instance`` uses the first (or only) dictionary in
            ``params``
        """
        params1 = {}
        params2 = {"eps": 1e-6}
        return [params1, params2]
