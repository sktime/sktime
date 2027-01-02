#!/usr/bin/env python3 -u
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
import warnings

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.utils import check_array, check_consistent_length

from sktime.datatypes import check_is_scitype, convert, convert_to
from sktime.performance_metrics.forecasting._base import BaseForecastingErrorMetric
from sktime.performance_metrics.forecasting._coerce import _coerce_to_scalar

# TODO: Rework tests now


class _BaseProbaForecastingErrorMetric(BaseForecastingErrorMetric):
    """Base class for probabilistic forecasting error metrics in sktime.

    Extends sktime's BaseMetric to the forecasting interface. Forecasting error
    metrics measure the error (loss) between forecasts and true values. Lower
    values are better.

    Parameters
    ----------
    multioutput : 'uniform_average' (default), 1D array-like, or 'raw_values'
        Whether and how to aggregate metric for multivariate (multioutput) data.

        * If ``'uniform_average'`` (default),
          errors of all outputs are averaged with uniform weight.
        * If 1D array-like, errors are averaged across variables,
          with values used as averaging weights (same order).
        * If ``'raw_values'``,
          does not average across variables (outputs), per-variable errors are returned.

    score_average : bool, optional, default=True
        for interval and quantile losses only

        * if ``True``, metric/loss is averaged by upper/lower and/or quantile
        * if ``False``, metric/loss is not averaged by upper/lower and/or quantile
    """

    _tags = {
        "object_type": ["metric_forecasting_proba", "metric"],
        "reserved_params": ["multioutput", "score_average"],
        "scitype:y_pred": "pred_quantiles",
        "lower_is_better": True,
    }

    def __init__(self, multioutput="uniform_average", score_average=True):
        self.multioutput = multioutput
        self.score_average = score_average
        super().__init__(multioutput=multioutput)

    def __call__(self, y_true, y_pred, **kwargs):
        """Calculate metric value using underlying metric function.

        Parameters
        ----------
        y_true : pd.Series, pd.DataFrame or np.array of shape (fh,) or \
                (fh, n_outputs) where fh is the forecasting horizon
            Ground truth (correct) target values.

        y_pred : return object of probabilistic prediction method scitype:y_pred
            must be at fh and for variables equal to those in y_true.

        Returns
        -------
        loss : float or 1-column pd.DataFrame with calculated metric value(s)
            metric is always averaged (arithmetic) over fh values
            if multioutput = "raw_values",
                will have a column level corresponding to variables in y_true
            if multioutput = multioutput = "uniform_average" or or array-like
                entries will be averaged over output variable column
            if score_average = False,
                will have column levels corresponding to quantiles/intervals
            if score_average = True,
                entries will be averaged over quantiles/interval column
        """
        return self.evaluate(y_true, y_pred, multioutput=self.multioutput, **kwargs)

    def evaluate(self, y_true, y_pred, multioutput=None, **kwargs):
        """Evaluate the desired metric on given inputs.

        Parameters
        ----------
        y_true : pd.Series, pd.DataFrame or np.array of shape (fh,) or \
                (fh, n_outputs) where fh is the forecasting horizon
            Ground truth (correct) target values.

        y_pred : return object of probabilistic prediction method scitype:y_pred
            must be at fh and for variables equal to those in y_true

        multioutput : string "uniform_average" or "raw_values" determines how\
            multioutput results will be treated.

        Returns
        -------
        loss : float or 1-column pd.DataFrame with calculated metric value(s)
            metric is always averaged (arithmetic) over fh values
            if multioutput = "raw_values",
                will have a column level corresponding to variables in y_true
            if multioutput = multioutput = "uniform_average" or or array-like
                entries will be averaged over output variable column
            if score_average = False,
                will have column levels corresponding to quantiles/intervals
            if score_average = True,
                entries will be averaged over quantiles/interval column
        """
        # Input checks and conversions
        y_true_inner, y_pred_inner, multioutput = self._check_ys(
            y_true, y_pred, multioutput
        )

        # Don't want to include scores for 0 width intervals, makes no sense
        if 0 in y_pred_inner.columns.get_level_values(1):
            y_pred_inner = y_pred_inner.drop(0, axis=1, level=1)
            warnings.warn(
                "Dropping 0 width interval, do not include 0.5 quantile "
                "for interval metrics.",
                UserWarning,
                stacklevel=2,
            )

        # pass to inner function
        out = self._evaluate(y_true_inner, y_pred_inner, multioutput, **kwargs)

        if isinstance(multioutput, str):
            if self.score_average and multioutput == "uniform_average":
                if out.size > 0:
                    out_arr = out.to_numpy(copy=False)
                    if not (
                        np.issubdtype(out_arr.dtype, np.floating)
                        and np.isnan(out_arr).any()
                    ):
                        out = np.float64(out_arr.mean())
                    else:
                        out = out.mean(axis=1).iloc[0]
                else:
                    out = out.mean(axis=1).iloc[0]
            elif self.score_average and multioutput == "raw_values":
                out = _mean_by_column_level(out, level=0)  # average over scores
            elif not self.score_average and multioutput == "uniform_average":
                out = _mean_by_column_level(out, level=1)  # average over variables
            elif not self.score_average and multioutput == "raw_values":
                out = out  # don't average
        else:  # is np.array with weights
            if self.score_average:
                out_raw = _mean_by_column_level(out, level=0)
                out = out_raw.dot(multioutput)[0]
            else:
                out = _groupby_dot(out, multioutput)

        if isinstance(out, pd.DataFrame):
            out = out.squeeze(axis=0)

        return out

    def _evaluate(self, y_true, y_pred, multioutput, **kwargs):
        """Evaluate the desired metric on given inputs.

        Parameters
        ----------
        y_true : pd.DataFrame or of shape (fh,) or \
                (fh, n_outputs) where fh is the forecasting horizon
            Ground truth (correct) target values.

        y_pred : pd.DataFrame of shape (fh,) or  \
                (fh, n_outputs)  where fh is the forecasting horizon
            Forecasted values.

        multioutput : string "uniform_average" or "raw_values" determines how\
            multioutput results will be treated.

        Returns
        -------
        loss : pd.DataFrame of shape (, n_outputs), calculated loss metric.
        """
        # Default implementation relies on implementation of evaluate_by_index
        try:
            index_df = self._evaluate_by_index(y_true, y_pred, multioutput)
            out_df = pd.DataFrame(index_df.mean(axis=0)).T
            out_df.columns = index_df.columns
            return out_df
        except RecursionError as e:
            raise RecursionError(
                "Must implement one of _evaluate or _evaluate_by_index"
            ) from e

    def evaluate_by_index(self, y_true, y_pred, multioutput=None, **kwargs):
        """Return the metric evaluated at each time point.

        Parameters
        ----------
        y_true : pd.Series, pd.DataFrame or np.array of shape (fh,) or \
                (fh, n_outputs) where fh is the forecasting horizon
            Ground truth (correct) target values.

        y_pred : return object of probabilistic prediction method scitype:y_pred
            must be at fh and for variables equal to those in y_true

        multioutput : string "uniform_average" or "raw_values" determines how\
            multioutput results will be treated.

        Returns
        -------
        loss : pd.DataFrame of length len(fh), with calculated metric value(s)
            i-th column contains metric value(s) for prediction at i-th fh element
            if multioutput = "raw_values",
                will have a column level corresponding to variables in y_true
            if multioutput = multioutput = "uniform_average" or or array-like
                entries will be averaged over output variable column
            if score_average = False,
                will have column levels corresponding to quantiles/intervals
            if score_average = True,
                entries will be averaged over quantiles/interval column
        """
        # Input checks and conversions
        y_true_inner, y_pred_inner, multioutput = self._check_ys(
            y_true, y_pred, multioutput
        )

        # Don't want to include scores for 0 width intervals, makes no sense
        if 0 in y_pred_inner.columns.get_level_values(1):
            y_pred_inner = y_pred_inner.drop(0, axis=1, level=1)
            warnings.warn(
                "Dropping 0 width interval, do not include 0.5 quantile "
                "for interval metrics.",
                UserWarning,
                stacklevel=2,
            )

        # pass to inner function
        out = self._evaluate_by_index(y_true_inner, y_pred_inner, multioutput, **kwargs)

        if isinstance(multioutput, str):
            if self.score_average and multioutput == "uniform_average":
                out = out.mean(axis=1)  # average over all
            elif self.score_average and multioutput == "raw_values":
                out = _mean_by_column_level(out, level=0)  # average over scores
            elif not self.score_average and multioutput == "uniform_average":
                out = _mean_by_column_level(out, level=1)  # average over variables
            elif not self.score_average and multioutput == "raw_values":
                out = out  # don't average
        else:  # numpy array
            if self.score_average:
                out_raw = _mean_by_column_level(out, level=0)
                out = out_raw.dot(multioutput)
            else:
                out = _groupby_dot(out, multioutput)

        return out

    def _evaluate_by_index(self, y_true, y_pred, multioutput, **kwargs):
        """Logic for finding the metric evaluated at each index.

        By default this uses _evaluate to find jackknifed pseudosamples. This
        estimates the error at each of the time points.

        Parameters
        ----------
        y_true : pd.Series, pd.DataFrame or np.array of shape (fh,) or \
            (fh, n_outputs) where fh is the forecasting horizon
        Ground truth (correct) target values.

        y_pred : pd.Series, pd.DataFrame or np.array of shape (fh,) or  \
            (fh, n_outputs)  where fh is the forecasting horizon
            Forecasted values.

        multioutput : string "uniform_average" or "raw_values" determines how \
            multioutput results will be treated.
        """
        n = y_true.shape[0]
        out_series = pd.Series(index=y_pred.index)
        try:
            x_bar = self.evaluate(y_true, y_pred, multioutput, **kwargs)
            for i in range(n):
                out_series[i] = n * x_bar - (n - 1) * self.evaluate(
                    np.vstack((y_true[:i, :], y_true[i + 1 :, :])),
                    np.vstack((y_pred[:i, :], y_pred[i + 1 :, :])),
                    multioutput,
                    **kwargs,
                )
            return out_series
        except RecursionError as e:
            raise RecursionError(
                "Must implement one of _evaluate or _evaluate_by_index"
            ) from e

    def _check_consistent_input(self, y_true, y_pred, multioutput):
        check_consistent_length(y_true, y_pred)

        y_true = check_array(y_true, ensure_2d=False)

        if not isinstance(y_pred, pd.DataFrame):
            raise ValueError("y_pred should be a dataframe.")

        if not all(is_numeric_dtype(dt) for dt in y_pred.dtypes.unique()):
            raise ValueError("Data should be numeric.")

        if y_true.ndim == 1:
            y_true = y_true.reshape((-1, 1))

        n_outputs = y_true.shape[1]

        allowed_multioutput_str = ("raw_values", "uniform_average", "variance_weighted")
        if isinstance(multioutput, str):
            if multioutput not in allowed_multioutput_str:
                raise ValueError(
                    "Allowed 'multioutput' string values are "
                    f"{allowed_multioutput_str}. "
                    f"You provided multioutput={multioutput!r}"
                )
        elif multioutput is not None:
            multioutput = check_array(multioutput, ensure_2d=False)
            if n_outputs == 1:
                raise ValueError("Custom weights are useful only in multi-output case.")
            elif n_outputs != len(multioutput):
                raise ValueError(
                    "There must be equally many custom weights (%d) as outputs (%d)."
                    % (len(multioutput), n_outputs)
                )

        return y_true, y_pred, multioutput

    def _check_ys(self, y_true, y_pred, multioutput):
        if multioutput is None:
            multioutput = self.multioutput
        valid, msg, metadata = check_is_scitype(
            y_pred, scitype="Proba", return_metadata=True, var_name="y_pred"
        )

        if not valid:
            raise TypeError(msg)

        y_pred_mtype = metadata["mtype"]
        inner_y_pred_mtype = self.get_tag("scitype:y_pred")

        if y_pred_mtype == inner_y_pred_mtype:
            y_pred_inner = y_pred
        else:
            y_pred_inner = convert(
                y_pred,
                from_type=y_pred_mtype,
                to_type=inner_y_pred_mtype,
                as_scitype="Proba",
            )

        if inner_y_pred_mtype == "pred_interval":
            if 0.0 in y_pred_inner.columns.get_level_values(1):
                y_pred_inner = y_pred_inner.copy()
                for var in y_pred_inner.columns.get_level_values(0).unique():
                    y_pred_inner[var, 0.0, "upper"] = y_pred_inner[var, 0.0, "lower"]

        if not _is_columns_sorted_by_level_01(y_pred_inner.columns):
            y_pred_inner = y_pred_inner.sort_index(axis=1, level=[0, 1])

        y_true, y_pred, multioutput = self._check_consistent_input(
            y_true, y_pred, multioutput
        )

        return y_true, y_pred_inner, multioutput

    def _get_alpha_from(self, y_pred):
        """Fetch the alphas present in y_pred."""
        alphas = np.unique(list(y_pred.columns.get_level_values(1)))
        if not all((alphas > 0) & (alphas < 1)):
            raise ValueError("Alpha must be between 0 and 1.")

        return alphas

    def _check_alpha(self, alpha):
        """Check alpha input and coerce to np.ndarray."""
        if alpha is None:
            return None

        if isinstance(alpha, float):
            alpha = [alpha]

        if not isinstance(alpha, np.ndarray):
            alpha = np.asarray(alpha)

        if not all((alpha > 0) & (alpha < 1)):
            raise ValueError("Alpha must be between 0 and 1.")

        return alpha

    def _check_coverage(self, coverage):
        """Check coverage input and coerce to np.ndarray."""
        if coverage is None:
            return None

        if isinstance(coverage, float):
            coverage = [coverage]

        if not isinstance(coverage, np.ndarray):
            coverage = np.asarray(coverage)

        if not all((coverage > 0) & (coverage < 1)):
            raise ValueError("Coverage must be between 0 and 1.")

        return coverage

    def _handle_multioutput(self, loss, multioutput):
        """Handle output according to multioutput parameter.

        Parameters
        ----------
        loss : float, np.ndarray the evaluated metric value.

        multioutput : string "uniform_average" or "raw_values" determines how
            multioutput results will be treated.
        """
        if isinstance(multioutput, str):
            if multioutput == "raw_values":
                return loss
            elif multioutput == "uniform_average":
                # pass None as weights to np.average: uniform mean
                multioutput = None
            else:
                raise ValueError(
                    "multioutput is expected to be 'raw_values' "
                    "or 'uniform_average' but we got %r"
                    " instead." % multioutput
                )

        if loss.ndim > 1:
            out = np.average(loss, weights=multioutput, axis=1)
        else:
            out = np.average(loss, weights=multioutput)
        return out


def _is_columns_sorted_by_level_01(cols):
    """Return True if MultiIndex cols is already sorted by levels [0, 1]."""
    if not isinstance(cols, pd.MultiIndex) or len(cols) <= 1:
        return True
    try:
        lvl0 = cols.get_level_values(0)
        if not lvl0.is_monotonic_increasing:
            return False
        same_l0 = lvl0[:-1] == lvl0[1:]
        if same_l0.any():
            lvl1 = cols.get_level_values(1)
            return bool((lvl1[:-1][same_l0] <= lvl1[1:][same_l0]).all())
        return True
    except TypeError:
        return False


_L2_TILE_BYTES = 512 * 1024  # 512 KiB per scratch buffer (~1.5 MiB total < 2 MiB L2)


def _tile_rows(n_rows, n_cols, itemsize):
    """Choose a row tile size whose working buffers stay within L2 cache."""
    row_bytes = max(1, n_cols * itemsize)
    return max(1, min(n_rows, _L2_TILE_BYTES // row_bytes))


def _nan_safe_col_mean(col_sum, col_count, n_rows, has_nan):
    """Return (1, n_cols) column means, skipping NaNs when present."""
    if not has_nan:
        return (col_sum / n_rows).reshape(1, -1)
    safe_cnt = np.where(col_count > 0, col_count, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(col_count > 0, col_sum / safe_cnt, np.nan)
    return mean.reshape(1, -1)


def _mean_by_column_level(df, level):
    """Average DataFrame columns grouped by a MultiIndex level without transpose."""
    if not isinstance(df.columns, pd.MultiIndex) or df.shape[1] == 0:
        return df.T.groupby(level=level).mean().T

    codes = df.columns.codes[level]
    u_codes = np.unique(codes)
    n_groups = len(u_codes)
    n_cols = df.shape[1]
    if n_groups > 0 and n_cols % n_groups == 0:
        group_size = n_cols // n_groups
        if np.array_equal(codes, np.repeat(u_codes, group_size)):
            arr = df.to_numpy(copy=False).reshape(df.shape[0], n_groups, group_size)
            if np.issubdtype(arr.dtype, np.floating) and np.isnan(arr).any():
                return df.T.groupby(level=level).mean().T
            reduced = arr.mean(axis=2)
            cols = df.columns.levels[level][u_codes]
            if cols.name != df.columns.names[level]:
                cols = cols.rename(df.columns.names[level])
            return pd.DataFrame(reduced, index=df.index, columns=cols)

    return df.T.groupby(level=level).mean().T


def _groupby_dot(df, weights):
    """Groupby dot product.

    Groups df by axis 1, level 1, and applies dot product with weights.

    Parameters
    ----------
    df : pd.DataFrame
        dataframe to groupby
    weights : np.array
        weights to apply to each group

    Returns
    -------
    out : pd.DataFrame
        dataframe with weighted groupby dot product
    """
    if isinstance(df.columns, pd.MultiIndex) and df.shape[1] > 0:
        codes = df.columns.codes[1]
        u_codes = np.unique(codes)
        n_groups = len(u_codes)
        n_cols = df.shape[1]
        if n_groups > 0 and n_cols % n_groups == 0:
            group_size = n_cols // n_groups
            if group_size == len(weights) and np.array_equal(
                codes, np.repeat(u_codes, group_size)
            ):
                arr = df.to_numpy(copy=False).reshape(df.shape[0], n_groups, group_size)
                reduced = arr @ weights
                cols = df.columns.levels[1][u_codes]
                if cols.name != df.columns.names[1]:
                    cols = cols.rename(df.columns.names[1])
                return pd.DataFrame(reduced, index=df.index, columns=cols)

    out = df.T.groupby(level=1).apply(lambda x: x.T.dot(weights)).T
    # formerly
    # out = df.groupby(axis=1, level=1).apply(lambda x: x.dot(weights))
    # but groupby(axis=1) is deprecated
    return out


def _extract_interval_bounds(y_pred):
    """Extract lower/upper 2D arrays and (variable, score) MultiIndex from intervals."""
    lu = y_pred.columns.get_level_values(2)
    n_cols = len(lu)
    if (
        n_cols >= 2
        and n_cols % 2 == 0
        and (lu[0::2] == "lower").all()
        and (lu[1::2] == "upper").all()
    ):
        arr = y_pred.to_numpy(copy=False)
        lower = arr[:, 0::2]
        upper = arr[:, 1::2]
        col_mi = pd.MultiIndex.from_arrays(
            [
                y_pred.columns.get_level_values(0)[0::2],
                y_pred.columns.get_level_values(1)[0::2],
            ]
        )
        return lower, upper, col_mi

    lu_arr = np.asarray(lu)
    lo_mask = lu_arr == "lower"
    hi_mask = lu_arr == "upper"
    lower = y_pred.iloc[:, lo_mask].to_numpy(copy=False)
    upper = y_pred.iloc[:, hi_mask].to_numpy(copy=False)
    col_mi = pd.MultiIndex.from_arrays(
        [
            y_pred.columns.get_level_values(0)[lo_mask],
            y_pred.columns.get_level_values(1)[lo_mask],
        ]
    )
    return lower, upper, col_mi


def _is_regular_var_score_grid(y_true_np, col_mi):
    """Return scores_per_var if col_mi is a regular (n_outputs, S) grid, else 0."""
    n_outputs = y_true_np.shape[1]
    n_cols = col_mi.shape[0]
    if n_outputs > 0 and n_cols > 0 and n_cols % n_outputs == 0:
        scores_per_var = n_cols // n_outputs
        col_vars = col_mi.get_level_values(0)
        if np.array_equal(
            np.asarray(col_vars),
            np.repeat(np.asarray(col_mi.levels[0]), scores_per_var),
        ):
            return scores_per_var
    return 0


def _align_y_true_to_interval_cols(y_true_np, col_mi):
    """Map each interval column to its y_true column index without tiling."""
    scores_per_var = _is_regular_var_score_grid(y_true_np, col_mi)
    if scores_per_var > 0:
        return np.repeat(np.arange(y_true_np.shape[1], dtype=np.intp), scores_per_var)
    unique_vars = pd.Index(col_mi.get_level_values(0).unique())
    return unique_vars.get_indexer(col_mi.get_level_values(0))


class PinballLoss(_BaseProbaForecastingErrorMetric):
    r"""Pinball loss aka quantile loss for quantile/interval predictions.

    Can be used for both quantile and interval predictions.

    For a quantile prediction :math:`\widehat{y}
    at quantile point :math:`\alpha`,
    and a ground truth value :math:`y`, the pinball loss is defined as
    :math:`L_\alpha(y, \widehat{y}) := (y - \widehat{y}) \cdot (\alpha - H(y - \widehat{y}))`,
    where :math:`H` is the Heaviside step function defined as
    :math:`H(x) = 1` if :math:`x \ge 0` and :math:`H(x) = 0` otherwise.

    For a symmetric prediction interval :math:`I = [\widehat{y}_{\alpha}, \widehat{y}_{1 - \alpha}]`,
    the pinball loss is defined as
    :math:`L_\alpha(y, I) := L_\alpha(y, \widehat{y}_{\alpha}) + L_{1 - \alpha}(y, \widehat{y}_{1 - \alpha})`,
    or, in terms of coverage :math:`c = 1 - 2\alpha`, as
    :math:`L_c(y, I) := L_{1/2 - c/2}(y, a) + L_{1/2 + c/2}(y, b)`,
    if we write :math:`I = [a, b]`.

    * ``evaluate`` computes the average test sample loss.
    * ``evaluate_by_index`` produces the loss sample by test data point.
    * ``multivariate`` controls averaging over variables.
    * ``score_average`` controls averaging over quantiles/intervals.

    Parameters
    ----------
    multioutput : 'uniform_average' (default), 1D array-like, or 'raw_values'
        Whether and how to aggregate metric for multivariate (multioutput) data.

        * If ``'uniform_average'`` (default),
          errors of all outputs are averaged with uniform weight.
        * If 1D array-like, errors are averaged across variables,
          with values used as averaging weights (same order).
        * If ``'raw_values'``,
          does not average across variables (outputs), per-variable errors are returned.

    score_average : bool, optional, default = True
        specifies whether scores for each quantile should be averaged.

        * If True, metric/loss is averaged over all quantiles present in ``y_pred``.
        * If False, metric/loss is not averaged over quantiles.

    alpha (optional) : float, list of float, or 1D array-like, default=None
        quantiles to evaluate metric at.
        Can be specified if no explicit quantiles are present in the direct use of
        the metric, for instance in benchmarking via ``evaluate``, or tuning
        via ``ForecastingGridSearchCV``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from sktime.performance_metrics.forecasting.probabilistic import PinballLoss
    >>> y_true = pd.Series([3, -0.5, 2, 7, 2])
    >>> y_pred = pd.DataFrame({
    ...     ('Quantiles', 0.05): [1.25, 0, 1, 4, 0.625],
    ...     ('Quantiles', 0.5): [2.5, 0, 2, 8, 1.25],
    ...     ('Quantiles', 0.95): [3.75, 0, 3, 12, 1.875],
    ... })
    >>> pl = PinballLoss()
    >>> pl(y_true, y_pred)
    np.float64(0.1791666666666667)
    >>> pl = PinballLoss(score_average=False)
    >>> pl(y_true, y_pred).to_numpy()
    array([0.16625, 0.275  , 0.09625])
    >>> y_true = pd.DataFrame({
    ...     "Quantiles1": [3, -0.5, 2, 7, 2],
    ...     "Quantiles2": [4, 0.5, 3, 8, 3],
    ... })
    >>> y_pred = pd.DataFrame({
    ...     ('Quantiles1', 0.05): [1.5, -1, 1, 4, 0.65],
    ...     ('Quantiles1', 0.5): [2.5, 0, 2, 8, 1.25],
    ...     ('Quantiles1', 0.95): [3.5, 4, 3, 12, 1.85],
    ...     ('Quantiles2', 0.05): [2.5, 0, 2, 8, 1.25],
    ...     ('Quantiles2', 0.5): [5.0, 1, 4, 16, 2.5],
    ...     ('Quantiles2', 0.95): [7.5, 2, 6, 24, 3.75],
    ... })
    >>> pl = PinballLoss(multioutput='raw_values')
    >>> pl(y_true, y_pred).to_numpy()
    array([0.16233333, 0.465     ])
    >>> pl = PinballLoss(multioutput=np.array([0.3, 0.7]))
    >>> pl(y_true, y_pred)
    np.float64(0.3742000000000001)
    """  # noqa: E501

    _tags = {
        "scitype:y_pred": "pred_quantiles",
        "lower_is_better": True,
        "tests:skip_by_name": ["test_doctest_examples"],
    }

    def __init__(self, multioutput="uniform_average", score_average=True, alpha=None):
        self.score_average = score_average
        self.alpha = alpha
        self._alpha = self._check_alpha(alpha)
        self.metric_args = {"alpha": self._alpha}
        super().__init__(multioutput=multioutput, score_average=score_average)

    def _prepare_pinball_inputs(self, y_true, y_pred):
        """Validate alpha subset and extract 2D y_pred, 1D alpha, and layout info."""
        alpha = self._alpha
        y_pred_alphas = self._get_alpha_from(y_pred)
        if alpha is not None:
            if not np.isin(alpha, y_pred_alphas).all():
                msg = "not all quantile values in alpha are available in y_pred"
                raise ValueError(msg)
            self._check_alpha(alpha)
            col_alphas_all = y_pred.columns.get_level_values(1)
            col_mask = np.isin(col_alphas_all, alpha)
            alpha_preds = y_pred.iloc[:, col_mask] if not col_mask.all() else y_pred
        else:
            self._check_alpha(y_pred_alphas)
            alpha_preds = y_pred

        col_alphas = alpha_preds.columns.get_level_values(1).to_numpy(dtype=np.float64)
        y_pred_np = alpha_preds.to_numpy(copy=False)
        n_rows, n_cols = y_pred_np.shape
        if y_true.ndim == 1:
            y_true_2d = y_true.reshape(-1, 1)
        else:
            y_true_2d = y_true
        n_outputs = y_true_2d.shape[1]
        n_unique_alphas = len(np.unique(col_alphas))
        if n_unique_alphas > 0 and n_cols == n_outputs * n_unique_alphas:
            alpha_grid = col_alphas[:n_unique_alphas]
            if np.array_equal(
                col_alphas, np.tile(alpha_grid, n_outputs)
            ) and np.array_equal(
                np.asarray(alpha_preds.columns.get_level_values(0)),
                np.repeat(np.asarray(alpha_preds.columns.levels[0]), n_unique_alphas),
            ):
                return (
                    y_true_2d,
                    None,
                    y_pred_np,
                    col_alphas,
                    alpha_preds.columns,
                    n_rows,
                    n_cols,
                    n_outputs,
                    n_unique_alphas,
                )
            y_idx = np.repeat(np.arange(n_outputs, dtype=np.intp), n_unique_alphas)
        else:
            unique_vars = pd.Index(alpha_preds.columns.get_level_values(0).unique())
            y_idx = unique_vars.get_indexer(alpha_preds.columns.get_level_values(0))
        return (
            y_true_2d,
            y_idx,
            y_pred_np,
            col_alphas,
            alpha_preds.columns,
            n_rows,
            n_cols,
            0,
            0,
        )

    def _evaluate(self, y_true, y_pred, multioutput, **kwargs):
        """Compute mean pinball loss in L2-resident row tiles without copies."""
        (
            y_true_2d,
            y_idx,
            y_pred_np,
            col_alphas,
            col_mi,
            n_rows,
            n_cols,
            n_vars,
            n_q,
        ) = self._prepare_pinball_inputs(y_true, y_pred)
        if n_rows == 0:
            return pd.DataFrame(np.zeros((1, n_cols), dtype=np.float64), columns=col_mi)

        out_dtype = np.result_type(y_true_2d.dtype, y_pred_np.dtype, col_alphas.dtype)
        alpha_1d = col_alphas.astype(out_dtype, copy=False)
        alpha_m1_1d = (col_alphas - 1.0).astype(out_dtype, copy=False)
        y_typed = y_true_2d.astype(out_dtype, copy=False)
        yp_typed = y_pred_np.astype(out_dtype, copy=False)

        tile = _tile_rows(n_rows, n_cols, np.dtype(out_dtype).itemsize)
        diff_buf = np.empty((tile, n_cols), dtype=out_dtype)
        loss_buf = np.empty((tile, n_cols), dtype=out_dtype)
        col_sum = np.zeros(n_cols, dtype=out_dtype)
        has_nan = np.issubdtype(out_dtype, np.floating) and (
            np.isnan(y_typed).any() or np.isnan(yp_typed).any()
        )
        col_count = np.zeros(n_cols, dtype=np.int64) if has_nan else None

        if n_vars > 0:
            alpha_grid = alpha_1d[:n_q][None, None, :]
            alpha_m1_grid = alpha_m1_1d[:n_q][None, None, :]
            for r0 in range(0, n_rows, tile):
                r1 = min(r0 + tile, n_rows)
                b = r1 - r0
                d = diff_buf[:b].reshape(b, n_vars, n_q)
                l_tile = loss_buf[:b].reshape(b, n_vars, n_q)
                np.subtract(
                    y_typed[r0:r1, :, None],
                    yp_typed[r0:r1].reshape(b, n_vars, n_q),
                    out=d,
                )
                np.multiply(d, alpha_grid, out=l_tile)
                np.multiply(d, alpha_m1_grid, out=d)
                np.maximum(l_tile, d, out=l_tile)
                if has_nan:
                    valid = ~np.isnan(l_tile)
                    col_count += valid.sum(axis=0).reshape(n_cols)
                    col_sum += np.where(valid, l_tile, 0.0).sum(axis=0).reshape(n_cols)
                else:
                    col_sum += l_tile.sum(axis=0).reshape(n_cols)
        else:
            for r0 in range(0, n_rows, tile):
                r1 = min(r0 + tile, n_rows)
                b = r1 - r0
                d = diff_buf[:b]
                l_tile = loss_buf[:b]
                np.subtract(y_typed[r0:r1][:, y_idx], yp_typed[r0:r1], out=d)
                np.multiply(d, alpha_1d, out=l_tile)
                np.multiply(d, alpha_m1_1d, out=d)
                np.maximum(l_tile, d, out=l_tile)
                if has_nan:
                    valid = ~np.isnan(l_tile)
                    col_count += valid.sum(axis=0)
                    col_sum += np.where(valid, l_tile, 0.0).sum(axis=0)
                else:
                    col_sum += l_tile.sum(axis=0)

        col_mean = _nan_safe_col_mean(col_sum, col_count, n_rows, has_nan)
        return pd.DataFrame(col_mean, columns=col_mi)

    def _evaluate_by_index(self, y_true, y_pred, multioutput, **kwargs):
        """Logic for finding the metric evaluated at each index.

        y_true : pd.Series, pd.DataFrame or np.array of shape (fh,) or \
            (fh, n_outputs) where fh is the forecasting horizon
            Ground truth (correct) target value`s.

        y_pred : pd.Series, pd.DataFrame or np.array of shape (fh,) or  \
            (fh, n_outputs)  where fh is the forecasting horizon
            Forecasted values.

        multioutput : string "uniform_average" or "raw_values"
            Determines how multioutput results will be treated.
        """
        (
            y_true_2d,
            y_idx,
            y_pred_np,
            col_alphas,
            col_mi,
            n_rows,
            n_cols,
            n_vars,
            n_q,
        ) = self._prepare_pinball_inputs(y_true, y_pred)
        out_dtype = np.result_type(y_true_2d.dtype, y_pred_np.dtype, col_alphas.dtype)
        loss = np.empty((n_rows, n_cols), dtype=out_dtype)
        if n_rows > 0:
            alpha_1d = col_alphas.astype(out_dtype, copy=False)
            alpha_m1_1d = (col_alphas - 1.0).astype(out_dtype, copy=False)
            y_typed = y_true_2d.astype(out_dtype, copy=False)
            yp_typed = y_pred_np.astype(out_dtype, copy=False)

            tile = _tile_rows(n_rows, n_cols, np.dtype(out_dtype).itemsize)
            diff_buf = np.empty((tile, n_cols), dtype=out_dtype)
            if n_vars > 0:
                alpha_grid = alpha_1d[:n_q][None, None, :]
                alpha_m1_grid = alpha_m1_1d[:n_q][None, None, :]
                for r0 in range(0, n_rows, tile):
                    r1 = min(r0 + tile, n_rows)
                    b = r1 - r0
                    d = diff_buf[:b].reshape(b, n_vars, n_q)
                    l_tile = loss[r0:r1].reshape(b, n_vars, n_q)
                    np.subtract(
                        y_typed[r0:r1, :, None],
                        yp_typed[r0:r1].reshape(b, n_vars, n_q),
                        out=d,
                    )
                    np.multiply(d, alpha_grid, out=l_tile)
                    np.multiply(d, alpha_m1_grid, out=d)
                    np.maximum(l_tile, d, out=l_tile)
            else:
                for r0 in range(0, n_rows, tile):
                    r1 = min(r0 + tile, n_rows)
                    b = r1 - r0
                    d = diff_buf[:b]
                    l_tile = loss[r0:r1]
                    np.subtract(y_typed[r0:r1][:, y_idx], yp_typed[r0:r1], out=d)
                    np.multiply(d, alpha_1d, out=l_tile)
                    np.multiply(d, alpha_m1_1d, out=d)
                    np.maximum(l_tile, d, out=l_tile)

        return pd.DataFrame(loss, columns=col_mi)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Retrieve test parameters."""
        params1 = {}
        params2 = {"alpha": [0.1, 0.5, 0.9]}
        return [params1, params2]


class EmpiricalCoverage(_BaseProbaForecastingErrorMetric):
    r"""Empirical coverage percentage for interval predictions.

    Applies to interval predictions.

    Should be used together with ``ConstraintViolation`` if reported.

    Up to a constant, ``PinballLoss`` is a weighted sum of ``ConstraintViolation`` and
    ``EmpiricalCoverage``.

    For an interval prediction :math:`I = [a, b]` and a ground truth value :math:`y`,
    the empirical coverage loss is defined as

    :math:`L(y, I) := 1, \text{if } y \in I, 0 \text{ otherwise}`.

    When averaged over test samples, variables, or coverages, the average
    is the same as the empirical coverage percentage, i.e., the percentage of
    predictions that contain the true value, among the values averaged over.

    * ``evaluate`` computes the average test sample loss.
    * ``evaluate_by_index`` produces the loss sample by test data point.
    * ``multivariate`` controls averaging over variables.
    * ``score_average`` controls averaging over quantiles/intervals.

    Parameters
    ----------
    multioutput : 'uniform_average' (default), 1D array-like, or 'raw_values'
        Whether and how to aggregate metric for multivariate (multioutput) data.

        * If ``'uniform_average'`` (default),
          errors of all outputs are averaged with uniform weight.
        * If 1D array-like, errors are averaged across variables,
          with values used as averaging weights (same order).
        * If ``'raw_values'``,
          does not average across variables (outputs), per-variable errors are returned.

    score_average : bool, optional, default = True
        specifies whether scores for each coverage value should be averaged.

        * If True, metric/loss is averaged over all coverages present in ``y_pred``.
        * If False, metric/loss is not averaged over coverages.

    coverage (optional) : float, list of float, or 1D array-like, default=None
        nominal coverage to evaluate metric at.
        Can be specified if no explicit coverages are present in the direct use of
        the metric, for instance in benchmarking via ``evaluate``, or tuning
        via ``ForecastingGridSearchCV``.
    """

    _tags = {
        "scitype:y_pred": "pred_interval",
        "lower_is_better": False,
        # CI and test flags
        # -----------------
        "tests:skip_by_name": ["test_class_has_doctest_example"],
    }

    def __init__(
        self, multioutput="uniform_average", score_average=True, coverage=None
    ):
        self.score_average = score_average
        self.multioutput = multioutput
        self.coverage = coverage
        self._coverage = self._check_coverage(coverage)
        self.metric_args = {"coverage": self._coverage}
        super().__init__(score_average=score_average, multioutput=multioutput)

    def _evaluate(self, y_true, y_pred, multioutput, **kwargs):
        """Compute empirical coverage in L2 tiles without tiling y_true."""
        lower, upper, col_mi = _extract_interval_bounds(y_pred)
        y_true_np = y_true.to_numpy() if not isinstance(y_true, np.ndarray) else y_true
        if y_true_np.ndim == 1:
            y_true_np = y_true_np.reshape(-1, 1)
        n_rows = y_true_np.shape[0]
        n_cols = lower.shape[1]
        if n_rows == 0:
            return pd.DataFrame(np.zeros((1, n_cols), dtype=np.float64), columns=col_mi)

        scores_per_var = _is_regular_var_score_grid(y_true_np, col_mi)
        tile = _tile_rows(n_rows, n_cols, max(y_true_np.itemsize, lower.itemsize))
        covered_sum = np.zeros(n_cols, dtype=np.int64)
        if scores_per_var > 0:
            n_vars = y_true_np.shape[1]
            for r0 in range(0, n_rows, tile):
                r1 = min(r0 + tile, n_rows)
                b = r1 - r0
                yt_tile = y_true_np[r0:r1, :, None]
                lo_tile = lower[r0:r1].reshape(b, n_vars, scores_per_var)
                hi_tile = upper[r0:r1].reshape(b, n_vars, scores_per_var)
                covered_sum += (
                    ((yt_tile >= lo_tile) & (yt_tile <= hi_tile))
                    .sum(axis=0)
                    .reshape(n_cols)
                )
        else:
            y_idx = _align_y_true_to_interval_cols(y_true_np, col_mi)
            for r0 in range(0, n_rows, tile):
                r1 = min(r0 + tile, n_rows)
                yt_tile = y_true_np[r0:r1][:, y_idx]
                covered_sum += (
                    (yt_tile >= lower[r0:r1]) & (yt_tile <= upper[r0:r1])
                ).sum(axis=0)
        return pd.DataFrame((covered_sum / n_rows).reshape(1, n_cols), columns=col_mi)

    def _evaluate_by_index(self, y_true, y_pred, multioutput, **kwargs):
        """Logic for finding the metric evaluated at each index.

        y_true : pd.Series, pd.DataFrame or np.array of shape (fh,) or \
            (fh, n_outputs) where fh is the forecasting horizon
            Ground truth (correct) target values.

        y_pred : pd.Series, pd.DataFrame or np.array of shape (fh,) or  \
            (fh, n_outputs)  where fh is the forecasting horizon
            Forecasted values.

        multioutput : string "uniform_average" or "raw_values" determines how \
            multioutput results will be treated.
        """
        lower, upper, col_mi = _extract_interval_bounds(y_pred)

        if not isinstance(y_true, np.ndarray):
            y_true_np = y_true.to_numpy()
        else:
            y_true_np = y_true
        if y_true_np.ndim == 1:
            y_true_np = y_true_np.reshape(-1, 1)

        n_rows, n_cols = lower.shape
        truth_array = np.empty((n_rows, n_cols), dtype=int)
        if n_rows > 0:
            scores_per_var = _is_regular_var_score_grid(y_true_np, col_mi)
            tile = _tile_rows(n_rows, n_cols, max(y_true_np.itemsize, lower.itemsize))
            if scores_per_var > 0:
                n_vars = y_true_np.shape[1]
                for r0 in range(0, n_rows, tile):
                    r1 = min(r0 + tile, n_rows)
                    b = r1 - r0
                    yt_tile = y_true_np[r0:r1, :, None]
                    truth_array[r0:r1].reshape(b, n_vars, scores_per_var)[:] = (
                        yt_tile >= lower[r0:r1].reshape(b, n_vars, scores_per_var)
                    ) & (yt_tile <= upper[r0:r1].reshape(b, n_vars, scores_per_var))
            else:
                y_idx = _align_y_true_to_interval_cols(y_true_np, col_mi)
                for r0 in range(0, n_rows, tile):
                    r1 = min(r0 + tile, n_rows)
                    yt_tile = y_true_np[r0:r1][:, y_idx]
                    truth_array[r0:r1] = (yt_tile >= lower[r0:r1]) & (
                        yt_tile <= upper[r0:r1]
                    )

        return pd.DataFrame(truth_array, columns=col_mi)

    @classmethod
    def get_test_params(self):
        """Retrieve test parameters."""
        params1 = {}
        params2 = {"coverage": 0.5}
        return [params1, params2]


class IntervalWidth(_BaseProbaForecastingErrorMetric):
    """Interval width for interval predictions, sometimes also known as sharpness.

    Applies to interval predictions.

    Also known as "sharpness".

    For an interval prediction :math:`I = [a, b]` and a ground truth value :math:`y`,
    the interval width is defined as

    :math:`W(y, I) := b - a`.

    * ``evaluate`` computes the average test sample loss.
    * ``evaluate_by_index`` produces the loss sample by test data point.
    * ``multivariate`` controls averaging over variables.
    * ``score_average`` controls averaging over quantiles/intervals.

    Parameters
    ----------
    multioutput : 'uniform_average' (default), 1D array-like, or 'raw_values'
        Whether and how to aggregate metric for multivariate (multioutput) data.

        * If ``'uniform_average'`` (default),
          errors of all outputs are averaged with uniform weight.
        * If 1D array-like, errors are averaged across variables,
          with values used as averaging weights (same order).
        * If ``'raw_values'``,
          does not average across variables (outputs), per-variable errors are returned.

    score_average : bool, optional, default = True
        specifies whether scores for each coverage value should be averaged.

        * If True, metric/loss is averaged over all coverages present in ``y_pred``.
        * If False, metric/loss is not averaged over coverages.

    coverage (optional) : float, list of float, or 1D array-like, default=None
        nominal coverage to evaluate metric at.
        Can be specified if no explicit coverages are present in the direct use of
        the metric, for instance in benchmarking via ``evaluate``, or tuning
        via ``ForecastingGridSearchCV``.
    """

    _tags = {
        "scitype:y_pred": "pred_interval",
        "lower_is_better": True,
        # CI and test flags
        # -----------------
        "tests:skip_by_name": ["test_class_has_doctest_example"],
    }

    def __init__(
        self, multioutput="uniform_average", score_average=True, coverage=None
    ):
        self.score_average = score_average
        self.multioutput = multioutput
        self.coverage = coverage
        self._coverage = self._check_coverage(coverage)
        self.metric_args = {"coverage": self._coverage}
        super().__init__(score_average=score_average, multioutput=multioutput)

    def _evaluate(self, y_true, y_pred, multioutput, **kwargs):
        """Compute mean interval width in L2-resident row tiles."""
        lower, upper, col_mi = _extract_interval_bounds(y_pred)
        n_rows, n_cols = lower.shape
        if n_rows == 0:
            return pd.DataFrame(np.zeros((1, n_cols), dtype=np.float64), columns=col_mi)
        out_dtype = np.result_type(lower.dtype, upper.dtype, np.float64)
        tile = _tile_rows(n_rows, n_cols, np.dtype(out_dtype).itemsize)
        buf = np.empty((tile, n_cols), dtype=out_dtype)
        col_sum = np.zeros(n_cols, dtype=out_dtype)
        has_nan = (
            np.issubdtype(lower.dtype, np.floating) and np.isnan(lower).any()
        ) or (np.issubdtype(upper.dtype, np.floating) and np.isnan(upper).any())
        col_count = np.zeros(n_cols, dtype=np.int64) if has_nan else None
        for r0 in range(0, n_rows, tile):
            r1 = min(r0 + tile, n_rows)
            w_tile = buf[: r1 - r0]
            np.subtract(upper[r0:r1], lower[r0:r1], out=w_tile)
            if has_nan:
                valid = ~np.isnan(w_tile)
                col_count += valid.sum(axis=0)
                col_sum += np.where(valid, w_tile, 0.0).sum(axis=0)
            else:
                col_sum += w_tile.sum(axis=0)
        col_mean = _nan_safe_col_mean(col_sum, col_count, n_rows, has_nan)
        return pd.DataFrame(col_mean, columns=col_mi)

    def _evaluate_by_index(self, y_true, y_pred, multioutput, **kwargs):
        """Logic for finding the metric evaluated at each index.

        y_true : pd.Series, pd.DataFrame or np.array of shape (fh,) or \
            (fh, n_outputs) where fh is the forecasting horizon
            Ground truth (correct) target values.

        y_pred : pd.Series, pd.DataFrame or np.array of shape (fh,) or  \
            (fh, n_outputs)  where fh is the forecasting horizon
            Forecasted values.

        multioutput : string "uniform_average" or "raw_values" determines how \
            multioutput results will be treated.
        """
        lower, upper, col_mi = _extract_interval_bounds(y_pred)
        metric_array = upper - lower
        return pd.DataFrame(metric_array, columns=col_mi)

    @classmethod
    def get_test_params(self):
        """Retrieve test parameters."""
        params1 = {}
        params2 = {"coverage": 0.5}
        return [params1, params2]


class ConstraintViolation(_BaseProbaForecastingErrorMetric):
    r"""Average absolute constraint violations for interval predictions.

    Applies to interval predictions.

    Should be used together with ``EmpiricalCoverage`` if reported.

    Up to a constant, ``PinballLoss`` is a weighted sum of ``ConstraintViolation`` and
    ``EmpiricalCoverage``.

    For an interval prediction :math:`I = [a, b]` and a ground truth value :math:`y`,
    the constraint violation loss is defined as

    .. math::

        L(y, I) :=
        \begin{cases}
        a - y, & \text{if } y < a \\
        y - b, & \text{if } y > b \\
        0, & \text{otherwise}
        \end{cases}

    * ``evaluate`` computes the average test sample loss.
    * ``evaluate_by_index`` produces the loss sample by test data point.
    * ``multivariate`` controls averaging over variables.
    * ``score_average`` controls averaging over quantiles/intervals.

    Parameters
    ----------
    multioutput : 'uniform_average' (default), 1D array-like, or 'raw_values'
        Whether and how to aggregate metric for multivariate (multioutput) data.

        * If ``'uniform_average'`` (default),
          errors of all outputs are averaged with uniform weight.
        * If 1D array-like, errors are averaged across variables,
          with values used as averaging weights (same order).
        * If ``'raw_values'``,
          does not average across variables (outputs), per-variable errors are returned.

    score_average : bool, optional, default = True
        specifies whether scores for each coverage value should be averaged.

        * If True, metric/loss is averaged over all coverages present in ``y_pred``.
        * If False, metric/loss is not averaged over coverages.

    coverage (optional) : float, list of float, or 1D array-like, default=None
        nominal coverage to evaluate metric at.
        Can be specified if no explicit coverages are present in the direct use of
        the metric, for instance in benchmarking via ``evaluate``, or tuning
        via ``ForecastingGridSearchCV``.
    """

    _tags = {
        "scitype:y_pred": "pred_interval",
        "lower_is_better": True,
        # CI and test flags
        # -----------------
        "tests:skip_by_name": ["test_class_has_doctest_example"],
    }

    def __init__(
        self, multioutput="uniform_average", score_average=True, coverage=None
    ):
        self.score_average = score_average
        self.multioutput = multioutput
        self.coverage = coverage
        self._coverage = self._check_coverage(coverage)
        self.metric_args = {"coverage": self._coverage}
        super().__init__(score_average=score_average, multioutput=multioutput)

    def _evaluate(self, y_true, y_pred, multioutput, **kwargs):
        """Compute mean constraint violation in L2-resident row tiles."""
        lower, upper, col_mi = _extract_interval_bounds(y_pred)
        y_true_np = y_true.to_numpy() if not isinstance(y_true, np.ndarray) else y_true
        if y_true_np.ndim == 1:
            y_true_np = y_true_np.reshape(-1, 1)
        n_rows, n_cols = lower.shape
        if n_rows == 0:
            return pd.DataFrame(np.zeros((1, n_cols), dtype=np.float64), columns=col_mi)

        out_dtype = np.result_type(
            y_true_np.dtype, lower.dtype, upper.dtype, np.float64
        )
        y_typed = y_true_np.astype(out_dtype, copy=False)
        lo_typed = lower.astype(out_dtype, copy=False)
        hi_typed = upper.astype(out_dtype, copy=False)
        has_nan = (
            np.isnan(y_typed).any()
            or np.isnan(lo_typed).any()
            or np.isnan(hi_typed).any()
        )

        scores_per_var = _is_regular_var_score_grid(y_true_np, col_mi)
        tile = _tile_rows(n_rows, n_cols, np.dtype(out_dtype).itemsize)
        buf = np.empty((tile, n_cols), dtype=out_dtype)
        buf2 = np.empty((tile, n_cols), dtype=out_dtype) if has_nan else None
        col_sum = np.zeros(n_cols, dtype=out_dtype)
        col_count = np.zeros(n_cols, dtype=np.int64) if has_nan else None
        if scores_per_var > 0:
            n_vars = y_typed.shape[1]
            for r0 in range(0, n_rows, tile):
                r1 = min(r0 + tile, n_rows)
                b = r1 - r0
                yt_tile = y_typed[r0:r1, :, None]
                viol = buf[:b].reshape(b, n_vars, scores_per_var)
                np.subtract(
                    lo_typed[r0:r1].reshape(b, n_vars, scores_per_var),
                    yt_tile,
                    out=viol,
                )
                np.maximum(viol, 0.0, out=viol)
                if has_nan:
                    viol2 = buf2[:b].reshape(b, n_vars, scores_per_var)
                    np.subtract(
                        yt_tile,
                        hi_typed[r0:r1].reshape(b, n_vars, scores_per_var),
                        out=viol2,
                    )
                    np.maximum(viol2, 0.0, out=viol2)
                    np.add(viol, viol2, out=viol)
                    valid = ~np.isnan(viol)
                    col_count += valid.sum(axis=0).reshape(n_cols)
                    col_sum += np.where(valid, viol, 0.0).sum(axis=0).reshape(n_cols)
                else:
                    col_sum += viol.sum(axis=0).reshape(n_cols)
                    np.subtract(
                        yt_tile,
                        hi_typed[r0:r1].reshape(b, n_vars, scores_per_var),
                        out=viol,
                    )
                    np.maximum(viol, 0.0, out=viol)
                    col_sum += viol.sum(axis=0).reshape(n_cols)
        else:
            y_idx = _align_y_true_to_interval_cols(y_true_np, col_mi)
            for r0 in range(0, n_rows, tile):
                r1 = min(r0 + tile, n_rows)
                b = r1 - r0
                yt_tile = y_typed[r0:r1][:, y_idx]
                viol = buf[:b]
                np.subtract(lo_typed[r0:r1], yt_tile, out=viol)
                np.maximum(viol, 0.0, out=viol)
                if has_nan:
                    viol2 = buf2[:b]
                    np.subtract(yt_tile, hi_typed[r0:r1], out=viol2)
                    np.maximum(viol2, 0.0, out=viol2)
                    np.add(viol, viol2, out=viol)
                    valid = ~np.isnan(viol)
                    col_count += valid.sum(axis=0)
                    col_sum += np.where(valid, viol, 0.0).sum(axis=0)
                else:
                    col_sum += viol.sum(axis=0)
                    np.subtract(yt_tile, hi_typed[r0:r1], out=viol)
                    np.maximum(viol, 0.0, out=viol)
                    col_sum += viol.sum(axis=0)

        col_mean = _nan_safe_col_mean(col_sum, col_count, n_rows, has_nan)
        return pd.DataFrame(col_mean, columns=col_mi)

    def _evaluate_by_index(self, y_true, y_pred, multioutput, **kwargs):
        """Logic for finding the metric evaluated at each index.

        y_true : pd.Series, pd.DataFrame or np.array of shape (fh,) or \
            (fh, n_outputs) where fh is the forecasting horizon
            Ground truth (correct) target values.

        y_pred : pd.Series, pd.DataFrame or np.array of shape (fh,) or  \
            (fh, n_outputs)  where fh is the forecasting horizon
            Forecasted values.

        multioutput : string "uniform_average" or "raw_values" determines how \
            multioutput results will be treated.
        """
        lower, upper, col_mi = _extract_interval_bounds(y_pred)

        if not isinstance(y_true, np.ndarray):
            y_true_np = y_true.to_numpy()
        else:
            y_true_np = y_true

        if y_true_np.ndim == 1:
            y_true_np = y_true_np.reshape(-1, 1)

        n_rows, n_cols = lower.shape
        out_dtype = np.result_type(
            y_true_np.dtype, lower.dtype, upper.dtype, np.float64
        )
        int_distance = np.empty((n_rows, n_cols), dtype=out_dtype)
        if n_rows > 0:
            y_typed = y_true_np.astype(out_dtype, copy=False)
            lo_typed = lower.astype(out_dtype, copy=False)
            hi_typed = upper.astype(out_dtype, copy=False)
            scores_per_var = _is_regular_var_score_grid(y_true_np, col_mi)
            tile = _tile_rows(n_rows, n_cols, np.dtype(out_dtype).itemsize)
            buf = np.empty((tile, n_cols), dtype=out_dtype)
            if scores_per_var > 0:
                n_vars = y_typed.shape[1]
                for r0 in range(0, n_rows, tile):
                    r1 = min(r0 + tile, n_rows)
                    b = r1 - r0
                    yt_tile = y_typed[r0:r1, :, None]
                    viol = buf[:b].reshape(b, n_vars, scores_per_var)
                    out_tile = int_distance[r0:r1].reshape(b, n_vars, scores_per_var)
                    np.subtract(
                        lo_typed[r0:r1].reshape(b, n_vars, scores_per_var),
                        yt_tile,
                        out=viol,
                    )
                    np.maximum(viol, 0.0, out=viol)
                    np.copyto(out_tile, viol)
                    np.subtract(
                        yt_tile,
                        hi_typed[r0:r1].reshape(b, n_vars, scores_per_var),
                        out=viol,
                    )
                    np.maximum(viol, 0.0, out=viol)
                    np.add(out_tile, viol, out=out_tile)
            else:
                y_idx = _align_y_true_to_interval_cols(y_true_np, col_mi)
                for r0 in range(0, n_rows, tile):
                    r1 = min(r0 + tile, n_rows)
                    b = r1 - r0
                    yt_tile = y_typed[r0:r1][:, y_idx]
                    viol = buf[:b]
                    np.subtract(lo_typed[r0:r1], yt_tile, out=viol)
                    np.maximum(viol, 0.0, out=viol)
                    out_tile = int_distance[r0:r1]
                    np.copyto(out_tile, viol)
                    np.subtract(yt_tile, hi_typed[r0:r1], out=viol)
                    np.maximum(viol, 0.0, out=viol)
                    np.add(out_tile, viol, out=out_tile)

        return pd.DataFrame(int_distance, columns=col_mi)

    @classmethod
    def get_test_params(self):
        """Retrieve test parameters."""
        params1 = {}
        params2 = {"coverage": 0.5}
        return [params1, params2]


PANDAS_DF_MTYPES = ["pd.DataFrame", "pd-multiindex", "pd_multiindex_hier"]


class _BaseDistrForecastingMetric(_BaseProbaForecastingErrorMetric):
    """Intermediate base class for distributional prediction metrics/scores.

    Developer note:
    Experimental and overrides public methods of _BaseProbaForecastingErrorMetric.
    This should be refactored into one base class.
    """

    _tags = {
        "scitype:y_pred": "pred_proba",
        "lower_is_better": True,
    }

    def evaluate(self, y_true, y_pred, multioutput=None, **kwargs):
        """Evaluate the desired metric on given inputs.

        Parameters
        ----------
        y_true : pd.Series, pd.DataFrame or np.array of shape (fh,) or \
                (fh, n_outputs) where fh is the forecasting horizon
            Ground truth (correct) target values.

        y_pred : return object of probabilistic prediction method scitype:y_pred
            must be at fh and for variables equal to those in y_true

        multioutput : {'raw_values', 'uniform_average'} or array-like of shape \
                (n_outputs,), default='uniform_average'
            Defines whether and how to aggregate metric for across variables.

            * If 'uniform_average' (default), errors are mean-averaged across variables.
            * If array-like, errors are weighted averaged across variables,
            values as weights.
            * If 'raw_values', does not average errors across variables,
            columns are retained.

        Returns
        -------
        loss : float or 1-column pd.DataFrame with calculated metric value(s)
            float if multioutput = "uniform_average"
            metric is always averaged (arithmetic) over fh values
        """
        index_df = self.evaluate_by_index(y_true, y_pred, multioutput)
        out_df = pd.DataFrame(index_df.mean(axis=0)).T
        out_df.columns = index_df.columns

        if multioutput == "uniform_average":
            out_df = _coerce_to_scalar(out_df)
        return out_df

    def evaluate_by_index(
        self, y_true, y_pred, multioutput="uniform_average", **kwargs
    ):
        """Logic for finding the metric evaluated at each index.

        y_true : pd.Series, pd.DataFrame or np.array of shape (fh,) or \
            (fh, n_outputs) where fh is the forecasting horizon
            Ground truth (correct) target values.

        y_pred : sktime BaseDistribution of same shape as y_true
            Predictive distribution.
            Must have same index and columns as y_true.

        Returns
        -------
        loss : ``pd.Series`` or ``pd.DataFrame``
            Calculated metric, by time point (default=jackknife pseudo-values).

            ``pd.Series`` if ``self.multioutput="uniform_average"`` or array-like

            * index is equal to index of ``y_true``
            * entry at index i is metric at time i, averaged over variables

            ``pd.DataFrame`` if ``self.multioutput="raw_values"``

            * index and columns equal to those of ``y_true``
            * i,j-th entry is metric at time i, at variable j
        """
        multivariate = self.multivariate

        y_true = convert_to(y_true, to_type=PANDAS_DF_MTYPES)

        if multivariate:
            res = self._evaluate_by_index(
                y_true=y_true, y_pred=y_pred, multioutput=multioutput
            )
            res.columns = ["score"]
            return res
        else:
            res_by_col = []
            for col in y_pred.columns:
                y_pred_col = y_pred.loc[:, [col]]
                y_true_col = y_true.loc[:, [col]]
                res_for_col = self._evaluate_by_index(
                    y_true=y_true_col, y_pred=y_pred_col, multioutput=multioutput
                )
                res_for_col.columns = [col]
                res_by_col += [res_for_col]
            res = pd.concat(res_by_col, axis=1)

        return res


class LogLoss(_BaseDistrForecastingMetric):
    r"""Logarithmic loss for distributional predictions.

    For a predictive distribution :math:`d` with pdf :math:`p_d`
    and a ground truth value :math:`y`, the logarithmic loss is
    defined as :math:`L(y, d) := -\log p_d(y)`.

    * ``evaluate`` computes the average test sample loss.
    * ``evaluate_by_index`` produces the loss sample by test data point.
    * ``multivariate`` controls averaging over variables.

    Parameters
    ----------
    multioutput : 'uniform_average' (default), 1D array-like, or 'raw_values'
        Whether and how to aggregate metric for multivariate (multioutput) data.

        * If ``'uniform_average'`` (default),
          errors of all outputs are averaged with uniform weight.
        * If 1D array-like, errors are averaged across variables,
          with values used as averaging weights (same order).
        * If ``'raw_values'``,
          does not average across variables (outputs), per-variable errors are returned.

    multivariate : bool, optional, default=False

        * if True, behaves as multivariate log-loss:
          the log-loss is computed for entire row, results one score per row
        * if False, is univariate log-loss:
          the log-loss is computed per variable marginal, results in many scores per row
    """

    _tags = {
        # CI and test flags
        # -----------------
        "tests:skip_by_name": ["test_class_has_doctest_example"],
    }

    def __init__(self, multioutput="uniform_average", multivariate=False):
        self.multivariate = multivariate
        super().__init__(multioutput=multioutput)

    def _evaluate_by_index(self, y_true, y_pred, multioutput, **kwargs):
        res = -y_pred.log_pdf(y_true)
        # replace this by multivariate log_pdf once distr implements
        # i.e., pass multivariate on to log_pdf
        if self.multivariate:
            return pd.DataFrame(res.mean(axis=1), columns=["density"])
        else:
            return res

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Retrieve test parameters."""
        params1 = {}
        params2 = {"multivariate": True}
        return [params1, params2]


class SquaredDistrLoss(_BaseDistrForecastingMetric):
    r"""Squared loss for distributional predictions.

    Also known as:

    * continuous Brier loss
    * Gneiting loss
    * (mean) squared error/loss, i.e., confusingly named the same as the
      point prediction loss commonly known as the mean squared error

    For a predictive distribution :math:`d`
    and a ground truth value :math:`y`, the squared (distribution) loss is
    defined as :math:`L(y, d) := -2 p_d(y) + \|p_d\|^2`,
    where :math:`\|p_d\|^2` is the (function) L2-norm of :math:`p_d`.

    * ``evaluate`` computes the average test sample loss.
    * ``evaluate_by_index`` produces the loss sample by test data point.
    * ``multivariate`` controls averaging over variables.

    Parameters
    ----------
    multioutput : 'uniform_average' (default), 1D array-like, or 'raw_values'
        Whether and how to aggregate metric for multivariate (multioutput) data.

        * If ``'uniform_average'`` (default),
          errors of all outputs are averaged with uniform weight.
        * If 1D array-like, errors are averaged across variables,
          with values used as averaging weights (same order).
        * If ``'raw_values'``,
          does not average across variables (outputs), per-variable errors are returned.

    multivariate : bool, optional, default=False

        * if True, behaves as multivariate squared loss:
          the score is computed for entire row, results one score per row
        * if False, is univariate squared loss:
          the score is computed per variable marginal, results in many scores per row
    """

    _tags = {
        # CI and test flags
        # -----------------
        "tests:skip_by_name": ["test_class_has_doctest_example"],
    }

    def __init__(self, multioutput="uniform_average", multivariate=False):
        self.multivariate = multivariate
        super().__init__(multioutput=multioutput)

    def _evaluate_by_index(self, y_true, y_pred, multioutput, **kwargs):
        res = -2 * y_pred.pdf(y_true) + y_pred.pdfnorm(a=2)
        # replace this by multivariate pdf once distr implements
        # i.e., pass multivariate on to pdf
        if self.multivariate:
            return pd.DataFrame(res.mean(axis=1), columns=["density"])
        else:
            return res

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Retrieve test parameters."""
        params1 = {}
        params2 = {"multivariate": True}
        return [params1, params2]


class CRPS(_BaseDistrForecastingMetric):
    r"""Continuous rank probability score for distributional predictions.

    Also known as:

    * integrated squared loss (ISL)
    * integrated Brier loss (IBL)
    * energy loss

    For a predictive distribution :math:`d` and a ground truth value :math:`y`,
    the CRPS is defined as
    :math:`L(y, d) := \mathbb{E}_{Y \sim d}|Y-y| - \frac{1}{2} \mathbb{E}_{X,Y \sim d}|X-Y|`.

    * ``evaluate`` computes the average test sample loss.
    * ``evaluate_by_index`` produces the loss sample by test data point.
    * ``multivariate`` controls averaging over variables.

    Parameters
    ----------
    multioutput : 'uniform_average' (default), 1D array-like, or 'raw_values'
        Whether and how to aggregate metric for multivariate (multioutput) data.

        * If ``'uniform_average'`` (default),
          errors of all outputs are averaged with uniform weight.
        * If 1D array-like, errors are averaged across variables,
          with values used as averaging weights (same order).
        * If ``'raw_values'``,
          does not average across variables (outputs), per-variable errors are returned.

    multivariate : bool, optional, default=False

        * if True, behaves as multivariate CRPS:
          the score is computed for entire row, results one score per row
        * if False, is univariate CRPS:
          the score is computed per variable marginal, results in many scores per row
    """  # noqa: E501

    _tags = {
        # CI and test flags
        # -----------------
        "tests:skip_by_name": ["test_class_has_doctest_example"],
    }

    def __init__(self, multioutput="uniform_average", multivariate=False):
        self.multivariate = multivariate
        super().__init__(multioutput=multioutput)

    def _evaluate_by_index(self, y_true, y_pred, multioutput, **kwargs):
        # CRPS(d, y) = E_X,Y as d [abs(Y-y) - 0.5 abs(X-Y)]
        return y_pred.energy(y_true) - y_pred.energy() / 2

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Retrieve test parameters."""
        params1 = {}
        params2 = {"multivariate": True}
        return [params1, params2]


class AUCalibration(_BaseDistrForecastingMetric):
    r"""Area under the calibration curve for distributional predictions.

    Computes the unsigned area between the calibration curve and the diagonal.

    The calibration curve is the cumulative curve of the sample of
    predictive cumulative distribution functions evaluated at the true values.

    Mathematically, let :math:`d_1, \dots, d_N` be the predictive distributions,
    let :math:`y_1, \dots, y_N` be the true values, and let :math:`F_i` be the
    cumulative distribution function of :math:`d_i`.

    Define the calibration sample as :math:`c_i := F_i(y_i)`, for
    :math:`i = 1, \dots, N`. For perfect predictions, the sample of :math:`c_i` will be
    uniformly distributed on [0, 1], and i.i.d. from that uniform distribution.

    Let :math:`c_{(i)}` be the :math:`i`-th order statistic of the sample of
    :math:`c_i`, i.e., the :math:`i`-th smallest value in the sample.

    The (unsigned) area under the calibration curve - or, more precisely,
    between the diagonal and the calibration curve - is defined as

    .. math:: \frac{1}{N} \sum_{i=1}^N \left| c_{(i)} - \frac{i}{N} \right|.

    * ``evaluate`` returns the unsigned area between the calibration curve
      and the diagonal, i.e., the above quantity.
    * ``evaluate_by_index`` returns, for the :math:`i`-th test sample, the value
      :math:`\left| c_i - \frac{r_i}{N} \right|`,
      where :math:`r_i` is the rank of :math:`c_i`
      in the sample of :math:`c_i`. In case of ties, tied ranks are averaged.
    * ``multivariate`` controls averaging over variables.

    Parameters
    ----------
    multioutput : 'uniform_average' (default), 1D array-like, or 'raw_values'
        Whether and how to aggregate metric for multivariate (multioutput) data.

        * If ``'uniform_average'`` (default),
          errors of all outputs are averaged with uniform weight.
        * If 1D array-like, errors are averaged across variables,
          with values used as averaging weights (same order).
        * If ``'raw_values'``,
          does not average across variables (outputs), per-variable errors are returned.

    multivariate : bool, optional, default=False

        * if True, behaves as multivariate metric (sum of scores):
          the metric is computed for entire row, results one score per row
        * if False, is univariate metric, per variable:
          the metric is computed per variable marginal, results in many scores per row
    """  # noqa: E501

    _tags = {
        # CI and test flags
        # -----------------
        "tests:skip_by_name": ["test_class_has_doctest_example"],
    }

    def __init__(self, multioutput="uniform_average", multivariate=False):
        self.multivariate = multivariate
        super().__init__(multioutput=multioutput)

    def _evaluate_by_index(self, y_true, y_pred, multioutput, **kwargs):
        cdfs = y_pred.cdf(y_true)
        # using the average in case of ranks is fine
        # because the absolute sums in the metric average out
        cdfs_ranked = cdfs.rank(axis=0, method="average", pct=True)
        n = cdfs.shape[0]
        diagonal = np.arange(1, n + 1).reshape(-1, 1) / n

        res = (cdfs_ranked - diagonal).abs()

        if self.multivariate:
            return pd.DataFrame(res.mean(axis=1), columns=["score"])
        return res

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Retrieve test parameters."""
        params1 = {}
        params2 = {"multivariate": True}
        return [params1, params2]
