"""Overall Weighted Average (OWA) metric for forecasting."""

import numpy as np
import pandas as pd

from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.naive import NaiveForecaster
from sktime.param_est.seasonality import SeasonalityACF
from sktime.performance_metrics.forecasting import (
    MeanAbsolutePercentageError,
    MeanAbsoluteScaledError,
)
from sktime.performance_metrics.forecasting._base import BaseForecastingErrorMetric
from sktime.transformations.compose import TransformIf
from sktime.transformations.detrend import Deseasonalizer

__author__ = ["jgyasu"]


class OverallWeightedAverage(BaseForecastingErrorMetric):
    r"""Overall Weighted Average (OWA) metric as used in the M4 competition.

    The OWA metric combines MASE and sMAPE, each normalized by the corresponding
    error of a Naive-2 benchmark forecaster:

    .. math::
        \text{OWA} =
        0.5 \left(
            \frac{\text{MASE}}{\text{MASE}_{\text{Naive2}}}
            +
            \frac{\text{sMAPE}}{\text{sMAPE}_{\text{Naive2}}}
        \right)

    Lower values indicate better forecasting performance.

    For a single series, both ratios use errors aggregated over the entire
    forecast horizon. Let :math:`S` be the OWA for this horizon without
    sample weights. At each time point :math:`i`, ``evaluate_by_index``
    returns :math:`S`, even if the forecast was exact at that time point.
    If ``sample_weight`` is supplied, the indexed result is :math:`w_i S`,
    where :math:`w_i` is the weight at time point :math:`i`.

    The Naive-2 benchmark is defined as:

    * Detect seasonality using ``SeasonalityACF``
    * If seasonal (sp != 1), apply additive deseasonalization
    * Forecast using ``NaiveForecaster(strategy="last")``

    Parameters
    ----------
    sp : int, default=1
        Seasonal periodicity of the data.

    eps : float, default=None
        Numerical epsilon used in denominator to avoid division by zero.
        Absolute values smaller than eps are replaced by eps.
        If None, defaults to np.finfo(np.float64).eps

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
        Controls which method a direct call to the metric uses.

        * ``False`` (default) calls ``evaluate`` for the overall score.
        * ``True`` calls ``evaluate_by_index`` for the repeated horizon score,
          with sample weights applied as described above.

    References
    ----------
    Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2020).
    The M4 Competition: 100,000 time series and 61 forecasting methods.
    International Journal of Forecasting, 36(1), 54-74.
    https://doi.org/10.1016/j.ijforecast.2019.04.014

    Examples
    --------
    The sales forecast misses only the third day, by 20 units. Compare the
    daily absolute errors with the OWA for the four-day horizon.

    >>> import pandas as pd
    >>> from sktime.performance_metrics.forecasting import OverallWeightedAverage
    >>> dates = pd.period_range("2026-03-01", periods=18, freq="D")
    >>> train = pd.Series(
    ...     [96, 102, 98, 103, 96, 99, 103, 94, 95, 102, 99, 95, 101, 100],
    ...     index=dates[:14],
    ... )
    >>> actual = pd.Series([110, 112, 108, 111], index=dates[14:])
    >>> forecast = pd.Series([110, 112, 128, 111], index=dates[14:])
    >>> (actual - forecast).abs().tolist()
    [0, 0, 20, 0]
    >>> metric = OverallWeightedAverage(sp=1)
    >>> score = metric.evaluate(actual, forecast, y_train=train)
    >>> round(float(score), 6)
    0.461403
    >>> indexed = metric.evaluate_by_index(actual, forecast, y_train=train)
    >>> indexed.round(6).tolist()
    [0.461403, 0.461403, 0.461403, 0.461403]
    """

    _tags = {
        "requires-y-train": True,
        "python_dependencies": ["statsmodels"],
        "tests:skip_by_name": ["test_uniform_average_time"],
    }

    def __init__(
        self,
        sp=1,
        multioutput="uniform_average",
        multilevel="uniform_average",
        by_index=False,
        eps=None,
    ):
        self.sp = sp
        self.eps = eps
        super().__init__(
            multioutput=multioutput,
            multilevel=multilevel,
            by_index=by_index,
        )

    def _make_naive2_forecaster(self):
        """Construct the Naive-2 benchmark forecaster."""
        return TransformIf(
            SeasonalityACF(candidate_sp=self.sp),
            "sp",
            "!=",
            1,
            Deseasonalizer(sp=self.sp, model="additive"),
        ) * NaiveForecaster(strategy="last")

    def _predict_naive2(self, y_train, y_true):
        """Fit Naive-2 on training data and predict for the test horizon."""
        index = y_true.index

        if hasattr(index, "nlevels") and index.nlevels > 1:
            fh_index = index.get_level_values(-1).unique()
        else:
            fh_index = index

        fh = ForecastingHorizon(fh_index, is_relative=False)

        naive2 = self._make_naive2_forecaster()
        naive2.fit(y_train, fh=fh)
        return naive2.predict(fh)

    def _compute_owa(self, y_true, y_pred, y_train, **kwargs):
        """Compute aggregate OWA from model and Naive-2 benchmark forecasts."""
        y_pred_naive2 = self._predict_naive2(y_train, y_true)
        metric_kwargs = {k: v for k, v in kwargs.items() if k != "y_train"}

        mase = MeanAbsoluteScaledError(
            sp=self.sp,
            multioutput="raw_values",
            multilevel="raw_values",
        )
        smape = MeanAbsolutePercentageError(
            symmetric=True,
            multioutput="raw_values",
            multilevel="raw_values",
        )

        mase_model = mase(y_true, y_pred, y_train=y_train, **metric_kwargs)
        mase_naive2 = mase(y_true, y_pred_naive2, y_train=y_train, **metric_kwargs)

        smape_model = smape(y_true, y_pred, **metric_kwargs)
        smape_naive2 = smape(y_true, y_pred_naive2, **metric_kwargs)

        eps = self.eps
        if eps is None:
            eps = np.finfo(np.float64).eps
        mase_ratio = mase_model / np.maximum(mase_naive2, eps)
        smape_ratio = smape_model / np.maximum(smape_naive2, eps)

        owa = np.float64(0.5) * (mase_ratio + smape_ratio)
        if isinstance(owa, pd.DataFrame):
            owa = pd.Series(owa.to_numpy().ravel(), index=y_true.columns)
        elif isinstance(owa, np.ndarray):
            owa = pd.Series(owa, index=y_true.columns)
        return owa

    def _evaluate(self, y_true, y_pred, **kwargs):
        y_train = kwargs["y_train"]
        metric_kwargs = {k: v for k, v in kwargs.items() if k != "y_train"}
        owa = self._compute_owa(y_true, y_pred, y_train, **metric_kwargs)
        return self._handle_multioutput(owa, self.multioutput)

    def _evaluate_by_index(self, y_true, y_pred, **kwargs):
        y_train = kwargs["y_train"]
        metric_kwargs = {
            k: v for k, v in kwargs.items() if k not in ("y_train", "sample_weight")
        }
        owa = self._compute_owa(y_true, y_pred, y_train, **metric_kwargs)

        owa = pd.DataFrame(
            np.tile(np.asarray(owa).reshape(1, -1), (len(y_true), 1)),
            index=y_true.index,
            columns=y_true.columns,
        )
        owa = self._get_weighted_df(owa, **kwargs)
        return self._handle_multioutput(owa, self.multioutput)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        params1 = {}
        params2 = {"sp": 2}
        return [params1, params2]
