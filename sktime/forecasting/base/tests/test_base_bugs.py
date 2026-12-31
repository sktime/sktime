"""Regression tests for bugfixes related to base class related functionality."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

import pytest
from skbase.utils.dependencies import _check_estimator_deps, _check_soft_dependencies

from sktime.forecasting.arima import StatsModelsARIMA
from sktime.forecasting.auto_reg import AutoREG
from sktime.forecasting.compose import ForecastByLevel, TransformedTargetForecaster
from sktime.forecasting.ets import AutoETS
from sktime.forecasting.exp_smoothing import ExponentialSmoothing
from sktime.forecasting.model_selection import ForecastingGridSearchCV
from sktime.forecasting.naive import NaiveForecaster
from sktime.forecasting.reconcile import ReconcilerForecaster
from sktime.forecasting.sarimax import SARIMAX
from sktime.forecasting.structural import UnobservedComponents
from sktime.forecasting.trend import PolynomialTrendForecaster
from sktime.forecasting.varmax import VARMAX
from sktime.split import ExpandingWindowSplitter
from sktime.tests.test_switch import run_test_module_changed
from sktime.utils._testing.hierarchical import _make_hierarchical


@pytest.mark.skipif(
    not run_test_module_changed("sktime.forecasting.base")
    or not _check_estimator_deps(ExponentialSmoothing, severity="none"),
    reason="run only if base module has changed",
)
def test_heterogeneous_get_fitted_params():
    """Regression test for bugfix #4574, related to get_fitted_params."""
    from sktime.transformations.hierarchical.aggregate import Aggregator

    y = _make_hierarchical(hierarchy_levels=(2, 2), min_timepoints=7, max_timepoints=7)
    agg = Aggregator()
    y_agg = agg.fit_transform(y)

    param_grid = [
        {
            "forecaster": [ExponentialSmoothing()],
            "forecaster__trend": ["add", "mul"],
        },
        {
            "forecaster": [PolynomialTrendForecaster()],
            "forecaster__degree": [1, 2],
        },
    ]

    pipe = TransformedTargetForecaster(steps=[("forecaster", ExponentialSmoothing())])

    N_cv_fold = 2
    step_cv = 1
    fh = 2

    N_t = len(y_agg.index.get_level_values(2).unique())
    initial_window_cv_len = N_t - (N_cv_fold - 1) * step_cv - fh

    cv = ExpandingWindowSplitter(
        initial_window=initial_window_cv_len,
        step_length=step_cv,
        fh=fh,
    )

    gscv = ForecastingGridSearchCV(forecaster=pipe, param_grid=param_grid, cv=cv)
    gscv_bylevel = ForecastByLevel(gscv, "local")
    reconciler = ReconcilerForecaster(gscv_bylevel, method="ols")

    reconciler.fit(y_agg)
    reconciler.get_fitted_params()  # triggers an error pre-fix


@pytest.mark.skipif(
    not run_test_module_changed("sktime.forecasting.base"),
    reason="run only if base module has changed",
)
def test_predict_residuals_conversion():
    """Regression test for bugfix #4766, related to predict_residuals internal type."""
    from sktime.datasets import load_longley
    from sktime.split import temporal_train_test_split
    from sktime.transformations.difference import Differencer

    y, X = load_longley()
    y_train, y_test, X_train, X_test = temporal_train_test_split(y, X)
    pipe = Differencer() * NaiveForecaster()
    pipe.fit(y=y_train, X=X_train, fh=4)
    result = pipe.predict_residuals(y_train)

    assert type(result) is type(y_train)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.forecasting.base")
    or not _check_soft_dependencies("statsmodels", severity="none"),
    reason="run only if base module has changed",
)
def test_statsmodels_adapter_random_state_handling():
    """Regression test for #10968: avoid passing unsupported random_state."""
    import pandas as pd

    from sktime.forecasting.base import ForecastingHorizon
    from sktime.forecasting.base.adapters._statsmodels import _StatsModelsAdapter

    class MockPredictionResults:
        def conf_int(self, alpha):
            return pd.DataFrame([[0, 1], [0, 1], [0, 1]], columns=["lower", "upper"])

    class MockNonETSModel:
        def get_prediction(self, start=None, end=None, **kwargs):
            assert "random_state" not in kwargs
            return MockPredictionResults()

    class MockETSModel:
        def get_prediction(
            self,
            start=None,
            end=None,
            dynamic=False,
            index=None,
            method=None,
            simulate_repetitions=1000,
            **simulate_kwargs,
        ):
            # the seed must be passed directly, not nested, see #11467
            assert simulate_kwargs == {"rng": 42}
            return MockPredictionResults()

        def simulate(self, nsimulations, rng=None, **kwargs):
            return None

    class MockAdapter(_StatsModelsAdapter):
        _tags = {
            "capability:pred_int": True,
        }

        def __init__(self, model, random_state=None):
            self.model = model
            super().__init__(random_state=random_state)

        def _fit_forecaster(self, y, X=None):
            self._fitted_forecaster = self.model

        @staticmethod
        def _extract_conf_int(prediction_results, alpha):
            return prediction_results.conf_int(alpha)

    y = pd.Series([1, 2, 3, 4, 5])
    fh = ForecastingHorizon([1, 2, 3])

    non_ets = MockAdapter(MockNonETSModel(), random_state=42)
    non_ets.fit(y, fh=fh)
    non_ets.predict_interval(fh=fh, coverage=[0.9])

    ets = MockAdapter(MockETSModel(), random_state=42)
    ets.fit(y, fh=fh)
    ets.predict_interval(fh=fh, coverage=[0.9])


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.forecasting.base", "sktime.base"]),
    reason="run only if base module has changed",
)
def test_predict_quantiles_from_interval_multivariate():
    """Regression test for quantiles defaulting to intervals, multivariate case.

    Quantiles derived from ``_predict_interval`` were assigned to the wrong
    variables and alphas if ``y`` had more than one variable.
    """
    import numpy as np
    import pandas as pd

    from sktime.forecasting.base import BaseForecaster

    class _IntervalOnlyForecaster(BaseForecaster):
        """Forecaster whose interval for variable j has half-width 10 * (j+1) * c."""

        _tags = {
            "capability:multivariate": True,
            "capability:pred_int": True,
            "y_inner_mtype": "pd.DataFrame",
            "requires-fh-in-fit": False,
        }

        def _fit(self, y, X, fh):
            self.means_ = y.mean().values
            return self

        def _predict(self, fh, X):
            index = fh.to_absolute_index(self.cutoff)
            values = np.tile(self.means_, (len(index), 1))
            return pd.DataFrame(values, index=index, columns=self._y.columns)

        def _predict_interval(self, fh, X, coverage):
            index = fh.to_absolute_index(self.cutoff)
            columns = self._get_columns(method="predict_interval", coverage=coverage)
            values = []
            for j, mean in enumerate(self.means_):
                for c in coverage:
                    values += [mean - 10 * (j + 1) * c, mean + 10 * (j + 1) * c]
            values = np.tile(values, (len(index), 1))
            return pd.DataFrame(values, index=index, columns=columns)

    y = pd.DataFrame(
        {"a": [1.0, 2.0, 3.0], "b": [100.0, 101.0, 102.0], "c": [-5.0, -5.0, -5.0]}
    )
    alpha = [0.05, 0.25, 0.75, 0.95]

    f = _IntervalOnlyForecaster().fit(y, fh=[1, 2])
    pred_q = f.predict_quantiles(alpha=alpha)

    for j, var in enumerate(y.columns):
        for a in alpha:
            # lower end for alpha < 0.5, upper end for alpha >= 0.5
            expected = y[var].mean() + 10 * (j + 1) * (2 * a - 1)
            np.testing.assert_allclose(pred_q[(var, a)].values, expected)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.forecasting.base")
    or not _check_soft_dependencies("statsmodels", severity="none"),
    reason="run only if base module has changed and statsmodels is present",
)
@pytest.mark.parametrize(
    "forecaster",
    [
        AutoETS(trend="add"),
        AutoREG(lags=1),
        ExponentialSmoothing(trend="add"),
        SARIMAX(order=(1, 0, 0)),
        StatsModelsARIMA(order=(1, 0, 0)),
        UnobservedComponents(level="local level"),
    ],
)
def test_statsmodels_adapter_update_refits(forecaster):
    """Regression test for statsmodels forecasters ignoring new data in update.

    With ``update_params=True``, ``update`` advanced the cutoff but kept the model
    fitted on the old data. It should give the same result as ``fit`` on all data.
    """
    from pandas.testing import assert_series_equal

    from sktime.datasets import load_longley

    y, X = load_longley()
    X = X[["GNP"]]

    updated = forecaster.clone().fit(y[:10], X=X[:10], fh=[1, 2])
    updated.update(y[10:14], X=X[10:14], update_params=True)
    refitted = forecaster.clone().fit(y[:14], X=X[:14], fh=[1, 2])

    assert_series_equal(updated.predict(X=X[14:]), refitted.predict(X=X[14:]))


@pytest.mark.skipif(
    not run_test_module_changed("sktime.forecasting.base")
    or not _check_soft_dependencies("statsmodels", severity="none"),
    reason="run only if base module has changed and statsmodels is present",
)
@pytest.mark.parametrize("update_params", [True, False])
def test_statsmodels_adapter_update_with_longer_X(update_params):
    """Rows of X beyond y must not break the refit in update."""
    from pandas.testing import assert_series_equal

    from sktime.datasets import load_longley

    y, X = load_longley()
    X = X[["GNP"]]

    updated = SARIMAX(order=(1, 0, 0)).fit(y[:10], X=X[:10], fh=[1, 2])
    updated.update(y[10:12], X=X[10:14], update_params=update_params)
    updated.update(y[12:13], X=X[12:13], update_params=True)
    refitted = SARIMAX(order=(1, 0, 0)).fit(y[:13], X=X[:13], fh=[1, 2])

    assert_series_equal(updated.predict(X=X[13:15]), refitted.predict(X=X[13:15]))


@pytest.mark.skipif(
    not run_test_module_changed(
        ["sktime.forecasting.base", "sktime.forecasting.varmax"]
    )
    or not _check_soft_dependencies("statsmodels", severity="none"),
    reason="run only if base or varmax has changed and statsmodels is present",
)
def test_varmax_refit_keeps_data_from_update_without_refit():
    """Data passed with update_params=False must be used by a later refit."""
    from pandas.testing import assert_frame_equal

    from sktime.datasets import load_longley

    _, X = load_longley()
    y, X = X[["UNEMP", "ARMED"]], X[["GNP"]]

    updated = VARMAX(order=(1, 0), maxiter=5).fit(y[:10], X=X[:10], fh=[1, 2])
    updated.update(y[10:12], X=X[10:12], update_params=False)
    updated.update(y[12:14], X=X[12:14], update_params=True)
    refitted = VARMAX(order=(1, 0), maxiter=5).fit(y[:14], X=X[:14], fh=[1, 2])

    assert_frame_equal(updated.predict(X=X[14:]), refitted.predict(X=X[14:]))


@pytest.mark.skipif(
    not run_test_module_changed(
        ["sktime.forecasting.base", "sktime.forecasting.auto_reg"]
    )
    or not _check_soft_dependencies("statsmodels", severity="none"),
    reason="run only if base or auto_reg has changed and statsmodels is present",
)
def test_autoreg_update_does_not_duplicate_fitted_param_names():
    """Refitting in update must not add the parameter names a second time."""
    from sktime.datasets import load_airline

    y = load_airline()
    forecaster = AutoREG(lags=2).fit(y[:-12], fh=[1])
    names = forecaster._get_fitted_param_names()
    forecaster.update(y[-12:])

    assert forecaster._get_fitted_param_names() == names
