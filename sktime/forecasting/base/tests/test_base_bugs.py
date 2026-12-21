"""Regression tests for bugfixes related to base class related functionality."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

import pytest
from skbase.utils.dependencies import _check_estimator_deps, _check_soft_dependencies

from sktime.forecasting.compose import ForecastByLevel, TransformedTargetForecaster
from sktime.forecasting.exp_smoothing import ExponentialSmoothing
from sktime.forecasting.model_selection import ForecastingGridSearchCV
from sktime.forecasting.naive import NaiveForecaster
from sktime.forecasting.reconcile import ReconcilerForecaster
from sktime.forecasting.trend import PolynomialTrendForecaster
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
    not run_test_module_changed(["sktime.forecasting.base", "sktime.base._pretrain"]),
    reason="run only if forecasting base or pretrain module has changed",
)
def test_pretrain_after_fit_no_stale_state():
    """Pretraining clears fitted state and allows a subsequent fit and predict."""
    from sktime.exceptions import NotFittedError
    from sktime.forecasting.dummy_global import DummyGlobalForecaster
    from sktime.utils._testing.series import _make_series

    y_panel = _make_hierarchical(
        hierarchy_levels=(3,), min_timepoints=12, max_timepoints=12
    )
    y_single = _make_series(n_timepoints=20)

    f = DummyGlobalForecaster()

    f.pretrain(y_panel)
    f.fit(y_single, fh=[1, 2])
    assert f.is_fitted

    f.pretrain(y_panel)

    assert f.state == "pretrained"
    assert not f.is_fitted
    assert f.cutoff is None
    assert not hasattr(f, "last_value_")
    assert "last_value_" not in f.get_pretrained_params()

    with pytest.raises(NotFittedError):
        f.predict()

    f.fit(y_single, fh=[1, 2])
    assert f.is_fitted
    assert f.state == "fitted"
    preds = f.predict()
    assert len(preds) == 2


@pytest.mark.skipif(
    not run_test_module_changed(
        [
            "sktime.base._pretrain",
            "sktime.forecasting.base",
            "sktime.forecasting.ltsf",
        ]
    ),
    reason="run only if pretrain, forecasting base, or LTSF has changed",
)
@pytest.mark.parametrize("network_type", ["linear", "transformer"])
def test_ltsf_pretrain_after_fit(network_type):
    """LTSF resumes training its network while clearing task-fitted state."""
    pytest.importorskip("torch")

    from sktime.forecasting.ltsf import LTSFLinearForecaster, LTSFTransformerForecaster
    from sktime.utils._testing.series import _make_series

    y_panel = _make_hierarchical(
        hierarchy_levels=(2,), min_timepoints=8, max_timepoints=8, random_state=0
    )
    y_single = _make_series(n_timepoints=12, random_state=0)
    if network_type == "linear":
        f = LTSFLinearForecaster(seq_len=3, pred_len=2, num_epochs=1)
    else:
        f = LTSFTransformerForecaster(
            seq_len=4,
            context_len=2,
            pred_len=2,
            d_model=8,
            n_heads=1,
            d_ff=16,
            e_layers=1,
            d_layers=1,
            temporal_encoding=False,
            num_epochs=1,
        )

    f.pretrain(y_panel)
    network = f.network
    f.fit(y_single, fh=[1, 2])
    assert f.is_fitted
    assert f.cutoff is not None

    f.pretrain(y_panel)

    assert f.network is network
    assert f.n_pretrain_instances_ == 4
    assert f.state == "pretrained"
    assert not f.is_fitted
    assert f.cutoff is None
    assert not hasattr(f, "_cur_y")
    assert f.get_pretrained_params() == {"n_pretrain_instances_": 4}

    f.fit(y_single, fh=[1, 2])
    assert len(f.predict()) == 2


@pytest.mark.skipif(
    not run_test_module_changed("sktime.forecasting.base"),
    reason="run only if forecasting base has changed",
)
def test_pretrain_after_fit_converts_absolute_horizon_before_reset():
    """An absolute horizon keeps its meaning after fitted cutoff is cleared."""
    from sktime.forecasting.base import ForecastingHorizon
    from sktime.forecasting.dummy_global import DummyGlobalForecaster
    from sktime.utils._testing.series import _make_series

    class _HorizonForecaster(DummyGlobalForecaster):
        def _pretrain(self, y, X=None, fh=None):
            self.seen_fh_ = fh
            return super()._pretrain(y=y, X=X, fh=fh)

    y_panel = _make_hierarchical(
        hierarchy_levels=(2,), min_timepoints=12, max_timepoints=12
    )
    y_single = _make_series(n_timepoints=20)
    forecaster = _HorizonForecaster().pretrain(y_panel)
    forecaster.fit(y_single, fh=[1, 2])
    cutoff = forecaster.cutoff
    absolute_fh = ForecastingHorizon([cutoff[0] + 1, cutoff[0] + 2], is_relative=False)

    forecaster.pretrain(y_panel, fh=absolute_fh)

    assert forecaster.cutoff is None
    assert forecaster.seen_fh_.is_relative
    assert list(forecaster.seen_fh_) == [1, 2]
