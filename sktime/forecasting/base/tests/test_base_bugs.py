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
    not run_test_module_changed("sktime.forecasting.base"),
    reason="run only if base module has changed",
)
@pytest.mark.parametrize(
    "y_inner_mtype, expected_inner_mtype",
    [
        (["pd-multiindex", "pd_multiindex_hier"], "pd-multiindex"),
        ("pd-multiindex", "pd-multiindex"),
        ("pd_multiindex_hier", "pd_multiindex_hier"),
        ("numpy3D", "numpy3D"),
    ],
)
@pytest.mark.parametrize("input_kind", ["pd.Series", "pd.DataFrame", "np.ndarray"])
def test_forecaster_higher_scitype_coercion_series(
    y_inner_mtype, expected_inner_mtype, input_kind
):
    """Regression test for #7093: coerce Series input to higher inner scitype."""
    import numpy as np
    import pandas as pd

    from sktime.datatypes import check_is_mtype, update_data
    from sktime.forecasting.base import BaseForecaster

    class _HigherScitypeForecaster(BaseForecaster):
        _tags = {
            "capability:multivariate": True,
            "capability:exogenous": False,
            "capability:update": True,
            "requires-fh-in-fit": False,
            "y_inner_mtype": y_inner_mtype,
        }

        def _fit(self, y, X=None, fh=None):
            self._inner_fit_y = y.copy()
            return self

        def _update(self, y, X=None, update_params=True):
            if update_params:
                if isinstance(self._inner_fit_y, np.ndarray):
                    self._inner_fit_y = np.concatenate([self._inner_fit_y, y], axis=2)
                else:
                    self._inner_fit_y = update_data(self._inner_fit_y, y)
            return self

        def _predict(self, fh, X=None):
            if isinstance(self._inner_fit_y, np.ndarray):
                last_vals = self._inner_fit_y[:, :, -1:]
                return np.repeat(last_vals, len(fh), axis=2)
            abs_idx = fh.to_absolute_index(self.cutoff)
            groups = []
            level_names = list(self._inner_fit_y.index.names[:-1])
            for key, grp in self._inner_fit_y.groupby(
                level=list(range(len(level_names)))
            ):
                key_tuple = key if isinstance(key, tuple) else (key,)
                last_val = grp.iloc[-1].values
                mi = pd.MultiIndex.from_tuples(
                    [(*key_tuple, t) for t in abs_idx],
                    names=self._inner_fit_y.index.names,
                )
                groups.append(
                    pd.DataFrame(
                        np.tile(last_val, (len(abs_idx), 1)),
                        index=mi,
                        columns=self._inner_fit_y.columns,
                    )
                )
            return pd.concat(groups)

    idx = pd.period_range("2020-01", periods=10, freq="M")
    vals = np.arange(1.0, 11.0)
    if input_kind == "pd.Series":
        y = pd.Series(vals, index=idx, name="target")
    elif input_kind == "pd.DataFrame":
        y = pd.DataFrame({"target": vals}, index=idx)
    else:
        y = vals

    fh = [1, 2, 3]
    f = _HigherScitypeForecaster()
    f.fit(y, fh=fh)

    assert check_is_mtype(f._inner_fit_y, expected_inner_mtype)

    y_pred = f.predict()
    assert check_is_mtype(y_pred, input_kind)
    if input_kind == "pd.Series":
        assert isinstance(y_pred, pd.Series)
        assert y_pred.name == "target"
        np.testing.assert_allclose(y_pred.values, [10.0, 10.0, 10.0])
    elif input_kind == "pd.DataFrame":
        assert isinstance(y_pred, pd.DataFrame)
        assert list(y_pred.columns) == ["target"]
        np.testing.assert_allclose(y_pred["target"].values, [10.0, 10.0, 10.0])
    else:
        assert isinstance(y_pred, np.ndarray)
        np.testing.assert_allclose(y_pred.ravel(), [10.0, 10.0, 10.0])

    # fit_predict and update_predict_single also round-trip to the input mtype
    y_fp = _HigherScitypeForecaster().fit_predict(y, fh=fh)
    assert check_is_mtype(y_fp, input_kind)

    if input_kind != "np.ndarray":
        y_new_idx = pd.period_range("2020-11", periods=3, freq="M")
        y_new = (
            pd.Series([11.0, 12.0, 13.0], index=y_new_idx, name="target")
            if input_kind == "pd.Series"
            else pd.DataFrame({"target": [11.0, 12.0, 13.0]}, index=y_new_idx)
        )
        f_upd = _HigherScitypeForecaster().fit(y, fh=fh)
        y_upd_pred = f_upd.update_predict_single(y_new, fh=[1, 2], update_params=True)
        assert check_is_mtype(y_upd_pred, input_kind)
        if input_kind == "pd.Series":
            assert y_upd_pred.name == "target"
        np.testing.assert_allclose(np.asarray(y_upd_pred).ravel(), [13.0, 13.0])

        if expected_inner_mtype != "numpy3D":
            from sktime.split import ExpandingWindowSplitter

            f_up = _HigherScitypeForecaster().fit(y, fh=1)
            y_up = f_up.update_predict(
                y_new, cv=ExpandingWindowSplitter(fh=1, initial_window=1)
            )
            assert check_is_mtype(y_up, input_kind)
            np.testing.assert_allclose(np.asarray(y_up).ravel(), [11.0, 12.0])


@pytest.mark.skipif(
    not run_test_module_changed("sktime.forecasting.base"),
    reason="run only if base module has changed",
)
def test_forecaster_higher_scitype_coercion_panel_exog_multivariate_proba():
    """Regression test for #7093: Panel->Hier, exogenous X, col vectorization, proba."""
    import numpy as np
    import pandas as pd

    from sktime.datatypes import check_is_mtype
    from sktime.forecasting.base import BaseForecaster
    from sktime.utils._testing.panel import _make_panel

    class _PanelProbaExogForecaster(BaseForecaster):
        _tags = {
            "capability:multivariate": False,
            "capability:exogenous": True,
            "capability:pred_int": True,
            "requires-fh-in-fit": False,
            "y_inner_mtype": ["pd-multiindex", "pd_multiindex_hier"],
            "X_inner_mtype": ["pd-multiindex", "pd_multiindex_hier"],
        }

        def _fit(self, y, X=None, fh=None):
            self._inner_fit_y = y.copy()
            self._inner_fit_X = None if X is None else X.copy()
            return self

        def _predict(self, fh, X=None):
            self._inner_pred_X = None if X is None else X.copy()
            abs_idx = fh.to_absolute_index(self.cutoff)
            n_levels = self._inner_fit_y.index.nlevels - 1
            groups = []
            for key, grp in self._inner_fit_y.groupby(level=list(range(n_levels))):
                key_tuple = key if isinstance(key, tuple) else (key,)
                val = grp.iloc[-1].values
                mi = pd.MultiIndex.from_tuples(
                    [(*key_tuple, t) for t in abs_idx],
                    names=self._inner_fit_y.index.names,
                )
                groups.append(
                    pd.DataFrame(
                        np.tile(val, (len(abs_idx), 1)),
                        index=mi,
                        columns=self._inner_fit_y.columns,
                    )
                )
            return pd.concat(groups)

        def _predict_var(self, fh, X=None, cov=False):
            y_pred = self._predict(fh, X=X)
            return pd.DataFrame(
                np.ones_like(y_pred.values, dtype=float),
                index=y_pred.index,
                columns=y_pred.columns,
            )

    # 1. Series + exogenous X + probabilistic outputs
    idx_train = pd.period_range("2021-01", periods=8, freq="M")
    idx_test = pd.period_range("2021-09", periods=2, freq="M")
    y_ser = pd.Series(np.arange(1.0, 9.0), index=idx_train, name="sales")
    X_train = pd.DataFrame({"exog": np.arange(8.0)}, index=idx_train)
    X_test = pd.DataFrame({"exog": [8.0, 9.0]}, index=idx_test)

    f = _PanelProbaExogForecaster().fit(y_ser, X=X_train, fh=[1, 2])
    assert check_is_mtype(f._inner_fit_y, "pd-multiindex")
    assert check_is_mtype(f._inner_fit_X, "pd-multiindex")

    y_pred = f.predict(X=X_test)
    assert check_is_mtype(f._inner_pred_X, "pd-multiindex")
    assert isinstance(y_pred, pd.Series)
    assert y_pred.name == "sales"
    np.testing.assert_allclose(y_pred.values, [8.0, 8.0])

    # Probabilistic forecasts drop the dummy instance level for Series inputs
    pred_var = f.predict_var(X=X_test)
    assert not isinstance(pred_var.index, pd.MultiIndex)
    assert list(pred_var.index) == list(idx_test)

    pred_int = f.predict_interval(X=X_test, coverage=0.9)
    assert not isinstance(pred_int.index, pd.MultiIndex)
    assert list(pred_int.index) == list(idx_test)

    pred_q = f.predict_quantiles(X=X_test, alpha=[0.1, 0.9])
    assert not isinstance(pred_q.index, pd.MultiIndex)
    assert list(pred_q.index) == list(idx_test)

    # 2. Multivariate Series with capability:multivariate=False (col vec + Case 2)
    y_mv = pd.DataFrame(
        {"a": np.arange(1.0, 9.0), "b": np.arange(11.0, 19.0)}, index=idx_train
    )
    f_mv = _PanelProbaExogForecaster().fit(y_mv, X=X_train, fh=[1, 2])
    y_mv_pred = f_mv.predict(X=X_test)
    assert isinstance(y_mv_pred, pd.DataFrame)
    assert list(y_mv_pred.columns) == ["a", "b"]
    np.testing.assert_allclose(y_mv_pred["a"].values, [8.0, 8.0])
    np.testing.assert_allclose(y_mv_pred["b"].values, [18.0, 18.0])

    # 3. Panel input coerced to Hierarchical-only forecaster
    class _HierOnlyForecaster(_PanelProbaExogForecaster):
        _tags = {
            "capability:multivariate": True,
            "capability:exogenous": False,
            "y_inner_mtype": "pd_multiindex_hier",
        }

    y_panel = _make_panel(n_instances=2, n_timepoints=8, random_state=42)
    f_hier = _HierOnlyForecaster().fit(y_panel, fh=[1, 2])
    assert check_is_mtype(f_hier._inner_fit_y, "pd_multiindex_hier")

    y_panel_pred = f_hier.predict()
    assert check_is_mtype(y_panel_pred, "pd-multiindex")
    assert y_panel_pred.index.nlevels == 2
    assert len(y_panel_pred) == 4
    pred_var_panel = f_hier.predict_var()
    assert pred_var_panel.index.nlevels == 2


@pytest.mark.skipif(
    not run_test_module_changed("sktime.forecasting.base"),
    reason="run only if base module has changed",
)
def test_forecaster_higher_scitype_coercion_edge_cases():
    """Regression test for #7093 edge cases: ignored X, mixed X/y, inplace, proba."""
    import numpy as np
    import pandas as pd

    from sktime.base._proba._normal import Normal
    from sktime.datatypes import check_is_mtype, update_data
    from sktime.forecasting.base import BaseForecaster
    from sktime.split import ExpandingWindowSplitter
    from sktime.utils._testing.panel import _make_panel

    class _BasePanelHelper(BaseForecaster):
        _tags = {
            "capability:multivariate": True,
            "capability:exogenous": False,
            "capability:update": True,
            "requires-fh-in-fit": False,
            "y_inner_mtype": ["pd-multiindex", "pd_multiindex_hier"],
        }

        def _fit(self, y, X=None, fh=None):
            self._inner_fit_y = y.copy()
            return self

        def _update(self, y, X=None, update_params=True):
            if update_params:
                self._inner_fit_y = update_data(self._inner_fit_y, y)
            return self

        def _predict(self, fh, X=None):
            abs_idx = fh.to_absolute_index(self.cutoff)
            n_levels = self._inner_fit_y.index.nlevels - 1
            groups = []
            for key, grp in self._inner_fit_y.groupby(level=list(range(n_levels))):
                key_tuple = key if isinstance(key, tuple) else (key,)
                val = grp.iloc[-1].values
                mi = pd.MultiIndex.from_tuples(
                    [(*key_tuple, t) for t in abs_idx],
                    names=self._inner_fit_y.index.names,
                )
                groups.append(
                    pd.DataFrame(
                        np.tile(val, (len(abs_idx), 1)),
                        index=mi,
                        columns=self._inner_fit_y.columns,
                    )
                )
            return pd.concat(groups)

    # 1. Ignored Panel X must not block Panel->Hierarchical promotion when exog=False
    class _HierNoExog(_BasePanelHelper):
        _tags = {
            "capability:exogenous": False,
            "y_inner_mtype": "pd_multiindex_hier",
        }

    yp = _make_panel(n_instances=2, n_timepoints=6, random_state=42)
    f_no_exog = _HierNoExog().fit(yp, X=yp, fh=[1, 2])
    assert check_is_mtype(f_no_exog._inner_fit_y, "pd_multiindex_hier")
    y_no_exog_pred = f_no_exog.predict(X=yp)
    assert check_is_mtype(y_no_exog_pred, "pd-multiindex")
    assert y_no_exog_pred.index.nlevels == 2

    # 2. Panel inner y with default Series inner X in update_predict_single
    class _PanelYSeriesX(_BasePanelHelper):
        _tags = {
            "capability:exogenous": True,
            "y_inner_mtype": "pd-multiindex",
            "X_inner_mtype": "pd.DataFrame",
        }

    idx = pd.period_range("2020-01", periods=6, freq="M")
    idx_new = pd.period_range("2020-07", periods=2, freq="M")
    y_ser = pd.Series(np.arange(1.0, 7.0), index=idx, name="target")
    X_tr = pd.DataFrame({"x": np.arange(6.0)}, index=idx)
    y_new = pd.Series([7.0, 8.0], index=idx_new, name="target")
    X_new = pd.DataFrame({"x": [6.0, 7.0]}, index=idx_new)

    f_sep = _PanelYSeriesX().fit(y_ser, X=X_tr, fh=[1, 2])
    f_sep.update(y_new, X=X_new, update_params=True)
    pred_sep = f_sep.predict(X=X_new)

    f_ups = _PanelYSeriesX().fit(y_ser, X=X_tr, fh=[1, 2])
    pred_ups = f_ups.update_predict_single(y_new, fh=[1, 2], X=X_new)
    assert isinstance(pred_ups, pd.Series)
    assert pred_ups.name == "target"
    np.testing.assert_allclose(pred_ups.values, pred_sep.values)

    # 3. update_predict with reset_forecaster=False preserves outer metadata/scitype
    y_new3 = pd.Series(
        [7.0, 8.0, 9.0],
        index=pd.period_range("2020-07", periods=3, freq="M"),
        name="target",
    )
    f_sp = _BasePanelHelper().fit(y_ser, fh=1)
    pred_sp = f_sp.update_predict(
        y_new3,
        cv=ExpandingWindowSplitter(fh=1, initial_window=1),
        reset_forecaster=False,
    )
    assert isinstance(pred_sp, pd.Series)
    assert pred_sp.name == "target"
    assert not isinstance(pred_sp.index, pd.MultiIndex)
    assert f_sp._y_metadata["mtype"] == "pd.Series"
    np.testing.assert_allclose(pred_sp.values, [7.0, 8.0])

    yp_new = _make_panel(n_instances=2, n_timepoints=3, random_state=99)
    max_t = yp.index.get_level_values(-1).max()
    new_t = pd.RangeIndex(max_t + 1, max_t + 4)
    yp_new.index = pd.MultiIndex.from_product(
        [yp.index.get_level_values(0).unique(), new_t], names=yp.index.names
    )
    f_ph = _HierNoExog().fit(yp, fh=1)
    pred_ph = f_ph.update_predict(
        yp_new,
        cv=ExpandingWindowSplitter(fh=1, initial_window=1),
        reset_forecaster=False,
    )
    assert check_is_mtype(pred_ph, "pd-multiindex")
    assert pred_ph.index.nlevels == 2
    assert f_ph._y_metadata["mtype"] == "pd-multiindex"

    # 4. Native Panel _predict_proba restores 1-level index for Series input
    class _NativeProbaPanel(_BasePanelHelper):
        _tags = {"capability:pred_int": True}

        def _predict_proba(self, fh, X=None, marginal=True):
            p = self._predict(fh, X=X)
            return Normal(mu=p, sigma=2.0, index=p.index, columns=p.columns)

    f_proba = _NativeProbaPanel().fit(y_ser, fh=[1, 2])
    pred_dist = f_proba.predict_proba()
    assert not isinstance(pred_dist.index, pd.MultiIndex)
    assert list(pred_dist.index) == list(idx_new)
    np.testing.assert_allclose(pred_dist.mean().values.ravel(), [6.0, 6.0])
    np.testing.assert_allclose(pred_dist.var().values.ravel(), [4.0, 4.0])


@pytest.mark.skipif(
    not run_test_module_changed("sktime.forecasting.base")
    or not _check_soft_dependencies("skpro", severity="none"),
    reason="run only if base module has changed and skpro is available",
)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("input_scitype", ["Series", "Panel"])
def test_forecaster_higher_scitype_coercion_empirical(input_scitype, weighted):
    """Regression test for #7093: Empirical samples are relabelled with the index."""
    import numpy as np
    import pandas as pd
    from skpro.distributions import Empirical

    from sktime.forecasting.base import BaseForecaster
    from sktime.utils._testing.panel import _make_panel

    class _HierEmpirical(BaseForecaster):
        _tags = {
            "capability:exogenous": False,
            "capability:pred_int": True,
            "requires-fh-in-fit": False,
            "y_inner_mtype": "pd_multiindex_hier",
        }

        def _fit(self, y, X=None, fh=None):
            self._inner_y = y
            return self

        def _predict_proba(self, fh, X=None, marginal=True):
            instances = self._inner_y.index.droplevel(-1).unique()
            times = fh.to_absolute_index(self.cutoff)
            idx = pd.MultiIndex.from_tuples(
                [(*inst, t) for inst in instances for t in times],
                names=self._inner_y.index.names,
            )
            center = pd.DataFrame(
                {col: np.arange(float(len(idx))) for col in self._inner_y}, index=idx
            )
            spl = pd.concat([center - 1, center + 1], keys=[0, 1])
            weights = None
            if weighted:
                weights = pd.Series(np.repeat([0.25, 0.75], len(idx)), index=spl.index)
            return Empirical(spl, weights=weights, index=idx, columns=center.columns)

    if input_scitype == "Series":
        idx = pd.period_range("2020-01", periods=6, freq="M")
        y = pd.Series(np.arange(6.0), index=idx, name="target")
        expected_idx = pd.period_range("2020-07", periods=2, freq="M")
    else:
        y = _make_panel(n_instances=2, n_timepoints=6, random_state=42)
        instances = y.index.get_level_values(0).unique()
        last_t = y.index.get_level_values(-1).max()
        expected_idx = pd.MultiIndex.from_product([instances, [last_t + 1, last_t + 2]])

    pred_dist = _HierEmpirical().fit(y, fh=[1, 2]).predict_proba()
    pred_mean = pred_dist.mean()

    assert list(pred_dist.index) == list(expected_idx)
    assert list(pred_mean.index) == list(expected_idx)
    expected_mean = np.arange(float(len(expected_idx))) + (0.5 if weighted else 0.0)
    np.testing.assert_allclose(pred_mean.to_numpy().ravel(), expected_mean)
    assert list(pred_dist.quantile([0.5]).index) == list(expected_idx)
