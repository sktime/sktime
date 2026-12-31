"""Testing advanced functionality of the base class."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

__author__ = ["fkiraly", "ciaran-g"]

from functools import reduce
from operator import mul

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal
from skbase.utils.dependencies import _check_estimator_deps, _check_soft_dependencies

from sktime.datatypes import check_is_mtype, convert
from sktime.datatypes._utilities import get_cutoff, get_window
from sktime.forecasting.base import BaseForecaster, ForecastingHorizon
from sktime.forecasting.compose import YfromX
from sktime.forecasting.naive import NaiveForecaster
from sktime.forecasting.theta import ThetaForecaster
from sktime.forecasting.var import VAR
from sktime.split import temporal_train_test_split
from sktime.tests.test_switch import run_test_module_changed
from sktime.utils._testing.hierarchical import _make_hierarchical
from sktime.utils._testing.panel import _make_panel
from sktime.utils._testing.series import _make_series
from sktime.utils.parallel import _get_parallel_test_fixtures

PANEL_MTYPES = ["pd-multiindex", "nested_univ", "numpy3D"]
HIER_MTYPES = ["pd_multiindex_hier"]

# list of parallelization backends to test
BACKENDS = _get_parallel_test_fixtures("config")


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.forecasting.base", "sktime.datatypes"])
    or not _check_soft_dependencies("skpro", severity="none"),
    reason="run only if base module has changed or datatypes module has changed",
)
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("mtype", PANEL_MTYPES)
def test_vectorization_series_to_panel(mtype, backend):
    """Test that forecaster vectorization works for Panel data.

    This test passes Panel data to the ARIMA forecaster which internally has an
    implementation for Series only, so the BaseForecaster has to vectorize.
    """
    n_instances = 10

    y = _make_panel(n_instances=n_instances, random_state=42, return_mtype=mtype)

    f = YfromX.create_test_instance()
    f.set_config(**backend.copy())
    y_pred = f.fit(y).predict([1, 2, 3])
    valid, _, metadata = check_is_mtype(
        y_pred, mtype, return_metadata=True, msg_return_dict="list"
    )

    msg = (
        f"vectorization of forecasters does not work for test example "
        f"of mtype {mtype}, using the YfromX forecaster"
    )

    assert valid, msg

    y_pred_instances = metadata["n_instances"]
    msg = (
        f"vectorization test produces wrong number of instances "
        f"expected {n_instances}, found {y_pred_instances}"
    )

    assert y_pred_instances == n_instances, msg

    y_pred_equal_length = metadata["is_equal_length"]
    msg = (
        "vectorization test produces non-equal length Panel forecast, should be "
        "equal length, and length equal to the forecasting horizon [1, 2, 3]"
    )
    assert y_pred_equal_length, msg

    cutoff_expected = get_cutoff(y)
    msg = (
        "estimator in vectorization test does not properly update cutoff, "
        f"expected {cutoff_expected}, but found {f.cutoff}"
    )
    assert f.cutoff == cutoff_expected, msg


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.forecasting.base", "sktime.datatypes"]),
    reason="run only if base module has changed or datatypes module has changed",
)
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("mtype", HIER_MTYPES)
def test_vectorization_series_to_hier(mtype, backend):
    """Test that forecaster vectorization works for Hierarchical data.

    This test passes Hierarchical data to the YfromX forecaster which internally has an
    implementation for Series only, so the BaseForecaster has to vectorize.
    """
    hierarchy_levels = (2, 4)
    n_instances = reduce(mul, hierarchy_levels)

    y = _make_hierarchical(hierarchy_levels=hierarchy_levels, random_state=84)
    y = convert(y, from_type="pd_multiindex_hier", to_type=mtype)

    f = YfromX.create_test_instance()
    assert not f.get_tag("capability:multivariate")  # check the assumption

    f.set_config(**backend.copy())
    y_pred = f.fit(y).predict([1, 2, 3])
    valid, _, metadata = check_is_mtype(
        y_pred, mtype, return_metadata=True, msg_return_dict="list"
    )

    msg = (
        f"vectorization of forecasters does not work for test example "
        f"of mtype {mtype}, using the YfromX forecaster"
    )

    assert valid, msg

    y_pred_instances = metadata["n_instances"]
    msg = (
        f"vectorization test produces wrong number of instances "
        f"expected {n_instances}, found {y_pred_instances}"
    )

    assert y_pred_instances == n_instances, msg

    y_pred_equal_length = metadata["is_equal_length"]
    msg = (
        "vectorization test produces non-equal length Panel forecast, should be "
        "equal length, and length equal to the forecasting horizon [1, 2, 3]"
    )
    assert y_pred_equal_length, msg

    msg = (
        "estimator in vectorization test does not properly update cutoff, "
        f"expected {y}, but found {f.cutoff}"
    )
    assert f.cutoff == get_cutoff(y), msg


PROBA_DF_METHODS = ["predict_interval", "predict_quantiles", "predict_var"]


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.forecasting.base", "sktime.datatypes"])
    or not _check_soft_dependencies("skpro", severity="none"),
    reason="run only if base module has changed or datatypes module has changed",
)
@pytest.mark.parametrize("method", PROBA_DF_METHODS)
@pytest.mark.parametrize("mtype", PANEL_MTYPES)
def test_vectorization_series_to_panel_proba(method, mtype):
    """Test that forecaster vectorization works for Panel data, predict_proba.

    This test passes Panel data to the ARIMA forecaster which internally has an
    implementation for Series only, so the BaseForecaster has to vectorize.
    """
    n_instances = 10

    y = _make_panel(n_instances=n_instances, random_state=42, return_mtype=mtype)

    est = _get_exog_proba_fcst()
    est.fit(y)
    y_pred = getattr(est, method)([1, 2, 3])

    if method in ["predict_interval", "predict_quantiles"]:
        expected_mtype = method.replace("ict", "")
    elif method in ["predict_var"]:
        expected_mtype = "pd-multiindex"
    else:
        raise RuntimeError(f"bug in test, unreachable state, method {method} queried")

    valid, _, _ = check_is_mtype(
        y_pred, expected_mtype, return_metadata=True, msg_return_dict="list"
    )

    msg = (
        f"vectorization of forecaster method {method} does not work for test example "
        f"of mtype {mtype}, using the ARIMA forecaster"
    )

    assert valid, msg


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.forecasting.base", "sktime.datatypes"])
    or not _check_soft_dependencies("skpro", severity="none"),
    reason="run only if base module has changed or datatypes module has changed",
)
@pytest.mark.parametrize("method", PROBA_DF_METHODS)
@pytest.mark.parametrize("mtype", HIER_MTYPES)
def test_vectorization_series_to_hier_proba(method, mtype):
    """Test that forecaster vectorization works for Hierarchical data, predict_proba.

    This test passes Hierarchical data to the ARIMA forecaster which internally has an
    implementation for Series only, so the BaseForecaster has to vectorize.
    """
    hierarchy_levels = (2, 4)
    y = _make_hierarchical(hierarchy_levels=hierarchy_levels, random_state=84)
    y = convert(y, from_type="pd_multiindex_hier", to_type=mtype)

    est = _get_exog_proba_fcst()
    est.fit(y)
    y_pred = getattr(est, method)([1, 2, 3])

    if method in ["predict_interval", "predict_quantiles"]:
        expected_mtype = method.replace("ict", "")
    elif method in ["predict_var"]:
        expected_mtype = "pd_multiindex_hier"
    else:
        raise RuntimeError(f"bug in test, unreachable state, method {method} queried")

    valid, _, _ = check_is_mtype(
        y_pred, expected_mtype, return_metadata=True, msg_return_dict="list"
    )

    msg = (
        f"vectorization of forecaster method {method} does not work for test example "
        f"of mtype {mtype}, using the ARIMA forecaster"
    )

    assert valid, msg


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.forecasting.base", "sktime.datatypes"])
    or not _check_soft_dependencies("skpro", severity="none"),
    reason="run only if base module has changed or datatypes module has changed",
)
@pytest.mark.parametrize("method", PROBA_DF_METHODS)
def test_vectorization_preserves_row_index_names(method):
    """Test that forecaster vectorization preserves row index names in forecast."""
    hierarchy_levels = (2, 4)
    y = _make_hierarchical(hierarchy_levels=hierarchy_levels, random_state=84)

    est = _get_exog_proba_fcst()
    est.fit(y, fh=3)
    y_pred = getattr(est, method)()

    msg = (
        f"vectorization of forecaster method {method} changes row index names, "
        f"but it shouldn't. Tested using the ARIMA forecaster."
    )

    assert y_pred.index.names == y.index.names, msg


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.forecasting.base", "sktime.datatypes"]),
    reason="run only if base module has changed or datatypes module has changed",
)
@pytest.mark.parametrize("mtype", HIER_MTYPES)
@pytest.mark.parametrize("exogeneous", [True, False])
def test_vectorization_multivariate(mtype, exogeneous):
    """Test that forecaster vectorization preserves row index names in forecast."""
    hierarchy_levels = (2, 4)
    n_instances = reduce(mul, hierarchy_levels)

    y = _make_hierarchical(
        hierarchy_levels=hierarchy_levels, random_state=84, n_columns=2
    )

    if exogeneous:
        y_fit = get_window(y, lag=pd.Timedelta("3D"))
        X_fit = y_fit
        X_pred = get_window(y, window_length=pd.Timedelta("3D"), lag=pd.Timedelta("0D"))
    else:
        y_fit = y
        X_fit = None
        X_pred = None

    est = YfromX.create_test_instance()
    est.fit(y=y_fit, X=X_fit, fh=3)
    y_pred = est.predict(X=X_pred)
    valid, _, metadata = check_is_mtype(
        y_pred, mtype, return_metadata=True, msg_return_dict="list"
    )

    msg = (
        f"vectorization of forecasters does not work for test example "
        f"of mtype {mtype}, using the ARIMA forecaster"
    )
    assert valid, msg

    msg = (
        "vectorization over variables produces wrong set of variables in predict, "
        f"expected {y_fit.columns}, found {y_pred.columns}"
    )
    assert set(y_fit.columns) == set(y_pred.columns), msg

    y_pred_instances = metadata["n_instances"]
    msg = (
        f"vectorization test produces wrong number of instances "
        f"expected {n_instances}, found {y_pred_instances}"
    )

    assert y_pred_instances == n_instances, msg

    y_pred_equal_length = metadata["is_equal_length"]
    msg = (
        "vectorization test produces non-equal length Panel forecast, should be "
        "equal length, and length equal to the forecasting horizon [1, 2, 3]"
    )
    assert y_pred_equal_length, msg


@pytest.mark.skipif(
    not run_test_module_changed("sktime.forecasting.base"),
    reason="run only if base module has changed",
)
def test_col_vectorization_correct_col_order():
    """Test that forecaster vectorization preserves column index ordering.

    Failure case is as in issue #4683 where the column index is correct,
    but the values are in fact coming from forecasters in jumbled order.
    """
    cols = ["realgdp", "realcons", "realinv", "realgovt", "realdpi", "cpi", "m1"]
    vals = np.random.rand(5, 7)
    y = pd.DataFrame(vals, columns=cols)

    f = NaiveForecaster()
    # force univariate tag to trigger vectorization over columns for sure
    f.set_tags(**{"capability:multivariate": False})

    f.fit(y=y, fh=1)
    y_pred = f.predict()

    # last value, so entries of last y column and y_pred should all be exactly equal
    # if they were jumbled, as in #4683 by lexicographic column name order,
    # this assertion would fail since the values are all different
    assert (y_pred == y.iloc[4]).all().all()


@pytest.mark.skipif(
    not run_test_module_changed("sktime.forecasting.base"),
    reason="run only if base module has changed",
)
def test_row_vectorization_correct_row_order():
    """Test that forecaster vectorization preserves row index ordering.

    Failure case is as in issue #5108 where the row index is correct,
    but the values are in fact coming from forecasters in jumbled order.
    """
    n_instances = 3
    n_points = 5

    t_ix = pd.date_range(start="2022-07-01", periods=n_points * n_instances, freq="D")
    y = pd.DataFrame(
        {
            "y": [*range(n_points * n_instances)],
            "id": ["T1"] * n_points + ["T2"] * n_points + ["T11"] * n_points,
            "timestamp": t_ix,
        }
    ).set_index(["id", "timestamp"])

    fh = 1

    forecaster = NaiveForecaster(strategy="last")

    forecaster.fit(y)
    y_pred = forecaster.predict(fh)

    last_ix = range(n_points - 1, n_points * n_instances, n_points)
    y_last = y.iloc[last_ix]

    assert all(y_last.index.get_level_values(0) == y_pred.index.get_level_values(0))
    assert all(y_last.values == y_pred.values)


@pytest.mark.skipif(
    not _check_estimator_deps([ThetaForecaster, VAR], severity="none"),
    reason="skip test if required soft dependency not available",
)
def test_dynamic_tags_reset_properly():
    """Test that dynamic tags are being reset properly."""
    from sktime.forecasting.compose import MultiplexForecaster

    # this forecaster will have the capability:multivariate tag set to True,
    # since VAR is multivariate
    f = MultiplexForecaster([("foo", ThetaForecaster()), ("var", VAR())])
    f.set_params(selected_forecaster="var")

    X_multivariate = _make_series(n_columns=2)
    # fit should reset the estimator, and set capability:multivariate to True
    # the fit will cause an error if this is not happening properly
    f.fit(X_multivariate)


@pytest.mark.skipif(
    not _check_estimator_deps(ThetaForecaster, severity="none"),
    reason="skip test if required soft dependency not available",
)
def test_predict_residuals():
    """Test that predict_residuals has no side-effect."""
    from sktime.forecasting.base import ForecastingHorizon
    from sktime.split import temporal_train_test_split

    y = _make_series(n_columns=1)
    y_train, y_test = temporal_train_test_split(y)
    fh = ForecastingHorizon(y_test.index, is_relative=False)
    forecaster = ThetaForecaster(sp=12)
    forecaster.fit(y_train, fh=fh)

    y_pred_1 = forecaster.predict()
    y_resid = forecaster.predict_residuals(y=y_train)
    y_pred_2 = forecaster.predict()
    assert_series_equal(y_pred_1, y_pred_2)
    assert y_resid.index.equals(y_train.index)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.forecasting.base", "sktime.datatypes"]),
    reason="run only if base module has changed or datatypes module has changed",
)
@pytest.mark.parametrize("nullable_type", ["Int64", "Float64", "boolean"])
def test_nullable_dtypes(nullable_type):
    """Test that basic forecasting vignette works with nullable DataFrame dtypes."""
    dtype = nullable_type

    X = pd.DataFrame()
    X["ints"] = pd.Series([1, 0] * 40, dtype=dtype)
    X.index = pd.date_range("1/1/21", periods=80)
    X_train = X.iloc[0:40]
    X_test = X.iloc[40:80]
    y = pd.Series([1, 0] * 20, dtype=dtype)
    y.index = pd.date_range("1/1/21", periods=40)

    f = YfromX.create_test_instance()

    fh = list(range(1, len(X_test) + 1))
    f.fit(X=X_train, y=y, fh=fh)
    y_pred = f.predict(X=X_test)
    assert isinstance(y_pred, pd.Series)
    assert len(y_pred) == 40
    assert y_pred.dtype == "float64"


@pytest.mark.skipif(
    not _check_estimator_deps(VAR, severity="none")
    or not run_test_module_changed(["sktime.forecasting.base", "sktime.datatypes"]),
    reason="run only if base module has changed or datatypes module has changed",
)
def test_range_fh_in_fit():
    """Test using ``range`` in ``fit``."""
    test_dataset = _make_panel(n_instances=10, n_columns=5)

    var_model = VAR().fit(test_dataset, fh=range(1, 2 + 1))
    var_predictions = var_model.predict()

    assert isinstance(var_predictions, pd.DataFrame)
    assert var_predictions.shape == (10 * 2, 5)


@pytest.mark.skipif(
    not _check_estimator_deps(VAR, severity="none")
    or not run_test_module_changed(["sktime.forecasting.base", "sktime.datatypes"]),
    reason="run only if base module has changed or datatypes module has changed",
)
def test_range_fh_in_predict():
    """Test using ``range`` in ``predict``."""
    test_dataset = _make_panel(n_instances=10, n_columns=5)

    var_model = VAR().fit(test_dataset)

    with pytest.raises(
        ValueError,
        match=(
            "The forecasting horizon `fh` must be passed either to `fit` or `predict`,"
            " but was found in neither."
        ),
    ):
        _ = var_model.predict()

    var_predictions = var_model.predict(fh=range(1, 2 + 1))

    assert isinstance(var_predictions, pd.DataFrame)
    assert var_predictions.shape == (10 * 2, 5)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.forecasting.base", "sktime.datatypes"]),
    reason="run only if base module has changed or datatypes module has changed",
)
@pytest.mark.parametrize("remember_data", [True, False])
def test_remember_data(remember_data):
    """Test that the ``remember_data`` flag works as expected.

    True: data is stored as self._X, self._y.
    False: data is not stored, self._X and self._y are not set.
    """
    from sktime.datasets import load_airline
    from sktime.forecasting.base import BaseForecaster

    y = load_airline()
    X = load_airline()

    class _MinimalForecaster(BaseForecaster):
        _tags = {"capability:exogenous": True}

        def _fit(self, y, X, fh):
            return self

        def _predict(self, fh, X):
            return pd.Series(0, index=fh.to_absolute_index(self.cutoff))

    f = _MinimalForecaster()
    f.set_config(**{"remember_data": remember_data})

    f.fit(y, X=X, fh=3)

    if not remember_data:
        assert not hasattr(f, "_y") or f._y is None
        assert not hasattr(f, "_X") or f._X is None
    else:
        assert hasattr(f, "_y") and f._y is not None
        assert hasattr(f, "_X") and f._X is not None


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.forecasting.base", "sktime.datatypes"]),
    reason="run only if base module has changed or datatypes module has changed",
)
def test_panel_with_inner_freq():
    """Test that panel data with inner frequency set returns the correct predictions."""
    from sktime.datasets import load_airline

    y = load_airline()
    ind = pd.date_range(
        start="1960-01-01", periods=len(y.index), freq="h", name="datetime"
    )
    y = pd.DataFrame(y.values, index=ind, columns=["passengers"])

    y_pan = y.set_index([y.index.hour.rename("hour"), y.index]).sort_index()
    assert y_pan.loc[0].index.freq == pd.Timedelta("24h"), "Expected 24H frequency"

    fh = 2
    y_train, y_test = temporal_train_test_split(y_pan, test_size=fh)

    # fit update predict
    forecaster = NaiveForecaster()
    forecaster.fit(y_train)
    forecaster.update(y_test)
    y_pred_update = forecaster.predict(fh=fh)

    # fit no update
    forecaster.fit(y_pan)
    y_pred = forecaster.predict(fh=fh)
    assert y_pred.equals(y_pred_update), "Expected same predictions after update."

    # test predictions against no panel case (simple here :))
    forecaster = NaiveForecaster(sp=24)
    forecaster.fit(y)
    fh = np.arange(1, 49)
    y_pred_simple = forecaster.predict(fh=fh)

    msg = "Panel not returning same predictions as simple case."
    assert y_pred.droplevel("hour").sort_index().equals(y_pred_simple), msg


def _get_exog_proba_fcst():
    """Fast forecaster that can use exogenous data and make proba forecasts."""
    from sklearn.linear_model import LinearRegression
    from skpro.regression.residual import ResidualDouble

    lin_reg = LinearRegression()
    reg_proba = ResidualDouble(lin_reg, lin_reg)

    return YfromX(reg_proba)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.forecasting.base"]),
    reason="run only if forecasting base module has changed",
)
def test_pretrain_respects_preexisting_attrs():
    """Test that pretrain does not misclassify preexisting attrs as set by pretrain.

    Regression test for bug #10531, but also a general API contract test.
    """

    from sktime.forecasting.naive import NaiveForecaster
    from sktime.utils._testing.hierarchical import _make_hierarchical

    y_panel = _make_hierarchical(
        hierarchy_levels=(2,),
        min_timepoints=5,
        max_timepoints=5,
    )

    forecaster = NaiveForecaster()

    forecaster.pretrain(y_panel)

    msg = "pretrain should not misclassify preexisting attrs as set by pretrain"
    assert len(forecaster._pretrained_attrs) == 0, msg
    assert len(forecaster.get_pretrained_params()) == 0, msg


def test_fh_instances_panel_subset_and_skip_unrequested():
    """Test Panel subset, spy skip, numpy3D, CategoricalIndex, and #8748."""
    from sktime.datatypes import convert_to, get_examples
    from sktime.forecasting.naive import NaiveForecaster
    from sktime.utils._testing.hierarchical import _make_hierarchical

    y_panel = _make_hierarchical(
        hierarchy_levels=(3,),
        max_timepoints=8,
        min_timepoints=8,
        same_cutoff=True,
    )
    fcst = NaiveForecaster(strategy="last").fit(y_panel)
    y_full = fcst.predict(fh=[1, 2])

    # Spy on internal per-instance forecasters to prove h0_1 is not invoked
    calls = []
    for inst_key in fcst.forecasters_.index:
        inner = fcst.forecasters_.loc[inst_key, "forecasters"]
        orig_predict = inner._predict

        def _wrapped_predict(fh, X=None, _k=inst_key, _orig=orig_predict):
            calls.append(_k)
            return _orig(fh=fh, X=X)

        inner._predict = _wrapped_predict

    fh_sub = ForecastingHorizon([1, 2], instances=["h0_2", "h0_0"])
    y_sub = fcst.predict(fh=fh_sub)
    assert calls == ["h0_2", "h0_0"]
    assert list(y_sub.index.droplevel(-1).unique()) == ["h0_2", "h0_0"]
    expected = pd.concat([y_full.loc[["h0_2"]], y_full.loc[["h0_0"]]], axis=0)
    assert y_sub.equals(expected)

    # Also test numpy3D Panel mtype conversion back to subset instance count
    y_np3d = convert_to(y_panel, to_type="numpy3D", as_scitype="Panel")
    fcst_np = NaiveForecaster().fit(y_np3d)
    y_sub_np = fcst_np.predict(fh=ForecastingHorizon([1, 2], instances=[1]))
    assert y_sub_np.shape == (1, 1, 2)

    # CategoricalIndex panel level (tests groupby observed=True handling)
    y_cat = y_panel.copy()
    cat_vals = pd.CategoricalIndex(y_cat.index.get_level_values(0))
    y_cat.index = pd.MultiIndex.from_arrays(
        [cat_vals, y_cat.index.get_level_values(1)],
        names=y_cat.index.names,
    )
    fcst_cat = NaiveForecaster(strategy="last").fit(y_cat)
    y_cat_sub = fcst_cat.predict(
        fh=ForecastingHorizon([1, 2], instances=["h0_2", "h0_0"])
    )
    assert list(y_cat_sub.index.droplevel(-1).unique()) == ["h0_2", "h0_0"]

    # Exact issue #8748 snippet
    y_hier_ex = get_examples("pd_multiindex_hier")[1]
    forecaster_8748 = NaiveForecaster().fit(y_hier_ex, fh=[1, 2])
    y_hier_subset = y_hier_ex.loc[y_hier_ex.index.get_level_values("foo") == "a"]
    y_pred_8748 = forecaster_8748.predict(
        fh=ForecastingHorizon([1, 2], instances=["a"]), X=y_hier_subset
    )
    assert list(y_pred_8748.index.droplevel(-1).unique()) == [
        ("a", 0),
        ("a", 1),
        ("a", 2),
    ]


def test_fh_instances_fit_and_fit_predict():
    """Test passing fh with instances to fit() and fit_predict()."""
    from sktime.forecasting.dummy_global import DummyGlobalForecaster
    from sktime.forecasting.naive import NaiveForecaster
    from sktime.utils._testing.hierarchical import _make_hierarchical

    y_panel = _make_hierarchical(
        hierarchy_levels=(3,),
        max_timepoints=8,
        min_timepoints=8,
        same_cutoff=True,
    )
    fh_a = ForecastingHorizon([1, 2], instances=["h0_0"])

    for cls in (NaiveForecaster, DummyGlobalForecaster):
        fcst_fit = cls().fit(y_panel, fh=fh_a)
        assert fcst_fit.fh.instances == ("h0_0",)
        y_pred_fit = fcst_fit.predict()
        assert list(y_pred_fit.index.droplevel(-1).unique()) == ["h0_0"]

        y_pred_fp = cls().fit_predict(y_panel, fh=fh_a)
        assert list(y_pred_fp.index.droplevel(-1).unique()) == ["h0_0"]
        assert y_pred_fp.equals(y_pred_fit)


def test_fh_instances_hierarchical_leaf_and_prefix():
    """Test Hierarchical subset prediction with leaf tuples and shorter prefixes."""
    from sktime.forecasting.naive import NaiveForecaster
    from sktime.utils._testing.hierarchical import _make_hierarchical

    y_hier = _make_hierarchical(
        hierarchy_levels=(2, 2),
        max_timepoints=8,
        min_timepoints=8,
        same_cutoff=True,
    )
    fcst = NaiveForecaster(strategy="mean").fit(y_hier)
    y_full = fcst.predict(fh=[1, 2])

    # Exact leaf tuple subset in non-sorted order
    fh_leaf = ForecastingHorizon([1, 2], instances=[("h0_1", "h1_1"), ("h0_0", "h1_0")])
    y_leaf = fcst.predict(fh=fh_leaf)
    expected_leaf = pd.concat(
        [
            y_full.xs(("h0_1", "h1_1"), level=[0, 1], drop_level=False),
            y_full.xs(("h0_0", "h1_0"), level=[0, 1], drop_level=False),
        ],
        axis=0,
    )
    assert y_leaf.equals(expected_leaf)

    # Shorter hierarchy prefix expands all descendant leaves without running h0_0
    calls = []
    for inst_key in fcst.forecasters_.index:
        inner = fcst.forecasters_.loc[inst_key, "forecasters"]
        orig_predict = inner._predict

        def _wrapped_predict(fh, X=None, _k=inst_key, _orig=orig_predict):
            calls.append(_k)
            return _orig(fh=fh, X=X)

        inner._predict = _wrapped_predict

    fh_prefix = ForecastingHorizon([1, 2], instances=[("h0_1",)])
    y_prefix = fcst.predict(fh=fh_prefix)
    assert calls == [("h0_1", "h1_0"), ("h0_1", "h1_1")]
    assert list(y_prefix.index.droplevel(-1).unique()) == [
        ("h0_1", "h1_0"),
        ("h0_1", "h1_1"),
    ]


class _MockGlobalExogForecaster(BaseForecaster):
    """Lightweight non-vectorized global Panel/Hierarchical exog forecaster."""

    _tags = {
        "y_inner_mtype": ["pd-multiindex", "pd_multiindex_hier"],
        "X_inner_mtype": ["pd-multiindex", "pd_multiindex_hier"],
        "requires-fh-in-fit": False,
        "capability:exogenous": True,
        "capability:pred_int": True,
        "capability:pred_int:insample": True,
    }

    def _fit(self, y, X=None, fh=None):
        self._y_fit = y
        self._mean_scale = (X.iloc[:, 0].mean() if X is not None else 0.0) + 1.0
        return self

    def _predict(self, fh, X=None):
        assert fh.instances is None
        fh_abs = fh.to_absolute_index(self.cutoff)
        insts = self._y_fit.index.droplevel(-1).unique()
        idx = pd.MultiIndex.from_tuples(
            [
                (inst + (t,) if isinstance(inst, tuple) else (inst, t))
                for inst in insts
                for t in fh_abs
            ],
            names=self._y_fit.index.names,
        )
        if X is not None:
            vals = X.loc[idx].to_numpy() * 2.0
        else:
            vals = np.full((len(idx), self._y_fit.shape[1]), self._mean_scale)
        return pd.DataFrame(vals, index=idx, columns=self._y_fit.columns)

    def _predict_var(self, fh, X=None, cov=False):
        pred = self._predict(fh=fh, X=X)
        return pd.DataFrame(0.25, index=pred.index, columns=pred.columns)


def test_fh_instances_requires_fh_in_fit_and_global_boundary():
    """Test reduction forecasters, DummyGlobalForecaster, and global exog boundary."""
    from sklearn.linear_model import LinearRegression

    from sktime.forecasting.compose import DirectReductionForecaster
    from sktime.forecasting.dummy_global import DummyGlobalForecaster
    from sktime.utils._testing.hierarchical import _make_hierarchical

    y_panel = _make_hierarchical(
        hierarchy_levels=(3,),
        max_timepoints=10,
        min_timepoints=10,
        same_cutoff=True,
    )
    X_full = _make_hierarchical(
        hierarchy_levels=(3,),
        max_timepoints=12,
        min_timepoints=12,
        same_cutoff=True,
    )
    X_fit = X_full.loc[y_panel.index]

    # DirectReductionForecaster (local & global shifted multioutput)
    for pooling in ["local", "global"]:
        fcst_mo = DirectReductionForecaster(
            LinearRegression(),
            window_length=2,
            X_treatment="shifted",
            pooling=pooling,
            windows_identical=True,
        ).fit(y_panel, fh=[1, 2])
        y_full_mo = fcst_mo.predict()
        y_sub_mo = fcst_mo.predict(
            fh=ForecastingHorizon([1, 2], instances=["h0_2", "h0_0"])
        )
        expected_mo = pd.concat(
            [y_full_mo.loc[["h0_2"]], y_full_mo.loc[["h0_0"]]], axis=0
        )
        assert np.allclose(y_sub_mo.to_numpy(), expected_mo.to_numpy())
        assert y_sub_mo.index.equals(expected_mo.index)
        assert fcst_mo.predict().equals(y_full_mo)

    # Fit with instances then switch instances under requires-fh-in-fit=True
    fcst_switch = DirectReductionForecaster(
        LinearRegression(),
        window_length=2,
        X_treatment="shifted",
        pooling="global",
        windows_identical=True,
    ).fit(y_panel, fh=ForecastingHorizon([1, 2], instances=["h0_0"]))
    y_sw_default = fcst_switch.predict()
    assert list(y_sw_default.index.droplevel(-1).unique()) == ["h0_0"]
    y_sw_b = fcst_switch.predict(fh=ForecastingHorizon([1, 2], instances=["h0_1"]))
    assert list(y_sw_b.index.droplevel(-1).unique()) == ["h0_1"]

    # Local vectorized concurrent exog forecaster accepts both full X and subset X
    fcst_local = DirectReductionForecaster(
        LinearRegression(),
        window_length=2,
        X_treatment="concurrent",
        pooling="local",
        windows_identical=False,
    ).fit(y_panel, X=X_fit, fh=[1, 2])
    fh_h2 = ForecastingHorizon([1, 2], instances=["h0_2"])
    y_loc_full_X = fcst_local.predict(fh=fh_h2, X=X_full)
    y_loc_sub_X = fcst_local.predict(fh=fh_h2, X=X_full.loc[["h0_2"]])
    assert y_loc_full_X.equals(y_loc_sub_X)

    # DummyGlobalForecaster & MockGlobalExogForecaster
    fcst_dg = DummyGlobalForecaster().fit(y_panel)
    y_dg_sub = fcst_dg.predict(
        fh=ForecastingHorizon([1, 2], instances=["h0_2", "h0_0"])
    )
    assert list(y_dg_sub.index.droplevel(-1).unique()) == ["h0_2", "h0_0"]

    fcst_glob = _MockGlobalExogForecaster().fit(y_panel, X=X_fit)
    y_glob_sub = fcst_glob.predict(
        fh=ForecastingHorizon([1, 2], instances=["h0_2", "h0_0"]), X=X_full
    )
    expected_glob = pd.concat(
        [
            X_full.xs("h0_2", level=0, drop_level=False).iloc[-2:] * 2.0,
            X_full.xs("h0_0", level=0, drop_level=False).iloc[-2:] * 2.0,
        ],
        axis=0,
    )
    assert np.allclose(y_glob_sub.to_numpy(), expected_glob.to_numpy())
    assert list(y_glob_sub.index.droplevel(-1).unique()) == ["h0_2", "h0_0"]

    # Non-vectorized global exog requires all fitted instances in X
    with pytest.raises(ValueError, match="require all fitted instances"):
        fcst_glob.predict(fh=fh_h2, X=X_full.loc[["h0_2"]])

    # Panel-pooled estimator on Hierarchical data (outer Panel vectorization)
    y_hier = _make_hierarchical(
        hierarchy_levels=(2, 2),
        max_timepoints=10,
        min_timepoints=10,
        same_cutoff=True,
    )
    fcst_panel_pool = DirectReductionForecaster(
        LinearRegression(),
        window_length=2,
        X_treatment="shifted",
        pooling="panel",
        windows_identical=True,
    ).fit(y_hier, fh=[1, 2])
    y_hier_sub = fcst_panel_pool.predict(
        fh=ForecastingHorizon([1, 2], instances=[("h0_1", "h1_0")])
    )
    assert list(y_hier_sub.index.droplevel(-1).unique()) == [("h0_1", "h1_0")]


def test_fh_instances_probabilistic_and_predict_proba():
    """Test predict_interval, predict_quantiles, predict_var, and predict_proba."""
    from sktime.utils._testing.hierarchical import _make_hierarchical

    class _DummyProbaPanelForecaster(BaseForecaster):
        _tags = {
            "y_inner_mtype": ["pd.DataFrame", "pd-multiindex"],
            "X_inner_mtype": ["pd.DataFrame", "pd-multiindex"],
            "requires-fh-in-fit": False,
            "capability:pred_int": True,
            "capability:pred_int:insample": True,
            "capability:exogenous": False,
        }

        def _fit(self, y, X=None, fh=None):
            self._y_fit = y
            return self

        def _predict(self, fh, X=None):
            fh_abs = fh.to_absolute_index(self.cutoff)
            insts = self._y_fit.index.droplevel(-1).unique()
            idx = pd.MultiIndex.from_tuples(
                [(inst, t) for inst in insts for t in fh_abs],
                names=self._y_fit.index.names,
            )
            vals = np.arange(len(idx), dtype=float).reshape(-1, 1)
            return pd.DataFrame(vals, index=idx, columns=self._y_fit.columns)

        def _predict_var(self, fh, X=None, cov=False):
            pred = self._predict(fh=fh, X=X)
            return pd.DataFrame(0.25, index=pred.index, columns=pred.columns)

    y_panel = _make_hierarchical(
        hierarchy_levels=(3,),
        max_timepoints=8,
        min_timepoints=8,
        same_cutoff=True,
    )
    fcst_global = _DummyProbaPanelForecaster().fit(y_panel)
    fh_sub = ForecastingHorizon([1, 2], instances=["h0_2", "h0_0"])

    q_sub = fcst_global.predict_quantiles(fh=fh_sub, alpha=[0.25, 0.75])
    i_sub = fcst_global.predict_interval(fh=fh_sub, coverage=0.9)
    v_sub = fcst_global.predict_var(fh=fh_sub)
    p_sub = fcst_global.predict_proba(fh=fh_sub)
    for out in (q_sub, i_sub, v_sub, p_sub):
        assert list(out.index.droplevel(-1).unique()) == ["h0_2", "h0_0"]

    # Nested probabilistic fallback calls must preserve self._fh.instances
    for meth in ("predict_quantiles", "predict_interval", "predict_proba"):
        f_keep = _DummyProbaPanelForecaster().fit(
            y_panel, fh=ForecastingHorizon([1, 2], instances=["h0_2"])
        )
        _ = getattr(f_keep, meth)()
        assert f_keep.fh.instances == ("h0_2",)
        assert list(f_keep.predict().index.droplevel(-1).unique()) == ["h0_2"]
        fh_new = ForecastingHorizon([1, 2], instances=["h0_0"])
        _ = getattr(f_keep, meth)(fh=fh_new)
        assert f_keep.fh.instances == ("h0_0",)
        assert list(f_keep.predict().index.droplevel(-1).unique()) == ["h0_0"]

    # Also test global exog predict_quantiles / predict_interval / predict_proba
    X_full = _make_hierarchical(
        hierarchy_levels=(3,),
        max_timepoints=10,
        min_timepoints=10,
        same_cutoff=True,
    )
    fcst_glob_ex = _MockGlobalExogForecaster().fit(y_panel, X=X_full.loc[y_panel.index])
    for out in (
        fcst_glob_ex.predict_quantiles(fh=fh_sub, X=X_full, alpha=[0.2, 0.8]),
        fcst_glob_ex.predict_interval(fh=fh_sub, X=X_full, coverage=0.8),
        fcst_glob_ex.predict_var(fh=fh_sub, X=X_full),
        fcst_glob_ex.predict_proba(fh=fh_sub, X=X_full),
    ):
        assert list(out.index.droplevel(-1).unique()) == ["h0_2", "h0_0"]

    # Vectorized probabilistic forecaster
    class _DummyProbaSeriesForecaster(BaseForecaster):
        _tags = {
            "y_inner_mtype": "pd.DataFrame",
            "X_inner_mtype": "pd.DataFrame",
            "requires-fh-in-fit": False,
            "capability:pred_int": True,
            "capability:exogenous": False,
        }

        def _fit(self, y, X=None, fh=None):
            self._last = y.iloc[-1]
            return self

        def _predict(self, fh, X=None):
            idx = fh.to_absolute_index(self.cutoff)
            vals = np.tile(self._last.to_numpy(), (len(idx), 1))
            return pd.DataFrame(vals, index=idx, columns=self._last.index)

        def _predict_var(self, fh, X=None, cov=False):
            idx = fh.to_absolute_index(self.cutoff)
            return pd.DataFrame(1.0, index=idx, columns=self._last.index)

    fcst_vec = _DummyProbaSeriesForecaster().fit(y_panel)
    assert list(fcst_vec.predict_interval(fh=fh_sub).index.droplevel(-1).unique()) == [
        "h0_2",
        "h0_0",
    ]
    assert list(fcst_vec.predict_quantiles(fh=fh_sub).index.droplevel(-1).unique()) == [
        "h0_2",
        "h0_0",
    ]
    assert list(fcst_vec.predict_var(fh=fh_sub).index.droplevel(-1).unique()) == [
        "h0_2",
        "h0_0",
    ]

    with pytest.raises(
        NotImplementedError,
        match="automated vectorization for predict_proba is not implemented",
    ):
        fcst_vec.predict_proba(fh=fh_sub)

    if _check_soft_dependencies("skpro", severity="none"):
        from skpro.distributions import Normal as SkproNormal

        class _DummySkproGlobalForecaster(BaseForecaster):
            _tags = {
                "y_inner_mtype": ["pd.DataFrame", "pd-multiindex"],
                "X_inner_mtype": ["pd.DataFrame", "pd-multiindex"],
                "requires-fh-in-fit": False,
                "capability:pred_int": True,
                "capability:exogenous": True,
            }

            def _fit(self, y, X=None, fh=None):
                self._y_fit = y
                return self

            def _predict(self, fh, X=None):
                fh_abs = fh.to_absolute_index(self.cutoff)
                insts = self._y_fit.index.droplevel(-1).unique()
                idx = pd.MultiIndex.from_tuples(
                    [(inst, t) for inst in insts for t in fh_abs],
                    names=self._y_fit.index.names,
                )
                return pd.DataFrame(1.0, index=idx, columns=self._y_fit.columns)

            def _predict_proba(self, fh, X=None, marginal=True):
                pred = self._predict(fh=fh, X=X)
                return SkproNormal(
                    mu=pred.to_numpy(),
                    sigma=0.5,
                    index=pred.index,
                    columns=pred.columns,
                )

        fcst_skpro = _DummySkproGlobalForecaster().fit(
            y_panel, X=X_full.loc[y_panel.index]
        )
        dist_sub = fcst_skpro.predict_proba(fh=fh_sub, X=X_full)
        assert list(dist_sub.index.droplevel(-1).unique()) == ["h0_2", "h0_0"]


def test_fh_instances_error_cases():
    """Test error handling for invalid fh.instances on fitted forecasters."""
    from sklearn.linear_model import LinearRegression

    from sktime.forecasting.compose import DirectReductionForecaster
    from sktime.forecasting.naive import NaiveForecaster
    from sktime.utils._testing.hierarchical import _make_hierarchical
    from sktime.utils._testing.series import _make_series

    y_series = _make_series(n_timepoints=10, n_columns=2)
    fcst_s = NaiveForecaster().fit(y_series)
    with pytest.raises(ValueError, match="not Series data"):
        fcst_s.predict(fh=ForecastingHorizon([1, 2], instances=["h0_0"]))

    y_panel = _make_hierarchical(
        hierarchy_levels=(3,),
        max_timepoints=10,
        min_timepoints=10,
        same_cutoff=True,
    )
    fcst_p = NaiveForecaster().fit(y_panel)
    with pytest.raises(ValueError, match="was not found"):
        fcst_p.predict(fh=ForecastingHorizon([1, 2], instances=["unknown"]))

    with pytest.raises(ValueError, match="exceeds"):
        fcst_p.predict(fh=ForecastingHorizon([1, 2], instances=[("h0_0", "extra")]))

    # Missing requested instance in exogenous X (both global and vectorized local)
    X_full = _make_hierarchical(
        hierarchy_levels=(3,),
        max_timepoints=12,
        min_timepoints=12,
        same_cutoff=True,
    )
    fcst_glob_ex = _MockGlobalExogForecaster().fit(y_panel, X=X_full.loc[y_panel.index])
    fcst_local_exog = DirectReductionForecaster(
        LinearRegression(),
        window_length=2,
        X_treatment="concurrent",
        pooling="local",
        windows_identical=False,
    ).fit(y_panel, X=X_full.loc[y_panel.index], fh=[1, 2])
    X_missing = X_full.loc[["h0_0", "h0_1"]]
    with pytest.raises(ValueError, match="exogenous `X`"):
        fcst_glob_ex.predict(
            fh=ForecastingHorizon([1, 2], instances=["h0_0", "h0_2"]),
            X=X_missing,
        )
    with pytest.raises(ValueError, match="exogenous `X`"):
        fcst_local_exog.predict(
            fh=ForecastingHorizon([1, 2], instances=["h0_0", "h0_2"]),
            X=X_missing,
        )

    # Wrong fh values with requires-fh-in-fit=True
    fcst_req = DirectReductionForecaster(
        LinearRegression(),
        window_length=2,
        X_treatment="shifted",
        pooling="global",
        windows_identical=True,
    ).fit(y_panel, fh=[1, 2])
    with pytest.raises(ValueError, match="different forecasting horizon"):
        fcst_req.predict(fh=ForecastingHorizon([1, 2, 3], instances=["h0_0"]))


def test_fh_instances_score():
    """Test BaseForecaster.score with fh.instances on Panel and Hierarchical y."""
    from sklearn.linear_model import LinearRegression

    from sktime.forecasting.compose import DirectReductionForecaster
    from sktime.forecasting.naive import NaiveForecaster
    from sktime.performance_metrics.forecasting import (
        mean_absolute_percentage_error,
    )
    from sktime.utils._testing.hierarchical import _make_hierarchical

    y_panel = _make_hierarchical(
        hierarchy_levels=(3,),
        max_timepoints=8,
        min_timepoints=8,
        same_cutoff=True,
    )
    y_train = y_panel.groupby(level=0).head(6)
    y_test = y_panel.groupby(level=0).tail(2)

    fcst = NaiveForecaster(strategy="last").fit(y_train)
    fh_sub = ForecastingHorizon([1, 2], instances=["h0_2", "h0_0"])
    score_full = fcst.score(y_test, fh=fh_sub)
    y_pred_sub = fcst.predict(fh=fh_sub)
    y_test_ordered = pd.concat([y_test.loc[["h0_2"]], y_test.loc[["h0_0"]]], axis=0)
    expected = mean_absolute_percentage_error(
        y_test_ordered, y_pred_sub, symmetric=False
    )
    assert np.isclose(score_full, expected)

    # Already-subsetted y (even in original sorted order) matches requested order
    y_test_sub_sorted = y_test.loc[["h0_0", "h0_2"]]
    assert np.isclose(fcst.score(y_test_sub_sorted, fh=fh_sub), expected)

    # fh=None reuses instances stored on self._fh during fit()
    fcst_fit_fh = NaiveForecaster(strategy="last").fit(y_train, fh=fh_sub)
    assert np.isclose(fcst_fit_fh.score(y_test), expected)

    # Missing requested instance in y raises a clear error
    with pytest.raises(ValueError, match="not found in y"):
        fcst.score(y_test.loc[["h0_0"]], fh=fh_sub)

    # requires-fh-in-fit=True global forecaster with score(y_test, fh=fh_sub)
    fcst_glob = DirectReductionForecaster(
        LinearRegression(),
        window_length=2,
        X_treatment="shifted",
        pooling="global",
        windows_identical=True,
    ).fit(y_train, fh=[1, 2])
    expected_glob = mean_absolute_percentage_error(
        y_test_ordered, fcst_glob.predict(fh=fh_sub), symmetric=False
    )
    assert np.isclose(fcst_glob.score(y_test, fh=fh_sub), expected_glob)

    # Hierarchical data with shorter prefix selector
    y_hier = _make_hierarchical(
        hierarchy_levels=(2, 2),
        max_timepoints=8,
        min_timepoints=8,
        same_cutoff=True,
    )
    y_hier_train = y_hier.groupby(level=[0, 1]).head(6)
    y_hier_test = y_hier.groupby(level=[0, 1]).tail(2)
    fcst_hier = NaiveForecaster(strategy="mean").fit(y_hier_train)
    fh_hier = ForecastingHorizon([1, 2], instances=["h0_1"])
    expected_hier = mean_absolute_percentage_error(
        y_hier_test.xs("h0_1", level=0, drop_level=False),
        fcst_hier.predict(fh=fh_hier),
        symmetric=False,
    )
    assert np.isclose(fcst_hier.score(y_hier_test, fh=fh_hier), expected_hier)

    # fh.instances=None and Series inputs retain existing behavior
    assert np.isclose(
        fcst.score(y_test, fh=[1, 2]),
        mean_absolute_percentage_error(
            y_test, fcst.predict(fh=[1, 2]), symmetric=False
        ),
    )
    from sktime.utils._testing.series import _make_series

    y_ser = _make_series(n_timepoints=10)
    fcst_ser = NaiveForecaster(strategy="last").fit(y_ser.iloc[:8])
    assert isinstance(float(fcst_ser.score(y_ser.iloc[8:], fh=[1, 2])), float)

    # update_predict_single supports fh.instances for vectorized and global forecasters
    from sktime.forecasting.dummy_global import DummyGlobalForecaster

    y_panel_tr = y_panel.groupby(level=0).head(6)
    y_panel_upd = y_panel.groupby(level=0).tail(2)
    for cls in (NaiveForecaster, DummyGlobalForecaster):
        f_ups = cls().fit(y_panel_tr)
        p_ups = f_ups.update_predict_single(y_panel_upd, fh=fh_sub)
        assert list(p_ups.index.droplevel(-1).unique()) == ["h0_2", "h0_0"]
        assert f_ups.fh.instances == ("h0_2", "h0_0")
        assert f_ups.predict().equals(p_ups)


def test_fh_instances_column_vec_and_requires_fh_semantics():
    """Test column-only global vectorization and requires-fh-in-fit semantics."""
    from sklearn.linear_model import LinearRegression

    from sktime.forecasting.compose import DirectReductionForecaster
    from sktime.utils._testing.hierarchical import _make_hierarchical

    # 1. Column-only vectorized multivariate Panel global forecaster
    y_mv = _make_hierarchical(
        hierarchy_levels=(3,),
        max_timepoints=12,
        min_timepoints=12,
        n_columns=2,
        same_cutoff=True,
    )
    y_mv_tr = y_mv.groupby(level=0).head(10)
    y_mv_upd = y_mv.groupby(level=0).tail(2)
    fh_sub = ForecastingHorizon([1, 2], instances=["h0_2", "h0_0"])

    f_mv = DirectReductionForecaster(
        LinearRegression(), window_length=3, pooling="global"
    ).fit(y_mv_tr, fh=[1, 2])
    assert f_mv._is_vectorized and f_mv._y_schema.iter_indices[0] is None
    p_mv_full = f_mv.predict()
    p_mv_sub = f_mv.predict(fh=fh_sub)
    expected_mv = pd.concat([p_mv_full.loc[["h0_2"]], p_mv_full.loc[["h0_0"]]], axis=0)
    assert list(p_mv_sub.columns) == ["c0", "c1"]
    assert p_mv_sub.equals(expected_mv)

    p_mv_ups = f_mv.update_predict_single(y_mv_upd, fh=fh_sub)
    assert list(p_mv_ups.index.droplevel(-1).unique()) == ["h0_2", "h0_0"]

    X_mv = _make_hierarchical(
        hierarchy_levels=(3,),
        max_timepoints=14,
        min_timepoints=14,
        same_cutoff=True,
    )
    f_mv_x = DirectReductionForecaster(
        LinearRegression(), window_length=3, pooling="global"
    ).fit(y_mv_tr, X=X_mv.loc[y_mv_tr.index], fh=[1, 2])
    p_mv_x_full = f_mv_x.predict(X=X_mv)
    p_mv_x_sub = f_mv_x.predict(fh=fh_sub, X=X_mv)
    expected_mv_x = pd.concat(
        [p_mv_x_full.loc[["h0_2"]], p_mv_x_full.loc[["h0_0"]]], axis=0
    )
    assert p_mv_x_sub.equals(expected_mv_x)
    with pytest.raises(ValueError, match="not found in exogenous"):
        f_mv_x.predict(fh=fh_sub, X=X_mv.loc[["h0_2"]])
    with pytest.raises(ValueError, match="require all fitted instances"):
        f_mv_x.predict(
            fh=ForecastingHorizon([1, 2], instances=["h0_2"]),
            X=X_mv.loc[["h0_2"]],
        )

    # 2. requires-fh-in-fit=True preserves fitted relative time semantics
    y_int = pd.Series(np.arange(10, dtype=float), index=pd.RangeIndex(10))
    f_req_ser = DirectReductionForecaster(LinearRegression(), window_length=3).fit(
        y_int, fh=[1, 2]
    )
    p_req_ser = f_req_ser.predict(fh=ForecastingHorizon([1, 2], is_relative=False))
    assert p_req_ser.index.tolist() == [10, 11]
    assert p_req_ser.equals(f_req_ser.predict())

    y_panel_int = _make_hierarchical(
        hierarchy_levels=(3,),
        max_timepoints=10,
        min_timepoints=10,
        index_type="range",
        same_cutoff=True,
    )
    f_req_pan = DirectReductionForecaster(
        LinearRegression(), window_length=3, pooling="global"
    ).fit(y_panel_int, fh=[1, 2])
    p_req_sub = f_req_pan.predict(
        fh=ForecastingHorizon([1, 2], is_relative=False, instances=["h0_2", "h0_0"])
    )
    assert list(p_req_sub.index.droplevel(-1).unique()) == ["h0_2", "h0_0"]
    assert p_req_sub.index.get_level_values(-1).unique().tolist() == [13, 14]
    assert f_req_pan.fh.instances is None
    p_req_all = f_req_pan.predict()
    assert list(p_req_all.index.droplevel(-1).unique()) == ["h0_0", "h0_1", "h0_2"]
    assert p_req_sub.equals(
        pd.concat([p_req_all.loc[["h0_2"]], p_req_all.loc[["h0_0"]]], axis=0)
    )
