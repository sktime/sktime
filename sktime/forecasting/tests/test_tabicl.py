# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for TabICLForecaster."""

import sys
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
import skbase.utils.dependencies as skbase_deps
from skbase.utils.dependencies import _check_soft_dependencies
from sklearn.base import BaseEstimator, RegressorMixin, clone

import sktime.forecasting.base._base as forecasting_base
import sktime.utils.dependencies as sktime_deps
from sktime.datasets import load_airline
from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.compose._reduce import (
    DirectTabularRegressionForecaster,
    DirRecTabularRegressionForecaster,
    RecursiveTabularRegressionForecaster,
)
from sktime.forecasting.tabicl import TabICLForecaster
from sktime.tests.test_switch import run_test_for_class
from sktime.utils._testing.hierarchical import _make_hierarchical
from sktime.utils.estimator_checks import check_estimator


class _DummyTabICLRegressor(BaseEstimator, RegressorMixin):
    """Lightweight sklearn-compatible stand-in for ``tabicl.TabICLRegressor``."""

    init_calls = []
    fit_calls = []

    def __init__(
        self,
        n_estimators=8,
        norm_methods=None,
        feat_shuffle_method="latin",
        outlier_threshold=4.0,
        batch_size=8,
        kv_cache=False,
        model_path=None,
        allow_auto_download=True,
        checkpoint_version="tabicl-regressor-v2-20260212.ckpt",
        device=None,
        use_amp="auto",
        use_fa3="auto",
        offload_mode="auto",
        disk_offload_dir=None,
        random_state=42,
        n_jobs=None,
        verbose=False,
        inference_config=None,
    ):
        self.n_estimators = n_estimators
        self.norm_methods = norm_methods
        self.feat_shuffle_method = feat_shuffle_method
        self.outlier_threshold = outlier_threshold
        self.batch_size = batch_size
        self.kv_cache = kv_cache
        self.model_path = model_path
        self.allow_auto_download = allow_auto_download
        self.checkpoint_version = checkpoint_version
        self.device = device
        self.use_amp = use_amp
        self.use_fa3 = use_fa3
        self.offload_mode = offload_mode
        self.disk_offload_dir = disk_offload_dir
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.inference_config = inference_config

        _DummyTabICLRegressor.init_calls.append(self.get_params(deep=False))

    def fit(self, X, y):
        """Fit deterministic linear-plus-mean baseline on tabular features."""
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        _DummyTabICLRegressor.fit_calls.append(
            {"n_samples": len(y_arr), "n_features": X_arr.shape[1]}
        )
        self.n_features_in_ = X_arr.shape[1]
        # Deterministic, feature-sensitive prediction so lag/exog order matters.
        self.weights_ = np.linspace(0.05, 0.15, self.n_features_in_)
        self.bias_ = float(np.mean(y_arr - X_arr @ self.weights_))
        return self

    def predict(self, X):
        """Predict target values for tabular samples."""
        X_arr = np.asarray(X, dtype=float)
        return X_arr @ self.weights_ + self.bias_


@pytest.fixture
def dummy_tabicl(monkeypatch):
    """Replace ``tabicl.TabICLRegressor`` with ``_DummyTabICLRegressor``."""
    _DummyTabICLRegressor.init_calls.clear()
    _DummyTabICLRegressor.fit_calls.clear()

    fake_tabicl = ModuleType("tabicl")
    fake_tabicl.TabICLRegressor = _DummyTabICLRegressor
    monkeypatch.setitem(sys.modules, "tabicl", fake_tabicl)

    # Bypass soft-dependency checks so unit tests run without tabicl installed.
    monkeypatch.setattr(
        skbase_deps, "_check_estimator_deps", lambda *args, **kwargs: True
    )
    monkeypatch.setattr(
        forecasting_base, "_check_estimator_deps", lambda *args, **kwargs: True
    )
    monkeypatch.setattr(
        sktime_deps, "_check_estimator_deps", lambda *args, **kwargs: True
    )
    return _DummyTabICLRegressor


def _make_deterministic_series(n=40, start="2020-01", freq="M", name="y"):
    """Create a deterministic pandas Series with a PeriodIndex."""
    idx = pd.period_range(start=start, periods=n, freq=freq)
    values = 100.0 + np.arange(n, dtype=float) * 1.5 + np.sin(np.arange(n) * 0.5)
    return pd.Series(values, index=idx, name=name)


# ---------------------------------------------------------------------------
# A. Dependency-independent unit tests (using _DummyTabICLRegressor)
# ---------------------------------------------------------------------------


def test_soft_dependency_isolation_without_tabicl(monkeypatch):
    """Module import and test params work without tabicl; fit raises cleanly."""
    assert len(TabICLForecaster.get_test_params()) >= 2
    assert TabICLForecaster.get_class_tag("python_dependencies") == "tabicl>=2.0.3"

    if not _check_soft_dependencies("tabicl>=2.0.3", severity="none"):
        y = _make_deterministic_series(20)
        forecaster = TabICLForecaster(window_length=4)
        with pytest.raises(ModuleNotFoundError, match="tabicl"):
            forecaster.fit(y, fh=[1, 2])
    else:
        # Simulate missing dependency when tabicl happens to be installed.
        y = _make_deterministic_series(20)
        forecaster = TabICLForecaster(window_length=4)
        monkeypatch.setattr(
            forecasting_base,
            "_check_estimator_deps",
            lambda *args, **kwargs: (_ for _ in ()).throw(
                ModuleNotFoundError("requires package 'tabicl>=2.0.3'")
            ),
        )
        with pytest.raises(ModuleNotFoundError, match="tabicl"):
            forecaster.fit(y, fh=[1, 2])


def test_make_reduction_delegation_and_parameter_forwarding(
    dummy_tabicl, monkeypatch, tmp_path
):
    """Verify _make_delegate calls make_reduction and forwards all TabICL params."""
    import sktime.forecasting.compose as compose_mod

    recorded_calls = []
    real_make_reduction = compose_mod.make_reduction

    def spy_make_reduction(*args, **kwargs):
        recorded_calls.append({"args": args, "kwargs": kwargs})
        return real_make_reduction(*args, **kwargs)

    monkeypatch.setattr(compose_mod, "make_reduction", spy_make_reduction)

    custom_cfg = {"COL_CONFIG": {"offload": False}}
    model_path = str(tmp_path / "custom_tabicl.ckpt")
    offload_dir = str(tmp_path / "offload")
    forecaster = TabICLForecaster(
        n_estimators=4,
        norm_methods=["none", "robust"],
        feat_shuffle_method="shift",
        outlier_threshold=3.5,
        batch_size=2,
        kv_cache="repr",
        model_path=model_path,
        allow_auto_download=False,
        checkpoint_version="tabicl-regressor-v2-custom.ckpt",
        device="cpu",
        use_amp=False,
        use_fa3=False,
        offload_mode="cpu",
        disk_offload_dir=offload_dir,
        random_state=123,
        n_jobs=2,
        verbose=True,
        inference_config=custom_cfg,
        strategy="direct",
        window_length=6,
        pooling="local",
        windows_identical=False,
    )

    y = _make_deterministic_series(30)
    fh = ForecastingHorizon([1, 2], is_relative=True)
    forecaster.fit(y, fh=fh)

    assert len(recorded_calls) == 1
    mr_kwargs = recorded_calls[0]["kwargs"]
    assert isinstance(mr_kwargs["estimator"], _DummyTabICLRegressor)
    assert mr_kwargs["strategy"] == "direct"
    assert mr_kwargs["window_length"] == 6
    assert mr_kwargs["scitype"] == "tabular-regressor"
    assert mr_kwargs["pooling"] == "local"
    assert mr_kwargs["windows_identical"] is False

    assert isinstance(forecaster.forecaster_, DirectTabularRegressionForecaster)

    # 1 initial construction + 1 clone per horizon step in Direct strategy (fh=[1, 2])
    assert len(dummy_tabicl.init_calls) == 3
    expected_reg_params = {
        "n_estimators": 4,
        "norm_methods": ["none", "robust"],
        "feat_shuffle_method": "shift",
        "outlier_threshold": 3.5,
        "batch_size": 2,
        "kv_cache": "repr",
        "model_path": model_path,
        "allow_auto_download": False,
        "checkpoint_version": "tabicl-regressor-v2-custom.ckpt",
        "device": "cpu",
        "use_amp": False,
        "use_fa3": False,
        "offload_mode": "cpu",
        "disk_offload_dir": offload_dir,
        "random_state": 123,
        "n_jobs": 2,
        "verbose": True,
        "inference_config": custom_cfg,
    }
    assert all(call == expected_reg_params for call in dummy_tabicl.init_calls)


@pytest.mark.parametrize("kv_cache", [False, True, "kv", "repr"])
def test_kv_cache_and_checkpoint_defaults(dummy_tabicl, kv_cache):
    """Verify TabICLv2 default checkpoint and kv_cache forwarding via __init__."""
    y = _make_deterministic_series(25)
    forecaster = TabICLForecaster(kv_cache=kv_cache, window_length=4)
    forecaster.fit(y)
    y_pred = forecaster.predict(fh=[1, 2, 3])

    assert len(y_pred) == 3
    init_kwargs = dummy_tabicl.init_calls[-1]
    assert init_kwargs["kv_cache"] == kv_cache
    assert init_kwargs["checkpoint_version"] == "tabicl-regressor-v2-20260212.ckpt"


def test_recursive_fit_predict_and_non_consecutive_fh(dummy_tabicl):
    """Test recursive strategy with late fh and non-consecutive horizons."""
    y = _make_deterministic_series(35)
    forecaster = TabICLForecaster(strategy="recursive", window_length=5)

    assert forecaster.get_tag("requires-fh-in-fit") is False
    forecaster.fit(y)
    assert isinstance(forecaster.forecaster_, RecursiveTabularRegressionForecaster)

    fh = ForecastingHorizon([1, 3, 5], is_relative=True)
    y_pred = forecaster.predict(fh=fh)

    expected_idx = fh.to_absolute(y.index[-1]).to_pandas()
    assert isinstance(y_pred, pd.Series)
    assert len(y_pred) == 3
    pd.testing.assert_index_equal(y_pred.index, expected_idx)
    assert not y_pred.isna().any()


@pytest.mark.parametrize("windows_identical", [True, False])
def test_direct_strategy_and_non_consecutive_fh(dummy_tabicl, windows_identical):
    """Test direct strategy requires fh in fit and handles non-consecutive fh."""
    y = _make_deterministic_series(35)
    forecaster = TabICLForecaster(
        strategy="direct",
        window_length=5,
        windows_identical=windows_identical,
    )

    assert forecaster.get_tag("requires-fh-in-fit") is True
    with pytest.raises(ValueError):
        forecaster.fit(y)

    fh = ForecastingHorizon([1, 3, 5], is_relative=True)
    forecaster.fit(y, fh=fh)
    assert isinstance(forecaster.forecaster_, DirectTabularRegressionForecaster)

    y_pred = forecaster.predict()
    expected_idx = fh.to_absolute(y.index[-1]).to_pandas()
    assert len(y_pred) == 3
    pd.testing.assert_index_equal(y_pred.index, expected_idx)
    assert not y_pred.isna().any()
    # Direct reducer fits one estimator per requested horizon step.
    assert len(dummy_tabicl.fit_calls) == 3


def test_dirrec_strategy(dummy_tabicl):
    """Test dirrec strategy delegation and dynamic tags."""
    y = _make_deterministic_series(35)
    forecaster = TabICLForecaster(strategy="dirrec", window_length=5)

    assert forecaster.get_tag("requires-fh-in-fit") is True
    assert forecaster.get_tag("capability:exogenous") is False

    fh = [1, 2, 3]
    forecaster.fit(y, fh=fh)
    assert isinstance(forecaster.forecaster_, DirRecTabularRegressionForecaster)

    y_pred = forecaster.predict()
    assert len(y_pred) == 3
    assert not y_pred.isna().any()


@pytest.mark.parametrize("strategy", ["multioutput", "invalid"])
def test_invalid_strategy_raises(dummy_tabicl, strategy):
    """Unsupported strategy values raise ValueError before delegate construction."""
    y = _make_deterministic_series(25)
    forecaster = TabICLForecaster(strategy=strategy, window_length=4)
    with pytest.raises(ValueError, match=strategy):
        forecaster.fit(y, fh=[1, 2])
    assert dummy_tabicl.init_calls == []


@pytest.mark.parametrize("pooling", ["panel", "invalid", None])
def test_invalid_pooling_raises(dummy_tabicl, pooling):
    """Unsupported pooling values raise ValueError before delegate construction."""
    y = _make_deterministic_series(25)
    forecaster = TabICLForecaster(
        strategy="recursive", pooling=pooling, window_length=4
    )
    with pytest.raises(ValueError, match="Invalid `pooling`"):
        forecaster.fit(y, fh=[1, 2])
    assert dummy_tabicl.init_calls == []


def test_dirrec_with_global_pooling_raises(dummy_tabicl):
    """strategy='dirrec' with pooling='global' raises before delegate construction."""
    y_hier = _make_hierarchical(
        hierarchy_levels=(2, 2),
        max_timepoints=20,
        min_timepoints=20,
        random_state=42,
    )
    forecaster = TabICLForecaster(
        strategy="dirrec",
        pooling="global",
        window_length=4,
    )
    assert forecaster.pooling == "global"
    with pytest.raises(ValueError, match="pooling='global'"):
        forecaster.fit(y_hier, fh=[1, 2])
    assert forecaster.pooling == "global"
    assert dummy_tabicl.init_calls == []


@pytest.mark.parametrize("strategy", ["recursive", "direct", "dirrec"])
@pytest.mark.parametrize("windows_identical", [True, False])
def test_windows_identical_forwarded_for_all_strategies(
    dummy_tabicl, monkeypatch, strategy, windows_identical
):
    """windows_identical is safely forwarded to make_reduction for all strategies."""
    import sktime.forecasting.compose as compose_mod

    recorded_kwargs = []
    real_make_reduction = compose_mod.make_reduction

    def spy_make_reduction(*args, **kwargs):
        recorded_kwargs.append(kwargs)
        return real_make_reduction(*args, **kwargs)

    monkeypatch.setattr(compose_mod, "make_reduction", spy_make_reduction)

    y = _make_deterministic_series(30)
    forecaster = TabICLForecaster(
        strategy=strategy,
        window_length=4,
        windows_identical=windows_identical,
    )
    forecaster.fit(y, fh=[1, 2])
    y_pred = forecaster.predict()

    assert len(recorded_kwargs) == 1
    assert recorded_kwargs[0]["windows_identical"] is windows_identical
    assert len(y_pred) == 2
    assert not y_pred.isna().any()


def test_exogenous_and_update_workflow(dummy_tabicl):
    """Test exogenous X support and online update delegation."""
    y = _make_deterministic_series(35)
    X = pd.DataFrame(
        {"exog1": np.linspace(0.0, 10.0, 35), "exog2": np.cos(np.arange(35))},
        index=y.index,
    )

    y_train, y_upd = y.iloc[:28], y.iloc[28:32]
    X_train, X_upd, X_pred = X.iloc[:28], X.iloc[28:32], X.iloc[32:35]

    forecaster = TabICLForecaster(strategy="recursive", window_length=4)
    forecaster.fit(y_train, X=X_train, fh=[1, 2, 3])
    forecaster.update(y_upd, X=X_upd, update_params=False)

    y_pred = forecaster.predict(fh=[1, 2, 3], X=X_pred)
    assert len(y_pred) == 3
    pd.testing.assert_index_equal(y_pred.index, X_pred.index)


def test_global_pooling_hierarchical(dummy_tabicl):
    """Test pooling='global' on hierarchical panel data."""
    y_hier = _make_hierarchical(
        hierarchy_levels=(2, 2),
        max_timepoints=20,
        min_timepoints=20,
        random_state=42,
    )
    forecaster = TabICLForecaster(
        strategy="recursive",
        window_length=4,
        pooling="global",
    )
    assert forecaster.get_tag("y_inner_mtype") == [
        "pd.DataFrame",
        "pd-multiindex",
        "pd_multiindex_hier",
    ]
    forecaster.fit(y_hier)
    y_pred = forecaster.predict(fh=[1, 2])
    assert isinstance(y_pred, pd.DataFrame)
    assert len(y_pred) == 8


def test_direct_global_pooling_hierarchical(dummy_tabicl, monkeypatch):
    """Test direct + global pooling on hierarchical panel data."""
    y_hier = _make_hierarchical(
        hierarchy_levels=(2, 2),
        max_timepoints=20,
        min_timepoints=20,
        random_state=42,
    )

    import sktime.forecasting.compose as compose_mod

    recorded_kwargs = []
    real_make_reduction = compose_mod.make_reduction

    def spy_make_reduction(*args, **kwargs):
        recorded_kwargs.append(kwargs)
        return real_make_reduction(*args, **kwargs)

    monkeypatch.setattr(compose_mod, "make_reduction", spy_make_reduction)

    fh = ForecastingHorizon([1, 2, 3], is_relative=True)
    forecaster = TabICLForecaster(
        strategy="direct",
        window_length=4,
        pooling="global",
    )
    forecaster.fit(y_hier, fh=fh)

    y_pred = forecaster.predict()

    assert recorded_kwargs[0]["pooling"] == "global"
    assert forecaster.forecaster_.pooling == "global"
    assert isinstance(forecaster.forecaster_, DirectTabularRegressionForecaster)
    assert isinstance(y_pred, pd.DataFrame)
    assert len(y_pred) == 12
    assert len(dummy_tabicl.fit_calls) == 3


def test_clone_get_params_and_set_params(dummy_tabicl):
    """Test sklearn clone, get_params, set_params, and dynamic tag updates."""
    forecaster = TabICLForecaster(
        n_estimators=2,
        kv_cache=True,
        checkpoint_version="tabicl-regressor-v2-20260212.ckpt",
        strategy="recursive",
        window_length=5,
    )
    params = forecaster.get_params(deep=False)
    assert params["n_estimators"] == 2
    assert params["kv_cache"] is True
    assert params["checkpoint_version"] == "tabicl-regressor-v2-20260212.ckpt"
    assert params["strategy"] == "recursive"
    assert params["window_length"] == 5

    cloned = clone(forecaster)
    assert cloned is not forecaster
    assert cloned.get_params(deep=False) == params

    forecaster.set_params(strategy="direct", kv_cache="repr", pooling="global")
    assert forecaster.strategy == "direct"
    assert forecaster.kv_cache == "repr"
    assert forecaster.pooling == "global"
    assert forecaster.get_tag("requires-fh-in-fit") is True
    assert forecaster.get_tag("y_inner_mtype") == [
        "pd.DataFrame",
        "pd-multiindex",
        "pd_multiindex_hier",
    ]


def test_check_estimator_with_dummy_regressor(dummy_tabicl):
    """Run sktime's full API conformance suite using the dummy regressor."""
    results = check_estimator(
        TabICLForecaster,
        raise_exceptions=True,
        verbose=0,
    )
    assert all(val == "PASSED" for val in results.values())


# ---------------------------------------------------------------------------
# B. Optional integration tests with real tabicl package
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _check_soft_dependencies("tabicl>=2.0.3", severity="none"),
    reason="tabicl>=2.0.3 not installed",
)
def test_real_tabicl_delegate_construction_without_download():
    """Verify _make_delegate constructs a real TabICLRegressor without fitting."""
    from tabicl import TabICLRegressor

    forecaster = TabICLForecaster(
        n_estimators=1,
        batch_size=1,
        kv_cache="repr",
        checkpoint_version="tabicl-regressor-v2-20260212.ckpt",
        device="cpu",
        allow_auto_download=False,
        strategy="recursive",
        window_length=4,
    )
    delegate = forecaster._make_delegate()
    assert isinstance(delegate, RecursiveTabularRegressionForecaster)
    assert isinstance(delegate.estimator, TabICLRegressor)
    assert delegate.estimator.kv_cache == "repr"
    assert delegate.estimator.checkpoint_version == "tabicl-regressor-v2-20260212.ckpt"
    assert delegate.estimator.device == "cpu"


@pytest.mark.skipif(
    not run_test_for_class(TabICLForecaster),
    reason="run integration test only when tabicl>=2.0.3 and VM tests are enabled",
)
@pytest.mark.parametrize("kv_cache", [False, True])
def test_real_tabicl_fit_predict_cpu(kv_cache):
    """Integration test fitting and predicting with real TabICLv2 on CPU."""
    y = load_airline().iloc[:48]
    forecaster = TabICLForecaster(
        n_estimators=1,
        batch_size=1,
        kv_cache=kv_cache,
        checkpoint_version="tabicl-regressor-v2-20260212.ckpt",
        device="cpu",
        strategy="recursive",
        window_length=6,
    )
    forecaster.fit(y, fh=[1, 2, 3])
    y_pred = forecaster.predict()

    assert len(y_pred) == 3
    assert not y_pred.isna().any()
    assert np.all(np.isfinite(y_pred.to_numpy()))
