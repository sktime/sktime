# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for TabICLForecaster."""

import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from skbase.utils.dependencies import _check_soft_dependencies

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

_TABICL_VM = pytest.mark.skipif(
    not run_test_for_class(TabICLForecaster),
    reason="run test only if tabicl is installed and VM tests are enabled",
)


def _make_series(n=40, start="2020-01", freq="M", name="y"):
    """Create a deterministic pandas Series with a PeriodIndex."""
    idx = pd.period_range(start=start, periods=n, freq=freq)
    values = 100.0 + np.arange(n, dtype=float) * 1.5 + np.sin(np.arange(n) * 0.5)
    return pd.Series(values, index=idx, name=name)


def _small_forecaster(**kwargs):
    """Return a cheap CPU TabICLForecaster for integration tests."""
    params = {
        "n_estimators": 1,
        "batch_size": 1,
        "kv_cache": False,
        "device": "cpu",
        "random_state": 42,
        "window_length": 4,
    }
    params.update(kwargs)
    return TabICLForecaster(**params)


def test_soft_dependency_isolation_without_tabicl():
    """Module import and test params work without tabicl; fit raises cleanly."""
    assert len(TabICLForecaster.get_test_params()) >= 2
    assert TabICLForecaster.get_class_tag("python_dependencies") == "tabicl>=2.0.3"
    assert TabICLForecaster().device == "cpu"

    if not _check_soft_dependencies("tabicl>=2.0.3", severity="none"):
        y = _make_series(20)
        forecaster = TabICLForecaster(window_length=4)
        with pytest.raises(ModuleNotFoundError, match="tabicl"):
            forecaster.fit(y, fh=[1, 2])


def test_set_params_updates_dynamic_tags():
    """Changing reduction parameters updates the corresponding tags."""
    forecaster = TabICLForecaster(strategy="recursive", pooling="local")

    forecaster.set_params(strategy="direct")
    assert forecaster.get_tag("requires-fh-in-fit") is True

    forecaster.set_params(strategy="dirrec")
    assert forecaster.get_tag("capability:exogenous") is False

    forecaster.set_params(strategy="recursive", pooling="global")
    assert forecaster.get_tag("y_inner_mtype") == [
        "pd.DataFrame",
        "pd-multiindex",
        "pd_multiindex_hier",
    ]


@_TABICL_VM
@pytest.mark.parametrize("strategy", ["multioutput", "invalid"])
def test_invalid_strategy_raises(strategy):
    """Unsupported strategy values raise ValueError before delegate construction."""
    y = _make_series(25)
    forecaster = TabICLForecaster(strategy=strategy, window_length=4)
    with pytest.raises(ValueError, match=strategy):
        forecaster.fit(y, fh=[1, 2])


@_TABICL_VM
@pytest.mark.parametrize("pooling", ["panel", "invalid", None])
def test_invalid_pooling_raises(pooling):
    """Unsupported pooling values raise ValueError before delegate construction."""
    y = _make_series(25)
    forecaster = TabICLForecaster(
        strategy="recursive", pooling=pooling, window_length=4
    )
    with pytest.raises(ValueError, match="Invalid `pooling`"):
        forecaster.fit(y, fh=[1, 2])


@_TABICL_VM
def test_dirrec_with_global_pooling_raises():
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
    with pytest.raises(ValueError, match="pooling='global'"):
        forecaster.fit(y_hier, fh=[1, 2])


@_TABICL_VM
def test_direct_global_pooling_hierarchical_rejected():
    """Direct + global pooling is rejected before delegate construction."""
    y_hier = _make_hierarchical(
        hierarchy_levels=(2, 2),
        max_timepoints=20,
        min_timepoints=20,
        random_state=42,
    )
    forecaster = TabICLForecaster(
        strategy="direct",
        window_length=4,
        pooling="global",
    )
    with pytest.raises(ValueError, match="direct.*global"):
        forecaster.fit(y_hier, fh=[1, 2, 3])


@_TABICL_VM
def test_direct_strategy_requires_fh_in_fit():
    """Direct reduction requires fh during fit."""
    y = _make_series(25)
    forecaster = TabICLForecaster(strategy="direct", window_length=4)
    assert forecaster.get_tag("requires-fh-in-fit") is True
    with pytest.raises(ValueError):
        forecaster.fit(y)


@pytest.mark.skipif(
    not _check_soft_dependencies("tabicl>=2.0.3", severity="none"),
    reason="tabicl>=2.0.3 not installed",
)
def test_tabicl_delegate_construction_without_download():
    """_make_delegate constructs a cached TabICLRegressor without fitting."""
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


@_TABICL_VM
def test_tabicl_checkpoint_cache_and_fitted_state_isolation():
    """Immutable checkpoint weights are shared, fitted state is not."""
    from tabicl import TabICLRegressor

    from sktime.forecasting.tabicl import (
        _CachedTabICLWeights,
        _get_cached_tabicl_regressor_class,
        _tabicl_checkpoint_cache_key,
    )

    key = _tabicl_checkpoint_cache_key(
        None,
        allow_auto_download=True,
        checkpoint_version="tabicl-regressor-v2-20260212.ckpt",
    )
    first = _CachedTabICLWeights(
        key,
        model_path=None,
        allow_auto_download=True,
        checkpoint_version="tabicl-regressor-v2-20260212.ckpt",
    )
    same = _CachedTabICLWeights(
        key,
        model_path=None,
        allow_auto_download=True,
        checkpoint_version="tabicl-regressor-v2-20260212.ckpt",
    )
    assert first is same

    y = _make_series(20)
    X = y.to_frame().to_numpy()
    target = y.to_numpy()

    cached_regressor_class = _get_cached_tabicl_regressor_class(TabICLRegressor)
    first_regressor = cached_regressor_class(
        n_estimators=1,
        batch_size=1,
        kv_cache=True,
        device="cpu",
    )
    second_regressor = cached_regressor_class(
        n_estimators=1,
        batch_size=1,
        kv_cache=True,
        device="cpu",
    )

    first_regressor.fit(X, target)
    second_regressor.fit(X, target)

    assert first_regressor is not second_regressor
    assert first_regressor.model_ is not second_regressor.model_
    assert first_regressor.model_kv_cache_ is not second_regressor.model_kv_cache_


@_TABICL_VM
@pytest.mark.parametrize(
    "strategy,pooling",
    [
        ("recursive", "local"),
        ("direct", "local"),
        ("dirrec", "local"),
        ("recursive", "global"),
    ],
)
def test_tabicl_fit_predict_supported_reductions(strategy, pooling):
    """Real TabICL fit/predict works across supported reductions."""
    if pooling == "global":
        y = _make_hierarchical(
            hierarchy_levels=(2, 1),
            max_timepoints=20,
            min_timepoints=20,
            random_state=42,
        )
        fh = [1, 3]
    else:
        y = _make_series(30)
        fh = [1, 3, 5]

    forecaster = _small_forecaster(strategy=strategy, pooling=pooling)
    forecaster.fit(y, fh=fh)
    y_pred = forecaster.predict()

    if strategy == "direct":
        assert isinstance(forecaster.forecaster_, DirectTabularRegressionForecaster)
    elif strategy == "dirrec":
        assert isinstance(forecaster.forecaster_, DirRecTabularRegressionForecaster)
    else:
        assert isinstance(forecaster.forecaster_, RecursiveTabularRegressionForecaster)

    assert isinstance(y_pred, pd.DataFrame if pooling == "global" else pd.Series)
    if pooling == "global":
        expected_rows = y.index.get_level_values(0).nunique() * len(fh)
    else:
        expected_rows = len(fh)
        expected_idx = (
            ForecastingHorizon(fh, is_relative=True)
            .to_absolute(y.index[-1])
            .to_pandas()
        )
        pd.testing.assert_index_equal(y_pred.index, expected_idx)
    assert len(y_pred) == expected_rows
    assert np.isfinite(y_pred.to_numpy(dtype=float)).all()


@_TABICL_VM
@pytest.mark.parametrize("strategy", ["recursive", "direct"])
def test_exogenous_update_requires_matching_x(strategy):
    """Update must pass X if and only if fit used exogenous variables."""
    y = _make_series(35)
    X = pd.DataFrame({"exog1": np.linspace(0.0, 10.0, 35)}, index=y.index)

    fitted_with_x = _small_forecaster(strategy=strategy)
    fitted_with_x.fit(y.iloc[:28], X=X.iloc[:28], fh=[1, 2, 3])
    assert fitted_with_x._fit_with_exog_ is True
    delegate_cutoff_before = fitted_with_x.forecaster_.cutoff
    with pytest.raises(ValueError, match="must be provided"):
        fitted_with_x.update(y.iloc[28:32])
    pd.testing.assert_index_equal(
        fitted_with_x.forecaster_.cutoff,
        delegate_cutoff_before,
    )

    fitted_with_x.update(y.iloc[28:32], X=X.iloc[28:32], update_params=False)
    y_pred = fitted_with_x.predict(fh=[1, 2, 3], X=X.iloc[32:35])
    assert len(y_pred) == 3

    fitted_without_x = _small_forecaster(strategy=strategy)
    fitted_without_x.fit(y.iloc[:28], fh=[1, 2, 3])
    assert fitted_without_x._fit_with_exog_ is False
    delegate_cutoff_before = fitted_without_x.forecaster_.cutoff
    with pytest.raises(ValueError, match="must be omitted"):
        fitted_without_x.update(y.iloc[28:32], X=X.iloc[28:32])
    pd.testing.assert_index_equal(
        fitted_without_x.forecaster_.cutoff,
        delegate_cutoff_before,
    )
    fitted_without_x.update(y.iloc[28:32], update_params=False)
    assert fitted_without_x.cutoff.equals(pd.PeriodIndex([y.index[31]]))


@_TABICL_VM
def test_dirrec_with_exogenous_allows_update_without_x():
    """Dirrec ignores X, so update() without X succeeds after fit(y, X=X)."""
    y = _make_series(35)
    X = pd.DataFrame({"exog1": np.linspace(0.0, 10.0, 35)}, index=y.index)

    forecaster = _small_forecaster(strategy="dirrec")
    assert forecaster.get_tag("capability:exogenous") is False
    forecaster.fit(y.iloc[:28], X=X.iloc[:28], fh=[1, 2, 3])
    assert forecaster._fit_with_exog_ is False
    forecaster.update(y.iloc[28:32], update_params=False)
    assert forecaster.cutoff.equals(pd.PeriodIndex([y.index[31]]))


@_TABICL_VM
def test_tabicl_pickle_load_in_fresh_process(tmp_path):
    """A fitted forecaster with real TabICL can be restored in a fresh process."""
    y = load_airline().iloc[:24]
    forecaster = _small_forecaster(strategy="recursive")
    forecaster.fit(y, fh=[1, 2])

    pickle_path = tmp_path / "tabicl_forecaster.pkl"
    with pickle_path.open("wb") as file:
        pickle.dump(forecaster, file)

    script = """
import pickle
import sys
from sktime.forecasting.tabicl import TabICLForecaster

with open(sys.argv[1], "rb") as file:
    forecaster = pickle.load(file)
assert isinstance(forecaster, TabICLForecaster)
prediction = forecaster.predict(fh=[1, 2])
assert len(prediction) == 2
"""
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-c",
            script,
            str(pickle_path),
        ],
        cwd=str(Path(__file__).resolve().parents[3]),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        "Fresh-process TabICL deserialization failed.\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )


# Golden values from the official tabicl.TabICLRegressor, bypassing sktime.
# Isolated venv: Python 3.12.13, tabicl==2.2.1, torch==2.16.0+cpu.
# Checkpoint tabicl-regressor-v2-20260212.ckpt from jingang/TabICL.
# Input: load_airline()[:48], window_length=6, fh=[1, 2, 3],
# n_estimators=1, batch_size=1, device="cpu", random_state=42.
# Recursive windows are lag-6 features; direct windows match local
# make_reduction with windows_identical=True.
#
# import numpy as np
# from tabicl import TabICLRegressor
# y = AIRLINE[:48]  # load_airline() values, first 48 points
# def make():
#     return TabICLRegressor(
#         n_estimators=1, batch_size=1, kv_cache=False, device="cpu",
#         random_state=42, checkpoint_version="tabicl-regressor-v2-20260212.ckpt",
#     )
# Recursive: fit on lag-6 windows, then roll the last window forward.
# Direct: one TabICLRegressor per horizon step, windows with fh_max future targets.
_TABICL_GOLDEN_CASES = [
    pytest.param(
        "recursive",
        False,
        [202.3005828857422, 210.2882843017578, 220.34051513671875],
        id="recursive",
    ),
    pytest.param(
        "recursive",
        True,
        [202.30052185058594, 210.28823852539062, 220.34048461914062],
        id="recursive-kv",
    ),
    pytest.param(
        "direct",
        False,
        [202.785888671875, 200.89633178710938, 209.27928161621094],
        id="direct",
    ),
]


@_TABICL_VM
@pytest.mark.parametrize("strategy,kv_cache,expected", _TABICL_GOLDEN_CASES)
def test_tabicl_airline_predictions_match_upstream_reference(
    strategy, kv_cache, expected
):
    """TabICLForecaster matches independent TabICLRegressor reduction outputs."""
    y = load_airline().iloc[:48]
    forecaster = TabICLForecaster(
        n_estimators=1,
        batch_size=1,
        kv_cache=kv_cache,
        device="cpu",
        random_state=42,
        strategy=strategy,
        window_length=6,
    )
    y_pred = forecaster.fit(y, fh=[1, 2, 3]).predict()
    np.testing.assert_allclose(
        y_pred.to_numpy(),
        np.asarray(expected, dtype=float),
        rtol=1e-5,
        atol=1e-4,
    )
