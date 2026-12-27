"""Tests for measurement."""

import time

import pandas as pd
import pytest

from sktime.forecasting.naive import NaiveForecaster
from sktime.tests.test_switch import run_test_module_changed
from sktime.utils._testing.scenarios import TestScenario
from sktime.utils._testing.scenarios_forecasting import ForecasterFitPredictPanelSimple
from sktime.utils._testing.series import _make_series
from sktime.utils.profiling import measure
from sktime.utils.profiling._measure import COUNTERS, _prepare

pytestmark = pytest.mark.skipif(
    not run_test_module_changed("sktime.utils.profiling"),
    reason="run only if profiling module has changed",
)


SERIES = "ForecasterFitPredictUnivariateNoXEarlyFh"


class _SlowForecaster(NaiveForecaster):
    def _predict(self, fh=None, X=None):
        time.sleep(0.05)
        self._block = bytearray(5 * 2**20)
        return super()._predict(fh, X)


@pytest.mark.parametrize(
    "estimator, methods",
    [
        ("sktime.forecasting.naive.NaiveForecaster", ["fit", "predict"]),
        (
            "sktime.transformations.series.exponent.ExponentTransformer",
            ["fit", "transform"],
        ),
        (
            "sktime.classification.dummy.DummyClassifier",
            ["fit", "predict", "predict_proba"],
        ),
        ("sktime.regression.dummy.DummyRegressor", ["fit", "predict"]),
    ],
)
def test_measure_scitypes(estimator, methods):
    """Test that default scenarios run for different scitypes."""
    from importlib import import_module

    module, name = estimator.rsplit(".", 1)
    results = measure(getattr(import_module(module), name), repeats=2)

    assert results["error"].isna().all()
    assert set(results["method"]) == set(methods)
    assert (results[["wall_min", "cpu_median", "calls_total"]] > 0).all(axis=None)
    assert (results["wall_min"] <= results["wall_median"]).all()
    assert results.attrs["environment"]["pandas"] == pd.__version__


def test_measure_attributes_cost_to_method():
    """Test that time and memory are measured in the method that causes them."""
    results = measure(_SlowForecaster(), [SERIES], repeats=2, counters=False)
    results = results.set_index("method")

    assert results.loc["predict", "wall_min"] >= 0.05
    assert results.loc["predict", "cpu_min"] < results.loc["predict", "wall_min"]
    assert results.loc["predict", "peak_mb"] >= 5
    assert results.loc["fit", "peak_mb"] < 1
    assert "calls_total" not in results.columns


def test_counters_reproducible():
    """Test that call counts are the same in repeated runs, and scale with data."""
    scenarios = {n: ForecasterFitPredictPanelSimple(n_instances=n) for n in [10, 100]}
    first, second = (measure(NaiveForecaster(), scenarios, repeats=1) for _ in "ab")
    pd.testing.assert_frame_equal(first[COUNTERS], second[COUNTERS])

    clones = first[first["method"] == "fit"].set_index("scenario")["clone"]
    assert clones.to_dict() == {10: 10, 100: 100}


def test_measure_reports_errors():
    """Test that a failing scenario does not prevent measuring the others."""
    failing = TestScenario({"fit": {"y": "not a series"}}, ["fit"])
    scenarios = {"failing": failing, "series": SERIES}
    results = measure(NaiveForecaster(), scenarios, repeats=1)

    assert results["scenario"].tolist() == ["failing", "series", "series"]
    assert "TypeError" in results["error"][0]
    assert results["error"][1:].isna().all()


def test_prepare_sets_nested_random_state():
    """Test that all random_state parameters are fixed, without changing the input."""
    from sklearn.ensemble import RandomForestRegressor

    from sktime.forecasting.compose import make_reduction

    est = make_reduction(RandomForestRegressor(), window_length=3)
    seeds = [_prepare(est).get_params()["estimator__random_state"] for _ in range(2)]
    assert seeds[0] is not None and seeds[0] == seeds[1]
    assert est.get_params()["estimator__random_state"] is None


def test_scenarios_by_name():
    """Test that named scenarios run even if they are not applicable by tags."""
    name = "ForecasterFitPredictPanelSimple"
    assert name not in measure(NaiveForecaster(), repeats=1)["scenario"].tolist()

    results = measure(NaiveForecaster(), [name], repeats=1)
    assert results["scenario"].tolist() == [name, name]
    assert results["error"].isna().all()


def test_sizes():
    """Test that sizes are passed to named scenarios, and raise if not supported."""
    name = "ForecasterFitPredictPanelSimple"
    results = measure(NaiveForecaster(), [name], n_instances=8, repeats=1)
    assert results["clone"][0] == 8

    with pytest.raises(ValueError, match="supports n_instances"):
        measure(NaiveForecaster(), [SERIES], n_instances=8)


def test_repeated_method():
    """Test that repeated calls of a method have separate results."""
    args = {"fit": {"y": _make_series(), "fh": [1]}, "predict": {}}
    scenario = TestScenario(args, ["fit", "predict", "predict"])
    results = measure(NaiveForecaster(), [scenario], repeats=1)
    assert results["method"].tolist() == ["fit", "predict", "predict_2"]


@pytest.mark.parametrize(
    "scenarios, match",
    [
        (["NoScenario"], "Unknown scenarios"),
        ([ForecasterFitPredictPanelSimple(n_instances=n) for n in [2, 3]], "unique"),
        ([TestScenario({"fit": {}})], "default_method_sequence"),
    ],
)
def test_invalid_scenarios(scenarios, match):
    """Test that invalid scenarios raise informative errors."""
    with pytest.raises(ValueError, match=match):
        measure(NaiveForecaster(), scenarios)
