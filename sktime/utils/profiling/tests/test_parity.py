"""Tests for parity checks."""

import numpy as np
import pandas as pd
import pytest

from sktime.forecasting.naive import NaiveForecaster
from sktime.tests.test_switch import run_test_module_changed
from sktime.utils._testing.hierarchical import _make_hierarchical
from sktime.utils._testing.scenarios import TestScenario
from sktime.utils.dependencies import _check_soft_dependencies
from sktime.utils.profiling import check_parity, compare_outputs

pytestmark = pytest.mark.skipif(
    not run_test_module_changed("sktime.utils.profiling"),
    reason="run only if profiling module has changed",
)


SERIES = ["ForecasterFitPredictUnivariateNoXEarlyFh"]


def _df(values=(1.0, 2.0, np.nan), **kwargs):
    return pd.DataFrame({"a": list(values)}, **kwargs)


def _nested(values):
    return pd.DataFrame({"a": [pd.Series(x) for x in values]})


OUTPUTS = [
    _df(),
    _df()["a"],
    _df(["x", "y", None]),
    _df([1, "x", None]),
    _df(pd.Categorical(["x", "y"])),
    _df(pd.date_range("2000", periods=2)),
    _df([True, False]),
    _df(pd.array([1, None], dtype="Int64")),
    _df([np.inf, -np.inf]),
    _df([1 + 1j, 2.0]),
    _df([]),
    _nested([[1.0, 2.0], [3.0]]),
    _make_hierarchical(),
    [_df(), _df([1.0])],
    np.arange(3),
    np.array(["x", "y"]),
    np.zeros((2, 3, 4)),
    1.5,
]


@pytest.mark.parametrize("output", OUTPUTS, ids=lambda x: type(x).__name__)
def test_compare_outputs_equal(output):
    """Test that all supported types of output are equal to themselves."""
    from copy import deepcopy

    res = compare_outputs(output, deepcopy(output), exact=True)
    assert res["equal"], res["message"]
    assert res["max_abs_diff"] == 0


DIFFERENT_VALUES = [
    (_df([1.0, 2.0]), _df([1.0, 2.5]), 0.5),
    (_df([1, 2]), _df([1, 4]), 2),
    (_df([True, False]), _df([True, True]), 1),
    (_df([1.0, np.nan]), _df([1.0, 2.0]), np.inf),
    (_df([1.0, np.inf]), _df([1.0, -np.inf]), np.inf),
    (_df(["x", "y"]), _df(["x", "z"]), np.nan),
    (_df(["x", None]), _df(["x", "z"]), np.nan),
    (_df([1.0, 2.0]), _df([1.0]), np.nan),
    (_nested([[1.0], [2.0]]), _nested([[1.0], [3.0]]), 1),
    (np.zeros((2, 3)), np.ones((2, 3)), 1),
]


@pytest.mark.parametrize("reference, candidate, diff", DIFFERENT_VALUES)
def test_compare_outputs_different_values(reference, candidate, diff):
    """Test that differing values are found, regardless of the other checks."""
    res = compare_outputs(reference, candidate, check_type=False, check_index=False)
    assert not res["equal"]
    assert not res["close"]
    assert not res["exact"]
    assert res["message"] != ""
    np.testing.assert_equal(res["max_abs_diff"], diff)


def test_compare_outputs_tolerance():
    """Test tolerances, and that exact overrides them."""
    reference, candidate = _df([100.0]), _df([100.0 + 1e-6])

    assert not compare_outputs(reference, candidate)["equal"]
    assert compare_outputs(reference, candidate, atol=1e-5)["equal"]
    assert compare_outputs(reference, candidate, rtol=1e-7)["equal"]

    res = compare_outputs(reference, candidate, atol=1e-5, exact=True)
    assert not res["equal"]
    assert res["close"]
    assert res["max_abs_diff"] == pytest.approx(1e-6, rel=1e-3)


@pytest.mark.parametrize(
    "candidate",
    [
        _df(index=[1, 2, 3]),
        _df(index=pd.RangeIndex(3, name="time")),
        _df().rename(columns={"a": "b"}),
    ],
)
def test_compare_outputs_index(candidate):
    """Test that differences in index, index name and columns are found."""
    res = compare_outputs(_df(), candidate)
    assert not res["equal"]
    assert not res["same_index"]
    assert res["close"]
    assert compare_outputs(_df(), candidate, check_index=False)["equal"]


@pytest.mark.parametrize("candidate", [_df()["a"], _df().astype("float32")])
def test_compare_outputs_type(candidate):
    """Test that differences in container type and dtype are found."""
    res = compare_outputs(_df(), candidate)
    assert not res["equal"]
    assert not res["same_type"]
    assert res["close"]
    assert compare_outputs(_df(), candidate, check_type=False)["equal"]


def test_compare_outputs_unsupported():
    """Test that unsupported outputs raise instead of passing."""
    with pytest.raises(TypeError, match="not supported"):
        compare_outputs(None, None)


@pytest.mark.skipif(
    not _check_soft_dependencies(["polars", "pyarrow"], severity="none"),
    reason="requires polars",
)
@pytest.mark.parametrize("min_timepoints", [2, 5])
def test_compare_outputs_polars(min_timepoints):
    """Test comparison of polars with pandas, also if freq cannot be inferred."""
    from sktime.datatypes import convert_to

    df = _make_hierarchical(
        hierarchy_levels=(2,),
        min_timepoints=min_timepoints,
        max_timepoints=min_timepoints,
    )
    df_polars = convert_to(df, "polars_panel")
    assert compare_outputs(df, df_polars, check_type=False)["equal"]
    assert not compare_outputs(df, df_polars)["equal"]
    assert not compare_outputs(df + 1, df_polars, check_type=False)["equal"]


def _last_value_forecast(y, fh):
    last = y.groupby(level=0).last()
    cutoff = y.index.get_level_values(-1).max()
    time = cutoff + pd.to_timedelta(fh, unit="D")
    index = pd.MultiIndex.from_product([last.index, time], names=y.index.names)
    return last.loc[index.get_level_values(0)].set_axis(index)


def test_check_parity_function():
    """Test comparison of an estimator with a function."""
    y = _make_hierarchical(hierarchy_levels=(10,), random_state=0)
    scenario = TestScenario(
        {"fit": {"y": y, "fh": [1, 2, 3]}, "predict": {}}, ["fit", "predict"]
    )
    args = NaiveForecaster(), _last_value_forecast, [scenario]
    res = check_parity(*args, raise_exceptions=True)

    assert len(res) == 1
    assert res["parity"][0] == "equal"
    assert res["speedup"][0] > 1


def test_check_parity_function_ambiguous_argument():
    """Test that a function is not called if arguments differ between methods."""
    scenarios = ["ForecasterFitPredictUnivariateWithX"]
    res = check_parity(NaiveForecaster(), _last_value_forecast, scenarios)
    assert res["parity"].tolist() == ["candidate error"]
    assert "X in predict differs" in res["message"][0]


def test_check_parity_old_and_new_class():
    """Test comparison of PAAlegacy and PAA, which are equal only up to tolerance."""
    from sktime.transformations.dictionary_based import PAAlegacy
    from sktime.transformations.paa import PAA

    X = np.random.default_rng(1).normal(size=(5, 1, 100))
    scenario = TestScenario(
        {"fit": {"X": X}, "transform": {"X": X}}, ["fit", "transform"]
    )
    args = PAAlegacy(num_intervals=8), PAA(frames=8), [scenario]
    res = check_parity(*args)
    assert res["parity"].tolist() == ["equal"]
    assert 0 < res["max_abs_diff"][0] < 1e-14
    assert check_parity(*args, exact=True)["parity"].tolist() == ["different"]


def test_check_parity_failures():
    """Test that differing outputs and errors are reported, or raised."""

    class _Broken(NaiveForecaster):
        def _predict(self, fh, X):
            raise RuntimeError("broken")

    last, mean = NaiveForecaster("last"), NaiveForecaster("mean")

    for reference, candidate, parity in [
        (last, mean, "different"),
        (last, _Broken(), "candidate error"),
        (_Broken(), last, "reference error"),
        (_Broken(), _Broken(), "both error"),
    ]:
        res = check_parity(reference, candidate, SERIES)
        assert res["parity"].tolist() == [parity]
        assert res["message"][0] != ""
        with pytest.raises(AssertionError, match=parity):
            check_parity(reference, candidate, SERIES, raise_exceptions=True)


def test_check_parity_random():
    """Test handling of estimators with and without control of randomness."""
    from sklearn.ensemble import RandomForestRegressor

    from sktime.forecasting.compose import make_reduction

    est = make_reduction(RandomForestRegressor(n_estimators=2), window_length=3)
    assert check_parity(est, est, SERIES)["parity"].tolist() == ["equal"]

    class _Stochastic(NaiveForecaster):
        _tags = {"property:randomness": "stochastic"}

    res = check_parity(_Stochastic(), NaiveForecaster(), SERIES)
    assert res["parity"].tolist() == ["skipped"]
