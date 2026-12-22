#!/usr/bin/env python3 -u

__author__ = ["fkiraly"]
__all__ = []

import numpy as np
import pandas as pd
import pytest

from sktime.forecasting.naive import NaiveForecaster
from sktime.registry import get_base_class_lookup, get_obj_scitype_list
from sktime.utils._testing.scenarios import TestScenario
from sktime.utils._testing.scenarios_forecasting import (
    ForecasterFitPredictUnivariateNoX,
)
from sktime.utils._testing.scenarios_getter import retrieve_scenarios
from sktime.utils.deep_equals import deep_equals


@pytest.fixture(params=get_obj_scitype_list())
def estimator_class(request):
    lookup = get_base_class_lookup()
    return lookup[request.param]


def test_get_scenarios_for_class(estimator_class):
    """Test retrieval of scenarios by class."""
    scenarios = retrieve_scenarios(obj=estimator_class)

    assert isinstance(scenarios, list), "return of retrieve_scenarios is not a list"
    assert np.all(isinstance(x, TestScenario) for x in scenarios), (
        "return of retrieve_scenarios is not a list of scenarios"
    )

    # todo: remove once fully refactored to scenarios
    # assert len(scenarios) > 0


@pytest.mark.parametrize("scitype_string", get_obj_scitype_list())
def test_get_scenarios_for_string(scitype_string):
    """Test retrieval of scenarios by string."""
    scenarios = retrieve_scenarios(obj=scitype_string)

    assert isinstance(scenarios, list), "return of retrieve_scenarios is not a list"
    assert np.all(isinstance(x, TestScenario) for x in scenarios), (
        "return of retrieve_scenarios is not a list of scenarios"
    )

    # todo: remove once fully refactored to scenarios
    # assert len(scenarios) > 0


def test_get_scenarios_errors():
    """Test that errors are raised for bad input args."""
    with pytest.raises(TypeError):
        retrieve_scenarios()

    with pytest.raises(TypeError):
        retrieve_scenarios(obj=1)

    with pytest.raises(ValueError):
        retrieve_scenarios(obj=["forecaster", "foo"])


def test_get_scenarios_for_list():
    """Test retrieval of scenarios by list of strings."""
    scenarios = retrieve_scenarios(obj=["forecaster", "classifier"])
    expected = retrieve_scenarios("forecaster") + retrieve_scenarios("classifier")
    assert [type(x) for x in scenarios] == [type(x) for x in expected]


SIZED_SCITYPES = ["forecaster", "transformer", "classifier", "regressor"]


@pytest.mark.parametrize("m", [24, 25])
@pytest.mark.parametrize("scitype_string", SIZED_SCITYPES)
def test_scenario_sizes(scitype_string, m):
    """Test that sizes are respected in the generated data."""
    n = 60
    scenarios = retrieve_scenarios(scitype_string, n_timepoints=n, n_instances=m)
    for scenario in scenarios:
        data = scenario.get_args("fit")
        data = data["y"] if scitype_string == "forecaster" else data["X"]
        if scenario.n_instances is None:
            assert len(data) == n
        elif isinstance(data, np.ndarray):
            assert data.shape == (m, 1, n)
        elif isinstance(data.index, pd.MultiIndex):
            sizes = data.groupby(level=list(range(data.index.nlevels - 1))).size()
            assert len(sizes) == m
            assert n / 2 < sizes.max() <= n
        else:
            assert len(data) == m
            assert len(data.iloc[0, 0]) == n


@pytest.mark.parametrize("scitype_string", SIZED_SCITYPES)
def test_scenario_reproducible(scitype_string):
    """Test that scenarios generate the same data every time."""
    for scenario in retrieve_scenarios(scitype_string):
        assert deep_equals(scenario.args, scenario.args), type(scenario).__name__


def test_scenario_size_not_supported():
    """Test that only retrieval ignores sizes that a scenario does not support."""
    assert len(retrieve_scenarios(NaiveForecaster, n_instances=5)) > 0
    with pytest.raises(ValueError, match="n_instances"):
        ForecasterFitPredictUnivariateNoX(n_instances=5)
