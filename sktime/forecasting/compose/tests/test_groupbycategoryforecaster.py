import itertools

import numpy as np
import pandas as pd
import pytest

from sktime.forecasting.base import BaseForecaster
from sktime.forecasting.compose import GroupbyCategoryForecaster
from sktime.forecasting.naive import NaiveForecaster


def _PredefinedCategory():
    """Test fixture transformer class."""
    from sktime.transformations.base import BaseTransformer

    class PredefinedCategory(BaseTransformer):
        _tags = {
            "scitype:transform-input": "Panel",
            "scitype:transform-output": "Panel",
        }

        def __init__(self, transform_output):
            self.transform_output = transform_output
            super().__init__()

        def fit(self, X, y=None):
            return self

        def transform(self, X, y=None):
            return self.transform_output

    return PredefinedCategory


@pytest.fixture
def timeseries_index():
    series_ids = [
        ("A", "A1"),
        ("A", "A2"),
        ("B", "B1"),
        ("B", "B2"),
        ("C", "C1"),
        ("C", "C2"),
    ]
    dates = pd.date_range(start="2020-01-01", periods=10, freq="D")

    multiindex_tuples = [(*a, b) for a, b in itertools.product(series_ids, dates)]

    return pd.MultiIndex.from_tuples(
        multiindex_tuples, names=["level0", "level1", "dates"]
    )


@pytest.fixture
def categories(timeseries_index):
    unique_series = timeseries_index.droplevel(-1).unique()

    categories = pd.DataFrame(
        index=unique_series,
        data={"category": np.arange(len(unique_series)) % 2},
    )
    categories.loc[("C", "C1"), "category"] = 3
    return categories


@pytest.fixture
def timeseries(timeseries_index):
    return pd.DataFrame(
        index=timeseries_index,
        data={"target": np.arange(len(timeseries_index))},
    )


def test_predefined_output(timeseries):
    transform_output = pd.Series(["A"])
    transformer = _PredefinedCategory()(transform_output=transform_output)

    # Should completely ignore the input and return the predefined output
    output = transformer.fit_transform(X=timeseries)

    assert output.equals(transform_output)


def test_predefined_output_groupby(timeseries, categories):
    """Test if the correct forecasters are fitted for each category"""
    categorizer = _PredefinedCategory()(transform_output=categories)
    forecaster = GroupbyCategoryForecaster(
        forecasters={
            0: NaiveForecaster(strategy="mean"),
            1: NaiveForecaster(strategy="drift"),
        },
        transformer=categorizer,
        fallback_forecaster=NaiveForecaster(strategy="last"),
    )

    forecaster.fit(timeseries)
    fitted_params = forecaster.get_fitted_params()
    forecasters = fitted_params["forecasters"]
    assert len(forecasters) == 3
    assert forecasters[0].strategy == "mean"
    assert forecasters[1].strategy == "drift"
    assert forecasters[3].strategy == "last"


def test_series_without_panel_level():
    from sktime.datasets import load_airline
    from sktime.transformations.adi_cv import ADICVTransformer

    y = load_airline()
    X = pd.DataFrame(0, index=pd.date_range("2020-01-01", periods=10), columns=["B"])

    forecaster = GroupbyCategoryForecaster(
        forecasters={
            0: NaiveForecaster(strategy="mean"),
            1: NaiveForecaster(strategy="drift"),
        },
        transformer=ADICVTransformer(features=["class"]),
        fallback_forecaster=NaiveForecaster(strategy="last"),
    )

    forecaster.fit(y, X)
    y_pred = forecaster.predict(X=X, fh=3)

    assert y_pred.index.nlevels == 1


@pytest.mark.parametrize(
    "forecasters",
    [
        {0: NaiveForecaster(strategy="mean"), 1: NaiveForecaster(strategy="drift")},
        {"smooth": NaiveForecaster(strategy="mean")},
        {1: NaiveForecaster(strategy="mean"), "1": NaiveForecaster(strategy="drift")},
    ],
)
def test_get_params_str_step_names(forecasters):
    """Category forecasters are exposed as steps with unique str names."""
    forecaster = GroupbyCategoryForecaster(forecasters=forecasters)
    params = forecaster.get_params()

    # all parameter names are str, also for non-str categories
    assert all(isinstance(name, str) for name in params)

    # one step per category forecaster, the str name of the category is used
    step_names = [
        name for name, value in params.items() if isinstance(value, BaseForecaster)
    ]
    assert len(step_names) == len(forecasters)

    # deep parameters of the category forecasters are reachable via the step name
    for name in step_names:
        assert f"{name}__strategy" in params


def test_set_params_deep_parameters():
    """Deep parameters of category forecasters can be set via set_params."""
    forecaster = GroupbyCategoryForecaster(
        forecasters={
            0: NaiveForecaster(strategy="mean"),
            1: NaiveForecaster(strategy="drift"),
        }
    )

    # setting a deep parameter via the step name
    forecaster.set_params(**{"0__strategy": "drift"})
    assert forecaster.forecasters[0].strategy == "drift"

    # setting a deep parameter via the forecasters parameter
    forecaster.set_params(**{"forecasters__1__strategy": "last"})
    assert forecaster.forecasters[1].strategy == "last"

    # replacing a category forecaster
    replacement = NaiveForecaster(strategy="mean")
    forecaster.set_params(**{"1": replacement})
    assert forecaster.forecasters[1] is replacement

    # replacing the entire forecasters dict
    new_forecasters = {2: NaiveForecaster(strategy="mean")}
    forecaster.set_params(forecasters=new_forecasters)
    assert list(forecaster.forecasters) == [2]


@pytest.mark.parametrize(
    "category", ["forecasters", "transformer", "fallback_forecaster"]
)
def test_category_named_like_constructor_parameter(category):
    """A category named like a constructor parameter does not shadow it."""
    category_forecaster = NaiveForecaster(strategy="mean")
    forecaster = GroupbyCategoryForecaster(
        forecasters={category: category_forecaster, "other": NaiveForecaster()}
    )
    params = forecaster.get_params()

    # the constructor parameters keep their own values in get_params
    assert params["forecasters"] is forecaster.forecasters
    assert params["transformer"] is forecaster.transformer
    assert params["fallback_forecaster"] is forecaster.fallback_forecaster

    # the category forecaster is exposed under a step name of its own
    step_names = [
        name
        for name, value in params.items()
        if isinstance(value, BaseForecaster) and value is category_forecaster
    ]
    assert len(step_names) == 1
    step_name = step_names[0]
    assert step_name != category
    assert f"{step_name}__strategy" in params

    # deep parameters of the category forecaster can be set via the step name
    forecaster.set_params(**{f"{step_name}__strategy": "drift"})
    assert forecaster.forecasters[category].strategy == "drift"

    # the whole forecasters dict is replaced, not only the category forecaster
    replacement = NaiveForecaster(strategy="last")
    forecaster.set_params(forecasters={category: replacement})
    assert list(forecaster.forecasters) == [category]
    assert forecaster.forecasters[category] is replacement


def test_get_fitted_params(timeseries, categories):
    """get_fitted_params returns str keys and only fitted category forecasters."""
    categorizer = _PredefinedCategory()(transform_output=categories)
    forecaster = GroupbyCategoryForecaster(
        forecasters={
            0: NaiveForecaster(strategy="mean"),
            1: NaiveForecaster(strategy="drift"),
            2: NaiveForecaster(strategy="mean"),
        },
        transformer=categorizer,
        fallback_forecaster=NaiveForecaster(strategy="last"),
    )
    forecaster.fit(timeseries)
    fitted_params = forecaster.get_fitted_params()

    # all fitted parameter names are str
    assert all(isinstance(name, str) for name in fitted_params)

    # fitted category forecasters are accessible via their step name
    assert fitted_params["0"].strategy == "mean"
    assert fitted_params["1"].strategy == "drift"

    # the fallback forecaster is fitted to the category without a forecaster
    assert fitted_params["3"].strategy == "last"

    # a category without data is not fitted, and is not reported
    assert "2" not in fitted_params


def test_step_names_do_not_depend_on_insertion_order():
    """Step names for colliding categories are assigned deterministically."""
    first = GroupbyCategoryForecaster(
        forecasters={
            1: NaiveForecaster(strategy="mean"),
            "1": NaiveForecaster(strategy="drift"),
        }
    )
    second = GroupbyCategoryForecaster(
        forecasters={
            "1": NaiveForecaster(strategy="drift"),
            1: NaiveForecaster(strategy="mean"),
        }
    )

    def name_to_strategy(forecaster):
        params = forecaster.get_params()
        return {name: params[name].strategy for name in ("1", "1_1") if name in params}

    # the int category keeps the plain name in both insertion orders
    assert name_to_strategy(first) == {"1": "mean", "1_1": "drift"}
    assert name_to_strategy(second) == {"1": "mean", "1_1": "drift"}


def test_set_params_replaces_mapping_before_named_update():
    """A named-step update in the same call as the mapping applies to the kept one."""
    forecaster = GroupbyCategoryForecaster(
        forecasters={"smooth": NaiveForecaster(strategy="last")}
    )

    forecaster.set_params(
        forecasters={"smooth": NaiveForecaster(strategy="last")},
        smooth__strategy="mean",
    )

    assert forecaster.forecasters["smooth"].strategy == "mean"


def test_set_params_without_arguments_keeps_fitted_state():
    """set_params with no parameters leaves a fitted compositor fitted."""
    from sktime.datasets import load_airline

    forecaster = GroupbyCategoryForecaster(
        forecasters={"smooth": NaiveForecaster()},
        fallback_forecaster=NaiveForecaster(),
    )
    forecaster.fit(load_airline(), fh=[1, 2])
    assert forecaster.is_fitted

    forecaster.set_params()

    assert forecaster.is_fitted
    assert len(forecaster.predict()) == 2
