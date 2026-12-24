# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Test label alignment when forecasting individual groups and variables."""

__author__ = ["JohnsonLiu-2035"]

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from sktime.forecasting.compose import YfromX
from sktime.forecasting.naive import NaiveForecaster
from sktime.tests.test_switch import run_test_module_changed

pytestmark = pytest.mark.skipif(
    not run_test_module_changed("sktime.forecasting.base"),
    reason="run only if the forecasting base module has changed",
)


def _targets():
    """Return two targets with distinct levels in two groups."""
    index = pd.MultiIndex.from_product([["a", "b"], range(3)], names=["group", "time"])
    return pd.DataFrame(
        {"x": [1.0, 3, 5, 100, 104, 108], "v": [11.0, 13, 15, 50, 54, 58]},
        index=index,
    )


@pytest.mark.parametrize("method", ["update", "update_predict_single"])
@pytest.mark.parametrize("reorder", ["rows", "columns", "both"])
@pytest.mark.parametrize("update_params", [True, False])
def test_update_by_label(method, reorder, update_params):
    """An update in a different order must reach the matching fitted models."""
    y = _targets()
    train = y.iloc[[0, 1, 3, 4]]
    new = y.iloc[[5, 2]] if reorder != "columns" else y.iloc[[2, 5]]
    if reorder != "rows":
        new = new[["v", "x"]]
    model = NaiveForecaster(strategy="mean", window_length=2).fit(train, fh=[1, 3])
    result = getattr(model, method)(new, update_params=update_params)
    if method == "update":
        result = model.predict()
    index = pd.MultiIndex.from_product([["a", "b"], [3, 5]], names=y.index.names)
    expected = pd.DataFrame(
        {"x": [4.0, 4.0, 106.0, 106.0], "v": [14.0, 14.0, 56.0, 56.0]},
        index=index,
    )
    pd.testing.assert_frame_equal(result, expected)
    pd.testing.assert_frame_equal(model.predict(), expected)


@pytest.mark.parametrize("reverse_fit, reverse_predict", [(True, False), (False, True)])
@pytest.mark.parametrize(
    "hierarchy, pooling", [(False, "local"), (True, "local"), (True, "panel")]
)
def test_predictor_order(reverse_fit, reverse_predict, hierarchy, pooling):
    """Supply predictors for each target group regardless of their block order."""
    levels = [["a", "b"]]
    if hierarchy:
        levels = [["north", "south"], ["site"]]
    index = pd.MultiIndex.from_product(levels + [range(3)])
    future = pd.MultiIndex.from_product(levels + [[3, 4]])
    X = pd.DataFrame({"price": [1, 2, 3, 10, 13, 16]}, index=index)
    y = pd.DataFrame({"sales": [5, 7, 9, 41, 53, 65]}, index=index)
    X_pred = pd.DataFrame({"price": [4, 5, 19, 22]}, index=future)
    if reverse_fit:
        X = X.reindex(index.set_levels(levels[0][::-1], level=0))
    if reverse_predict:
        X_pred = X_pred.reindex(future.set_levels(levels[0][::-1], level=0))
    model = YfromX(LinearRegression(), pooling=pooling).fit(y, X=X)
    actual = model.predict(fh=[1, 2], X=X_pred)
    # The two series follow sales = 2 * price + 3 and sales = 4 * price + 1.
    expected = pd.DataFrame({"sales": [11.0, 13, 77, 89]}, index=future)
    pd.testing.assert_frame_equal(actual, expected)


def test_additional_predictor_group():
    """Ignore unrelated predictor groups without truncating a target group."""
    y = _targets()[["x"]]
    model = YfromX(LinearRegression()).fit(y, X=y.rename(columns={"x": "price"}))
    index = pd.MultiIndex.from_product([["other", "b", "a"], [3]], names=y.index.names)
    X = pd.DataFrame({"price": [500.0, 112, 7]}, index=index)
    actual = model.predict(fh=1, X=X)
    expected = pd.DataFrame({"x": [7.0, 112]}, index=index[[2, 1]])
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize("axis", ["instance", "column"])
@pytest.mark.parametrize("method", ["update", "update_predict_single"])
def test_invalid_update_labels(axis, method):
    """Reject unrelated labels before advancing the cutoff or changing memory."""
    y = _targets()
    train = y.iloc[[0, 1, 3, 4]]
    new = y.iloc[[2, 5]]
    if axis == "instance":
        new = new.rename(index={"b": "other"}, level=0)
    else:
        new = new.rename(columns={"v": "other"})
    model = NaiveForecaster().set_config(remember_data=True).fit(train, fh=1)
    before = model.predict()
    with pytest.raises(ValueError, match=axis):
        getattr(model, method)(new)
    pd.testing.assert_frame_equal(model.predict(), before)
    pd.testing.assert_frame_equal(model._y, train)


@pytest.mark.parametrize("stage", ["fit", "predict"])
def test_missing_predictor_group(stage):
    """Fail before a shorter or mismatched predictor iterator reaches the models."""
    y = _targets()[["x"]]
    X = y.rename(columns={"x": "price"})
    missing = X.rename(index={"b": "other"}, level=0)
    model = YfromX(LinearRegression())
    if stage == "fit":
        with pytest.raises(ValueError, match="X.*instance"):
            model.fit(y, X=missing)
    else:
        model.fit(y, X=X)
        with pytest.raises(ValueError, match="X.*instance"):
            model.predict(fh=1, X=missing.rename(index={2: 3}, level=-1))


def test_unlabelled_predictors():
    """NumPy panels supply positions, even when target keys are integers."""
    y = _targets()[["x"]].rename(index={"a": 1, "b": 0}, level=0)
    X = y.to_numpy().reshape(2, 1, 3)
    model = YfromX(LinearRegression()).fit(y, X=X)
    future = np.concatenate([X, np.array([[[7.0]], [[112.0]]])], axis=2)
    pred = model.predict(fh=1, X=future)
    np.testing.assert_allclose(pred["x"], [7.0, 112.0])


@pytest.mark.parametrize("reverse_y", [True, False])
def test_separate_update_orders(reverse_y):
    """Place training and update predictors in the matching child histories."""
    y = _targets()[["x"]]
    X = y.rename(columns={"x": "price"}) * 2
    model = YfromX(LinearRegression()).set_config(remember_data=True)
    model.fit(y.iloc[[0, 1, 3, 4]], X=X.iloc[[3, 4, 0, 1]])
    rows = [5, 2] if reverse_y else [2, 5]
    model.update(y.iloc[rows], X=X.iloc[rows[::-1]])
    for group in ["a", "b"]:
        child = model.forecasters_.loc[group].iloc[0]
        pd.testing.assert_frame_equal(child._X, X.loc[group])
        pd.testing.assert_frame_equal(child._y, y.loc[group])


def test_forecast_intervals_after_column_update():
    """Univariate models keep the right interval scale and variable name."""
    y = _targets().xs("a").copy()
    y["v"] = [20.0, 31.0, 45.0]
    model = NaiveForecaster().fit(y.iloc[:2], fh=[1, 2])
    model.update(y.iloc[2:, ::-1])
    actual = model.predict_interval(coverage=[0.8])
    for column in y.columns:
        local = NaiveForecaster().fit(y[column].iloc[:2], fh=[1, 2])
        local.update(y[column].iloc[2:])
        expected = local.predict_interval(coverage=[0.8]).rename_axis(y.index.name)
        pd.testing.assert_frame_equal(actual[column], expected[column])


@pytest.mark.parametrize("panel", [True, False])
def test_labeled_update_after_array_fit(panel):
    """Use positional matches and retain the names from a first labeled update."""
    y = _targets()
    if panel:
        train = y.iloc[[0, 1, 3, 4]].to_numpy().reshape(2, 2, 2).transpose(0, 2, 1)
        new = y.iloc[[2, 5]]
        expected = new.rename(index={2: 3}, level=-1)
    else:
        train = y.iloc[:2].to_numpy()
        new = y.loc["a"].iloc[2:]
        expected = new.rename(index={2: 3})
    model = NaiveForecaster().fit(train, fh=1)
    model.update(new)
    pd.testing.assert_frame_equal(model.predict(), expected)


@pytest.mark.parametrize("panel", [True, False])
def test_incomplete_update(panel):
    """Fail before changing the cutoff if a fitted group or variable is absent."""
    y = _targets()
    if panel:
        train, new = y.iloc[[0, 1, 3, 4]], y.iloc[[2]]
    else:
        train, new = y.loc["a"].iloc[:2], y.loc["a"].iloc[2:, :1]
    model = NaiveForecaster().fit(train, fh=1)
    before = model.predict()
    with pytest.raises(ValueError, match="same instances and columns"):
        model.update(new)
    pd.testing.assert_frame_equal(model.predict(), before)


def test_moving_cutoff_order():
    """Rolling forecasts use the variable order from fit at each cutoff."""
    y = pd.DataFrame({"x": np.arange(9.0), "v": np.arange(9.0) + 10})
    model = NaiveForecaster(strategy="mean", window_length=2).fit(y.iloc[:5], fh=1)
    actual = model.update_predict(y.iloc[5:, ::-1], reset_forecaster=False)
    expected = y.iloc[6:] - 1.5
    pd.testing.assert_frame_equal(actual, expected)
