# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Forecasting horizon tests for residual boosting."""

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline

from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.compose import FhPlexForecaster, ForecastingPipeline, YfromX
from sktime.forecasting.naive import NaiveForecaster
from sktime.forecasting.residual_booster import ResidualBoostingForecaster
from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.lag import Lag

pytestmark = pytest.mark.skipif(
    not run_test_for_class(ResidualBoostingForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)


@pytest.mark.parametrize("absolute", [False, True])
def test_residual_boosting_fixed_horizon_base(absolute):
    """Use all training times to compute errors and only requested times to predict."""
    dates = pd.period_range("2020-01", periods=9, freq="M")
    y = pd.Series([1.0, 4.0, 2.0, 3.0, 8.0, 7.0], index=dates[:6], name="sales")
    future = dates[[6, 8]]
    fh = ForecastingHorizon(future, is_relative=False) if absolute else [1, 3]
    booster = ResidualBoostingForecaster(
        FhPlexForecaster(NaiveForecaster()), NaiveForecaster(strategy="mean")
    ).fit(y, fh=fh)

    # In-sample last-value errors are [0, 3, -2, 1, 5, -1], with mean 1.
    expected = pd.Series([8.0, 8.0], index=future, name="sales")
    pd.testing.assert_series_equal(booster.predict(), expected)
    intervals = booster.predict_interval(coverage=0.8)
    pd.testing.assert_index_equal(intervals.index, future)
    np.testing.assert_allclose(intervals.mean(axis=1), expected)


@pytest.mark.parametrize(
    "base_fixed, residual_fixed", [(True, False), (False, True), (True, True)]
)
def test_residual_boosting_requires_fh(base_fixed, residual_fixed):
    """A horizon-dependent component makes the composite horizon-dependent."""
    fixed = FhPlexForecaster(NaiveForecaster())
    booster = ResidualBoostingForecaster(
        fixed if base_fixed else NaiveForecaster(),
        fixed if residual_fixed else NaiveForecaster(),
    )
    assert booster.get_tag("requires-fh-in-fit")
    y = pd.Series(np.arange(6.0))
    with pytest.raises(ValueError, match="fit.*ResidualBoostingForecaster"):
        booster.fit(y)


def test_residual_boosting_optional_fh():
    """The prediction horizon can still be deferred for flexible components."""
    booster = ResidualBoostingForecaster(
        NaiveForecaster(), NaiveForecaster(strategy="mean")
    )
    assert not booster.get_tag("requires-fh-in-fit")
    y = pd.Series([2.0, 6.0, 1.0, 10.0])
    booster.fit(y)
    np.testing.assert_allclose(booster.predict(fh=[1, 3]), [12.0, 12.0])


def test_residual_boosting_panel_cutoffs():
    """Residuals retain each instance's last observed time on unbalanced panels."""
    dates = pd.period_range("2020-01", periods=8, freq="M")
    sales = pd.Series([1.0, 4, 2, 3, 8, 7, 4, 9], index=dates, name="sales")
    stores = {"a": sales.iloc[:-2], "b": sales}
    y = pd.concat(stores, names=["store", "date"]).to_frame()
    model = ResidualBoostingForecaster(
        NaiveForecaster(), NaiveForecaster(strategy="mean")
    )
    actual = model.fit(y, fh=[1, 3]).predict()
    expected = pd.concat(
        {k: model.clone().fit(v, fh=[1, 3]).predict() for k, v in stores.items()},
        names=["store", "date"],
    ).to_frame()
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize("fixed_component", ["base", "residual", None])
@pytest.mark.parametrize("absolute", [True, False])
def test_frozen_update_uses_errors(fixed_component, absolute):
    """Even a batch longer than the training history supplies errors to the residual."""
    dates = pd.period_range("2020-01", periods=12, freq="M")
    values = pd.Series([1.0, 4, 2, 3, 8, 7, 4, 9, 6], index=dates[:9])
    y = pd.concat({"a": values, "b": 2 * values}, names=["store", "date"]).to_frame("y")
    base = NaiveForecaster()
    residual = NaiveForecaster()
    if fixed_component == "base":
        base = FhPlexForecaster(base)
    elif fixed_component == "residual":
        residual = FhPlexForecaster(residual)

    model = ResidualBoostingForecaster(base, residual)
    train = y.index.get_level_values("date") < dates[4]
    fh = ForecastingHorizon(dates[[9, 11]], is_relative=False) if absolute else [1, 3]
    model.fit(y.loc[train], fh=fh)
    model.update(y.loc[~train], update_params=False)

    # Store a's base prediction is 6 and its latest error is 6 - 9 = -3.
    expected = pd.DataFrame(
        {"y": [3.0, 3.0, 6.0, 6.0]},
        index=pd.MultiIndex.from_product(
            [["a", "b"], dates[[9, 11]]], names=["store", "date"]
        ),
    )
    pd.testing.assert_frame_equal(model.predict(), expected)


def test_fixed_base_with_sparse_panel_dates():
    """Compute each series' training errors and frozen updates on its own dates."""
    dates = pd.period_range("2020-01", periods=9, freq="M")
    sales = pd.Series([1.0, 4, 2, 2, 3, 7, 4, 6, 8], index=dates, name="sales")
    stores = {"a": sales.iloc[[0, 1, 4]], "b": sales.iloc[[0, 3, 4, 5]]}
    y = pd.concat(stores, names=["store", "date"]).to_frame()
    train = y.index.get_level_values("date") < dates[4]
    model = ResidualBoostingForecaster(
        FhPlexForecaster(NaiveForecaster()), NaiveForecaster(strategy="mean")
    ).fit(y.loc[train], fh=[1, 3])
    np.testing.assert_allclose(model.predict().loc["a", "sales"], 5.5)
    model.update(y.loc[~train], update_params=False)

    expected = {}
    for key, series in stores.items():
        single = model.clone().fit(series.iloc[:2], fh=[1, 3])
        single.update(series.iloc[2:], update_params=False)
        expected[key] = single.predict()
    expected = pd.concat(expected, names=["store", "date"]).to_frame()
    pd.testing.assert_frame_equal(model.predict(), expected)


def test_frozen_update_with_gap_in_X():
    """Computing the latest error requires only the observed predictor row."""
    y = pd.Series([1.0, 3, 2, 4, 7, 8], index=[0, 1, 2, 3, 4, 10], name="sales")
    X = pd.DataFrame(
        {"price": [0.5, 5, 3, 6, 1, 4, 7, 5]}, index=[0, 1, 2, 3, 4, 10, 11, 13]
    )
    model = ResidualBoostingForecaster(
        FhPlexForecaster(YfromX(Ridge())), NaiveForecaster()
    ).fit(y.iloc[:5], X.iloc[:5], fh=[1, 3])
    base_fit = model.base_future_
    residual_fit = model.residual_forecaster_
    model.update(y.iloc[5:], X.iloc[5:6], update_params=False)

    regressor = Ridge().fit(X.iloc[:5], y.iloc[:5])
    error = y.iloc[-1] - regressor.predict(X.iloc[5:6])[0]
    expected = pd.Series(
        regressor.predict(X.iloc[6:]) + error, index=X.index[6:], name="sales"
    )
    pd.testing.assert_series_equal(model.predict(X=X.iloc[6:]), expected)
    assert model.base_future_ is base_fit
    assert model.residual_forecaster_ is residual_fit


def test_fixed_base_preserves_global_residual_regression():
    """A single regression pools errors from both stores, even with a fixed base."""
    sales = pd.Series(np.arange(9.0), name="sales")
    y = pd.concat({"a": sales, "b": -2 * sales}, names=["store", "t"]).to_frame()
    X = pd.concat({"a": sales, "b": sales}, names=["store", "t"]).to_frame("x")
    train = y.index.get_level_values("t") < 6
    future = X.index.get_level_values("t").isin([6, 8])
    model = ResidualBoostingForecaster(
        FhPlexForecaster(NaiveForecaster()), YfromX(Ridge(), pooling="global")
    ).fit(y.loc[train], X.loc[train], fh=[1, 3])

    errors = y.loc[train, "sales"].groupby(level="store").diff().fillna(0)
    regressor = Ridge().fit(X.loc[train], errors)
    expected = X.loc[future].copy()
    expected["sales"] = [5, 5, -10, -10] + regressor.predict(expected)
    pd.testing.assert_frame_equal(model.predict(X=X.loc[future]), expected[["sales"]])


def test_frozen_update_with_different_panel_cutoffs():
    """At a's update time 6, store b already has an observed predictor at 7."""
    sales = pd.Series([1.0, 4, 2, 3, 8, 7, 4, 9, 6, 0, 3, 5], name="sales")
    y = pd.concat({"a": sales, "b": -2 * sales}, names=["store", "t"]).to_frame()
    X = pd.concat({"a": sales, "b": sales}, names=y.index.names).to_frame("price")
    t = y.index.get_level_values("t")
    new_times = np.where(y.index.get_level_values("store") == "a", 6, 8)
    train = t < new_times
    update = t == new_times
    future = t.isin([9, 11])
    fh = ForecastingHorizon([9, 11], is_relative=False)
    model = ResidualBoostingForecaster(
        FhPlexForecaster(NaiveForecaster()), YfromX(Ridge(), pooling="global")
    ).fit(y.loc[train], X.loc[train], fh=fh)
    model.update(y.loc[update], X.loc[update], update_params=False)

    errors = y["sales"].groupby(level="store").diff().fillna(0)
    regressor = Ridge().fit(X.loc[train], errors.loc[train])
    expected = y.loc[future].copy()
    expected["sales"] = [4, 4, -12, -12] + regressor.predict(X.loc[future])
    pd.testing.assert_frame_equal(model.predict(X=X.loc[future]), expected)


def test_step_zero_preserves_instance_order():
    """The step-zero models fitted for b, a must receive rows in that order."""
    sales = pd.Series([1.0, 4, 2, 3, 8, 7, 4, 9, 6], name="sales")
    stores = {"b": sales.iloc[:7], "a": -2 * sales}
    y = pd.concat(stores, names=["store", "t"]).to_frame()
    train = y.index.get_level_values("t") < y.index.get_level_values("store").map(
        {"b": 6, "a": 8}
    )
    model = ResidualBoostingForecaster(
        FhPlexForecaster(NaiveForecaster()), NaiveForecaster()
    ).fit(y.loc[train], fh=[1])
    model.update(y.loc[~train], update_params=False)

    # Store b contributes 4 + (4 - 7), and store a contributes -12 + (-12 + 18).
    expected = pd.DataFrame(
        {"sales": [-6.0, 1.0]},
        index=pd.MultiIndex.from_tuples([("a", 9), ("b", 7)], names=["store", "t"]),
    )
    pd.testing.assert_frame_equal(model.predict().sort_index(), expected)


@pytest.mark.parametrize("fixed", [True, False])
@pytest.mark.parametrize("pooling", ["local", "global"])
@pytest.mark.parametrize("train_a,train_b,next_b", [(6, 6, 6), (6, 6, 7), (5, 7, 7)])
def test_staggered_exogenous_base(fixed, pooling, train_a, train_b, next_b):
    """Compute observed errors with the fitted regressions and their own predictors."""
    price = pd.Series(np.arange(10.0), name="price")
    X = pd.concat({"b": price, "a": price + 10}, names=["store", "t"]).to_frame()
    y = X.rename(columns={"price": "sales"}) * 2
    stores = X.index.get_level_values("store")
    y.loc[stores == "a"] *= -1
    t = X.index.get_level_values("t")
    train = t < np.where(stores == "b", train_b, train_a)
    update = t == np.where(stores == "b", next_b, train_a)
    future = t >= 8
    base = YfromX(LinearRegression(), pooling=pooling)
    if fixed:
        base = FhPlexForecaster(base)
    fh = ForecastingHorizon(t[future].unique(), is_relative=False)
    model = ResidualBoostingForecaster(base, NaiveForecaster())
    model.fit(y.loc[train], X.loc[train], fh=fh)
    model.update(y.loc[update], X.loc[update], update_params=False)

    # The two local lines have slopes +2 and -2, so both latest errors are zero.
    expected = y.loc[future].copy()
    if pooling == "global":
        regressor = LinearRegression().fit(X.loc[train], y.loc[train])
        errors = y.loc[update].to_numpy() - regressor.predict(X.loc[update])
        expected.iloc[:, :] = regressor.predict(X.loc[future]) + errors.repeat(
            2, axis=0
        )
    actual = model.predict(X=X.loc[future])
    pd.testing.assert_frame_equal(actual.sort_index(), expected.sort_index())


@pytest.mark.parametrize("refit", [True, False])
def test_panel_predictors_keep_model_order(refit):
    """Incoming and forecast predictors can have a different group order."""
    price = pd.Series(np.arange(8.0), name="price")
    X = pd.concat({"b": price, "a": price + 10}, names=["store", "t"]).to_frame()
    y = X.rename(columns={"price": "sales"}) * 2
    y.loc[y.index.get_level_values("store") == "a"] *= -1
    t = X.index.get_level_values("t")
    model = ResidualBoostingForecaster(YfromX(LinearRegression()), NaiveForecaster())
    model.fit(y.loc[t < 4], X.loc[t < 4], fh=[1, 2])
    rows = (t >= 4) & (t < 6)
    model.update(y.loc[rows], X.loc[rows].sort_index(), update_params=refit)
    for future in [X.loc[t >= 6], X.loc[t >= 6].sort_index()]:
        actual = model.predict(X=future)
        pd.testing.assert_frame_equal(actual.sort_index(), y.loc[t >= 6].sort_index())


def test_refit_keeps_daily_panel_frequency():
    """Refitting on combined panel observations keeps daily horizon arithmetic."""
    dates = pd.date_range("2020-01-01", periods=12, freq="D")
    sales = pd.Series(np.arange(12.0), index=dates, name="sales")
    y = pd.concat({"a": sales, "b": 2 * sales}, names=["store", "t"]).to_frame()
    t = y.index.get_level_values("t")
    model = ResidualBoostingForecaster(
        FhPlexForecaster(NaiveForecaster()), NaiveForecaster()
    )
    model.fit(y.loc[t < dates[6]], fh=[1, 3])
    model.update(y.loc[(t >= dates[6]) & (t < dates[9])])
    expected = model.clone().fit(y.loc[t < dates[9]], fh=[1, 3]).predict()
    pd.testing.assert_frame_equal(model.predict(), expected)


@pytest.mark.parametrize("fixed", [False, True])
def test_frozen_update_preserves_lagged_predictors(fixed):
    """The first updated error depends on the last predictor from training."""
    y = pd.Series(np.arange(14.0), name="sales")
    X = y.to_frame("price")
    regressor = make_pipeline(SimpleImputer(strategy="constant", fill_value=0), Ridge())
    base = ForecastingPipeline([Lag(lags=1, index_out="original"), YfromX(regressor)])
    if fixed:
        base = FhPlexForecaster(base)
    model = ResidualBoostingForecaster(base, NaiveForecaster())
    model.fit(y.iloc[:10], X.iloc[:10], fh=[1, 3])
    model.update(y.iloc[10:11], X.iloc[10:11], update_params=False)

    regressor.fit(X.shift().iloc[:10], y.iloc[:10])
    expected_error = y.iloc[10] - regressor.predict(X.iloc[[9]])[0]
    np.testing.assert_allclose(model.residual_forecaster_.predict(), expected_error)


@pytest.mark.parametrize("first_refit", [True, False])
def test_update_recomputes_residuals(first_refit):
    """A refit includes all previously seen observations and exogenous predictors."""
    y = pd.Series([1.0, 2, 4, 7, 5, 9, 3, 6, 8], name="sales")
    X = pd.DataFrame({"price": [2.0, 5, 1, 1, 5, 3, 7, 9, 4, 2, 3, 6]})
    X["ads"] = np.arange(len(X))
    model = ResidualBoostingForecaster(YfromX(Ridge()), NaiveForecaster())
    model.fit(y.iloc[:5], X=X.iloc[:5], fh=[1, 3])
    model.update(y.iloc[5:7], X=X.iloc[5:7, ::-1], update_params=first_refit)
    model.update(y.iloc[7:], X=X.iloc[7:9])

    expected = model.clone().fit(y, X=X.iloc[:9], fh=[1, 3])
    future = X.iloc[9:]
    pd.testing.assert_series_equal(model.predict(X=future), expected.predict(X=future))
