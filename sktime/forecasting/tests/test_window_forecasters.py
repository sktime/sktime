#!/usr/bin/env python3 -u
"""Tests for window forecasters."""
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

__author__ = ["mloning"]

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.base._sktime import _BaseWindowForecaster
from sktime.forecasting.compose import make_reduction
from sktime.forecasting.naive import NaiveForecaster
from sktime.registry import all_estimators
from sktime.split import temporal_train_test_split
from sktime.tests.test_switch import run_test_for_class
from sktime.utils._testing.forecasting import make_forecasting_problem
from sktime.utils._testing.series import _make_series

FH0 = 1

WINDOW_FORECASTERS = [
    forecaster
    for (name, forecaster) in all_estimators(estimator_types="forecaster")
    if issubclass(forecaster, _BaseWindowForecaster)
]

# testing data
y = make_forecasting_problem()
y_train, y_test = temporal_train_test_split(y, train_size=0.75)


@pytest.mark.skipif(
    not run_test_for_class(WINDOW_FORECASTERS),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("Forecaster", WINDOW_FORECASTERS)
def test_last_window(Forecaster):
    """Test window forecaster common API points."""
    f = Forecaster.create_test_instance()
    n_columns = 1

    f = Forecaster.create_test_instance()
    y_train = _make_series(n_columns=n_columns)
    # passing the same fh to both fit and predict works
    f.fit(y_train, fh=FH0)

    actual, _ = f._get_last_window()
    expected = y_train.iloc[-f.window_length_ :]

    np.testing.assert_array_equal(actual, expected)
    assert len(actual) == f.window_length_


@pytest.mark.skipif(
    not run_test_for_class(NaiveForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_insample_and_outofsample_forecasting():
    n = 20
    df = pd.DataFrame(
        index=pd.period_range("2020-01-01", periods=n, freq="D"),
        data={"value": np.arange(n)},
    )

    model = NaiveForecaster(strategy="mean", window_length=7)
    model.fit(df)

    assert (model.predict(fh=3).values.flatten() == [16, 16, 16]).all()
    assert (model.predict(fh=[0]).values.flatten() == [15]).all()
    assert (model.predict(fh=[0, 1, 2, 3]).values.flatten() == [15, 16, 16, 16]).all()


@pytest.mark.skipif(
    not run_test_for_class(WINDOW_FORECASTERS),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "forecaster",
    [
        NaiveForecaster("mean"),
        NaiveForecaster("mean", sp=4),
        NaiveForecaster("drift"),
        make_reduction(LinearRegression(), strategy="recursive", window_length=3),
        make_reduction(LinearRegression(), strategy="direct", window_length=3),
        make_reduction(LinearRegression(), strategy="multioutput", window_length=3),
        make_reduction(LinearRegression(), strategy="dirrec", window_length=3),
    ],
)
def test_update_params(forecaster):
    """Test update refits to all data if and only if update_params=True."""
    y = pd.Series(np.random.default_rng(42).normal(size=30))
    fh = [1, 2]

    updated = forecaster.clone().fit(y[:20], fh=fh)
    updated.update(y[20:])
    refitted = forecaster.clone().fit(y, fh=fh)
    pd.testing.assert_series_equal(updated.predict(), refitted.predict())

    moved = forecaster.clone().fit(y[:20], fh=fh)
    moved.update(y[20:], update_params=False)
    assert not np.allclose(moved.predict(), refitted.predict())


@pytest.mark.skipif(
    not run_test_for_class(WINDOW_FORECASTERS),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("strategy", ["recursive", "direct", "multioutput", "dirrec"])
def test_update_predict_single_with_future_exogenous_data(strategy):
    """Test the refit uses only the rows of X that have a y."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"x": rng.normal(size=32)})
    y = 3 * X["x"][:30] + rng.normal(size=30)
    fh = [1, 2]
    forecaster = make_reduction(LinearRegression(), strategy=strategy, window_length=3)

    updated = forecaster.clone().fit(y[:20], X=X[:20], fh=fh)
    y_pred = updated.update_predict_single(y[20:], X=X[20:])

    refitted = forecaster.clone().fit(y, X=X[:30], fh=fh)
    pd.testing.assert_series_equal(y_pred, refitted.predict(X=X[30:]))


@pytest.mark.skipif(
    not run_test_for_class(WINDOW_FORECASTERS),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_update_without_exogenous_data():
    """Test update without X keeps the fitted model and warns, as it cannot refit."""
    y = pd.Series(np.random.default_rng(42).normal(size=30))
    X = pd.DataFrame({"x": np.sin(np.arange(32.0))})
    forecaster = make_reduction(
        LinearRegression(), strategy="recursive", window_length=3
    ).fit(y[:20], X=X[:20], fh=[1, 2])
    coefficients = forecaster.estimator_.coef_.copy()

    with pytest.warns(UserWarning, match="X is missing"):
        forecaster.update(y[20:])

    np.testing.assert_array_equal(forecaster.estimator_.coef_, coefficients)
    assert forecaster.cutoff[0] == 29


@pytest.mark.skipif(
    not run_test_for_class(WINDOW_FORECASTERS),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_update_with_past_forecasting_horizon():
    """Test update beyond an absolute fh keeps the fitted model and warns."""
    y = pd.Series(np.random.default_rng(42).normal(size=30))
    fh = ForecastingHorizon([22, 23], is_relative=False)
    forecaster = make_reduction(LinearRegression(), strategy="direct", window_length=3)
    forecaster.fit(y[:20], fh=fh)

    with pytest.warns(UserWarning, match="fh is no longer fully out-of-sample"):
        forecaster.update(y[20:23])

    assert forecaster.cutoff[0] == 22
