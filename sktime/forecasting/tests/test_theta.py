"""Tests for ThetaForecaster."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

__author__ = ["big-o", "kejsitake", "ciaran-g"]

import numpy as np
import pandas as pd
import pytest

from sktime.datasets import load_airline
from sktime.forecasting.tests._config import TEST_OOS_FHS
from sktime.forecasting.theta import ThetaForecaster, ThetaModularForecaster
from sktime.split import temporal_train_test_split
from sktime.tests.test_switch import run_test_for_class
from sktime.utils.validation.forecasting import check_fh


@pytest.mark.skipif(
    not run_test_for_class(ThetaForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_predictive_performance_on_airline():
    """Check prediction performance on airline dataset.

    Performance on this dataset should be reasonably good.

    Raises
    ------
    AssertionError - if point forecasts do not lie close to the test data
    """
    y = np.log1p(load_airline())
    y_train, y_test = temporal_train_test_split(y)
    fh = np.arange(len(y_test)) + 1

    f = ThetaForecaster(sp=12)
    f.fit(y_train)
    y_pred = f.predict(fh=fh)

    np.testing.assert_allclose(y_pred, y_test, rtol=0.05)


@pytest.mark.skipif(
    not run_test_for_class(ThetaForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("fh", TEST_OOS_FHS)
def test_pred_errors_against_y_test(fh):
    """Check prediction performance on airline dataset.

    Y_test must lie in the prediction interval with coverage=0.9.

    Arguments
    ---------
    fh: ForecastingHorizon, fh at which to test prediction

    Raises
    ------
    AssertionError - if point forecasts do not lie within the prediction intervals
    """
    y = load_airline()
    y_train, y_test = temporal_train_test_split(y)

    f = ThetaForecaster()
    f.fit(y_train, fh=fh)

    intervals = f.predict_interval(fh=fh, coverage=0.9)

    y_test = y_test.iloc[check_fh(fh) - 1]

    # Performance should be good enough that all point forecasts lie within the
    # prediction intervals.
    assert np.all(y_test > intervals[(y.name, 0.9, "lower")].values)
    assert np.all(y_test < intervals[(y.name, 0.9, "upper")].values)


@pytest.mark.skipif(
    not run_test_for_class(ThetaForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_forecaster_with_initial_level():
    """Check prediction performance on airline dataset.

    Performance on this dataset should be reasonably good.

    Raises
    ------
    AssertionError - if point forecasts do not lie close to the test data
    """
    y = np.log1p(load_airline())
    y_train, y_test = temporal_train_test_split(y)
    fh = np.arange(len(y_test)) + 1

    f = ThetaForecaster(initial_level=0.1, sp=12)
    f.fit(y_train)
    y_pred = f.predict(fh=fh)

    np.testing.assert_allclose(y_pred, y_test, rtol=0.05)


@pytest.mark.skipif(
    not run_test_for_class(ThetaForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("noise", [0.1, 1, 3])
def test_theta_forecast_equals_average_of_theta_lines(noise):
    """Check forecasts against the definition of the theta method.

    The forecast is the average of the linear trend, extrapolated, and of simple
    exponential smoothing applied to the theta=2 line, 2 * y - trend.
    The noise levels result in different values of the smoothing parameter.
    """
    n = 60
    t = np.arange(1, n + 1)
    rng = np.random.default_rng(1)
    y = pd.Series(100 + 0.5 * t + np.sin(t / 5) + rng.normal(0, noise, n))

    f = ThetaForecaster(deseasonalize=False).fit(y)
    # in-sample and out-of-sample
    fh = np.array([-59, -20, -1, 0, 1, 2, 12])
    y_pred = f.predict(fh=fh)

    slope, intercept = np.polyfit(t, y, deg=1)
    alpha = f.initial_level_
    # levels[i] is the smoothed level of the theta=2 line after i observations
    initial_level = f._fitted_forecaster.params["initial_level"]
    levels = [2 * initial_level - (intercept + slope)]
    for value in 2 * y - (intercept + slope * t):
        levels.append(alpha * value + (1 - alpha) * levels[-1])
    ses = np.array(levels)[np.minimum(n + fh - 1, n)]
    expected = (intercept + slope * (n + fh) + ses) / 2

    np.testing.assert_allclose(y_pred, expected, rtol=1e-8)


@pytest.mark.skipif(
    not run_test_for_class(ThetaForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_theta_unsigned_integer_horizon():
    """Check that an unsigned integer horizon does not wrap around at the cutoff.

    Failure case: subtracting 1 from an unsigned 0 resulted in 4294967295 steps.
    """
    f = ThetaForecaster(sp=12).fit(load_airline())

    y_pred = f.predict(fh=pd.Index([0, 1, 2], dtype="uint32"))

    np.testing.assert_allclose(y_pred, f.predict(fh=[0, 1, 2]))


@pytest.mark.skipif(
    not run_test_for_class(ThetaForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("initial_level", [0.5, 1e-9])
def test_theta_timedelta_horizon(initial_level):
    """Check that a horizon of time differences is counted in periods.

    Failure case: the drift was computed from the number of nanoseconds.
    The very small level covers the case where the drift is the simple trend.
    """
    index = pd.date_range("2024-01-01", periods=30, freq="D")
    y = pd.Series(np.arange(30.0) + np.sin(np.arange(30)), index=index)
    f = ThetaForecaster(initial_level=initial_level, deseasonalize=False).fit(y)
    f.initial_level_ = initial_level

    y_pred = f.predict(fh=pd.TimedeltaIndex(["-1D", "0D", "1D", "2D"]))

    np.testing.assert_allclose(y_pred, f.predict(fh=[-1, 0, 1, 2]))


@pytest.mark.skipif(
    not run_test_for_class([ThetaForecaster, ThetaModularForecaster]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_theta_and_thetamodular():
    """Check predictions ThetaForecaster and ThetaModularForecaster align.

    Raises
    ------
    AssertionError - if point forecasts of Theta and ThetaModular do not lie
    close to each other.
    """
    y = np.log1p(load_airline())
    y_train, y_test = temporal_train_test_split(y)
    fh = np.arange(len(y_test)) + 1

    f = ThetaForecaster(sp=12)
    f.fit(y_train)
    y_pred_theta = f.predict(fh=fh)

    f1 = ThetaModularForecaster(theta_values=(0, 2))
    f1.fit(y_train)
    y_pred_thetamodular = f1.predict(fh=fh)

    np.testing.assert_allclose(y_pred_theta, y_pred_thetamodular, rtol=0.06)


@pytest.mark.skipif(
    not run_test_for_class(ThetaForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def check_panel_theta_quantiles():
    """Test predict quantiles with theta on panel data with datetime index."""
    # make panel with hour of day panel and datetime index
    y = load_airline()
    y.index = pd.date_range(start="1960-01-01", periods=len(y.index), freq="h")
    y.index.names = ["datetime"]
    y.name = "passengers"
    y = y.to_frame()
    y["hour_of_day"] = y.index.hour
    y = y.reset_index().set_index(["hour_of_day", "datetime"]).sort_index()

    forecaster = ThetaForecaster(sp=1)
    forecaster.fit(y)
    forecaster.predict(fh=[1, 3])
    forecaster.predict_quantiles(fh=[1, 3], alpha=[0.1, 0.5, 0.9])
