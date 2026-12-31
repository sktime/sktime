#!/usr/bin/env python3 -u
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests simple forecasts based on naive assumptions."""

__author__ = ["mloning", "Piyush1729", "Flix6x"]

import numpy as np
import pandas as pd
import pytest
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.datatypes._utilities import get_cutoff
from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.naive import NaiveForecaster
from sktime.forecasting.tests._config import (
    TEST_OOS_FHS,
    TEST_SPS,
    TEST_WINDOW_LENGTHS_INT,
)
from sktime.tests.test_switch import run_test_for_class
from sktime.utils._testing.forecasting import _assert_correct_pred_time_index
from sktime.utils.validation.forecasting import check_fh

n_timepoints = 30
n_train = 20
s = pd.Series(np.arange(n_timepoints))
y_train = s.iloc[:n_train]
y_test = s.iloc[n_train:]


@pytest.mark.skipif(
    not run_test_for_class(NaiveForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("fh", TEST_OOS_FHS)
@pytest.mark.parametrize("sp", [1, None])
def test_strategy_last(fh, sp):
    """Test last strategy."""
    f = NaiveForecaster(strategy="last", sp=sp)
    f.fit(y_train)
    y_pred = f.predict(fh)
    expected = np.repeat(y_train.iloc[-1], len(f.fh))
    np.testing.assert_array_equal(y_pred, expected)


@pytest.mark.skipif(
    not run_test_for_class(NaiveForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("fh", TEST_OOS_FHS)
@pytest.mark.parametrize("window_length", TEST_WINDOW_LENGTHS_INT)
def test_strategy_mean(fh, window_length):
    """Test mean strategy."""
    f = NaiveForecaster(strategy="mean", window_length=window_length)
    f.fit(y_train)
    y_pred = f.predict(fh)

    if window_length is None:
        window_length = len(y_train)

    expected = np.repeat(y_train.iloc[-window_length:].mean(), len(f.fh))
    np.testing.assert_array_equal(y_pred, expected)


@pytest.mark.skipif(
    not run_test_for_class(NaiveForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("fh", TEST_OOS_FHS)
@pytest.mark.parametrize("sp", TEST_SPS)
def test_strategy_last_seasonal(fh, sp):
    """Test last strategy on seasonal data."""
    f = NaiveForecaster(strategy="last", sp=sp)
    f.fit(y_train)
    y_pred = f.predict(fh)

    # check predicted index
    cutoff = get_cutoff(y_train, return_index=True)
    _assert_correct_pred_time_index(y_pred.index, cutoff, fh)

    # check values
    fh = check_fh(fh)  # get well formatted fh
    reps = int(np.ceil(max(fh) / sp))
    expected = np.tile(y_train.iloc[-sp:], reps=reps)[fh - 1]
    np.testing.assert_array_equal(y_pred, expected)


@pytest.mark.skipif(
    not run_test_for_class(NaiveForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("fh", TEST_OOS_FHS)
@pytest.mark.parametrize("sp", TEST_SPS)
@pytest.mark.parametrize("window_length", [*TEST_WINDOW_LENGTHS_INT, None])
def test_strategy_mean_seasonal(fh, sp, window_length):
    """Test mean strategy on seasonal data."""
    if (window_length is not None and window_length > sp) or (window_length is None):
        f = NaiveForecaster(strategy="mean", sp=sp, window_length=window_length)
        f.fit(y_train)
        y_pred = f.predict(fh)

        # check predicted index
        cutoff = get_cutoff(y_train, return_index=True)
        _assert_correct_pred_time_index(y_pred.index, cutoff, fh)

        if window_length is None:
            window_length = len(y_train)

        # check values
        fh = check_fh(fh)  # get well formatted fh
        reps = int(np.ceil(max(fh) / sp))
        last_window = y_train.iloc[-window_length:].to_numpy().astype(float)
        last_window = np.pad(
            last_window,
            (sp - len(last_window) % sp, 0),
            "constant",
            constant_values=np.nan,
        )

        last_window = last_window.reshape(int(np.ceil(len(last_window) / sp)), sp)
        expected = np.tile(np.nanmean(last_window, axis=0), reps=reps)[fh - 1]
        np.testing.assert_array_equal(y_pred, expected)


@pytest.mark.skipif(
    not run_test_for_class(NaiveForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("n_seasons", [1, 3])
@pytest.mark.parametrize("sp", TEST_SPS)
def test_strategy_mean_seasonal_simple(n_seasons, sp):
    """Create 2d matrix (seasons on rows, time points of each season on columns)."""
    values = np.random.normal(size=(n_seasons, sp))
    y = pd.Series(values.ravel())

    expected = values.mean(axis=0)
    assert expected.shape == (sp,)

    f = NaiveForecaster(strategy="mean", sp=sp)
    f.fit(y)
    fh = np.arange(1, sp + 1)
    y_pred = f.predict(fh)

    np.testing.assert_array_equal(y_pred, expected)


@pytest.mark.skipif(
    not run_test_for_class(NaiveForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("fh", TEST_OOS_FHS)
@pytest.mark.parametrize("window_length", [*TEST_WINDOW_LENGTHS_INT, None])
def test_strategy_drift_unit_slope(fh, window_length):
    """Test drift strategy for constant slope 1."""
    if window_length != 1:
        f = NaiveForecaster(strategy="drift", window_length=window_length)
        f.fit(y_train)
        y_pred = f.predict(fh)

        if window_length is None:
            window_length = len(y_train)

        # get well formatted fh values
        fh = check_fh(fh)

        expected = y_train.iloc[-1] + np.arange(0, max(fh) + 1)[fh]
        np.testing.assert_array_equal(y_pred, expected)


@pytest.mark.skipif(
    not run_test_for_class(NaiveForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("fh", TEST_OOS_FHS)
@pytest.mark.parametrize("window_length", [*TEST_WINDOW_LENGTHS_INT, None])
def test_strategy_drift_flat_line(fh, window_length):
    """Test flat time series data."""
    if window_length != 1:
        y_train = pd.Series(np.ones(20))
        f = NaiveForecaster(strategy="drift", window_length=window_length)
        f.fit(y_train)
        y_pred = f.predict(fh)

        if window_length is None:
            window_length = len(y_train)

        # get well formatted fh values
        fh = check_fh(fh)
        expected = np.ones(len(fh))

        np.testing.assert_array_equal(y_pred, expected)


@pytest.mark.skipif(
    not run_test_for_class(NaiveForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("fh", TEST_OOS_FHS)
@pytest.mark.parametrize("window_length", [*TEST_WINDOW_LENGTHS_INT, None])
def test_strategy_drift_window_length(fh, window_length):
    """Test whether window_length is properly working."""
    if window_length != 1:
        if window_length is None:
            window_length = len(y_train)

        values = np.random.normal(size=window_length)
        y = pd.Series(values)
        f = NaiveForecaster(strategy="drift", window_length=window_length)
        f.fit(y)
        y_pred = f.predict(fh)

        slope = (values[-1] - values[0]) / (window_length - 1)

        # get well formatted fh values
        fh = check_fh(fh)
        expected = values[-1] + slope * fh

        np.testing.assert_array_equal(y_pred, expected)


@pytest.mark.skipif(
    not run_test_for_class(NaiveForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("n", [3, 5])
@pytest.mark.parametrize("window_length", list({4, 5, *TEST_WINDOW_LENGTHS_INT}))
@pytest.mark.parametrize("sp", list({3, 4, 8, *TEST_SPS}))
@pytest.mark.parametrize("strategy", ["last", "mean"])
def test_strategy_mean_and_last_seasonal_additional_combinations(
    n, window_length, sp, strategy
):
    """Check that naive forecasters yield the right forecasts given simple data.

    Test for perfectly cyclic data, and for robustness against a missing value. More
    specifically, check time series of n * window_length with a 1:n-1 train/test split,
    for different combinations of the period and seasonal periodicity. The time series
    contains perfectly cyclic data, so switching between the "mean" and "last"
    strategies should not make a difference.
    """
    # given <window_length> hours of data with a seasonal periodicity of <sp> hours
    freq = pd.Timedelta("1h")
    data = pd.Series(
        index=pd.date_range("2021-06-01 00:00", periods=n * window_length, freq=freq),
        data=([float(i) for i in range(1, sp + 1)] * n * window_length)[
            : n * window_length
        ],
    )

    # For selected cases, remove a redundant data point by making it NaN
    if window_length > sp:
        # create a trailing NaN value in the training set
        data.iloc[window_length - 1] = np.nan

    # Split into train and test data
    train_data = data[:window_length]
    test_data = data[window_length:]

    # Forecast data does not retain the original frequency
    test_data.index.freq = None

    # For example, for n=2, window_length=4, sp=3:

    # print(train_data)
    # 2021-06-01 00:00:00    1.0
    # 2021-06-01 01:00:00    2.0
    # 2021-06-01 02:00:00    3.0
    # 2021-06-01 03:00:00    NaN
    # Freq: H, dtype: int64

    # print(test_data)
    # 2021-06-01 04:00:00    2.0  # (value of 3 hours earlier)
    # 2021-06-01 05:00:00    3.0  # (value of 3 hours earlier)
    # 2021-06-01 06:00:00    1.0  # (value of 6 hours earlier)
    # 2021-06-01 07:00:00    2.0  # (value of 6 hours earlier)
    # dtype: float64

    # forecast the next <(n-1) x window_length> hours with periodicity of <sp> hours
    fh = ForecastingHorizon(test_data.index, is_relative=False)
    model = NaiveForecaster(strategy=strategy, sp=sp)
    model.fit(train_data)
    forecast_data = model.predict(fh)

    # Make sure that the model (object) reports that it handles missing data
    assert model.get_tag("capability:missing_values")

    if sp < window_length:
        # We expect a perfect forecast given our perfectly cyclic data
        pd.testing.assert_series_equal(forecast_data, test_data)
    else:
        # We expect a few forecasts yield NaN values
        for i in range(1 + len(test_data) // sp):
            test_data[i * sp : i * sp + sp - window_length] = np.nan
        pd.testing.assert_series_equal(forecast_data, test_data)


@pytest.mark.skipif(
    not run_test_for_class(NaiveForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "strategy,sp,window_length",
    [
        ("last", 1, None),
        ("last", 24, None),
        ("mean", 1, None),
        ("mean", 24, None),
        ("mean", 1, 24),
        ("mean", 24, 48),
        ("drift", 1, None),
        ("drift", 1, 24),
    ],
)
@pytest.mark.parametrize("n_periods", [10000, 9999, 12128])
def test_naive_predict_var_backwards(strategy, sp, window_length, n_periods):
    """Checks naive prediction variance computations.

    Test whether, given h=1 and large T, the forecast standard error
    is approximately equal to the residual standard errors.
    This property is noted in the Forecasting: Principles and
    Practice textbook (FPP3) [1]_.

    More specifically, predict_var computes the forecast standard errors
    (and hence variance) from the residuals standard errors times
    some constant. According to FPP3, this operation can be fully inverted.
    Hence, for this unit test, we redo our computations backwards and
    check that our results are approximately equal.

    References
    ----------
    .. [1] https://otexts.com/fpp3/prediction-intervals.html#benchmark-methods
    """
    mu, sigma = 0.0, 10.0
    fake_idx = pd.date_range("1980", periods=n_periods + 1, freq="h")
    np.random.seed(42)
    y = pd.Series(np.random.normal(mu, sigma, size=n_periods), index=fake_idx[:-1])

    h = 1
    forecaster = NaiveForecaster(strategy, sp=sp, window_length=window_length)
    sigma2 = forecaster.fit(y).predict_var(fh=h)
    sigma = np.sqrt(sigma2).iloc[0, 0]

    T = len(y.dropna())
    if strategy == "last":
        # This is trivial because square root of (h) when h=1 is just 1
        sigma_res = sigma / np.sqrt(h)
    elif strategy == "mean":
        sigma_res = sigma / np.sqrt(1 + (1 / T))
    else:
        sigma_res = sigma / np.sqrt(1 + (1 / (T - 1)))

    upper_bound, lower_bound = (sigma + 0.001), (sigma - 0.001)
    assert lower_bound < sigma_res < upper_bound


@pytest.mark.skipif(
    not run_test_for_class(NaiveForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "strategy,sp,window_length",
    [
        ("last", 1, None),
        ("last", 24, None),
        ("mean", 1, None),
        ("mean", 24, None),
        ("mean", 1, 24),
        ("mean", 24, 48),
        ("drift", 1, None),
        ("drift", 1, 24),
    ],
)
@pytest.mark.parametrize("fh", TEST_OOS_FHS)
def test_naive_predict_interval_mean(strategy, sp, window_length, fh):
    """Checks naive prediction interval means are equal to mean predictions.

    Note: this is largely a smoke test to check the validity of tricky rolling
    mean and seasonal mean array operations within pred_var.
    """
    n_timepoints = 100000
    mu, sigma = 0.0, 10.0
    fake_idx = pd.date_range("1980", periods=n_timepoints + 1, freq="h")
    np.random.seed(42)
    y = pd.Series(np.random.normal(mu, sigma, size=n_timepoints), index=fake_idx[:-1])

    forecaster = NaiveForecaster(strategy, sp=sp, window_length=window_length).fit(y)
    y_pred_interval = forecaster.predict_interval(fh=fh)
    y_pred = forecaster.predict(fh=fh)
    pd.testing.assert_series_equal(y_pred_interval.mean(axis=1), y_pred)


@pytest.mark.skipif(
    not run_test_for_class(NaiveForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "strategy,sp,lower,upper",
    [
        (
            "last",
            1,
            [-22.07661, -31.71836, -39.11673, -45.35385, -50.84886],
            [24.47787, 34.11962, 41.51799, 47.75511, 53.25012],
        ),
        (
            "last",
            24,
            [-45.45926, -18.718647, -36.369212, -12.929395, -13.960794],
            [1.025702, 27.766313, 10.115747, 33.555565, 32.524165],
        ),
        ("mean", 1, -16.45385, 16.47319),
        (
            "drift",
            1,
            [-22.07676, -31.71876, -39.11745, -45.35493, -50.85035],
            [24.47795, 34.11987, 41.51848, 47.75589, 53.25123],
        ),
    ],
)
def test_naive_predict_interval_against_R_naive(strategy, sp, lower, upper):
    """Checks naive prediction interval computations.

    Compare prediction interval results with R implementation in [1]_.

    Note:
    - Seasonality is not applicable to "mean" strategy in R.
    - Argument "window_length" is not available in R.

    References
    ----------
    .. [1] https://github.com/robjhyndman/forecast/blob/master/R/naive.R
    """
    n_timepoints = 100000
    mu, sigma = 0.0, 10.0
    fake_idx = pd.date_range("1980", periods=n_timepoints + 1, freq="h")
    np.random.seed(42)
    y = pd.Series(np.random.normal(mu, sigma, size=n_timepoints), index=fake_idx[:-1])

    h = list(range(1, 6))
    coverage = 0.90
    forecaster = NaiveForecaster(strategy, sp=sp)
    y_pred_ints = forecaster.fit(y).predict_interval(fh=h, coverage=coverage)

    expected = pd.DataFrame(
        columns=pd.MultiIndex.from_product([[0], [coverage], ["lower", "upper"]]),
        index=y_pred_ints.index,
    )

    expected[(0, coverage, "lower")] = lower
    expected[(0, coverage, "upper")] = upper

    pd.testing.assert_frame_equal(y_pred_ints, expected)


if _check_soft_dependencies("pandas>=2.2.0", severity="none"):
    MONTH_END_FREQ = "ME"
else:
    MONTH_END_FREQ = "M"


@pytest.mark.skipif(
    not run_test_for_class(NaiveForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("freq", ["2D", "W", "W-TUE", MONTH_END_FREQ])
def test_naive_sp_greater_1_not_nan(freq):
    sample_dates = pd.date_range(start="2001-01-01", periods=30, freq=freq)
    sample_values = np.random.default_rng(seed=0).random(size=len(sample_dates))

    sample_dataset = pd.Series(sample_values, index=sample_dates)

    model = NaiveForecaster(sp=2)
    model.fit(sample_dataset)

    predictions: pd.Series = model.predict(fh=3)
    null_predictions_count = predictions.isna().sum()

    assert null_predictions_count == 0


@pytest.mark.skipif(
    not run_test_for_class(NaiveForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("tz", [None, "UTC"])
@pytest.mark.parametrize("fh", [[1, 2, 3, 8], [-4, 0, 2]])
@pytest.mark.parametrize("freq", ["D", "2D", "W-TUE", MONTH_END_FREQ])
def test_naive_seasonal_last_datetime_index_without_freq(freq, fh, tz):
    """Test seasonal last strategy if DatetimeIndex has no freq attribute set."""
    index = pd.date_range(start="2024-01-01", periods=30, freq=freq, tz=tz)
    y = pd.Series(np.arange(30.0), index=index)
    y_no_freq = pd.Series(np.arange(30.0), index=pd.DatetimeIndex(list(index)))
    assert y_no_freq.index.freq is None

    y_pred = NaiveForecaster(strategy="last", sp=7).fit(y_no_freq).predict(fh)
    y_pred_freq = NaiveForecaster(strategy="last", sp=7).fit(y).predict(fh)

    # last observed value in the same season, y counts up from 0 to 29
    expected = [29 + h - 7 * max(1, int(np.ceil(h / 7))) for h in fh]
    np.testing.assert_array_equal(y_pred, expected)
    pd.testing.assert_series_equal(y_pred, y_pred_freq, check_freq=False)
    # data passed by the user should not be changed
    assert y_no_freq.index.freq is None


@pytest.mark.skipif(
    not run_test_for_class(NaiveForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("set_freq", [True, False])
@pytest.mark.parametrize("is_relative", [True, False])
@pytest.mark.parametrize("fh", [[1, 2, 3, 8], [-28, -4, 0, 2], [-31, -30, 1, 2]])
@pytest.mark.parametrize(
    "start, freq, tz",
    [
        ("2024-01-01 00:00", "D", None),
        ("2024-01-01 12:00", "D", None),
        ("2024-01-02 12:00", "W-TUE", None),
        ("2024-01-01 00:00", "MS", None),
        ("2024-01-01 12:00", "2MS", "Europe/Berlin"),
        ("2024-03-20 12:00", "B", "Europe/Berlin"),
        # daylight saving time starts, or ends, in the observed time range
        ("2024-03-20 12:00", "D", "Europe/Berlin"),
        ("2024-03-09 00:00", "h", "America/New_York"),
        ("2024-11-02 10:00", "h", "America/New_York"),
        # daylight saving time starts in the forecasting horizon
        ("2024-03-08 21:00", "h", "America/New_York"),
        # daylight saving time starts between the horizon and the observed range
        ("2024-03-10 01:00", "h", "America/New_York"),
    ],
)
def test_naive_seasonal_last_datetime_index_positions(
    start, freq, tz, fh, is_relative, set_freq
):
    """Test that seasons are counted in time steps, and time stamps are preserved."""
    # first two time stamps are before the observed range, last eight are after
    full_index = pd.date_range(start=start, periods=40, freq=freq, tz=tz)
    index = full_index[2:32]
    if not set_freq:
        index = pd.DatetimeIndex(list(index))
    y = pd.Series(np.arange(30.0), index=index)

    if is_relative:
        fh_pred = ForecastingHorizon(fh, is_relative=True)
        fh_freq = ForecastingHorizon(fh, is_relative=True, freq=freq)
        expected_index = fh_freq.to_absolute_index(full_index[[31]])
    else:
        expected_index = full_index[[31 + h for h in fh]]
        fh_pred = ForecastingHorizon(expected_index, is_relative=False)
    y_pred = NaiveForecaster(strategy="last", sp=7).fit(y).predict(fh_pred)

    # integer index has neither time of day nor time zone, used as reference
    y_int = pd.Series(np.arange(30.0))
    expected = NaiveForecaster(strategy="last", sp=7).fit(y_int).predict(fh)
    np.testing.assert_array_equal(y_pred, expected)
    assert list(y_pred.index) == list(expected_index)


@pytest.mark.skipif(
    not run_test_for_class(NaiveForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "freq, tz, fh, expected",
    [
        # horizon in a different time zone than the training data
        (
            "D",
            "UTC",
            pd.date_range("2024-01-31", periods=3, tz="UTC").tz_convert(
                "America/New_York"
            ),
            [23, 24, 25],
        ),
        # one, and several, time stamps between two steps
        ("D", None, pd.DatetimeIndex(["2024-01-31 06:00"]), [np.nan]),
        (
            "D",
            None,
            pd.DatetimeIndex(["2024-01-02 06:00", "2024-01-02 18:00", "2024-01-31"]),
            [np.nan, np.nan, 23],
        ),
        ("h", None, pd.DatetimeIndex(["2024-01-02 06:30"]), [np.nan]),
        # distant horizon, about two million hourly steps after the start
        ("h", None, pd.DatetimeIndex(["2024-01-02 06:00", "2261-01-01"]), [23, 24]),
        # distant past, for fixed steps, calendar steps, and multiple steps
        ("D", None, pd.DatetimeIndex(["1700-01-01"]), [4]),
        ("W-MON", None, pd.DatetimeIndex(["1700-01-04"]), [0]),
        ("2W-MON", None, pd.DatetimeIndex(["2023-12-18", "2023-12-25"]), [6, np.nan]),
        ("B", None, pd.DatetimeIndex(["1700-01-01"]), [6]),
        ("2MS", None, pd.DatetimeIndex(["2023-11-01", "2023-12-01"]), [6, np.nan]),
        # only one of horizon and training data has a time zone
        ("h", "UTC", pd.DatetimeIndex(["2024-01-02 06:00"]), [np.nan]),
        ("W-MON", None, pd.DatetimeIndex(["2024-08-05"], tz="UTC"), [np.nan]),
    ],
)
def test_naive_seasonal_last_absolute_horizon(freq, tz, fh, expected):
    """Test absolute horizons that are not a continuation of the training index."""
    index = pd.date_range("2024-01-01", periods=30, freq=freq, tz=tz)
    y = pd.Series(np.arange(30.0), index=index)
    fh_pred = ForecastingHorizon(fh, is_relative=False)
    y_pred = NaiveForecaster(strategy="last", sp=7).fit(y).predict(fh_pred)
    np.testing.assert_array_equal(y_pred, expected)
    assert list(y_pred.index) == list(fh)


@pytest.mark.skipif(
    not run_test_for_class(NaiveForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "start, freq, fh, expected",
    [
        # difference of the time stamps exceeds the range of pd.Timedelta
        ("1700-01-01", "h", pd.DatetimeIndex(["2200-01-01"]), 29),
        # position is not exact when converted to float
        ("2024-01-01", "ns", [2**53 + 3], 29),
    ],
)
def test_naive_seasonal_last_nanosecond_limits(start, freq, fh, expected):
    """Test horizons near the limits of nanosecond resolution and float precision."""
    start = np.datetime64(start, "ns")
    index = pd.date_range(start, periods=30, freq=freq)
    y = pd.Series(np.arange(30.0), index=index)
    fh_pred = ForecastingHorizon(fh, is_relative=isinstance(fh, list))
    y_pred = NaiveForecaster(strategy="last", sp=7).fit(y).predict(fh_pred)
    np.testing.assert_array_equal(y_pred, [expected])


@pytest.mark.skipif(
    not run_test_for_class(NaiveForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_insample_with_numpy_input():
    """Test insample prediction with numpy input."""
    y = np.random.random(1000)
    forecaster = NaiveForecaster()
    forecaster.fit(y)
    y_pred = forecaster.predict(np.arange(0, 10))
    assert len(y_pred) == 10
