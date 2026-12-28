"""ETS tests."""

__author__ = ["HYang1996"]

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal

from sktime.datasets import load_airline
from sktime.forecasting.ets import AutoETS
from sktime.tests.test_switch import run_test_for_class

# test results against R implementation on airline dataset
y = load_airline()

# dummy time series that results in infinite ICs
inf_ic_ts = pd.Series(
    10 * np.sin(np.array(range(0, 264)) / 10) + 12,
    pd.date_range("2017-01-01", periods=264, freq="W"),
)


@pytest.mark.skipif(
    not run_test_for_class(AutoETS),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_airline_default():
    """Default condition.

    fit <- ets(AirPassengers, model = "ZZZ")
    components: "M" "A" "M" "TRUE" (error, trend, season, damped)
    discrepancy lies in damped (True in R but False in statsmodels)
    """
    fit_result_R = ["mul", "add", "mul"]

    forecaster = AutoETS(auto=True, sp=12, n_jobs=-1)
    forecaster.fit(y)
    fitted_forecaster = forecaster._fitted_forecaster
    fit_result = [
        fitted_forecaster.error,
        fitted_forecaster.trend,
        fitted_forecaster.seasonal,
    ]

    assert_array_equal(fit_result_R, fit_result)


@pytest.mark.skipif(
    not run_test_for_class(AutoETS),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.xfail(reason="flaky results on linux")
def test_airline_allow_multiplicative_trend():
    """Allow multiplicative trend.

    fit <- ets(AirPassengers, model = "ZZZ",
    allow.multiplicative.trend = TRUE)
    components: "M" "M" "M" "TRUE"
    discrepancy lies in damped (True in R but False in statsmodels)
    Test failed on linux environment, fixed by fixing pandas==1.1.5 in #581
    """
    fit_result_R = ["mul", "mul", "mul"]

    forecaster = AutoETS(auto=True, sp=12, n_jobs=-1, allow_multiplicative_trend=True)
    forecaster.fit(y)
    fitted_forecaster = forecaster._fitted_forecaster
    fit_result = [
        fitted_forecaster.error,
        fitted_forecaster.trend,
        fitted_forecaster.seasonal,
    ]

    assert_array_equal(fit_result_R, fit_result)


@pytest.mark.skipif(
    not run_test_for_class(AutoETS),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_inf_ic_true():
    """Ignore infinite IC models when ignore_inf_ic is `True`."""
    forecaster = AutoETS(auto=True, sp=52, n_jobs=-1, ignore_inf_ic=True)
    forecaster.fit(inf_ic_ts)
    fitted_forecaster = forecaster._fitted_forecaster
    # check that none of the information criteria are infinite
    assert (
        np.isfinite(fitted_forecaster.aic)
        and np.isfinite(fitted_forecaster.bic)
        and np.isfinite(fitted_forecaster.aicc)
    )


@pytest.mark.skipif(
    not run_test_for_class(AutoETS),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.xfail
def test_inf_ic_false():
    """Don't ignore infinite IC models when ignore_inf_ic is False."""
    forecaster = AutoETS(auto=True, sp=52, n_jobs=-1, ignore_inf_ic=False)
    forecaster.fit(inf_ic_ts)
    fitted_forecaster = forecaster._fitted_forecaster
    # check that all of the information criteria are infinite
    assert (
        np.isinf(fitted_forecaster.aic)
        and np.isinf(fitted_forecaster.bic)
        and np.isinf(fitted_forecaster.aicc)
    )


@pytest.mark.skipif(
    not run_test_for_class(AutoETS),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_autoets_predict_interval_multiplicative():
    """Test predict_interval for multiplicative AutoETS, see #11467.

    Multiplicative models use simulated intervals, which failed when the
    seed was passed nested in simulate_kwargs.
    """
    y = load_airline()
    f = AutoETS(error="mul", trend="add", seasonal="mul", sp=12, random_state=42)
    f.fit(y)

    a = f.predict_interval(fh=[1, 2, 3], coverage=0.9)
    b = f.predict_interval(fh=[1, 2, 3], coverage=0.9)

    pd.testing.assert_frame_equal(a, b)


@pytest.mark.skipif(
    not run_test_for_class(AutoETS),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("params", [{"auto": True}, {"error": "mul"}])
def test_autoets_predict_quantiles_non_consecutive_fh(params):
    """Test predict_quantiles with an fh that does not start at 1, see #8134.

    Simulated intervals (e.g., multiplicative error, chosen by auto=True on
    airline) failed with a ValueError if fh did not start at 1.
    """
    f = AutoETS(n_jobs=1, random_state=42, **params)
    f.fit(y)

    full = f.predict_quantiles(fh=[1, 2, 3, 4, 5], alpha=[0.1, 0.9])
    part = f.predict_quantiles(fh=[2, 5], alpha=[0.1, 0.9])

    pd.testing.assert_frame_equal(part, full.iloc[[1, 4]])


@pytest.mark.skipif(
    not run_test_for_class(AutoETS),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("params", [{}, {"error": "mul"}])
def test_autoets_predict_quantiles_timedelta_fh(params):
    """Test predict_quantiles with an fh of durations, on daily data."""
    y_daily = pd.Series(
        y.to_numpy()[:60], index=pd.date_range("2020-01-01", periods=60, freq="D")
    )
    f = AutoETS(n_jobs=1, random_state=42, **params)
    f.fit(y_daily)

    full = f.predict_quantiles(fh=[1, 2, 3, 4, 5], alpha=[0.1, 0.9])
    part = f.predict_quantiles(fh=pd.to_timedelta([2, 5], unit="D"), alpha=[0.1, 0.9])

    pd.testing.assert_frame_equal(part, full.iloc[[1, 4]])


@pytest.mark.skipif(
    not run_test_for_class(AutoETS),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    ("fh", "expanded_fh", "expected_slice"),
    [
        ([0], [-1, 0], slice(1, None)),
        ([-3], [-3, -2], slice(None, -1)),
        ([-143], [-143, -142], slice(None, -1)),
        ([0, 1], [-1, 0, 1], slice(1, None)),
        ([0, 2, 5], [-1, 0, 2, 5], slice(1, None)),
    ],
)
def test_autoets_predict_interval_single_insample_step(fh, expanded_fh, expected_slice):
    """Test predict_interval when fh spans a single in-sample step, see #4092.

    statsmodels skips in-sample simulation when nsmooth == 1, raising ValueError
    or returning mismatched lengths when combined with out-of-sample steps.
    """
    from sktime.forecasting.base import ForecastingHorizon
    from sktime.forecasting.base.adapters import _StatsModelsAdapter

    f = AutoETS(error="mul", trend="add", seasonal="mul", sp=12, random_state=42)
    f.fit(y)

    intervals = f.predict_interval(fh=fh, coverage=0.9)
    exp_intervals = _StatsModelsAdapter._predict_interval(
        f,
        ForecastingHorizon(expanded_fh, is_relative=True, freq=f.fh.freq),
        None,
        [0.9],
    ).iloc[expected_slice]

    pd.testing.assert_frame_equal(intervals, exp_intervals)
    assert np.isfinite(intervals.to_numpy()).all()
    assert (
        intervals[(y.name, 0.9, "lower")] <= intervals[(y.name, 0.9, "upper")]
    ).all()


@pytest.mark.skipif(
    not run_test_for_class(AutoETS),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_autoets_4092_auto_multiplicative_insample():
    """Test AutoETS #4092 parameter set with single-step in-sample fh."""
    from sktime.utils._testing.forecasting import make_forecasting_problem

    y_train = make_forecasting_problem(index_type="range")
    forecaster = AutoETS(
        error="mul",
        trend="mul",
        damped_trend=True,
        seasonal="mul",
        sp=2,
        initialization_method="heuristic",
        maxiter=100,
        auto=True,
        information_criterion="bic",
        allow_multiplicative_trend=True,
        random_state=42,
    )
    forecaster.fit(y_train)

    for fh in [[-3], [0]]:
        intervals = forecaster.predict_interval(fh=fh, coverage=0.9)
        assert intervals.shape == (1, 2)
        assert np.isfinite(intervals.to_numpy()).all()
