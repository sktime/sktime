"""Tests for Arps decline curve analysis forecasters."""

import numpy as np
import pandas as pd
import pytest

from sktime.forecasting.arps_dca import ArpsExponential, ArpsHyperbolic
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(ArpsExponential),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_decline_rate_per_day_for_any_datetime_resolution(unit):
    """Test the fitted decline rate is per day, whatever the datetime resolution."""
    start = np.datetime64("2020-01-01", unit)
    index = pd.DatetimeIndex(start + np.arange(30).astype("timedelta64[D]"))
    y = pd.Series(1000 * np.exp(-0.01 * np.arange(30)), index=index)

    forecaster = ArpsExponential().fit(y)

    np.testing.assert_allclose(forecaster.get_fitted_params()["Di"], 0.01, rtol=1e-6)


@pytest.mark.skipif(
    not run_test_for_class(ArpsHyperbolic),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_hyperbolic_cumulative_harmonic_limit():
    """A fitted harmonic decline should recover the integrated rate between horizons."""
    y = pd.Series(1000 / (1 + 0.1 * np.arange(20)))
    model = ArpsHyperbolic(output="cumulative", b_init=1.0).fit(y)
    forecast = model.predict(fh=[1, 2, 3])

    # Compare increments so the test is independent of the cumulative offset.
    expected = 10000 * np.log1p(0.1 * np.array([20, 21, 22]))
    np.testing.assert_allclose(np.diff(forecast), np.diff(expected), rtol=1e-6)


@pytest.mark.skipif(
    not run_test_for_class(ArpsHyperbolic),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_hyperbolic_cumulative_samples():
    """Integrate the rate independently for a batch of Monte Carlo parameters."""
    from scipy.integrate import quad

    t = np.array([0.0, 1.0, 10.0])
    b = np.array([0.5, np.nextafter(1.0, 0.0), 1.0, np.nextafter(1.0, 2.0), 1.5])
    expected = [
        [quad(ArpsHyperbolic._rate_func, 0, end, args=(1000, 0.1, bi))[0] for end in t]
        for bi in b
    ]
    with np.errstate(divide="raise", invalid="raise"):
        actual = ArpsHyperbolic._cum_func(t, 1000, 0.1, b[:, None])
    np.testing.assert_allclose(actual, expected, rtol=1e-12)


@pytest.mark.skipif(
    not run_test_for_class(ArpsHyperbolic),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_hyperbolic_cumulative_domain_endpoint():
    """For b > 1 the integral remains finite at 1 + b * Di * t = 0."""
    with np.errstate(divide="raise", invalid="raise"):
        actual = ArpsHyperbolic._cum_func(np.array([-1.0, 0.0]), 1000, 0.8, 1.25)
    np.testing.assert_allclose(actual, [-5000.0, 0.0])
