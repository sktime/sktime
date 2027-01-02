"""Tests for TSB estimator."""

import numpy as np
import pandas as pd
import pytest

from sktime.datasets import load_PBS_dataset
from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.tsb import TSB
from sktime.tests.test_switch import run_test_for_class

pytestmark = pytest.mark.skipif(
    not run_test_for_class(TSB),
    reason="run test only if softdeps are present and incrementally (if requested)",
)


@pytest.mark.parametrize(
    "index",
    [
        pd.RangeIndex(10, 19),
        pd.period_range("2024-01", periods=9, freq="M"),
        pd.date_range("2024-01-01", periods=9, freq="D"),
    ],
)
@pytest.mark.parametrize("relative", [True, False])
@pytest.mark.parametrize("steps", [[-5, -4, -3, -2, -1, 0], [-4, -2, 0, 1, 3], [1, 3]])
def test_tsb_historical_forecasts(index, relative, steps):
    """Each observed date uses the forecast made before seeing its demand."""
    y = pd.Series([0, 0, 4, 0, 2, 0], index=index[:6], name="sales")
    model = TSB(alpha=0.5, beta=0.5).fit(y)
    # At the first sale, p goes from 1/8 to 9/16 and demand size is 4.
    # The second sale changes size to 3 and probability to 41/64.
    forecasts = np.array([0, 0, 0, 2.25, 1.125, 1.921875] + [0.9609375] * 3)
    positions = len(y) - 1 + np.asarray(steps)
    dates = index[positions]
    fh = steps if relative else ForecastingHorizon(dates, is_relative=False)
    expected = pd.Series(forecasts[positions], index=dates, name="sales")
    pd.testing.assert_series_equal(model.predict(fh), expected, check_freq=False)


@pytest.mark.parametrize("remember_data", [True, False])
def test_tsb_residuals_match_prefix_forecasts(remember_data):
    """Later observations cannot affect earlier one-step forecasts."""
    y = pd.Series([6, 0, 0, 3, 18, 0, 2], name="sales")
    model = TSB().set_config(remember_data=remember_data).fit(y)
    forecasts = [0.0] + [
        TSB().fit(y.iloc[:i]).predict([1]).iloc[0] for i in range(1, len(y))
    ]
    residuals = model.predict_residuals(None if remember_data else y)
    pd.testing.assert_series_equal(residuals, y - np.asarray(forecasts))


def test_tsb_irregular_dates():
    """Gaps in observed dates have no fitted forecast."""
    y = pd.Series([4, 0, 2, 0], index=[10, 13, 14, 18])
    fh = ForecastingHorizon([9, 10, 12, 13, 18, 19], is_relative=False)
    actual = TSB(alpha=0.5, beta=0.5).fit(y).predict(fh)
    expected = pd.Series([np.nan, 0, np.nan, 3, 2.0625, 1.03125], index=fh.to_pandas())
    pd.testing.assert_series_equal(actual, expected)


@pytest.mark.parametrize(
    "alpha, beta, fh, expected_forecast",
    [
        (0.1, 0.1, np.array([10]), 0.015194),
        (0.4, 0.05, np.array([5]), 0.106244),
        (0.5, 0.05, np.array([15]), 0.116315),
    ],
)
def test_TSB(alpha, beta, fh, expected_forecast):
    """
    Test TSB forecaster.
    """
    y = load_PBS_dataset()
    forecaster = TSB(alpha, beta)
    forecaster.fit(y)
    y_pred = forecaster.predict(fh=fh)
    np.testing.assert_almost_equal(
        y_pred, np.full(len(fh), expected_forecast), decimal=5
    )
