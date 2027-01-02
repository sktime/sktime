"""Test CurveFitForecaster."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

import numpy as np
import pandas as pd
import pytest

from sktime.forecasting.trend import CurveFitForecaster
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(CurveFitForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("origin", ["first_index", "unix_zero"])
@pytest.mark.parametrize("freq", ["15min", "h", "D", "W", "MS"])
def test_curve_fit_normalise_index_datetime(freq, origin):
    """Test that normalise_index keeps DatetimeIndex time points distinct.

    Normalising rescales time by a constant, so a series that is linear in time
    should still be extrapolated exactly. This fails if normalised time points are
    rounded, e.g., hourly time points to 0, 1, 1, 2, 3 instead of 0, 1, 2, 3, 4.
    """
    index = pd.date_range("2024-01-01", periods=48, freq=freq)
    elapsed = (index - index[0]) / (index[1] - index[0])
    y = pd.Series(10.0 + 3.0 * elapsed, index=index)
    y_train, y_test = y.iloc[:36], y.iloc[36:]

    x_seen = []

    def line(x, a, b):
        x_seen.append(np.asarray(x))
        return a * x + b

    forecaster = CurveFitForecaster(line, origin=origin, normalise_index=True)
    y_pred = forecaster.fit(y_train).predict(fh=range(1, 13))

    np.testing.assert_allclose(y_pred, y_test, rtol=1e-5)

    # first call is in fit, last call is in predict
    x = np.concatenate([x_seen[0], x_seen[-1]])
    np.testing.assert_allclose(np.diff(x), np.diff(elapsed), rtol=1e-5)
