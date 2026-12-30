"""Tests for StatsForecast.

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.statsforecast import (
    StatsForecastAutoCES,
    StatsForecastMSTL,
    StatsForecastSeasonalExponentialSmoothing,
)
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(StatsForecastMSTL),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@patch("statsforecast.models.AutoETS", autospec=True)
def test_statsforecast_mstl(mock_autoets):
    """
    Check that StatsForecast MSTL adapter calls trend forecaster with
    the correct arguments.
    """
    from sktime.datasets import load_airline

    y = load_airline()

    predict = mock_autoets.return_value.predict
    predict.return_value = {
        "mean": np.arange(36, dtype=np.float64),
        "lo-95.0": np.arange(36, dtype=np.float64),
        "hi-95.0": np.arange(36, dtype=np.float64),
    }

    model = StatsForecastMSTL(season_length=[12])

    if not model.get_tag("capability:pred_int"):
        return

    model.fit(y)
    if _check_soft_dependencies("pandas>=2.2.0", severity="none"):
        freq = "ME"
    else:
        freq = "M"
    fh_index = pd.PeriodIndex(pd.date_range("1961-01", periods=36, freq=freq))
    fh = ForecastingHorizon(fh_index, is_relative=False)
    model.predict_interval(fh, coverage=0.95)
    predict.assert_called_with(36, X=None, level=[95.0])


@pytest.mark.skipif(
    not run_test_for_class(StatsForecastMSTL),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "fh",
    [[1, 2, 3], [1], 0, 5, None],
    ids=["valid fh", "different fh predict", "in-sample", "scalar", "None fh"],
)
def test_statsforecast_mstl_with_fh(request, fh):
    """
    Check that StatsForecast MSTL adapter calls trend forecaster with
    the correct arguments.
    """
    from sklearn.ensemble import GradientBoostingRegressor

    from sktime.datasets import load_airline
    from sktime.forecasting.compose import make_reduction

    y = load_airline()

    regressor = GradientBoostingRegressor()
    reduction_forecaster = make_reduction(
        regressor, window_length=15, strategy="direct"
    )

    model = StatsForecastMSTL(
        season_length=[3, 12], trend_forecaster=reduction_forecaster
    )

    try:
        # fit with fh passed to model
        model.fit(y, fh=fh)
    except NotImplementedError:
        assert "in-sample" in request.node.name, (
            "Unexpected exception raised - should have failed with "
            "NotImplementedError, DirectTabularRegressionForecaster "
            "can not perform in-sample prediction ..."
        )
        return
    except ValueError:
        assert "None fh" in request.node.name, (
            "Unexpected exception raised - should have failed with ValueError, "
            "The forecasting horizon `fh` must be passed to `fit` of ..."
        )
        return
    if "different fh predict" in request.node.name:
        # predict with different fh
        fh.append(2)
        with pytest.raises(
            ValueError,
            match="A different forecasting horizon `fh` has been provided",
        ):
            model.predict(fh=fh)
    else:
        model.predict(fh=fh)


@pytest.mark.skipif(
    not run_test_for_class(StatsForecastAutoCES),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_constant_series_prediction_with_ces() -> None:
    """Test that StatsForecastAutoCES can predict constant series."""
    dummy_past_data = pd.Series([2] * 10)

    ces_model = StatsForecastAutoCES()
    _ = ces_model.fit(dummy_past_data)

    dummy_future_predictions = ces_model.predict(fh=range(5))

    # StatsForecast switches from CES to Naive if the series is constant
    assert np.all(dummy_future_predictions == 2)


@pytest.mark.skipif(
    not run_test_for_class(StatsForecastSeasonalExponentialSmoothing),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "y, expected_fitted, expected_forecast",
    [
        # complete seasons, observations per position: (1, 3, 5) and (2, 4, 6)
        ([1, 2, 3, 4, 5, 6], [np.nan, np.nan, 1, 2, 2, 3], [3.5, 4.5, 3.5]),
        # incomplete season at the start, first observation is not used
        ([1, 2, 3, 4, 5, 6, 7], [np.nan] * 3 + [2, 3, 3, 4], [4.5, 5.5, 4.5]),
    ],
    ids=["complete seasons", "incomplete season"],
)
def test_seasonal_exponential_smoothing_values(y, expected_fitted, expected_forecast):
    """Check in-sample and out-of-sample predictions against hand-computed values."""
    y = pd.Series(y, dtype="float64")
    forecaster = StatsForecastSeasonalExponentialSmoothing(season_length=2, alpha=0.5)
    forecaster.fit(y)

    y_fitted = forecaster.predict(fh=ForecastingHorizon(y.index, is_relative=False))
    y_pred = forecaster.predict(fh=[1, 2, 3])

    np.testing.assert_allclose(y_fitted, expected_fitted)
    np.testing.assert_allclose(y_pred, expected_forecast)


@pytest.mark.skipif(
    not run_test_for_class(StatsForecastSeasonalExponentialSmoothing),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("fh", [[1, 2], [0], [-1, 0, 1]])
def test_seasonal_exponential_smoothing_short_series(fh):
    """Check that predictions are nan if the series is shorter than one season."""
    y = pd.Series([1.0, 2.0])
    forecaster = StatsForecastSeasonalExponentialSmoothing(season_length=4, alpha=0.5)

    y_pred = forecaster.fit(y).predict(fh=fh)

    assert len(y_pred) == len(fh)
    assert y_pred.isna().all()


@pytest.mark.skipif(
    not run_test_for_class(StatsForecastSeasonalExponentialSmoothing),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("h", [1, 5, 7])
def test_seasonal_exponential_smoothing_pred_int(h):
    """Check that intervals need ``prediction_intervals`` and match statsforecast."""
    from statsforecast.models import SeasonalExponentialSmoothing
    from statsforecast.utils import ConformalIntervals

    from sktime.datasets import load_airline

    y = load_airline()
    params = {"season_length": 12, "alpha": 0.5}

    without_intervals = StatsForecastSeasonalExponentialSmoothing(**params)
    assert not without_intervals.get_tag("capability:pred_int")

    params["prediction_intervals"] = ConformalIntervals(n_windows=2, h=h)
    forecaster = StatsForecastSeasonalExponentialSmoothing(**params)
    assert forecaster.get_tag("capability:pred_int")
    assert not forecaster.get_tag("capability:pred_int:insample")

    # non-contiguous horizon, to check that the right steps are selected
    pred_int = forecaster.fit(y).predict_interval(fh=[2, 5], coverage=0.9)

    expected = SeasonalExponentialSmoothing(**params).fit(y.to_numpy(dtype="float64"))
    expected = expected.predict(h=max(h, 5), level=[90])
    np.testing.assert_allclose(pred_int.iloc[:, 0], expected["lo-90"][[1, 4]])
    np.testing.assert_allclose(pred_int.iloc[:, 1], expected["hi-90"][[1, 4]])


@pytest.mark.skipif(
    not run_test_for_class(StatsForecastSeasonalExponentialSmoothing),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("dtype, max_step", [("int8", 127), ("uint8", 255)])
def test_seasonal_exponential_smoothing_pred_int_small_int_fh(dtype, max_step):
    """Check that the largest step does not overflow if fh has a small integer type."""
    from statsforecast.utils import ConformalIntervals

    forecaster = StatsForecastSeasonalExponentialSmoothing(
        season_length=2,
        alpha=0.5,
        prediction_intervals=ConformalIntervals(n_windows=2, h=1),
    )
    forecaster.fit(pd.Series(np.arange(20, dtype="float64")))
    fh = ForecastingHorizon(pd.Index([2, max_step], dtype=dtype), is_relative=True)

    pred_int = forecaster.predict_interval(fh=fh)

    expected = forecaster.predict_interval(fh=[2, max_step])
    np.testing.assert_allclose(pred_int, expected)
    assert list(pred_int.index) == list(expected.index)


@pytest.mark.skipif(
    not run_test_for_class(StatsForecastSeasonalExponentialSmoothing),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_seasonal_exponential_smoothing_pred_int_invalid_fh():
    """Check that horizons without intervals raise informative errors."""
    from statsforecast.utils import ConformalIntervals

    forecaster = StatsForecastSeasonalExponentialSmoothing(
        season_length=2,
        alpha=0.5,
        prediction_intervals=ConformalIntervals(n_windows=2, h=3),
    )
    forecaster.fit(pd.Series(np.arange(20, dtype="float64")))

    with pytest.raises(ValueError, match="only up to 3 steps ahead"):
        forecaster.predict_interval(fh=[1, 4])
    with pytest.raises(NotImplementedError, match="in-sample"):
        forecaster.predict_interval(fh=[0, 1])
