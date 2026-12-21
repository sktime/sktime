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
    StatsForecastAutoARIMA,
    StatsForecastAutoCES,
    StatsForecastMSTL,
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
    not run_test_for_class(StatsForecastAutoARIMA),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_statsforecast_autoarima_evaluate_exogenous_matches_oos_predict():
    """Predict with train+test X, as ``evaluate`` does, must match test-only X.

    Regression test for #5894. ``evaluate`` passes exogenous data covering the
    training window and the forecast horizon. StatsForecast expects only the
    future exogenous rows, so using the leading training rows silently returns
    the wrong forecasts.
    """
    from sktime.forecasting.model_evaluation import evaluate
    from sktime.split import SingleWindowSplitter

    n_train, horizon = 24, 6
    index = pd.RangeIndex(n_train + horizon)
    x = np.concatenate(
        [np.linspace(-1.0, 1.0, n_train), np.linspace(8.0, 10.0, horizon)]
    )
    X = pd.DataFrame({"x": x}, index=index)
    y = pd.Series(2.0 + 3.0 * x, index=index, name="y")

    y_train, y_test = y.iloc[:n_train], y.iloc[n_train:]
    X_train, X_test = X.iloc[:n_train], X.iloc[n_train:]
    fh = list(range(1, horizon + 1))
    forecaster = StatsForecastAutoARIMA(
        d=0,
        max_p=0,
        max_q=0,
        max_P=0,
        max_Q=0,
        start_p=0,
        start_q=0,
        seasonal=False,
        stepwise=False,
        n_jobs=1,
    )
    forecaster.fit(y_train, X=X_train, fh=fh)

    y_pred_oos = forecaster.predict(fh=fh, X=X_test)
    y_pred_full_x = forecaster.predict(fh=fh, X=X)
    pd.testing.assert_series_equal(y_pred_full_x, y_pred_oos)

    cv = SingleWindowSplitter(fh=fh)
    results = evaluate(
        forecaster=forecaster.clone(),
        y=y,
        X=X,
        cv=cv,
        return_data=True,
    )
    pd.testing.assert_series_equal(results["y_pred"].iloc[0], y_pred_oos)
    np.testing.assert_allclose(y_pred_oos.to_numpy(), y_test.to_numpy(), atol=0.2)


@pytest.mark.skipif(
    not run_test_for_class(StatsForecastAutoARIMA),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_statsforecast_autoarima_predict_numpy_future_exogenous():
    """Future-only numpy ``X`` must predict after conversion to a default RangeIndex.

    ``_check_X_y`` converts numpy ``X`` to a DataFrame indexed ``0..n-1``.
    Selecting rows by absolute forecast labels such as ``24..26`` then raises
    ``KeyError``. Predictions must match the same future values given as an
    indexed DataFrame.
    """
    n_train, horizon = 24, 3
    x_train = np.linspace(-1.0, 1.0, n_train)
    x_future = np.linspace(8.0, 10.0, horizon)
    y_train = 2.0 + 3.0 * x_train
    fh = list(range(1, horizon + 1))
    forecaster = StatsForecastAutoARIMA(
        d=0,
        max_p=0,
        max_q=0,
        max_P=0,
        max_Q=0,
        start_p=0,
        start_q=0,
        seasonal=False,
        stepwise=False,
        n_jobs=1,
    )
    forecaster.fit(y_train, X=x_train.reshape(-1, 1), fh=fh)

    X_future_np = x_future.reshape(-1, 1)
    y_pred_np = forecaster.predict(fh=fh, X=X_future_np)
    y_int_np = forecaster.predict_interval(fh=fh, X=X_future_np, coverage=0.9)

    X_future_df = pd.DataFrame(
        {"x": x_future}, index=pd.RangeIndex(n_train, n_train + horizon)
    )
    y_pred_df = forecaster.predict(fh=fh, X=X_future_df)
    y_int_df = forecaster.predict_interval(fh=fh, X=X_future_df, coverage=0.9)

    np.testing.assert_allclose(np.asarray(y_pred_np), np.asarray(y_pred_df))
    np.testing.assert_allclose(np.asarray(y_int_np), np.asarray(y_int_df))
