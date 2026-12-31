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


# TODO 1.5.0: remove this deprecation test once default of 'approximation' is False
@pytest.mark.skipif(
    not run_test_for_class(StatsForecastAutoARIMA),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_statsforecast_autoarima_approximation_deprecation() -> None:
    """Test deprecation warning for StatsForecastAutoARIMA approximation default."""
    import warnings

    y = pd.Series(np.arange(30, dtype=float) + np.sin(np.arange(30)))

    with pytest.warns(DeprecationWarning, match="approximation.*1\\.5\\.0"):
        default_model = StatsForecastAutoARIMA()
    assert default_model._get_statsforecast_params()["approximation"] is None

    # Explicit values must not emit DeprecationWarning during init or fit
    for approx_val in (None, False, True):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)
            model = StatsForecastAutoARIMA(approximation=approx_val, max_p=1, max_q=1)
            model.fit(y)
        dep_warnings = [
            w
            for w in caught
            if issubclass(w.category, DeprecationWarning)
            and "approximation" in str(w.message)
        ]
        assert dep_warnings == []
        assert model._get_statsforecast_params()["approximation"] is approx_val

    # Calling set_params to an explicit value should also silence the warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        default_model.set_params(approximation=False)
    dep_warnings = [
        w
        for w in caught
        if issubclass(w.category, DeprecationWarning)
        and "approximation" in str(w.message)
    ]
    assert dep_warnings == []
    assert default_model._get_statsforecast_params()["approximation"] is False


@pytest.mark.skipif(
    not run_test_for_class(StatsForecastAutoARIMA),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_statsforecast_autoarima_matches_statsforecast_long_series() -> None:
    """Verify StatsForecastAutoARIMA matches statsforecast AutoARIMA on long series.

    Regression test for issue #4598: statsforecast.models.AutoARIMA defaults to
    approximation=False, while approximation=None triggers approximation when
    len(y) > 150.
    """
    from statsforecast.models import AutoARIMA
    from statsforecast.utils import AirPassengers

    y = np.resize(AirPassengers, 288)

    # New default (approximation=False) matches native statsforecast.models.AutoARIMA()
    sf_pred = AutoARIMA().fit(y).predict(h=2)["mean"]
    sk_pred_false = (
        StatsForecastAutoARIMA(approximation=False).fit(y).predict(fh=[1, 2]).ravel()
    )
    np.testing.assert_allclose(sk_pred_false, sf_pred)

    # TODO 1.5.0: remove the approximation=None deprecation comparison below
    # During deprecation cycle, default retains approximation=None behaviour
    with pytest.warns(DeprecationWarning, match="approximation.*1\\.5\\.0"):
        sk_pred_default = StatsForecastAutoARIMA().fit(y).predict(fh=[1, 2]).ravel()
    sk_pred_none = (
        StatsForecastAutoARIMA(approximation=None).fit(y).predict(fh=[1, 2]).ravel()
    )
    sf_pred_none = AutoARIMA(approximation=None).fit(y).predict(h=2)["mean"]
    np.testing.assert_allclose(sk_pred_default, sk_pred_none)
    np.testing.assert_allclose(sk_pred_none, sf_pred_none)
