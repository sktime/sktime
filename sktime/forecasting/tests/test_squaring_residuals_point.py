"""Regression tests for point-model training in SquaringResiduals."""

import numpy as np
import pandas as pd
import pytest

from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.naive import NaiveForecaster
from sktime.forecasting.squaring_residuals import SquaringResiduals
from sktime.forecasting.trend import TrendForecaster
from sktime.tests.test_switch import run_test_for_class

pytestmark = pytest.mark.skipif(
    not run_test_for_class(SquaringResiduals),
    reason="run only if softdeps are present and incrementally (if requested)",
)


def _make_y(index_kind):
    index = {
        "range": pd.RangeIndex(12),
        "period": pd.period_range("2020-01", periods=12, freq="M"),
        "datetime": pd.date_range("2020-01-01", periods=12, freq="D"),
    }[index_kind]
    return pd.Series(
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 100.0, 200.0, 300.0],
        index=index,
        name="y",
    )


@pytest.mark.parametrize("index_kind", ["range", "period", "datetime"])
@pytest.mark.parametrize("initial_window", [2, 5])
@pytest.mark.parametrize("strategy", ["square", "abs"])
@pytest.mark.parametrize("point_model", [NaiveForecaster(), TrendForecaster()])
@pytest.mark.parametrize("absolute", [False, True])
def test_point_model_uses_full_history(
    index_kind, initial_window, strategy, point_model, absolute
):
    """Calibration windows do not truncate the final point model, see #12040."""
    y = _make_y(index_kind)
    fh = ForecastingHorizon(y.index[10:], is_relative=False) if absolute else [1, 2]
    train = y.iloc[:10]
    wrapped = SquaringResiduals(
        forecaster=point_model,
        residual_forecaster=NaiveForecaster(strategy="mean"),
        initial_window=initial_window,
        strategy=strategy,
    ).fit(train, fh=fh)
    expected = point_model.clone().fit(train, fh=fh).predict()
    pd.testing.assert_series_equal(wrapped.predict(), expected)
    pd.testing.assert_index_equal(wrapped.forecaster_.cutoff, wrapped.cutoff)


@pytest.mark.parametrize("index_kind", ["range", "period", "datetime"])
def test_point_model_refits_after_repeated_updates(index_kind):
    """Parameter-updating calls refit the point model on all observations seen."""
    y = _make_y(index_kind)
    model = SquaringResiduals(forecaster=NaiveForecaster(), initial_window=2)
    model.fit(y.iloc[:8], fh=[1])
    model.update(y.iloc[8:10])
    model.update(y.iloc[10:])
    expected = NaiveForecaster().fit(y, fh=[1]).predict()
    pd.testing.assert_series_equal(model.predict(), expected)
    pd.testing.assert_index_equal(model.forecaster_.cutoff, model.cutoff)


@pytest.mark.parametrize("strategy", ["square", "abs"])
def test_final_point_fit_preserves_calibration(strategy):
    """Refitting the point model does not replace the rolling residual targets."""
    y = _make_y("range").iloc[:10]
    model = SquaringResiduals(
        forecaster=NaiveForecaster(),
        residual_forecaster=NaiveForecaster(strategy="mean"),
        initial_window=2,
        strategy=strategy,
    ).fit(y, fh=[1])
    residuals = y.diff().iloc[2:]
    targets = residuals**2 if strategy == "square" else residuals.abs()
    np.testing.assert_allclose(model._res_forecasters[1].predict([1]), targets.mean())
    np.testing.assert_allclose(model.predict(), 100.0)
