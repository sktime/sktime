# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Regression tests for ensemble weights at observed timestamps."""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import nnls
from sklearn.linear_model import LinearRegression

from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.compose import make_reduction
from sktime.forecasting.naive import NaiveForecaster
from sktime.forecasting.online_learning import OnlineEnsembleForecaster
from sktime.forecasting.online_learning._prediction_weighted_ensembler import (
    NNLSEnsemble,
)
from sktime.forecasting.trend import PolynomialTrendForecaster


def _online_data(kind, positions):
    if kind == "integer":
        index = pd.RangeIndex(20)
    elif kind == "period":
        index = pd.period_range("2020-01", periods=20, freq="M")
    else:
        index = pd.date_range("2020-01-01", periods=20, freq="D")
    train = pd.Series(np.arange(10, dtype=float), index=index[:10])
    updates = pd.Series(np.array(positions, dtype=float), index=index[positions])
    return train, updates


@pytest.mark.parametrize("kind", ["integer", "period", "datetime"])
@pytest.mark.parametrize("positions", [[12, 14], [10, 11]])
def test_online_ensemble_weights_use_actual_observation_timestamps(kind, positions):
    """Only the contiguous update is currently aligned to the correct forecasts."""
    train, updates = _online_data(kind, positions)
    algorithm = NNLSEnsemble(n_estimators=2)
    ensemble = OnlineEnsembleForecaster(
        [("last", NaiveForecaster()), ("trend", PolynomialTrendForecaster(degree=1))],
        ensemble_algorithm=algorithm,
    ).fit(train)
    fh = ForecastingHorizon(updates.index, is_relative=False)
    expected = np.column_stack(
        [model.predict(fh) for _, model in ensemble.forecasters_]
    ).T
    ensemble.update(updates, update_params=False)
    np.testing.assert_allclose(algorithm.total_y_pred, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("kind", ["integer", "period", "datetime"])
@pytest.mark.parametrize("positions", [[12, 14], [10, 12], [15]])
def test_online_forecast_uses_weights_learned_at_observed_times(kind, positions):
    """Compare the final public forecast with independently optimized weights."""
    train, updates = _online_data(kind, positions)
    algorithm = NNLSEnsemble(n_estimators=2)
    ensemble = OnlineEnsembleForecaster(
        [("last", NaiveForecaster()), ("trend", PolynomialTrendForecaster(degree=1))],
        ensemble_algorithm=algorithm,
    ).fit(train)
    fh = ForecastingHorizon(updates.index, is_relative=False)
    predictions = np.column_stack([f.predict(fh) for _, f in ensemble.forecasters_])
    weights, _ = nnls(predictions, updates.to_numpy())
    ensemble.update(updates, update_params=False)
    next_fh = ForecastingHorizon([1], freq=train.index)
    next_predictions = np.column_stack(
        [f.predict(next_fh) for _, f in ensemble.forecasters_]
    )
    expected = next_predictions @ weights
    actual = ensemble.predict(next_fh)
    np.testing.assert_allclose(actual.to_numpy(), expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("kind", ["integer", "period", "datetime"])
def test_multiple_sparse_weight_updates_use_the_current_cutoff(kind):
    """Later update batches remain aligned after the cutoff advances."""
    train, first = _online_data(kind, [12, 14])
    _, second = _online_data(kind, [16, 19])
    algorithm = NNLSEnsemble(n_estimators=2)
    ensemble = OnlineEnsembleForecaster(
        [("last", NaiveForecaster()), ("trend", PolynomialTrendForecaster(degree=1))],
        ensemble_algorithm=algorithm,
    ).fit(train)
    expected_parts = []
    for updates in (first, second):
        fh = ForecastingHorizon(updates.index, is_relative=False, freq=train.index)
        expected_parts.append(
            np.column_stack([f.predict(fh) for _, f in ensemble.forecasters_]).T
        )
        ensemble.update(updates, update_params=False)
    np.testing.assert_allclose(
        algorithm.total_y_pred, np.concatenate(expected_parts, axis=1), atol=1e-10
    )


@pytest.mark.parametrize("kind", ["integer", "period", "datetime"])
@pytest.mark.parametrize("positions", [[10, 11], [12, 14]])
def test_online_weight_update_preserves_required_relative_horizon(kind, positions):
    """Direct reducers retain the relative horizon supplied during fitting."""
    train, updates = _online_data(kind, positions)
    fh = np.array(positions) - 9
    algorithm = NNLSEnsemble(n_estimators=2)
    reducer = make_reduction(LinearRegression(), strategy="direct", window_length=3)
    ensemble = OnlineEnsembleForecaster(
        [("direct", reducer), ("last", NaiveForecaster())],
        ensemble_algorithm=algorithm,
    ).fit(train, fh=fh)
    expected = np.column_stack(
        [model.predict(fh) for _, model in ensemble.forecasters_]
    ).T
    ensemble.update(updates, update_params=False)
    np.testing.assert_allclose(algorithm.total_y_pred, expected, atol=1e-10)
