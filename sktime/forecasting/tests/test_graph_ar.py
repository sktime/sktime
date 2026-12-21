# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for the correlation graph autoregressive forecaster."""

import numpy as np
import pandas as pd
import pytest

from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.graph_ar import GraphARForecaster
from sktime.tests.test_switch import run_test_for_class

pytestmark = pytest.mark.skipif(
    not run_test_for_class(GraphARForecaster), reason="Estimator unavailable"
)


def _example_series():
    signal = np.arange(16, dtype=float)
    return pd.DataFrame(
        {"up": signal, "down": -signal, "flat": np.full(16, 5.0)},
        index=pd.period_range("2020-01", periods=16, freq="M"),
    )


def test_graph_ar_signed_edges_and_constant_series():
    """Perfectly anticorrelated series connect; a constant series is isolated."""
    forecaster = GraphARForecaster(epochs=2, random_state=0).fit(_example_series())

    np.testing.assert_allclose(
        forecaster.adjacency_,
        [[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    )
    assert np.isfinite(forecaster.predict(fh=[1, 2])).all().all()


def test_graph_ar_sparse_absolute_horizon():
    """A sparse absolute horizon selects the corresponding recursive predictions."""
    y = _example_series()
    forecaster = GraphARForecaster(epochs=2, random_state=0).fit(y)
    dense = forecaster.predict(fh=[1, 2, 3, 4])
    sparse = forecaster.predict(fh=dense.index[[1, 3]])

    pd.testing.assert_frame_equal(sparse, dense.iloc[[1, 3]])
    pd.testing.assert_index_equal(sparse.columns, y.columns)


def test_graph_ar_updates_context_without_refitting():
    """New observations change the lag window while the graph remains fixed."""
    y = _example_series()
    forecaster = GraphARForecaster(epochs=2, random_state=0).set_config(
        remember_data=False
    )
    forecaster.fit(y.iloc[:-1])
    old_graph = forecaster.adjacency_.copy()
    before = forecaster.predict(fh=[2])

    forecaster.update(y.iloc[[-1]], update_params=False)
    after = forecaster.predict(fh=[1])

    pd.testing.assert_index_equal(after.index, before.index)
    np.testing.assert_array_equal(forecaster.adjacency_, old_graph)
    assert not np.allclose(after, before)


def test_graph_ar_supplied_weights_are_normalized_without_mutating_input():
    """An explicit graph retains direction and sign after row normalization."""
    weights = np.array([[9, 2, -6], [0, 0, 0], [5, 0, 0]], dtype=float)
    original = weights.copy()
    forecaster = GraphARForecaster(adjacency=weights, epochs=2, random_state=0)
    forecaster.fit(_example_series())

    np.testing.assert_array_equal(weights, original)
    np.testing.assert_allclose(
        forecaster.adjacency_, [[0, 0.25, -0.75], [0, 0, 0], [1, 0, 0]]
    )


def test_graph_ar_rejects_a_graph_with_the_wrong_size():
    """An explicit graph must have one row and column per target series."""
    forecaster = GraphARForecaster(adjacency=np.eye(2), epochs=2, random_state=0)

    with pytest.raises(ValueError, match="one row and column per series"):
        forecaster.fit(_example_series())


@pytest.mark.parametrize("remember_data", [False, True])
def test_graph_ar_rejects_different_update_columns(remember_data):
    """Reject missing, extra, and renamed targets before changing the forecast."""
    y = _example_series()
    update = y.iloc[[-1]]
    forecaster = GraphARForecaster(epochs=2, random_state=0).set_config(
        remember_data=remember_data
    )
    forecaster.fit(y.iloc[:-1])
    expected = forecaster.predict(fh=[1])

    for invalid in (
        update.drop(columns="flat"),
        update.assign(extra=0.0),
        update.rename(columns={"flat": "different"}),
        update["up"],
        update[["up", "down"]].to_numpy(),
    ):
        with pytest.raises(ValueError, match="same target columns"):
            forecaster.update(invalid)
        pd.testing.assert_frame_equal(forecaster.predict(fh=[1]), expected)

    forecaster.update(update)
    pd.testing.assert_index_equal(forecaster.predict(fh=[1]).columns, y.columns)


def test_graph_ar_refit_preserves_graph_after_reordered_update():
    """A reordered update re-fits with the original node identities."""
    y = _example_series().loc[:, ["flat", "up", "down"]]
    weights = np.array([[0, 1, 0], [0, 0, -1], [0, 0, 0]])
    forecaster = GraphARForecaster(adjacency=weights, epochs=2, random_state=0)
    forecaster.set_config(remember_data=True).fit(y.iloc[:-1])
    expected = forecaster.clone().fit(y).predict(fh=[1, 2])
    reordered = y.iloc[[-1]].loc[:, ["down", "flat", "up"]]

    forecaster.update(reordered, update_params=True)

    np.testing.assert_array_equal(forecaster.adjacency_, weights)
    pd.testing.assert_frame_equal(forecaster.predict(fh=[1, 2]), expected)


@pytest.mark.parametrize("rows", [[-2], slice(-6, None, 2), slice(-5, None, 2)])
def test_graph_ar_past_update_keeps_forecast_dates_aligned(rows):
    """A historical correction keeps the cutoff at the latest observation."""
    y = _example_series().set_axis(pd.date_range("2020-01-01", periods=16, freq="D"))
    forecaster = GraphARForecaster(epochs=2, random_state=0).set_config(
        remember_data=False
    )
    forecaster.fit(y)
    expected = forecaster.predict(fh=[1])
    correction = y.iloc[rows].assign(up=100.0)

    forecaster.update(correction, update_params=False)

    actual = forecaster.predict(fh=[1])
    pd.testing.assert_index_equal(actual.index, expected.index)
    assert not np.allclose(actual, expected)


def test_graph_ar_array_updates_append_observations():
    """Array updates have an implicit index and append to the fitted history."""
    y = _example_series().reset_index(drop=True).to_numpy()
    forecaster = GraphARForecaster(epochs=2, random_state=0).set_config(
        remember_data=True
    )
    forecaster.fit(y[:-1])
    expected = forecaster.clone().fit(y).predict(fh=[1, 2])

    forecaster.update(y[-1:])

    assert forecaster.cutoff[0] == len(y) - 1
    np.testing.assert_allclose(forecaster.predict(fh=[1, 2]), expected)


@pytest.mark.parametrize("index_kind", ["integer", "period", "datetime"])
def test_graph_ar_array_update_after_dataframe_fit(index_kind):
    """Unlabeled updates use the fitted order and continue the fitted index."""
    y = _example_series()
    if index_kind == "integer":
        y = y.reset_index(drop=True)
    elif index_kind == "datetime":
        y = y.set_axis(pd.date_range("2020-01-01", periods=len(y), freq="D"))
    y = y.loc[:, ["down", "up", "flat"]]
    weights = np.array([[0, 1, 0], [0, 0, -1], [0, 0, 0]])
    forecaster = GraphARForecaster(adjacency=weights, epochs=2, random_state=0)
    forecaster.set_config(remember_data=True).fit(y.iloc[:-2])
    expected = forecaster.clone().fit(y).predict(fh=[1, 2])

    forecaster.update(y.iloc[-2:].to_numpy())

    assert forecaster.cutoff[0] == y.index[-1]
    actual = forecaster.predict(fh=[1, 2])
    assert isinstance(actual, np.ndarray)
    np.testing.assert_allclose(actual, expected.to_numpy())


def test_graph_ar_rejects_array_update_with_unknown_timestamp_frequency():
    """An array cannot supply timestamps when the fitted frequency is unknown."""
    index = pd.date_range("2020-01-01", periods=17, freq="D").delete(-2)
    y = _example_series().set_axis(index)
    forecaster = GraphARForecaster(epochs=2, random_state=0).fit(y)
    fh = ForecastingHorizon([1], freq="D")
    expected = forecaster.predict(fh)

    with pytest.raises(ValueError, match="known frequency"):
        forecaster.update(y.iloc[[-1]].to_numpy())

    pd.testing.assert_frame_equal(forecaster.predict(fh), expected)


def test_graph_ar_single_timestamp_update_keeps_fitted_frequency():
    """A one-row update may have no frequency metadata of its own."""
    index = pd.date_range("2020-01-01", periods=16, freq="D")
    y = _example_series().set_axis(index)
    forecaster = GraphARForecaster(epochs=2, random_state=0).fit(y.iloc[:-1])
    update = y.iloc[[-1]].set_axis(pd.DatetimeIndex([index[-1]]))

    forecaster.update(update, update_params=False)

    expected_index = pd.date_range("2020-01-17", periods=2, freq="D")
    pd.testing.assert_index_equal(forecaster.predict(fh=[1, 2]).index, expected_index)


@pytest.mark.parametrize("explicit_frequency", [False, True])
def test_graph_ar_preserves_state_after_off_frequency_update(explicit_frequency):
    """Reject an off-grid timestamp before advancing cutoff or storing data."""
    index = pd.date_range("2020-01-01", periods=17, freq="MS")
    y = _example_series().set_axis(index[:-1])
    forecaster = GraphARForecaster(epochs=2, random_state=0)
    forecaster.set_config(remember_data=True).fit(y)
    expected = forecaster.predict(fh=[1, 2])
    history = forecaster._y.copy()
    update = y.iloc[[-1]].set_axis(pd.DatetimeIndex([index[-1]]))
    invalid = update.set_axis(update.index + pd.Timedelta(days=1))
    if explicit_frequency:
        daily_index = pd.date_range(invalid.index[0], periods=2, freq="D")
        invalid = y.iloc[-2:].set_axis(daily_index)

    with pytest.raises(ValueError, match="frequency"):
        forecaster.update(invalid, update_params=False)

    pd.testing.assert_frame_equal(forecaster._y, history)
    pd.testing.assert_frame_equal(forecaster.predict(fh=[1, 2]), expected)

    forecaster.update(update, update_params=False)

    assert forecaster.cutoff[0] == index[-1]
    assert forecaster.cutoff.freq == index.freq
