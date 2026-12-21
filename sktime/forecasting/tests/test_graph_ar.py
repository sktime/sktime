# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for the correlation graph autoregressive forecaster."""

import numpy as np
import pandas as pd
import pytest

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
