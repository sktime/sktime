"""Regression tests for CINNForecaster's prediction randomness."""

import numpy as np
import pandas as pd
import pytest

from sktime.forecasting.cinn import CINNForecaster
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(CINNForecaster),
    reason="run if soft dependencies are present and estimator tests are enabled",
)
def test_deterministic_cinn_predict_preserves_numpy_rng():
    """Deterministic predictions must not reseed the process-global generator."""
    t = np.arange(20.0)
    y = pd.Series(
        t + np.sin(t),
        index=pd.period_range("2024-01-01", periods=len(t), freq="D"),
    )
    model = CINNForecaster.create_test_instance().set_params(
        deterministic=True,
        sample_dim=4,
        batch_size=16,
        encoded_cond_size=4,
        val_split=0,
        n_coupling_layers=1,
        sp_list=[4],
    )
    model.fit(y)

    state_before = np.random.get_state()
    try:
        first = model.predict(fh=[1, 2, 3, 4])
        second = model.predict(fh=[1, 2, 3, 4])
        state_after = np.random.get_state()
    finally:
        np.random.set_state(state_before)

    pd.testing.assert_series_equal(first, second, check_exact=True)
    assert all(
        np.array_equal(before, after)
        for before, after in zip(state_before, state_after)
    )
