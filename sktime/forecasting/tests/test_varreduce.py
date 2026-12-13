"""Tests for VARReduce."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR

from sktime.datasets import load_longley
from sktime.forecasting.var import VAR
from sktime.forecasting.var_reduce import VARReduce
from sktime.tests.test_switch import run_test_for_class

__author__ = ["meraldoantonio"]


@pytest.mark.skipif(
    not run_test_for_class([VAR, VARReduce]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_VAR_against_statsmodels():
    """Compares default VARReduce to statmodels VAR."""
    y = load_longley()[1]

    y_var = VAR().fit_predict(y, fh=3)
    y_varr = VARReduce().fit_predict(y, fh=3)
    np.testing.assert_allclose(y_var.values, y_varr.values)


@pytest.mark.skipif(not run_test_for_class(VARReduce), reason="run if changed")
def test_varreduce_update_fixed_params():
    """Use the new lags for both fitted values and recursive predictions."""
    # The fitted one-lag model maps (x, y) to (-y, x).
    cycle = [[1, 0], [0, 1], [-1, 0], [0, -1]]
    y = pd.DataFrame(cycle * 3 + [[2, 0], [0, 3]], columns=["x", "y"])
    forecaster = VARReduce().fit(y.iloc[:12])
    forecaster.update(y.iloc[12:], update_params=False)

    pred = forecaster.predict(fh=[-1, 0, 1, 3])
    expected = pd.DataFrame(
        [[1, 0], [0, 2], [-3, 0], [3, 0]],
        index=[12, 13, 14, 16],
        columns=y.columns,
        dtype=float,
    )
    pd.testing.assert_frame_equal(pred, expected)


@pytest.mark.skipif(not run_test_for_class(VARReduce), reason="run if changed")
@pytest.mark.parametrize("remember_data", [False, True])
@pytest.mark.parametrize(
    "regressor",
    [
        None,
        SVR(),
        RandomForestRegressor(n_estimators=5, warm_start=True, random_state=42),
    ],
)
def test_varreduce_update_refit(remember_data, regressor):
    """Refitting includes observations from previous fixed-parameter updates."""
    y = pd.DataFrame(
        np.random.default_rng(42).normal(size=(24, 2)),
        index=pd.period_range("2020-01", periods=24, freq="M"),
    )
    forecaster = VARReduce(lags=2, regressor=regressor)
    forecaster.set_config(remember_data=remember_data)
    forecaster.fit(y.iloc[:20])
    forecaster.update(y.iloc[20:23], update_params=False)
    forecaster.update(y.iloc[23:], update_params=True)

    fh = [1, 3]
    expected = forecaster.clone().fit(y).predict(fh)
    pd.testing.assert_frame_equal(forecaster.predict(fh), expected)
