"""Tests for ComposableTimeSeriesForestRegressor."""

__author__ = ["shubham5080"]

import numpy as np
import pytest

from sktime.regression.compose import ComposableTimeSeriesForestRegressor
from sktime.tests.test_switch import run_test_for_class
from sktime.utils._testing.panel import make_regression_problem


@pytest.mark.skipif(
    not run_test_for_class(ComposableTimeSeriesForestRegressor),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_ctsf_regressor_numpy3d_inner_mtype():
    """Regression: X_inner_mtype is numpy3D; nested_univ dropped (#10716)."""
    X, y = make_regression_problem(
        n_instances=8, n_timepoints=12, return_numpy=True, random_state=0
    )
    assert X.ndim == 3

    reg = ComposableTimeSeriesForestRegressor(n_estimators=3, random_state=0)
    assert reg.get_tag("X_inner_mtype") == "numpy3D"

    reg.fit(X, y)
    y_pred = reg.predict(X)
    assert y_pred.shape == (X.shape[0],)
    assert np.all(np.isfinite(y_pred))


@pytest.mark.skipif(
    not run_test_for_class(ComposableTimeSeriesForestRegressor),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_ctsf_regressor_bootstrap_oob_score():
    """OOB scoring requires bootstrap trees fitted on sampled instances only."""
    X, y = make_regression_problem(
        n_instances=16, n_timepoints=12, return_numpy=True, random_state=0
    )
    reg = ComposableTimeSeriesForestRegressor(
        n_estimators=20,
        bootstrap=True,
        oob_score=True,
        random_state=0,
    )
    reg.fit(X, y)
    assert np.isfinite(reg.oob_score_)
    assert reg.oob_prediction_.shape == (X.shape[0],)
    assert np.all(np.isfinite(reg.oob_prediction_))


@pytest.mark.skipif(
    not run_test_for_class(ComposableTimeSeriesForestRegressor),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_ctsf_regressor_oob_skips_trees_without_holdout():
    """A bootstrap tree that draws every instance has no OOB rows to score."""
    X = np.random.default_rng(41).normal(size=(4, 1, 16))
    y = X.mean(axis=(1, 2))
    reg = ComposableTimeSeriesForestRegressor(
        n_estimators=20, bootstrap=True, oob_score=True, random_state=1
    )
    reg.fit(X, y)
    assert np.isfinite(reg.oob_score_)
    assert reg.oob_prediction_.shape == (4,)
    assert np.all(np.isfinite(reg.oob_prediction_))
