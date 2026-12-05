#!/usr/bin/env python3 -u
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file).
"""Unit tests of ColumnEnsembleForecaster functionality."""

__author__ = ["GuzalBulatova", "canbooo", "fkiraly"]

import numpy as np
import pandas as pd
import pytest

from sktime.forecasting.compose import ColumnEnsembleForecaster, YfromX
from sktime.forecasting.naive import NaiveForecaster
from sktime.forecasting.trend import PolynomialTrendForecaster
from sktime.tests.test_switch import run_test_for_class, run_test_module_changed


@pytest.mark.skipif(
    not run_test_for_class(ColumnEnsembleForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "forecasters",
    [
        [
            ("trend", PolynomialTrendForecaster(), 0),
            ("naive", NaiveForecaster(), 1),
            ("ses", NaiveForecaster(strategy="mean"), 2),
        ]
    ],
)
@pytest.mark.parametrize(
    "fh", [(np.arange(1, 11)), (np.arange(1, 33)), (np.arange(1, 3))]
)
def test_column_ensemble_shape(forecasters, fh):
    """Check the shape of the returned prediction."""
    y = pd.DataFrame(np.random.randint(0, 100, size=(100, 3)), columns=list("ABC"))
    forecaster = ColumnEnsembleForecaster(forecasters)
    forecaster.fit(y, fh=fh)
    actual = forecaster.predict()
    assert actual.shape == (len(fh), y.shape[1])


@pytest.mark.skipif(
    not run_test_for_class(ColumnEnsembleForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "forecasters",
    [
        [
            ("trend", PolynomialTrendForecaster(), 0),
            ("naive1", NaiveForecaster(), 1),
            ("naive", NaiveForecaster(), 0),
        ],
        [("trend", PolynomialTrendForecaster(), 0), ("naive", NaiveForecaster(), 1)],
    ],
)
def test_invalid_forecasters_indices(forecasters):
    """Check if invalid forecaster indices return correct Error."""
    y = pd.DataFrame(np.random.randint(0, 100, size=(100, 3)), columns=list("ABC"))
    forecaster = ColumnEnsembleForecaster(forecasters=forecasters)
    with pytest.raises(ValueError, match=r"column"):
        forecaster.fit(y, fh=2)


@pytest.mark.skipif(
    not run_test_for_class(ColumnEnsembleForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_column_ensemble_string_cols():
    """Check that ColumnEnsembleForecaster works with string columns."""
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    fc = ColumnEnsembleForecaster(
        [(f"trans_{col}", NaiveForecaster(), col) for col in "ab"]
    )
    fc.fit(df, fh=[1, 42])
    fc.predict()


@pytest.mark.skipif(
    not run_test_for_class(ColumnEnsembleForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_column_ensemble_multivariate_and_int():
    """Check that ColumnEnsembleForecaster works with string columns."""
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6], "c": [7, 8, 9]})
    fc = ColumnEnsembleForecaster(
        [("ab", NaiveForecaster(), ["a", 1]), ("c", NaiveForecaster(), np.int64(2))]
    )
    fc.fit(df, fh=[1, 42])
    fc.predict()


@pytest.mark.skipif(
    not run_test_for_class([ColumnEnsembleForecaster, YfromX])
    and not run_test_module_changed("sktime.transformations.hierarchical.aggregate")
    and not run_test_module_changed("sktime.transformations.hierarchical.reconcile"),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_column_ensemble_hierarchical():
    """Tests column ensemble with hierarchical reconciliation, see bug #3784."""
    from sktime.datatypes import get_examples
    from sktime.datatypes._utilities import get_window
    from sktime.transformations.hierarchical.aggregate import Aggregator
    from sktime.transformations.hierarchical.reconcile import Reconciler

    X = get_examples("pd_multiindex_hier")[0]
    y = get_examples("pd_multiindex_hier")[1]

    X_train = get_window(X, lag=1)
    y_train = get_window(y, lag=1)

    exog_fcst = YfromX.create_test_instance()

    f = Aggregator() * (Aggregator() ** exog_fcst) * Reconciler()

    f_hat = ColumnEnsembleForecaster(f)
    f_hat.fit(y=y_train, X=X_train, fh=1)


@pytest.mark.skipif(
    not run_test_for_class(ColumnEnsembleForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_column_ensemble_predict_var_columns():
    """Check predict_var columns for cov=False and cov=True."""
    index = pd.date_range("2020-01-01", periods=10, freq="D")
    y = pd.DataFrame(
        {
            "a": np.linspace(1.0, 10.0, 10),
            "b": np.linspace(2.0, 20.0, 10),
            "c": np.linspace(3.0, 15.0, 10),
        },
        index=index,
    )
    fh = [1, 2]

    fc = ColumnEnsembleForecaster(NaiveForecaster()).fit(y, fh=fh)
    var_no_cov = fc.predict_var(fh=fh, cov=False)
    assert not isinstance(var_no_cov.columns, pd.MultiIndex)
    assert var_no_cov.columns.equals(y.columns)

    expected_var_a = (
        NaiveForecaster().fit(y[["a"]], fh=fh).predict_var(fh=fh, cov=False)
    )
    np.testing.assert_allclose(var_no_cov["a"], expected_var_a.iloc[:, 0])

    var_cov = fc.predict_var(fh=fh, cov=True)
    assert isinstance(var_cov.columns, pd.MultiIndex)
    assert var_cov.columns.nlevels == 2
    assert list(var_cov.columns.get_level_values(0).unique()) == ["a", "b", "c"]


@pytest.mark.skipif(
    not run_test_for_class(ColumnEnsembleForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "forecasters,cols",
    [
        (
            [("ab", NaiveForecaster(), ["a", 1]), ("c", NaiveForecaster(), 2)],
            ["a", "b", "c"],
        ),
        ([("ab", NaiveForecaster(), ["a", "b"])], ["a", "b"]),
    ],
)
def test_column_ensemble_probabilistic_multicol_tuples(forecasters, cols):
    """Check probabilistic methods work when tuples index multiple columns."""
    index = pd.date_range("2020-01-01", periods=10, freq="D")
    y_full = pd.DataFrame(
        {
            "a": np.linspace(1.0, 10.0, 10),
            "b": np.linspace(2.0, 20.0, 10),
            "c": np.linspace(3.0, 15.0, 10),
        },
        index=index,
    )
    y = y_full[cols]
    fh = [1, 2]

    fc = ColumnEnsembleForecaster(forecasters).fit(y, fh=fh)

    pred_var = fc.predict_var(fh=fh, cov=False)
    assert not isinstance(pred_var.columns, pd.MultiIndex)
    assert list(pred_var.columns) == cols

    pred_q = fc.predict_quantiles(fh=fh, alpha=[0.1, 0.9])
    assert isinstance(pred_q.columns, pd.MultiIndex)
    assert pred_q.columns.nlevels == 2
    assert list(pred_q.columns.get_level_values(0).unique()) == cols

    pred_int = fc.predict_interval(fh=fh, coverage=0.8)
    assert isinstance(pred_int.columns, pd.MultiIndex)
    assert pred_int.columns.nlevels == 3
    assert list(pred_int.columns.get_level_values(0).unique()) == cols

    pred_var_cov = fc.predict_var(fh=fh, cov=True)
    assert isinstance(pred_var_cov.columns, pd.MultiIndex)
    assert pred_var_cov.columns.nlevels == 2
    assert list(pred_var_cov.columns.get_level_values(0).unique()) == cols

    ref = NaiveForecaster().fit(y, fh=fh)
    pd.testing.assert_frame_equal(
        pred_q, ref.predict_quantiles(fh=fh, alpha=[0.1, 0.9])
    )
    pd.testing.assert_frame_equal(pred_int, ref.predict_interval(fh=fh, coverage=0.8))
