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
from sktime.transformations.subset import ColumnSelect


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
def test_column_ensemble_predict_keeps_y_column_order():
    """predict columns follow y in fit, not the order of the forecasters list."""
    y = pd.DataFrame(
        {"sales": np.arange(1000.0, 1020.0), "cost": np.arange(20.0)},
        index=pd.period_range("2000-01", periods=20, freq="M"),
    )
    forecasters = [
        ("fc", NaiveForecaster(), "cost"),
        ("fs", NaiveForecaster(), "sales"),
    ]
    y_pred = ColumnEnsembleForecaster(forecasters).fit(y, fh=[1, 2]).predict()

    assert list(y_pred.columns) == ["sales", "cost"]
    np.testing.assert_array_equal(y_pred["sales"], [1019.0, 1019.0])
    np.testing.assert_array_equal(y_pred["cost"], [19.0, 19.0])


@pytest.mark.skipif(
    not run_test_for_class(ColumnEnsembleForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_column_ensemble_proba_keeps_y_column_order():
    """Probabilistic outputs follow y in fit, and stay aligned with predict."""
    y = pd.DataFrame({"sales": [0.0, 1.0, 2.0], "cost": [0.0, 10.0, 20.0]})

    def _fit(columns):
        fcs = [(col, NaiveForecaster(), col) for col in columns]
        return ColumnEnsembleForecaster(fcs).fit(y, fh=[1, 2])

    same_order = _fit(["sales", "cost"])
    reversed_order = _fit(["cost", "sales"])

    for method, kwargs in [
        ("predict_var", {}),
        ("predict_var", {"cov": True}),
        ("predict_interval", {"coverage": [0.5, 0.9]}),
        ("predict_quantiles", {"alpha": [0.1, 0.5]}),
    ]:
        expected = getattr(same_order, method)(**kwargs)
        actual = getattr(reversed_order, method)(**kwargs)
        pd.testing.assert_frame_equal(actual, expected)

    # default predict_proba combines predict and predict_var by position
    pred_dist = reversed_order.predict_proba(fh=[1])
    assert list(pred_dist.mean().columns) == ["sales", "cost"]
    np.testing.assert_allclose(pred_dist.mean().to_numpy(), [[2.0, 20.0]])
    np.testing.assert_allclose(pred_dist.var().to_numpy(), [[1.0, 100.0]])


@pytest.mark.skipif(
    not run_test_for_class(ColumnEnsembleForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "selectors",
    [["c", "b", "a"], [2, 0, 1], [["c", "a"], ["b"]], [["c", "b", "a"]], [[2, 0], [1]]],
)
def test_column_ensemble_proba_aligned_for_selectors(selectors):
    """Means and variances stay aligned for scalar, integer and list selectors."""
    y = pd.DataFrame({"a": [0.0, 1, 2], "b": [0.0, 10, 20], "c": [0.0, 100, 200]})
    fcs = [(str(i), NaiveForecaster(), sel) for i, sel in enumerate(selectors)]
    pred_dist = ColumnEnsembleForecaster(fcs).fit(y, fh=[1]).predict_proba()

    assert list(pred_dist.mean().columns) == ["a", "b", "c"]
    np.testing.assert_allclose(pred_dist.mean().to_numpy(), [[2.0, 20.0, 200.0]])
    np.testing.assert_allclose(pred_dist.var().to_numpy(), [[1.0, 100.0, 10000.0]])


@pytest.mark.skipif(
    not run_test_for_class(ColumnEnsembleForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_column_ensemble_keeps_order_of_partial_output():
    """Outputs that do not contain all variables of y are not reordered."""
    y = pd.DataFrame({"a": [0.0, 1, 2], "b": [0.0, 10, 20], "c": [0.0, 100, 200]})
    subset_fcst = NaiveForecaster() * ColumnSelect(["c", "b"])
    fcst = ColumnEnsembleForecaster([("f", subset_fcst, ["a", "b", "c"])])

    assert list(fcst.fit(y, fh=[1]).predict().columns) == ["c", "b"]
