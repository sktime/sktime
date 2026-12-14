# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for johansen parameter estimator."""

__author__ = ["OldPatrick"]

import numpy as np
import pandas as pd
import pytest
from skbase.utils.dependencies import _check_estimator_deps

from sktime.datasets import load_airline
from sktime.param_est.cointegration import (
    EngleGrangerCointegration,
    JohansenCointegration,
    PhillipsOuliarisCointegration,
)


@pytest.mark.skipif(
    not _check_estimator_deps(JohansenCointegration, severity="none"),
    reason="skip test if required soft dependencies not available",
)
def test_cointegration():
    """Test Cointegration on airline data."""
    X = load_airline()
    X2 = X.shift(1).bfill()
    df = pd.DataFrame({"X": X, "X2": X2})
    coint_est = JohansenCointegration()
    coint_est.fit(df)

    assert list(coint_est.get_fitted_params()["ind"]) == [0, 1]
    actual = coint_est.get_fitted_params()["ind"]
    expected = [0, 1]
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.skipif(
    not _check_estimator_deps(JohansenCointegration, severity="none"),
    reason="skip test if required soft dependencies not available",
)
def test_against_statsmodels():
    """Compare sktime's cointegration wrapper against statsmodels cointegration"""
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    X = load_airline()
    X2 = X.shift(1).bfill()
    df = pd.DataFrame({"X": X, "X2": X2})
    coint_est = JohansenCointegration(det_order=0, k_ar_diff=0)
    coint_est.fit(df)

    sktime_coint = coint_est.get_fitted_params()["cvm"]
    statsmodels_coint = coint_johansen(endog=df, det_order=0, k_ar_diff=0).cvm

    np.testing.assert_array_equal(sktime_coint, statsmodels_coint)


@pytest.mark.skipif(
    not _check_estimator_deps(EngleGrangerCointegration, severity="none"),
    reason="skip test if required soft dependencies not available",
)
def test_engle_granger_cointegration():
    """Test Engle-Granger Cointegration on airline data."""
    from arch.unitroot.cointegration import engle_granger

    X = load_airline()
    y = X.shift(1).bfill()

    coint_est = EngleGrangerCointegration()
    coint_est.fit(X=X, y=y)

    params = coint_est.get_fitted_params()
    arch_res = engle_granger(y=y, x=X)
    assert params["test_statistic"] == pytest.approx(arch_res.stat)
    assert params["pvalue"] == pytest.approx(arch_res.pvalue)
    assert params["cointegrated"] is bool(arch_res.pvalue < coint_est.p_threshold)


@pytest.mark.skipif(
    not _check_estimator_deps(PhillipsOuliarisCointegration, severity="none"),
    reason="skip test if required soft dependencies not available",
)
def test_phillips_ouliaris_cointegration():
    """Test Phillips-Ouliaris Cointegration on airline data."""
    from arch.unitroot.cointegration import phillips_ouliaris

    X = load_airline()
    y = X.shift(1).bfill()

    coint_est = PhillipsOuliarisCointegration()
    coint_est.fit(X=X, y=y)

    params = coint_est.get_fitted_params()
    arch_res = phillips_ouliaris(y=y, x=X)
    assert params["test_statistic"] == pytest.approx(arch_res.stat)
    assert params["pvalue"] == pytest.approx(arch_res.pvalue)
    assert params["cointegrated"] is bool(arch_res.pvalue < coint_est.p_threshold)


@pytest.mark.skipif(
    not _check_estimator_deps(EngleGrangerCointegration, severity="none"),
    reason="skip test if required soft dependencies not available",
)
@pytest.mark.parametrize(
    "estimator_cls",
    [EngleGrangerCointegration, PhillipsOuliarisCointegration],
)
def test_cointegration_numpy_y_with_pandas_X(estimator_cls):
    """Test positional numpy y aligns with indexed pandas X."""
    X = load_airline()
    y = X.shift(1).bfill()

    est_series = estimator_cls().fit(X=X, y=y)
    est_numpy = estimator_cls().fit(X=X, y=y.to_numpy())

    assert est_numpy.test_statistic_ == pytest.approx(est_series.test_statistic_)
    assert est_numpy.pvalue_ == pytest.approx(est_series.pvalue_)

    with pytest.raises(ValueError, match="same length"):
        estimator_cls().fit(X=X, y=y.to_numpy()[:-1])
