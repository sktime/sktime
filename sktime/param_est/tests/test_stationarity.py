# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for stationarity parameter estimators."""

__author__ = ["fkiraly"]
import warnings

import pytest
from skbase.utils.dependencies import _check_estimator_deps

from sktime.datasets import load_airline
from sktime.param_est.stationarity import (
    StationarityADF,
    StationarityADFArch,
    StationarityDFGLS,
    StationarityKPSS,
    StationarityKPSSArch,
    StationarityPhillipsPerron,
    StationarityVarianceRatio,
    StationarityZivotAndrews,
)


@pytest.mark.skipif(
    not _check_estimator_deps(StationarityADF, severity="none"),
    reason="skip test if required soft dependencies not available",
)
def test_stationarity_adf():
    """Test StationarityADF on airline data, identical to docstring example."""
    X = load_airline()
    sty_est = StationarityADF()
    sty_est.fit(X)
    assert not sty_est.get_fitted_params()["stationary"]


@pytest.mark.skipif(
    not _check_estimator_deps(StationarityKPSS, severity="none"),
    reason="skip test if required soft dependencies not available",
)
def test_stationarity_kpss():
    """Test StationarityKPSS on airline data, identical to docstring example."""
    X = load_airline()
    sty_est = StationarityKPSS()
    sty_est.fit(X)
    assert not sty_est.get_fitted_params()["stationary"]


@pytest.mark.skipif(
    not _check_estimator_deps(StationarityADF, severity="none"),
    reason="skip test if required soft dependencies not available",
)
@pytest.mark.parametrize("estimator", [StationarityADF, StationarityKPSS])
def test_stationarity_no_future_warning(estimator):
    """Test that statsmodels tests are called without FutureWarning."""
    X = load_airline()
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        estimator().fit(X)


def test_run_stationarity_test_tuple_fallback():
    """Test that tuple returns of older statsmodels versions are supported."""
    from sktime.param_est.stationarity._statsmodels import _run_stationarity_test

    def old_style_test(x):
        return 1.5, 0.03, 4, "ignored"

    assert _run_stationarity_test(old_style_test, x=None) == (1.5, 0.03, 4)


ARCH_ESTIMATORS = [
    StationarityADFArch,
    StationarityDFGLS,
    StationarityKPSSArch,
    StationarityPhillipsPerron,
    StationarityVarianceRatio,
    StationarityZivotAndrews,
]


@pytest.mark.parametrize(
    "estimator",
    [
        pytest.param(
            est,
            marks=pytest.mark.skipif(
                not _check_estimator_deps(est, severity="none"),
                reason="skip test if required soft dependencies not available",
            ),
        )
        for est in ARCH_ESTIMATORS
    ],
)
def test_stationarity_arch_pvalue_fitted(estimator):
    """Test that arch based estimators expose the p-value as fitted parameter."""
    X = load_airline()
    sty_est = estimator()
    sty_est.fit(X)
    pvalue = sty_est.get_fitted_params()["pvalue"]
    assert 0 <= pvalue <= 1
