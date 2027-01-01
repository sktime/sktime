# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for stationarity parameter estimators."""

__author__ = ["fkiraly"]

import numpy as np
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


@pytest.mark.skipif(
    not _check_estimator_deps(StationarityVarianceRatio, severity="none"),
    reason="skip test if required soft dependencies not available",
)
def test_stationarity_variance_ratio_direction():
    """Test StationarityVarianceRatio on series with known stationarity.

    The null of the variance ratio test is a random walk. White noise rejects it
    with a variance ratio below one, a random walk typically does not reject it,
    and a unit root series with positively autocorrelated increments rejects it
    with a variance ratio above one.
    """
    rng = np.random.default_rng(0)
    noise = rng.standard_normal(500)
    momentum = np.zeros(500)
    for t in range(1, 500):
        momentum[t] = 0.5 * momentum[t - 1] + noise[t]

    def _stationary(y):
        return StationarityVarianceRatio().fit(y).stationary_

    assert _stationary(noise)
    assert not _stationary(np.cumsum(noise))
    assert not _stationary(np.cumsum(momentum))
