# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for seasonality parameter estimators."""

__author__ = ["fkiraly"]

import numpy as np
import pandas as pd
import pytest
from skbase.utils.dependencies import _check_estimator_deps

from sktime.datasets import load_airline
from sktime.param_est.seasonality import (
    SeasonalityACF,
    SeasonalityACFqstat,
    SeasonalityCanovaHansen,
)


def _make_stable_seasonal_series(sp=12, n_obs=240, random_state=12345):
    """Generate a deterministic seasonal series with stable seasonality."""
    rng = np.random.default_rng(random_state)
    t = np.arange(n_obs) + 1
    signal = 2.0 * np.sin(2 * np.pi * t / sp)
    signal = signal + 0.3 * np.cos(4 * np.pi * t / sp)
    noise = rng.normal(scale=0.2, size=n_obs)
    return signal + noise


def _make_seasonal_unit_root_series(sp=12, n_obs=480, random_state=0):
    """Generate a series with a seasonal unit root at period ``sp``."""
    rng = np.random.default_rng(random_state)
    y = np.zeros(n_obs)
    innovations = rng.normal(scale=1.0, size=n_obs)

    for i in range(sp, n_obs):
        y[i] = y[i - sp] + innovations[i]

    return y


@pytest.mark.skipif(
    not _check_estimator_deps(SeasonalityACF, severity="none"),
    reason="skip test if required soft dependencies not available",
)
def test_seasonality_acf():
    """Test SeasonalityACF on airline data."""
    X = load_airline().diff()[1:]
    sp_est = SeasonalityACF()
    sp_est.fit(X)

    assert sp_est.get_fitted_params()["sp"] == 12
    actual = sp_est.get_fitted_params()["sp_significant"]
    expected = np.array([12, 11])
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.skipif(
    not _check_estimator_deps(SeasonalityACF, severity="none"),
    reason="skip test if required soft dependencies not available",
)
def test_seasonality_acf_pipeline():
    """Test SeasonalityACF pipeline on airline data."""
    from sktime.transformations.difference import Differencer

    X = load_airline()
    sp_est = Differencer() * SeasonalityACF()
    sp_est.fit(X)
    assert sp_est.get_fitted_params()["sp"] == 12
    actual = sp_est.get_fitted_params()["sp_significant"]
    expected = np.array([12, 11])
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.skipif(
    not _check_estimator_deps(SeasonalityACFqstat, severity="none"),
    reason="skip test if required soft dependencies not available",
)
def test_seasonality_acf_qstat():
    """Test SeasonalityACFqstat on airline data."""
    X = load_airline().diff()[1:]
    sp_est = SeasonalityACFqstat(candidate_sp=[3, 7, 12])
    sp_est.fit(X)

    actual = sp_est.get_fitted_params()["sp_significant"]
    expected = np.array([12, 7, 3])
    np.testing.assert_array_equal(actual, expected)


def test_seasonality_canova_hansen_stable_seasonality():
    """Test Canova-Hansen on a stable seasonal process."""
    X = _make_stable_seasonal_series()
    sp_est = SeasonalityCanovaHansen(sp=12)
    sp_est.fit(X)

    fitted = sp_est.get_fitted_params()
    assert fitted["sp"] == 12
    assert fitted["D"] == 0
    assert fitted["seasonal_unit_root"] is False
    assert fitted["critical_value"] == pytest.approx(2.7391007)
    assert fitted["test_statistic"] < fitted["critical_value"]


def test_seasonality_canova_hansen_seasonal_unit_root():
    """Test Canova-Hansen on a seasonal unit root process."""
    X = _make_seasonal_unit_root_series()
    sp_est = SeasonalityCanovaHansen(sp=12)
    sp_est.fit(X)

    fitted = sp_est.get_fitted_params()
    assert fitted["sp"] == 12
    assert fitted["D"] == 1
    assert fitted["seasonal_unit_root"] is True
    assert fitted["test_statistic"] > fitted["critical_value"]


def _textbook_canova_hansen(x, sp):
    """Joint statistic of Canova and Hansen (1995), from its definition."""
    n = len(x)
    t = np.arange(1, n + 1)
    f = np.column_stack(
        [np.cos(2 * np.pi * j * t / sp) for j in range(1, sp // 2 + 1)]
        + [np.sin(2 * np.pi * j * t / sp) for j in range(1, (sp - 1) // 2 + 1)]
    )
    design = np.column_stack([np.ones(n), f])
    resid = x - design @ np.linalg.solve(design.T @ design, design.T @ x)
    scores = [f_t * e_t for f_t, e_t in zip(f, resid)]

    m = int(np.round(sp * (n / 100) ** 0.25))
    omega = np.zeros((sp - 1, sp - 1))
    for s in range(n):
        for r in range(max(0, s - m), min(n, s + m + 1)):
            omega += (1 - abs(s - r) / (m + 1)) * np.outer(scores[s], scores[r]) / n

    stat, partial_sum = 0, np.zeros(sp - 1)
    for score in scores:
        partial_sum = partial_sum + score
        stat += partial_sum @ np.linalg.solve(omega, partial_sum) / n**2
    return stat


@pytest.mark.parametrize("sp", [2, 3, 4, 7, 12])
def test_seasonality_canova_hansen_statistic(sp):
    """Test the statistic against its definition, for even and odd periods."""
    X = np.random.default_rng(sp).normal(size=120)
    sp_est = SeasonalityCanovaHansen(sp=sp).fit(pd.Series(X))
    assert sp_est.test_statistic_ == pytest.approx(_textbook_canova_hansen(X, sp))


@pytest.mark.parametrize("term", [np.cos, np.sin])
@pytest.mark.parametrize("frequency", [1, 2, 3])
def test_seasonality_canova_hansen_detects_break_odd_sp(frequency, term):
    """Test that a changing pattern is detected at every frequency of an odd period."""
    t = np.arange(1, 701)
    noise = np.random.default_rng(0).normal(size=700)
    X = pd.Series(noise + 1.5 * term(2 * np.pi * frequency * t / 7) * (t > 350))
    assert SeasonalityCanovaHansen(sp=7).fit(X).D_ == 1


def test_seasonality_canova_hansen_scale_invariant():
    """Test that the statistic does not depend on the units of the series."""
    X = _make_seasonal_unit_root_series()
    stat = SeasonalityCanovaHansen(sp=12).fit(pd.Series(X)).test_statistic_
    for scale in [1e-200, 1e-9, 1e9, 1e200]:
        sp_est = SeasonalityCanovaHansen(sp=12).fit(pd.Series(X * scale))
        assert sp_est.test_statistic_ == pytest.approx(stat)
        assert sp_est.D_ == 1


def test_seasonality_canova_hansen_location_invariant():
    """Test that a large offset does not hide a changing pattern."""
    X = np.round(_make_seasonal_unit_root_series())
    stat = SeasonalityCanovaHansen(sp=12).fit(pd.Series(X)).test_statistic_
    sp_est = SeasonalityCanovaHansen(sp=12).fit(pd.Series(X + 1e15))
    assert sp_est.test_statistic_ == pytest.approx(stat)
    assert sp_est.D_ == 1


def test_seasonality_canova_hansen_exact_seasonality():
    """Test that a noise-free seasonal pattern counts as stable."""
    for offset in [0, 1e9]:
        X = pd.Series(np.tile([3.0, 1.0, 4.0, 1.5], 30) + offset)
        sp_est = SeasonalityCanovaHansen(sp=4).fit(X)
        assert sp_est.test_statistic_ == 0
        assert sp_est.D_ == 0


def test_seasonality_canova_hansen_short_series_warns():
    """Test that a series too short for the test is reported."""
    sp_est = SeasonalityCanovaHansen(sp=12)
    with pytest.warns(UserWarning, match="at least 29 observations, got 20"):
        sp_est.fit(pd.Series(np.arange(20.0)))
    assert np.isnan(sp_est.test_statistic_)
    assert sp_est.D_ == 0
