# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for seasonality parameter estimators."""

__author__ = ["fkiraly"]

import numpy as np
import pytest
from skbase.utils.dependencies import _check_estimator_deps

from sktime.datasets import load_airline
from sktime.param_est.seasonality import SeasonalityACF, SeasonalityACFqstat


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


@pytest.fixture(params=[SeasonalityACF, SeasonalityACFqstat])
def acf_estimator(request):
    """Run lag selection checks for the CI and Ljung-Box estimators."""
    if not _check_estimator_deps(request.param, severity="none"):
        pytest.skip("statsmodels is required")
    return request.param


@pytest.mark.parametrize("candidate", [24, np.int64(24), [48, 24]])
@pytest.mark.parametrize("nlags", [None, 3, 60])
def test_explicit_acf_lags(acf_estimator, candidate, nlags):
    """The requested lags determine the ACF length, even beyond the default."""
    X = np.tile(np.random.default_rng(912).normal(size=24), 10)
    model = acf_estimator(candidate_sp=candidate, nlags=nlags).fit(X)
    candidates = np.atleast_1d(candidate)
    assert len(model.acf_) == max(candidates) + 1
    assert set(model.sp_significant_) == set(candidates)
    assert model.sp_ in candidates
    if acf_estimator is SeasonalityACFqstat:
        np.testing.assert_array_equal(model.qstat_cand_, model.qstat_[candidates - 1])
        np.testing.assert_array_equal(
            model.pvalues_cand_, model.pvalues_[candidates - 1]
        )


@pytest.mark.parametrize(
    "candidate, ci_lags, qstat_lags",
    [(7, [7], [7]), (14, [], [14]), ([7, 14], [7], [14, 7])],
)
def test_weekly_acf_candidates(acf_estimator, candidate, ci_lags, qstat_lags):
    """Check lags 7 and 14 on four weeks of daily observations."""
    X = np.tile([1, 1, 1, 1, 1, 0, 0], 4)
    model = acf_estimator(candidate_sp=candidate).fit(X)
    expected = ci_lags if acf_estimator is SeasonalityACF else qstat_lags
    np.testing.assert_array_equal(model.sp_significant_, expected)
    assert model.sp_ == (expected[0] if expected else 1)


@pytest.mark.parametrize(
    "missing, nlags", [("drop", None), ("drop", 100), ("DROP", 100)]
)
def test_acf_drop_missing(acf_estimator, missing, nlags):
    """Dropping missing observations gives the same lag tests as a compact series."""
    X = np.array([1.0, np.nan, 0, np.nan, 1, 0, 1, 0, np.nan, 0])
    observed = X[np.isfinite(X)]
    model = acf_estimator(missing=missing, nlags=nlags).fit(X)
    expected = acf_estimator(nlags=len(observed) - 1).fit(observed)
    np.testing.assert_allclose(model.acf_, expected.acf_)
    np.testing.assert_allclose(model.confint_, expected.confint_)
    np.testing.assert_array_equal(model.sp_significant_, expected.sp_significant_)
    if acf_estimator is SeasonalityACFqstat:
        np.testing.assert_allclose(model.pvalues_cand_, expected.pvalues_cand_)


@pytest.mark.parametrize("missing", ["drop", "conservative"])
def test_acf_available_lags(acf_estimator, missing):
    """The number of usable observations bounds requested and automatic lags."""
    X = np.array([1.0, 2, np.nan, 3, 5, 7, 6, np.nan, 4, 8])
    model = acf_estimator(nlags=30, missing=missing).fit(X)
    assert len(model.acf_) == 8
    with pytest.raises(ValueError, match="candidate_sp"):
        acf_estimator(candidate_sp=8, missing=missing).fit(X)


def test_acf_missing_raise(acf_estimator):
    """The raise policy still applies when all observed values are identical."""
    from statsmodels.tools.sm_exceptions import MissingDataError

    with pytest.raises(MissingDataError):
        acf_estimator(missing="raise").fit(np.array([1.0, np.nan, 1.0]))


@pytest.mark.parametrize("data", [[1.0], [1.0, np.nan], [np.nan, np.nan]])
def test_too_few_observations(acf_estimator, data):
    """Report insufficient data before indexing the confidence intervals."""
    with pytest.raises(ValueError, match="two observations"):
        acf_estimator(missing="drop").fit(np.asarray(data))


@pytest.mark.parametrize("candidate", [0, 1, [-1, 2], 12, 2.5, [True, 3]])
def test_invalid_acf_candidates(acf_estimator, candidate):
    """Invalid lags must not select zero or index the ACF backwards."""
    with pytest.raises(ValueError, match="candidate_sp"):
        acf_estimator(candidate_sp=candidate).fit(np.arange(12.0))


@pytest.mark.parametrize("candidate", [None, []])
def test_no_acf_candidates(acf_estimator, candidate):
    """Two samples provide no eligible lag for seasonal tests."""
    model = acf_estimator(candidate_sp=candidate).fit(np.array([1.0, 2.0]))
    assert model.sp_ == 1
    assert model.sp_significant_ == []


@pytest.mark.parametrize("value", [1.0, 0.1, np.nan])
def test_undefined_autocorrelations(acf_estimator, value):
    """Undefined autocorrelations provide no evidence of seasonality."""
    model = acf_estimator().fit(np.full(96, value))
    assert model.sp_ == 1
    assert model.sp_significant_ == []


def test_acf_nan_confidence_limits():
    """A NaN lower confidence limit cannot establish positive autocorrelation."""
    if not _check_estimator_deps(SeasonalityACF, severity="none"):
        pytest.skip("statsmodels is required")
    X = np.arange(36.0)
    X[4] = np.nan
    model = SeasonalityACF(missing="none").fit(X)
    assert model.sp_ == 1
    assert model.sp_significant_ == []


@pytest.mark.parametrize("adjustment", ["none", "holm", "holm-sidak", "fdr_by"])
def test_qstat_undefined_pvalues(adjustment):
    """Multiple testing cannot make undefined p-values significant."""
    if not _check_estimator_deps(SeasonalityACFqstat, severity="none"):
        pytest.skip("statsmodels is required")
    model = SeasonalityACFqstat(candidate_sp=[3, 7], p_adjust=adjustment)
    model.fit(np.ones(36))
    assert model.sp_ == 1
    assert model.sp_significant_ == []
    np.testing.assert_array_equal(model.pvalues_adjusted_, [np.nan, np.nan])
