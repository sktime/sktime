# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for MultivariateGaussianScore and its Bartlett correction."""

import numpy as np
import pytest
from scipy.special import digamma

from sktime.detection._change_scores._multivariate_gaussian_score import (
    MultivariateGaussianScore,
    _bartlett_corrections,
    _likelihood_ratio_expected_value,
)


def _reference_expected_value(n, k, p):
    """Reference E[-2 log Lambda] using scipy.special.digamma."""
    g = -p * (n * np.log(n) - k * np.log(k) - (n - k) * np.log(n - k))
    for j in range(1, p + 1):
        g += (
            n * digamma((n - j) / 2.0)
            - k * digamma((k - j) / 2.0)
            - (n - k) * digamma((n - k - j) / 2.0)
        )
    return g


@pytest.mark.parametrize(
    "n, k, p",
    [
        (20, 10, 1),
        (20, 10, 2),
        (40, 15, 3),
        (400, 200, 3),
        (1000, 500, 4),
    ],
)
def test_likelihood_ratio_expected_value_matches_reference(n, k, p):
    """_likelihood_ratio_expected_value matches exact Wishart expectation."""
    got = _likelihood_ratio_expected_value(n, k, p)
    expected = _reference_expected_value(n, k, p)
    assert np.isclose(got, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("p", [1, 2, 3, 4])
def test_bartlett_correction_approaches_one_for_large_n(p):
    """Bartlett correction factor approaches 1 as sample size grows."""
    n = 10000
    k = 5000
    dof = p * (p + 3.0) / 2.0

    expected_val = _likelihood_ratio_expected_value(n, k, p)
    assert np.isclose(expected_val, dof, rtol=1e-2)

    corr = _bartlett_corrections(np.array([n]), np.array([k]), p)[0, 0]
    assert np.isclose(corr, 1.0, rtol=1e-2)


@pytest.mark.parametrize("n, k, p", [(20, 10, 2), (400, 200, 3)])
def test_multivariate_gaussian_score_null_mean(n, k, p):
    """Null-hypothesis mean of Bartlett-corrected score is close to df."""
    rng = np.random.default_rng(1)
    cut = np.array([[0, k, n]])
    dof = p * (p + 3.0) / 2.0

    score = MultivariateGaussianScore(apply_bartlett_correction=True)
    values = [score.evaluate(rng.normal(size=(n, p)), cut)[0, 0] for _ in range(500)]
    assert np.isclose(np.mean(values), dof, rtol=0.1)


def test_multivariate_gaussian_score_detects_clear_shift():
    """Bartlett-corrected score remains large on a clear mean shift."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    X[30:] += 10.0
    cut = np.array([[0, 30, 60]])

    raw = MultivariateGaussianScore(apply_bartlett_correction=False).evaluate(X, cut)
    corrected = MultivariateGaussianScore(apply_bartlett_correction=True).evaluate(
        X, cut
    )
    assert corrected[0, 0] > 0.5 * raw[0, 0]
    assert corrected[0, 0] > 100.0
