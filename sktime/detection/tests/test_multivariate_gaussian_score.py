# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for the multivariate Gaussian change score."""

import numpy as np
import pytest

from sktime.detection._change_scores import MultivariateGaussianScore
from sktime.detection._change_scores._multivariate_gaussian_score import (
    _likelihood_ratio_expected_value,
)
from sktime.tests.test_switch import run_test_module_changed

pytestmark = pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="run test only if anything in sktime.detection module has changed",
)

# segment length n, split point k, number of columns p
CUTS = [(20, 10, 1), (100, 50, 3), (100, 10, 3), (30, 8, 5)]


def _simulate_scores(n, k, p, apply_bartlett_correction, n_segments=1000):
    """Score the split at k in independent segments without a change."""
    X = np.random.default_rng(0).normal(size=(n_segments * n, p))
    starts = n * np.arange(n_segments)
    cuts = np.column_stack([starts, starts + k, starts + n])
    score = MultivariateGaussianScore(apply_bartlett_correction)
    return score.evaluate(X, cuts)[:, 0]


@pytest.mark.parametrize("n, k, p", CUTS)
def test_likelihood_ratio_expected_value(n, k, p):
    """Test the expected value against the mean of simulated scores."""
    scores = _simulate_scores(n, k, p, apply_bartlett_correction=False)
    standard_error = scores.std() / np.sqrt(len(scores))
    expected = _likelihood_ratio_expected_value(n, k, p)
    assert abs(scores.mean() - expected) < 4 * standard_error
