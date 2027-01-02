# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for MultivariateGaussianScore and Bartlett corrections."""

import numpy as np
import pytest

from sktime.detection._change_scores._multivariate_gaussian_score import (
    MultivariateGaussianScore,
    _bartlett_corrections,
    _half_integer_digamma,
    _half_integer_digamma_table,
    _likelihood_ratio_expected_value,
)
from sktime.tests.test_switch import run_test_for_class


def _naive_bartlett_corrections(seq_lengths, cut_points, dimension):
    corrections = np.zeros((len(seq_lengths), 1), dtype=np.float64)
    for i in range(len(seq_lengths)):
        g = _likelihood_ratio_expected_value(seq_lengths[i], cut_points[i], dimension)
        corrections[i, 0] = dimension * (dimension + 3.0) / g
    return corrections


@pytest.mark.skipif(
    not run_test_for_class(MultivariateGaussianScore),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("max_twice_n", [0, 1, 2, 3, 4, 5, 100])
def test_half_integer_digamma_table_matches_scalar(max_twice_n):
    """Test vectorized half-integer digamma table matches scalar implementation."""
    table = _half_integer_digamma_table(max_twice_n)
    expected = np.array(
        [_half_integer_digamma(m) for m in range(max_twice_n + 1)],
        dtype=np.float64,
    )
    np.testing.assert_allclose(table, expected, rtol=1e-13, atol=1e-13)


@pytest.mark.skipif(
    not run_test_for_class(MultivariateGaussianScore),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("dimension", [1, 2, 5, 10])
def test_bartlett_corrections_match_naive(dimension):
    """Test vectorized Bartlett corrections match reference scalar loop."""
    rng = np.random.default_rng(42 + dimension)
    min_side = dimension + 2
    seq_lengths = rng.integers(2 * min_side, 300, size=150)
    cut_points = np.array(
        [rng.integers(min_side, int(n) - min_side + 1) for n in seq_lengths],
        dtype=np.int64,
    )

    expected = _naive_bartlett_corrections(seq_lengths, cut_points, dimension)
    actual = _bartlett_corrections(seq_lengths, cut_points, dimension)

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(
    not run_test_for_class(MultivariateGaussianScore),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_bartlett_corrections_empty_and_single():
    """Test _bartlett_corrections on empty and single-element inputs."""
    empty = np.array([], dtype=np.int64)
    result = _bartlett_corrections(empty, empty, 3)
    assert result.shape == (0, 1)

    single_expected = _naive_bartlett_corrections([20], [10], 3)
    single_actual = _bartlett_corrections([20], [10], 3)
    np.testing.assert_allclose(single_actual, single_expected, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(
    not run_test_for_class(MultivariateGaussianScore),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_bartlett_corrections_boundary_and_fallback():
    """Test boundary cuts (k == dimension, n - k == dimension) and scalar fallback."""
    n = 20
    dimension = 3
    boundary_cuts = [2, 3, 10, 17, 18]

    for k in boundary_cuts:
        expected = _naive_bartlett_corrections([n], [k], dimension)
        actual = _bartlett_corrections([n], [k], dimension)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    seq_lengths = np.full(len(boundary_cuts), n, dtype=np.int64)
    cut_points = np.array(boundary_cuts, dtype=np.int64)
    expected_batch = _naive_bartlett_corrections(seq_lengths, cut_points, dimension)
    actual_batch = _bartlett_corrections(seq_lengths, cut_points, dimension)
    np.testing.assert_allclose(actual_batch, expected_batch, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(
    not run_test_for_class(MultivariateGaussianScore),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("n_vars", [1, 3, 6])
def test_multivariate_gaussian_score_bartlett_matches_naive(n_vars):
    """Test MultivariateGaussianScore.evaluate with Bartlett correction end-to-end."""
    rng = np.random.default_rng(100 + n_vars)
    n_samples = 120
    X = rng.standard_normal((n_samples, n_vars))
    X[60:] += 2.0

    min_side = n_vars + 2
    cuts = np.array(
        [[0, s, n_samples] for s in range(min_side, n_samples - min_side + 1, 5)]
        + [[10, 45, 90], [20, 60, 100]],
        dtype=np.int64,
    )

    raw_scores = MultivariateGaussianScore(apply_bartlett_correction=False).evaluate(
        X, cuts
    )
    expected_corrections = _naive_bartlett_corrections(
        cuts[:, 2] - cuts[:, 0], cuts[:, 1] - cuts[:, 0], n_vars
    )
    expected = expected_corrections * raw_scores

    actual = MultivariateGaussianScore(apply_bartlett_correction=True).evaluate(X, cuts)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
