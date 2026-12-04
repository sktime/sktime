# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for RankCost and RankScore interval scorers."""

import numpy as np
import pytest

from sktime.detection._change_scores._rank_score import (
    RankScore,
    _compute_sorted_ranks,
    _direct_rank_score,
)
from sktime.detection.costs._rank_cost import (
    RankCost,
    _compute_ranks_and_pinv_cdf_cov,
    _rank_cost,
)
from sktime.tests.test_switch import run_test_for_class


def _naive_rank_cost(starts, ends, centered_data_ranks, pinv_rank_cov):
    n_samples = centered_data_ranks.shape[0]
    costs = np.zeros(len(starts), dtype=np.float64)
    norm = 4.0 / np.square(n_samples)
    for i in range(len(starts)):
        start, end = starts[i], ends[i]
        mean_ranks = np.mean(centered_data_ranks[start:end], axis=0)
        costs[i] = -(end - start) * (mean_ranks.T @ pinv_rank_cov @ mean_ranks) * norm
    return costs


def _naive_direct_rank_score(change_cuts, centered_data_ranks, pinv_rank_cov):
    n_vars = centered_data_ranks.shape[1]
    scores = np.zeros(change_cuts.shape[0], dtype=np.float64)
    if len(scores) == 0:
        return scores
    max_len = int(np.max(change_cuts[:, 2] - change_cuts[:, 0]))
    seg_ranks = np.zeros((max_len, n_vars), dtype=np.float64)
    for i in range(change_cuts.shape[0]):
        seg_start, seg_split, seg_end = change_cuts[i]
        full_len = seg_end - seg_start
        pre_len = seg_split - seg_start
        post_len = seg_end - seg_split
        norm = 2.0 / np.sqrt(full_len * pre_len * post_len)
        _compute_sorted_ranks(centered_data_ranks, seg_start, seg_end, seg_ranks)
        sign = -1.0 if pre_len < post_len else 1.0
        mean_seg = sign * np.sum(seg_ranks[:pre_len, :], axis=0) * norm
        scores[i] = mean_seg @ pinv_rank_cov @ mean_seg
    return scores


@pytest.mark.skipif(
    not run_test_for_class(RankCost),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("n_vars", [1, 4])
@pytest.mark.parametrize("with_ties", [False, True])
def test_rank_cost_matches_naive(n_vars, with_ties):
    """Test vectorized RankCost matches reference loop implementation."""
    rng = np.random.default_rng(123)
    n_samples = 120
    if with_ties:
        X = rng.integers(0, 5, size=(n_samples, n_vars)).astype(np.float64)
    else:
        X = rng.standard_normal((n_samples, n_vars))

    starts = rng.integers(0, n_samples - 5, size=200)
    ends = rng.integers(starts + 2, n_samples + 1)
    cuts = np.column_stack([starts, ends])

    centered_ranks, pinv_cov = _compute_ranks_and_pinv_cdf_cov(X)
    expected = _naive_rank_cost(starts, ends, centered_ranks, pinv_cov).reshape(-1, 1)
    actual = RankCost().evaluate(X, cuts)

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(
    not run_test_for_class(RankCost),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_rank_cost_empty_segments():
    """Test _rank_cost returns empty array for empty segment arrays."""
    X = np.arange(10, dtype=np.float64).reshape(-1, 1)
    centered_ranks, pinv_cov = _compute_ranks_and_pinv_cdf_cov(X)
    empty = np.array([], dtype=np.int64)
    result = _rank_cost(empty, empty, centered_ranks, pinv_cov)
    assert result.shape == (0,)


@pytest.mark.skipif(
    not run_test_for_class(RankScore),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("n_vars", [1, 4])
@pytest.mark.parametrize("with_ties", [False, True])
def test_rank_score_matches_naive(n_vars, with_ties):
    """Test vectorized RankScore matches reference loop across grouped segments."""
    rng = np.random.default_rng(456)
    n_samples = 100
    if with_ties:
        X = rng.integers(0, 5, size=(n_samples, n_vars)).astype(np.float64)
    else:
        X = rng.standard_normal((n_samples, n_vars))

    # Mix contiguous runs sharing (start, end), single-split, and repeated segments
    cuts_list = (
        [[0, s, 100] for s in range(2, 98, 3)]
        + [[10, s, 60] for s in range(12, 58, 2)]
        + [[25, 40, 75], [0, 50, 100]]
    )
    cuts = np.array(cuts_list, dtype=np.int64)

    centered_ranks, pinv_cov = _compute_ranks_and_pinv_cdf_cov(X)
    expected = _naive_direct_rank_score(cuts, centered_ranks, pinv_cov).reshape(-1, 1)
    actual = RankScore().evaluate(X, cuts)

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(
    not run_test_for_class(RankScore),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_rank_score_empty_cuts():
    """Test _direct_rank_score returns empty array for empty cuts."""
    X = np.arange(10, dtype=np.float64).reshape(-1, 1)
    centered_ranks, pinv_cov = _compute_ranks_and_pinv_cdf_cov(X)
    empty_cuts = np.empty((0, 3), dtype=np.int64)
    result = _direct_rank_score(empty_cuts, centered_ranks, pinv_cov)
    assert result.shape == (0,)
