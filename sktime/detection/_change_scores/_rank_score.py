# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
# Ported from skchange (BSD-3-Clause), original authors: johannvk
"""Rank-based change score for multivariate data."""

__author__ = ["johannvk"]

import numpy as np

from sktime.detection._utils import col_cumsum
from sktime.detection.base._base_interval_scorer import BaseIntervalScorer
from sktime.detection.costs._rank_cost import _compute_ranks_and_pinv_cdf_cov


def _compute_sorted_ranks(centered_data_ranks, segment_start, segment_end, output):
    """Compute sorted ranks for a given segment.

    Parameters
    ----------
    centered_data_ranks : np.ndarray
        Centered data ranks for the full dataset.
    segment_start : int
        Start index (inclusive).
    segment_end : int
        End index (exclusive).
    output : np.ndarray
        Output array to store computed segment ranks.
    """
    n_vars = centered_data_ranks.shape[1]
    seg = centered_data_ranks[segment_start:segment_end, :]
    sorted_seg = np.sort(seg, axis=0)
    n = segment_end - segment_start

    for col in range(n_vars):
        upper = 1 + np.searchsorted(sorted_seg[:, col], seg[:, col], side="left")
        lower = np.searchsorted(sorted_seg[:, col], seg[:, col], side="right")
        output[:n, col] = (upper + lower) / 2.0

    output[:n, :] -= (n + 1) / 2.0


def _direct_rank_score(change_cuts, centered_data_ranks, pinv_rank_cov):
    """Compute the rank-based change score for segments.

    Parameters
    ----------
    change_cuts : np.ndarray
        Array of shape (n_cuts, 3) with [start, split, end].
    centered_data_ranks : np.ndarray
        Centered data ranks for the full dataset.
    pinv_rank_cov : np.ndarray
        Pseudo-inverse of the rank covariance matrix.

    Returns
    -------
    np.ndarray
        1D array of rank-based change scores.
    """
    n_cuts = change_cuts.shape[0]
    rank_scores = np.zeros(n_cuts, dtype=np.float64)
    if n_cuts == 0:
        return rank_scores

    n_vars = centered_data_ranks.shape[1]
    starts = change_cuts[:, 0]
    splits = change_cuts[:, 1]
    ends = change_cuts[:, 2]

    max_len = int(np.max(ends - starts))
    segment_data_ranks = np.zeros((max_len, n_vars), dtype=np.float64)

    boundaries = (
        np.flatnonzero((starts[1:] != starts[:-1]) | (ends[1:] != ends[:-1])) + 1
    )
    group_starts = np.concatenate(([0], boundaries))
    group_ends = np.concatenate((boundaries, [n_cuts]))

    for g_start, g_end in zip(group_starts, group_ends):
        seg_start = starts[g_start]
        seg_end = ends[g_start]
        full_len = float(seg_end - seg_start)

        _compute_sorted_ranks(
            centered_data_ranks, seg_start, seg_end, segment_data_ranks
        )
        cumsum_ranks = col_cumsum(
            segment_data_ranks[: seg_end - seg_start, :], init_zero=True
        )

        group_splits = splits[g_start:g_end]
        pre_lens = group_splits - seg_start
        post_lens = seg_end - group_splits
        norms = 2.0 / np.sqrt(
            full_len * pre_lens.astype(np.float64) * post_lens.astype(np.float64)
        )

        scaled_sums = cumsum_ranks[pre_lens] * norms[:, np.newaxis]
        rank_scores[g_start:g_end] = np.sum(
            (scaled_sums @ pinv_rank_cov) * scaled_sums, axis=1
        )

    return rank_scores


class RankScore(BaseIntervalScorer):
    """Rank-based change score for multivariate data.

    Uses mean rank statistics to detect changes in the distribution of
    multivariate data. The score measures the difference in mean ranks for
    each variable before and after a split, normalized by the pseudo-inverse
    of the rank covariance matrix [1]_.

    Requires sorting the data within each segment, so computational cost per
    evaluation is higher than cumulative-sum-based scores.

    References
    ----------
    .. [1] Lung-Yut-Fong, A., Levy-Leduc, C., & Cappe, O. (2015).
       Homogeneity and change-point detection tests for multivariate data using
       rank statistics.
    """

    _tags = {
        "authors": ["johannvk"],
        "maintainers": "johannvk",
        "task": "change_score",
        "is_aggregated": True,
    }

    def __init__(self):
        super().__init__()

    @property
    def min_size(self):
        return 2

    def get_model_size(self, p):
        return p * (p + 1) // 2

    def _evaluate(self, X, cuts):
        centered_data_ranks, pinv_rank_cov = _compute_ranks_and_pinv_cdf_cov(X)
        scores = _direct_rank_score(cuts, centered_data_ranks, pinv_rank_cov)
        return scores.reshape(-1, 1)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        return [{}, {}]
