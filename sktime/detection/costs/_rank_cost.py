# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
# Ported from skchange (BSD-3-Clause), original authors: johannvk
"""Rank-based multivariate cost function."""

__author__ = ["johannvk"]

import numpy as np

from sktime.detection._utils import col_cumsum
from sktime.detection.costs._base import BaseCost


def _rank_cost(segment_starts, segment_ends, centered_data_ranks, pinv_rank_cov):
    """Compute the rank cost for segments."""
    if len(segment_starts) == 0:
        return np.zeros(0, dtype=np.float64)

    n_samples = centered_data_ranks.shape[0]
    normalization_constant = 4.0 / np.square(n_samples)

    cumsum_ranks = col_cumsum(centered_data_ranks, init_zero=True)
    lengths = (segment_ends - segment_starts).astype(np.float64)
    sum_ranks = cumsum_ranks[segment_ends] - cumsum_ranks[segment_starts]
    mean_ranks = sum_ranks / lengths[:, np.newaxis]
    rank_scores = lengths * np.sum((mean_ranks @ pinv_rank_cov) * mean_ranks, axis=1)
    return -rank_scores * normalization_constant


def _compute_ranks_and_pinv_cdf_cov(X):
    """Compute centered data ranks and pseudo-inverse of the CDF covariance matrix."""
    from scipy.linalg import pinvh

    n_samples, n_variables = X.shape
    X_sorted = np.sort(X, axis=0)
    data_ranks = np.zeros_like(X, dtype=np.float64)

    for col in range(n_variables):
        lower = 1 + np.searchsorted(X_sorted[:, col], X[:, col], side="left")
        upper = np.searchsorted(X_sorted[:, col], X[:, col], side="right")
        data_ranks[:, col] = (lower + upper) / 2.0

    cdf_values = data_ranks / n_samples
    centered_cdf = cdf_values - 0.5

    cdf_cov = 4.0 * (centered_cdf.T @ centered_cdf) / n_samples
    cdf_cov = cdf_cov.reshape(n_variables, n_variables)
    pinv_cdf_cov = pinvh(cdf_cov)

    centered_data_ranks = data_ranks - (n_samples + 1) / 2.0
    return centered_data_ranks, pinv_cdf_cov


class RankCost(BaseCost):
    """Rank based multivariate cost.

    Uses mean rank statistics to detect changes in the distribution
    of multivariate data, aggregating over all variables using the
    pseudo-inverse of the covariance of the empirical CDF [1]_.

    Parameters
    ----------
    param : any, optional (default=None)
        Not used. Included for API consistency by convention.

    References
    ----------
    .. [1] Lung-Yut-Fong, A., Levy-Leduc, C., & Cappe, O. (2015).
       Homogeneity and change-point detection tests for multivariate data
       using rank statistics.

    Examples
    --------
    >>> import numpy as np
    >>> from sktime.detection.costs import RankCost
    >>> X = np.array([[0., 0.], [2., 1.], [0., 1.], [2., 0.],
    ...               [10., 5.], [12., 6.], [10., 6.], [12., 5.]])
    >>> cost = RankCost()
    >>> cost.evaluate(X, [[0, 4], [4, 8], [1, 5]]).round(2)
    array([[-3.37],
           [-3.37],
           [-0.84]])

    The cost is based on rank statistics and is therefore distribution free.
    The first two intervals each cover a homogeneous part of the series and
    attain a low cost, while the third straddles the change and is more costly.
    """

    _tags = {
        "authors": ["johannvk"],
        "maintainers": ["johannvk"],
        "is_aggregated": True,
        "supports_fixed_param": False,
    }

    def __init__(self, param=None):
        super().__init__(param)

    def _evaluate_optim_param(self, X, starts, ends):
        centered_data_ranks, pinv_rank_cov = _compute_ranks_and_pinv_cdf_cov(X)
        costs = _rank_cost(starts, ends, centered_data_ranks, pinv_rank_cov)
        return costs.reshape(-1, 1)

    @property
    def min_size(self):
        return 2

    def get_model_size(self, p):
        return p * (p + 1) // 2

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        return [{}, {}]
