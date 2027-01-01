# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Regression tests for empirical rank covariance centering."""

import numpy as np
import pytest
from scipy.stats import rankdata

from sktime.detection._change_scores._rank_score import RankScore
from sktime.detection.costs import RankCost
from sktime.detection.costs._rank_cost import _compute_ranks_and_pinv_cdf_cov


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("p", [1, 2, 3])
def test_rank_covariance_matches_centered_reference(tied, p):
    """The empirical CDF covariance must center at the mean midrank."""
    X = np.random.default_rng(21).normal(size=(17, p))
    if tied:
        X = X.round()
    ranks = rankdata(X, axis=0, method="average")
    centered = ranks - ranks.mean(axis=0)
    covariance = 4 * centered.T @ centered / len(X) ** 3
    actual_ranks, actual_inverse = _compute_ranks_and_pinv_cdf_cov(X)
    np.testing.assert_allclose(actual_ranks, centered)
    np.testing.assert_allclose(actual_inverse, np.linalg.pinv(covariance))
    cuts = np.array([[0, 5], [3, 14], [0, 17]])
    expected = []
    for start, end in cuts:
        mean = centered[start:end].mean(axis=0)
        expected.append(
            -4 * (end - start) * mean @ np.linalg.pinv(covariance) @ mean / len(X) ** 2
        )
    np.testing.assert_allclose(
        RankCost().evaluate(X, cuts).ravel(), expected, atol=1e-12
    )


@pytest.mark.parametrize(
    "scorer,cuts",
    [(RankCost(), [[0, 4], [2, 8]]), (RankScore(), [[0, 4, 8], [1, 3, 7]])],
)
@pytest.mark.parametrize("extra", ["constant", "duplicate"])
def test_rank_scores_ignore_redundant_features(scorer, cuts, extra):
    """A redundant variable cannot add rank evidence of a change."""
    X = np.array([1.0, 2.0, 3.0, 4.0, 9.0, 8.0, 7.0, 6.0]).reshape(-1, 1)
    other = np.ones_like(X) if extra == "constant" else X
    expected = scorer.evaluate(X, cuts)
    np.testing.assert_allclose(
        scorer.evaluate(np.c_[X, other], cuts), expected, atol=1e-12
    )


@pytest.mark.parametrize(
    "scorer,cuts", [(RankCost(), [[0, 4]]), (RankScore(), [[0, 4, 8]])]
)
def test_constant_rank_data_has_zero_score(scorer, cuts):
    """Singular, constant-only covariance remains supported."""
    np.testing.assert_allclose(scorer.evaluate(np.ones((8, 3)), cuts), 0)
