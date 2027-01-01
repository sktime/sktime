# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Regression tests for selecting variables under affine penalties."""

from itertools import combinations

import numpy as np
import pytest

from sktime.detection._anomaly_scores._l2_saving import L2Saving
from sktime.detection._compose import PenalisedScore, _penalise_scores_linear


@pytest.mark.parametrize("p", [2, 3, 5])
@pytest.mark.parametrize("intercept", [0.0, 3.0, 8.0])
@pytest.mark.parametrize("slope", [0.0, 2.0])
def test_affine_penalty_matches_all_nonempty_subsets(p, intercept, slope):
    """Optimize against exhaustive subsets, including all-below-slope rows."""
    scores = np.vstack(
        [np.zeros(p), np.ones(p), np.arange(p) * 3.0, -np.arange(1, p + 1)]
    )
    penalties = intercept + slope * np.arange(1, p + 1)
    expected = []
    for row in scores:
        candidates = [
            sum(row[list(indices)]) - penalties[k - 1]
            for k in range(1, p + 1)
            for indices in combinations(range(p), k)
        ]
        expected.append(max(candidates))
    np.testing.assert_allclose(_penalise_scores_linear(scores, penalties), expected)


@pytest.mark.parametrize("value,expected", [(1.0, 13.0), (0.0, -5.0)])
def test_penalised_saving_charges_one_intercept(value, expected):
    """Public saving scores agree with the documented array-penalty objective."""
    X = np.full((10, 2), value)
    actual = PenalisedScore(L2Saving(), penalty=np.array([5.0, 7.0])).evaluate(
        X, [[0, 10]]
    )
    np.testing.assert_allclose(actual, [[expected]])
