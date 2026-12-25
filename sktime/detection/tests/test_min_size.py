# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for scorers where the minimum interval size depends on the data."""

import numpy as np
import pytest

from sktime.detection._anomaly_scores._from_cost import LocalAnomalyScore, Saving
from sktime.detection._change_scores._from_cost import ChangeScore
from sktime.detection._change_scores._multivariate_gaussian_score import (
    MultivariateGaussianScore,
)
from sktime.detection._compose import PenalisedScore
from sktime.detection.costs import (
    GaussianCost,
    L2Cost,
    LinearRegressionCost,
    MultivariateGaussianCost,
    MultivariateTCost,
)
from sktime.tests.test_switch import run_test_module_changed

pytestmark = pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)


@pytest.mark.parametrize(
    "scorer, expected",
    [
        (L2Cost(), 1),
        (GaussianCost(), 2),
        (MultivariateGaussianCost(), 5),
        (MultivariateTCost(), 5),
        (MultivariateGaussianScore(), 5),
        (LinearRegressionCost(), 3),
        (LinearRegressionCost(covariate_cols=[1, 3]), 2),
    ],
)
def test_get_min_size(scorer, expected):
    """Test the minimum interval size for data with 4 variables."""
    assert scorer.get_min_size(4) == expected


def test_get_min_size_of_composite_scorers():
    """Test that composite scorers use the minimum size of the wrapped scorer."""
    cost = MultivariateGaussianCost()
    baseline_cost = MultivariateGaussianCost(param=(0.0, 1.0))

    assert ChangeScore(cost).get_min_size(4) == 5
    assert LocalAnomalyScore(cost).get_min_size(4) == 5
    assert Saving(baseline_cost).get_min_size(4) == 5
    assert PenalisedScore(ChangeScore(cost)).get_min_size(4) == 5


@pytest.mark.parametrize("p", [1, 3, 6])
@pytest.mark.parametrize(
    "cost", [MultivariateGaussianCost(), MultivariateTCost(fixed_dof=5)]
)
def test_costs_are_finite_at_min_size(cost, p):
    """Test that the smallest valid interval can be evaluated."""
    X = np.random.default_rng(0).normal(size=(30, p))
    min_size = cost.get_min_size(p)
    assert np.isfinite(cost.evaluate(X, [[0, min_size]])).all()
