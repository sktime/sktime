# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Regression tests for aggregation metadata on cost-based anomaly scores."""

import numpy as np
import pytest

from sktime.detection._anomaly_scores._from_cost import LocalAnomalyScore, Saving
from sktime.detection._compose import PenalisedScore
from sktime.detection.costs import L2Cost, MultivariateGaussianCost


def _score(wrapper, aggregated):
    cost = (
        MultivariateGaussianCost(param=(np.zeros(2), np.eye(2)))
        if aggregated
        else L2Cost(param=0.0)
    )
    return wrapper(cost)


@pytest.mark.parametrize("wrapper", [Saving, LocalAnomalyScore])
@pytest.mark.parametrize("aggregated", [False, True])
@pytest.mark.parametrize("operation", ["original", "clone", "reset"])
def test_anomaly_score_inherits_cost_aggregation(wrapper, aggregated, operation):
    """Tags survive the estimator construction and reconstruction lifecycle."""
    score = _score(wrapper, aggregated)
    if operation == "clone":
        score = score.clone()
    elif operation == "reset":
        score = score.reset()
    assert score.get_tag("is_aggregated") == aggregated


@pytest.mark.parametrize("wrapper", [Saving, LocalAnomalyScore])
def test_aggregated_anomaly_score_rejects_component_penalty(wrapper):
    """One joint likelihood cannot be treated as separate variable savings."""
    with pytest.raises(ValueError, match="constant for aggregated scores"):
        PenalisedScore(_score(wrapper, True), penalty=np.array([1.0, 2.0]))


@pytest.mark.parametrize("wrapper", [Saving, LocalAnomalyScore])
@pytest.mark.parametrize("aggregated", [False, True])
def test_scalar_penalty_keeps_anomaly_values(wrapper, aggregated):
    """Valid scalar penalties continue to sum the cost-derived scores."""
    score = _score(wrapper, aggregated)
    X = np.random.default_rng(42).normal(size=(40, 2))
    cuts = [[0, 40]] if wrapper is Saving else [[0, 10, 20, 40]]
    expected = score.evaluate(X, cuts).sum(axis=1, keepdims=True) - 3.0
    np.testing.assert_allclose(
        PenalisedScore(score, penalty=3.0).evaluate(X, cuts), expected
    )


@pytest.mark.parametrize(
    "wrapper,param", [(Saving, "baseline_cost"), (LocalAnomalyScore, "cost")]
)
def test_changing_cost_recomputes_aggregation(wrapper, param):
    """Replacing a joint cost with a per-variable cost must clear the tag."""
    score = _score(wrapper, True).set_params(**{param: L2Cost(param=0.0)})
    assert not score.get_tag("is_aggregated")
