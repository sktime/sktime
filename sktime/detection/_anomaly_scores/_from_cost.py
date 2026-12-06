# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
# Ported from skchange (BSD-3-Clause), original authors: Tveten
"""Saving-type anomaly scores from cost functions."""

__author__ = ["Tveten"]

import numpy as np

from sktime.detection._utils import col_cumsum
from sktime.detection.base._base_interval_scorer import BaseIntervalScorer
from sktime.detection.costs._l2_cost import L2Cost


def to_saving(scorer):
    """Convert a compatible scorer to a saving.

    Parameters
    ----------
    scorer : BaseIntervalScorer
        A cost-task scorer (with fixed baseline parameter) or an existing saving.

    Returns
    -------
    BaseIntervalScorer
        A ``Saving`` wrapping the cost, or the scorer itself if already a saving.
    """
    if not isinstance(scorer, BaseIntervalScorer):
        raise ValueError(f"scorer must be a BaseIntervalScorer. Got {type(scorer)}.")
    task = scorer.get_tag("task")
    if task == "cost":
        return Saving(scorer)
    elif task == "saving":
        return scorer
    raise ValueError(
        f"scorer must have tag 'task' equal to 'cost' or 'saving'. "
        f"Got scorer.get_tag('task') = {task}."
    )


class Saving(BaseIntervalScorer):
    """Saving based on a cost class.

    The saving is the difference between the cost of a fixed baseline parameter
    and the optimised (MLE) cost over a given interval. The baseline parameter
    should be robustly estimated across the entire dataset. Each saving
    indicates the potential cost reduction if the parameter were optimised
    for that interval.

    Parameters
    ----------
    baseline_cost : BaseCost
        A cost with a fixed ``param`` set. The optimised cost is derived by
        cloning with ``param=None``.
    """

    _tags = {
        "authors": ["Tveten"],
        "maintainers": "Tveten",
        "task": "saving",
    }

    def __init__(self, baseline_cost):
        self.baseline_cost = baseline_cost
        super().__init__()

        if not baseline_cost.get_tag("supports_fixed_param"):
            raise ValueError(
                "The baseline cost must support fixed parameter(s). "
                "Indicated by the tag 'supports_fixed_param'."
            )
        if baseline_cost.param is None:
            raise ValueError(
                "The baseline cost must have a fixed parameter set "
                "(``param`` must not be ``None``)."
            )
        self._optimised_cost = baseline_cost.clone().set_params(param=None)

    @property
    def min_size(self):
        return self._optimised_cost.min_size

    def get_model_size(self, p):
        return self._optimised_cost.get_model_size(p)

    def _evaluate(self, X, cuts):
        baseline_costs = self.baseline_cost.evaluate(X, cuts)
        optimised_costs = self._optimised_cost.evaluate(X, cuts)
        return baseline_costs - optimised_costs

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        from sktime.detection.costs._l2_cost import L2Cost

        return [
            {"baseline_cost": L2Cost(param=0.0)},
            {"baseline_cost": L2Cost(param=np.array([1.0]))},
        ]


def to_local_anomaly_score(scorer):
    """Convert a compatible scorer to a local anomaly score.

    Parameters
    ----------
    scorer : BaseIntervalScorer
        A cost-task scorer or an existing local anomaly score.

    Returns
    -------
    BaseIntervalScorer
        A ``LocalAnomalyScore`` wrapping the cost, or the scorer itself.
    """
    if not isinstance(scorer, BaseIntervalScorer):
        raise ValueError(f"scorer must be a BaseIntervalScorer. Got {type(scorer)}.")
    task = scorer.get_tag("task")
    if task == "cost":
        return LocalAnomalyScore(scorer)
    elif task == "local_anomaly_score":
        return scorer
    raise ValueError(
        f"scorer must have tag 'task' equal to 'cost' or 'local_anomaly_score'. "
        f"Got scorer.get_tag('task') = {task}."
    )


class LocalAnomalyScore(BaseIntervalScorer):
    """Local anomaly scores based on a cost function.

    Compares the cost behaviour of an inner interval with the surrounding data
    in an outer interval. The null hypothesis within each outer interval is
    stationarity; the alternative is a segment anomaly.

    Parameters
    ----------
    cost : BaseCost
        The cost function to evaluate data subsets.

    Notes
    -----
    Using costs to generate local anomaly scores is slower than direct anomaly
    scores because evaluating the cost on disjoint surrounding segments
    requires concatenation and re-evaluation per cut.
    """

    _tags = {
        "authors": ["Tveten"],
        "maintainers": "Tveten",
        "task": "local_anomaly_score",
    }

    def __init__(self, cost):
        self.cost = cost
        super().__init__()

    @property
    def min_size(self):
        return self.cost.min_size

    def get_model_size(self, p):
        return self.cost.get_model_size(p)

    def _evaluate(self, X, cuts):
        if type(self.cost) is L2Cost:
            return self._evaluate_l2(X, cuts)

        inner_intervals = cuts[:, 1:3]
        outer_intervals = cuts[:, [0, 3]]
        inner_costs = self.cost.evaluate(X, inner_intervals)
        outer_costs = self.cost.evaluate(X, outer_intervals)

        surrounding_costs = np.zeros_like(outer_costs)
        for i in range(cuts.shape[0]):
            before_data = X[cuts[i, 0] : cuts[i, 1]]
            after_data = X[cuts[i, 2] : cuts[i, 3]]
            surrounding_data = np.concatenate((before_data, after_data))
            n = surrounding_data.shape[0]
            surrounding_costs[i] = self.cost.evaluate(
                surrounding_data, np.array([[0, n]])
            )

        return outer_costs - (inner_costs + surrounding_costs)

    def _evaluate_l2(self, X, cuts):
        """Vectorized evaluation for L2Cost using cumulative sums."""
        if self.cost.param is None:
            # Shift by the global mean so large constant offsets do not lose precision.
            X_work = (
                X - np.mean(X, axis=0, dtype=np.float64)
                if X.shape[0] > 0
                else np.asarray(X, dtype=np.float64)
            )
            mean = None
        else:
            mean = self.cost._check_param(self.cost.param, X)
            X_work = X

        sums = col_cumsum(X_work, init_zero=True)
        sums2 = col_cumsum(X_work**2, init_zero=True)

        c0, c1, c2, c3 = cuts[:, 0], cuts[:, 1], cuts[:, 2], cuts[:, 3]
        outer_s = sums[c3] - sums[c0]
        outer_s2 = sums2[c3] - sums2[c0]
        outer_n = (c3 - c0).reshape(-1, 1)

        inner_s = sums[c2] - sums[c1]
        inner_s2 = sums2[c2] - sums2[c1]
        inner_n = (c2 - c1).reshape(-1, 1)

        surr_s = outer_s - inner_s
        surr_s2 = outer_s2 - inner_s2
        surr_n = outer_n - inner_n

        if mean is None:
            outer_costs = outer_s2 - outer_s**2 / outer_n
            inner_costs = inner_s2 - inner_s**2 / inner_n
            surr_costs = surr_s2 - surr_s**2 / surr_n
        else:
            outer_costs = outer_s2 - 2 * mean * outer_s + outer_n * mean**2
            inner_costs = inner_s2 - 2 * mean * inner_s + inner_n * mean**2
            surr_costs = surr_s2 - 2 * mean * surr_s + surr_n * mean**2

        return outer_costs - (inner_costs + surr_costs)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        from sktime.detection.costs._gaussian_cost import GaussianCost
        from sktime.detection.costs._l2_cost import L2Cost

        return [
            {"cost": L2Cost()},
            {"cost": GaussianCost()},
        ]
