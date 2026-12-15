# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
# Ported from skchange (BSD-3-Clause), original authors: Tveten
"""L2 cost function for change and anomaly detection."""

__author__ = ["Tveten"]


from sktime.detection._utils import check_mean
from sktime.detection.costs._base import BaseCost
from sktime.detection.costs._stable_moments import interval_squared_deviations


class L2Cost(BaseCost):
    """L2 cost of a constant mean.

    Parameters
    ----------
    param : float or array-like, optional (default=None)
        Fixed mean for the cost calculation. If ``None``, the optimal mean is
        calculated.

    Examples
    --------
    >>> import numpy as np
    >>> from sktime.detection.costs import L2Cost
    >>> X = np.concatenate([np.zeros(5), 10 * np.ones(5)]).reshape(-1, 1)
    >>> cost = L2Cost()
    >>> cost.evaluate(X, [[0, 5], [5, 10], [0, 10]])
    array([[  0.],
           [  0.],
           [250.]])

    The first two intervals each cover a constant level, so their cost is zero.
    The third spans the change and is therefore expensive.

    Passing ``param`` evaluates the cost at a fixed mean instead of the optimal
    one, which makes the second interval costly as well:

    >>> cost = L2Cost(param=0.0)
    >>> cost.evaluate(X, [[0, 5], [5, 10], [0, 10]])
    array([[  0.],
           [500.],
           [500.]])
    """

    _tags = {
        "authors": ["Tveten"],
        "maintainers": "Tveten",
        "supports_fixed_param": True,
    }

    def __init__(self, param=None):
        super().__init__(param)

    def _check_fixed_param(self, param, X):
        return check_mean(param, X)

    def _evaluate_optim_param(self, X, starts, ends):
        """Evaluate cost with optimal mean."""
        return interval_squared_deviations(X, starts, ends)

    def _evaluate_fixed_param(self, X, starts, ends, param):
        """Evaluate cost with fixed mean."""
        return interval_squared_deviations(X, starts, ends, mean=param)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        params = [
            {"param": None},
            {"param": 0.0},
        ]
        return params
