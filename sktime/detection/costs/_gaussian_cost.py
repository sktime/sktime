# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
# Ported from skchange (BSD-3-Clause), original authors: Tveten
"""Univariate Gaussian likelihood cost."""

__author__ = ["Tveten"]

import numpy as np

from sktime.detection._utils import check_mean, check_var, truncate_below
from sktime.detection.costs._base import BaseCost
from sktime.detection.costs._stable_moments import interval_squared_deviations


class GaussianCost(BaseCost):
    """Univariate Gaussian likelihood cost.

    Parameters
    ----------
    param : 2-tuple of float or np.ndarray, or None (default=None)
        Fixed mean(s) and variance(s) for the cost calculation.
        If ``None``, the maximum likelihood estimates are used.

    Examples
    --------
    >>> import numpy as np
    >>> from sktime.detection.costs import GaussianCost
    >>> X = np.array([0., 2., 0., 2., 10., 12., 10., 12.]).reshape(-1, 1)
    >>> cost = GaussianCost()
    >>> cost.evaluate(X, [[0, 4], [4, 8], [0, 8]]).round(2)
    array([[11.35],
           [11.35],
           [48.77]])

    The first two intervals are each well described by a single Gaussian, so
    their cost is low. The third spans the change in mean and is expensive.

    Passing ``param`` evaluates the cost at a fixed mean and variance instead
    of the maximum likelihood estimates of the interval:

    >>> cost = GaussianCost(param=(1.0, 1.0))
    >>> cost.evaluate(X, [[0, 4], [4, 8], [0, 8]]).round(2)
    array([[ 11.35],
           [411.35],
           [422.7 ]])
    """

    _tags = {
        "authors": ["Tveten"],
        "maintainers": "Tveten",
        "supports_fixed_param": True,
    }

    def __init__(self, param=None):
        super().__init__(param)

    def _check_fixed_param(self, param, X):
        mean, var = param
        mean = check_mean(mean, X)
        var = check_var(var, X)
        return mean, var

    @property
    def min_size(self):
        """Minimum size of the interval to evaluate."""
        return 2

    def get_model_size(self, p):
        """Get the number of parameters in the cost function."""
        return 2 * p

    def _evaluate_optim_param(self, X, starts, ends):
        """Evaluate cost with optimal parameters."""
        n = (ends - starts).reshape(-1, 1)
        squared_deviations = interval_squared_deviations(X, starts, ends)
        var = truncate_below(squared_deviations / n, 1e-16)
        return n * (np.log(2 * np.pi * var) + 1)

    def _evaluate_fixed_param(self, X, starts, ends, param):
        """Evaluate cost with fixed mean and variance."""
        mean, var = param
        n = (ends - starts).reshape(-1, 1)
        squared_deviations = interval_squared_deviations(X, starts, ends, mean=mean)
        return n * np.log(2 * np.pi * var) + squared_deviations / var

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        params = [
            {"param": None},
            {"param": (0.0, 1.0)},
            {"param": (np.zeros(1), np.ones(1))},
        ]
        return params
