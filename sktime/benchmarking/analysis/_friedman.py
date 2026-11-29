"""Friedman omnibus test evaluator for benchmark results."""

__all__ = ["FriedmanTest"]

import pandas as pd

from sktime.benchmarking.analysis._base import BaseBenchmarkAnalyzer


class FriedmanTest(BaseBenchmarkAnalyzer):
    """Friedman test for differences between estimators across datasets.

    Non-parametric omnibus test of the null hypothesis that all estimators
    perform equally across datasets, reproducing the legacy
    ``Evaluator.friedman_test`` (``scipy.stats.friedmanchisquare``). A
    significant result is the usual precondition for running a post-hoc test
    such as ``NemenyiTest``.

    Returns
    -------
    pandas.DataFrame
        Single row with columns ``["statistic", "p_value"]``.

    Examples
    --------
    >>> import pandas as pd
    >>> from sktime.benchmarking.analysis import FriedmanTest
    >>> results = pd.DataFrame(
    ...     {
    ...         "model_id": ["naive"] * 4 + ["theta"] * 4 + ["ets"] * 4,
    ...         "validation_id": ["data_1", "data_2", "data_3", "data_4"] * 3,
    ...         "MAE_mean": [3.1, 2.9, 4.2, 3.8]  # naive
    ...         + [2.5, 2.2, 3.9, 3.0]  # theta
    ...         + [2.7, 2.4, 4.0, 3.1],  # ets
    ...     }
    ... )
    >>> friedman = FriedmanTest(metric="MAE")
    >>> friedman.evaluate(results).round(3)
       statistic  p_value
    0        8.0    0.018

















    """

    _tags = {"property:analyzer_type": "omnibus"}

    def _evaluate(self, scores):
        from scipy.stats import friedmanchisquare

        estimator_scores = self._as_estimator_dict(scores)
        statistic, p_value = friedmanchisquare(*estimator_scores.values())
        return pd.DataFrame([[statistic, p_value]], columns=["statistic", "p_value"])
