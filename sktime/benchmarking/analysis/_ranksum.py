"""Wilcoxon rank-sum test evaluator for benchmark results."""

__all__ = ["RankSumTest"]

import itertools

import pandas as pd

from sktime.benchmarking.analysis._base import BaseBenchmarkAnalyzer


class RankSumTest(BaseBenchmarkAnalyzer):
    """Wilcoxon rank-sum test on each ordered pair of estimators.

    Non-parametric test of whether two estimators' per-dataset scores are drawn
    from the same distribution, reproducing the legacy
    ``Evaluator.ranksum_test`` (``scipy.stats.ranksums``). Computed for all
    ordered estimator pairs.

    Returns
    -------
    pandas.DataFrame
        Columns ``["estimator_1", "estimator_2", "statistic", "p_val"]``.

    Examples
    --------
    >>> import pandas as pd
    >>> from sktime.benchmarking.analysis import RankSumTest
    >>> results = pd.DataFrame(
    ...     {
    ...         "validation_id": ["d1", "d2", "d3", "d4", "d5"] * 2,
    ...         "model_id": ["m1"] * 5 + ["m2"] * 5,
    ...         "mae_mean": [0.10, 0.19, 0.14, 0.17, 0.12]
    ...         + [0.31, 0.26, 0.35, 0.28, 0.33],
    ...     }
    ... )
    >>> test = RankSumTest(metric="mae")
    >>> res = test.evaluate(results)
    """

    _tags = {"property:analyzer_type": "pairwise"}

    def _evaluate(self, scores):
        from scipy.stats import ranksums

        estimator_scores = self._as_estimator_dict(scores)
        rows = []
        for estim_1, estim_2 in itertools.product(estimator_scores.keys(), repeat=2):
            statistic, p_val = ranksums(
                estimator_scores[estim_1], estimator_scores[estim_2]
            )
            rows.append(
                {
                    "estimator_1": estim_1,
                    "estimator_2": estim_2,
                    "statistic": statistic,
                    "p_val": p_val,
                }
            )
        return pd.DataFrame(
            rows, columns=["estimator_1", "estimator_2", "statistic", "p_val"]
        )
