"""Wilcoxon signed-rank test evaluator for benchmark results."""

__all__ = ["WilcoxonSignedRankTest"]

import itertools

import pandas as pd

from sktime.benchmarking.analysis._base import BaseBenchmarkAnalyzer


class WilcoxonSignedRankTest(BaseBenchmarkAnalyzer):
    """Wilcoxon signed-rank test on each unique pair of estimators.

    Non-parametric paired test of whether the per-dataset score differences
    between two estimators are symmetric about zero, reproducing the legacy
    ``Evaluator.wilcoxon_test`` (``scipy.stats.wilcoxon``). Computed on each
    unique unordered pair of estimators.

    Returns
    -------
    pandas.DataFrame
        Columns ``["estimator_1", "estimator_2", "statistic", "p_val"]``.

    Examples
    --------
    >>> import pandas as pd
    >>> from sktime.benchmarking.analysis import WilcoxonSignedRankTest
    >>> results = pd.DataFrame(
    ...     {
    ...         "validation_id": ["d1", "d2", "d3", "d4", "d5"] * 2,
    ...         "model_id": ["m1"] * 5 + ["m2"] * 5,
    ...         "rmse_mean": [0.10, 0.19, 0.14, 0.18, 0.11]
    ...         + [0.30, 0.25, 0.36, 0.29, 0.32],
    ...     }
    ... )
    >>> res = WilcoxonSignedRankTest().evaluate(results)
    """

    _tags = {"property:analyzer_type": "pairwise"}

    def _evaluate(self, scores):
        from scipy.stats import wilcoxon

        estimator_scores = self._as_estimator_dict(scores)
        rows = []
        for estim_1, estim_2 in itertools.combinations(estimator_scores.keys(), 2):
            statistic, p_val = wilcoxon(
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
