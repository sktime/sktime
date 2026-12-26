"""Sign test evaluator for benchmark results."""

__all__ = ["SignTest"]

import itertools

import numpy as np
import pandas as pd

from sktime.benchmarking.analysis._base import BaseBenchmarkAnalyzer


class SignTest(BaseBenchmarkAnalyzer):
    """Sign test for consistent differences between estimator pairs.

    The two-sided binomial test counts wins among datasets where the two
    scores differ. Tied scores are excluded. If all scores tie, the p-value
    is 1.0. Computed for all ordered estimator pairs, including self-pairs.

    Returns
    -------
    pandas.DataFrame
        Columns ``["estimator_1", "estimator_2", "p_val"]``.
    """

    _tags = {"property:analyzer_type": "pairwise"}

    def _evaluate(self, scores):
        from scipy import stats

        estimator_scores = self._as_estimator_dict(scores)
        rows = []
        for estim_1, estim_2 in itertools.product(estimator_scores.keys(), repeat=2):
            x = np.asarray(estimator_scores[estim_1])
            y = np.asarray(estimator_scores[estim_2])
            n_wins = np.count_nonzero(x > y)
            n = np.count_nonzero(x != y)
            if n == 0:
                p_val = 1.0
            elif hasattr(stats, "binomtest"):
                p_val = stats.binomtest(n_wins, n).pvalue
            else:  # scipy < 1.7 returns the p-value directly
                p_val = stats.binom_test(n_wins, n)
            rows.append(
                {"estimator_1": estim_1, "estimator_2": estim_2, "p_val": p_val}
            )
        return pd.DataFrame(rows, columns=["estimator_1", "estimator_2", "p_val"])
