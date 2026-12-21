"""Nemenyi post-hoc test evaluator for benchmark results."""

__all__ = ["NemenyiTest"]

import pandas as pd
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.benchmarking.analysis._base import BaseBenchmarkAnalyzer


class NemenyiTest(BaseBenchmarkAnalyzer):
    """Nemenyi post-hoc test for pairwise differences between estimators.

    Pairwise post-hoc test, typically run after a significant
    ``FriedmanTest`` result. Like the Friedman test, it ranks the estimators
    within each dataset, see [1]_
    (``scikit_posthocs.posthoc_nemenyi_friedman``).

    Returns
    -------
    pandas.DataFrame
        Square matrix of pairwise p-values, indexed and columned by
        ``model_id``.

    References
    ----------
    .. [1] Demsar, J. (2006). Statistical comparisons of classifiers over multiple
       data sets. Journal of Machine Learning Research, 7, 1-30.
    """

    _tags = {
        "python_dependencies": "scikit_posthocs",
        "property:analyzer_type": "pairwise",
    }

    def _evaluate(self, scores):
        _check_soft_dependencies("scikit_posthocs")

        from scikit_posthocs import posthoc_nemenyi_friedman

        estimator_scores = pd.DataFrame(self._as_estimator_dict(scores))
        # pass an array, since some column names have a special meaning, e.g. "y"
        p_values = posthoc_nemenyi_friedman(estimator_scores.to_numpy())
        names = estimator_scores.columns
        return pd.DataFrame(p_values.to_numpy(), index=names, columns=names)
