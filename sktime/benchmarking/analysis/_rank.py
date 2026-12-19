"""Average-rank evaluator for benchmark results."""

__all__ = ["AverageRank"]

from sktime.benchmarking.analysis._base import BaseBenchmarkAnalyzer


class AverageRank(BaseBenchmarkAnalyzer):
    """Average ranks of estimators across datasets.

    Ranks the estimators on every dataset (task) and averages the ranks across
    datasets, reproducing the legacy ``Evaluator.rank``.

    Parameters
    ----------
    metric : str, optional (default=None)
        Metric to analyse; see ``BaseBenchmarkAnalyzer``.
    lower_is_better : bool, optional (default=True)
        If ``True``, the best (lowest) score on each dataset gets rank 1.

    Returns
    -------
    pandas.DataFrame
        Columns ``["model_id", "rank"]``, sorted by ascending average rank.

    Examples
    --------
    >>> import pandas as pd
    >>> from sktime.benchmarking.analysis import AverageRank
    >>> results = pd.DataFrame(
    ...     {
    ...         "validation_id": ["task_1", "task_2", "task_3"] * 2,
    ...         "model_id": ["model_a"] * 3 + ["model_b"] * 3,
    ...         "rmse_mean": [0.12, 0.18, 0.15, 0.25, 0.21, 0.30],
    ...     }
    ... )
    >>> ranker = AverageRank(metric="rmse", lower_is_better=True)
    >>> ranks = ranker.evaluate(results)
    """

    _tags = {"property:analyzer_type": "ranking"}

    def _evaluate(self, scores):
        return self._mean_ranks(scores)
