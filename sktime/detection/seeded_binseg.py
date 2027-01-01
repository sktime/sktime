# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
# Ported from skchange (BSD-3-Clause), original authors: Tveten
"""Seeded binary segmentation algorithm for changepoint detection."""

__author__ = ["Tveten"]
__all__ = ["SeededBinarySegmentation"]

import numpy as np
import pandas as pd

from sktime.detection._change_scores._cusum import CUSUM
from sktime.detection._change_scores._from_cost import to_change_score
from sktime.detection._compose import PenalisedScore
from sktime.detection._formatters import format_changepoints
from sktime.detection._utils import (
    as_2d_array,
    check_data,
    check_in_interval,
    check_interval_scorer,
    check_larger_than,
    check_penalty,
)
from sktime.detection.base import BaseDetector

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def make_seeded_intervals(n, min_length, max_length, growth_factor=1.5):
    """Create seeded intervals with exponentially growing length.

    Parameters
    ----------
    n : int
        Number of data points.
    min_length : int
        Minimum interval length.
    max_length : int
        Maximum interval length.
    growth_factor : float
        Multiplicative growth factor.

    Returns
    -------
    starts : np.ndarray
    ends : np.ndarray
    """
    max_length = min(max_length, n)
    if max_length < min_length:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    step_factor = 1 - 1 / growth_factor
    n_lengths = max(
        1, int(np.ceil(np.log(max_length / min_length) / np.log(growth_factor)))
    )
    interval_lens = np.unique(np.round(np.geomspace(min_length, max_length, n_lengths)))

    starts_list = []
    ends_list = []
    for interval_len in interval_lens:
        step = max(1, np.round(step_factor * interval_len))
        n_steps = int(np.ceil((n - interval_len) / step))
        for i in range(n_steps + 1):
            s = int(i * step)
            e = int(min(i * step + interval_len, n))
            starts_list.append(s)
            ends_list.append(e)
        if ends_list and ends_list[-1] - starts_list[-1] < min_length:
            starts_list[-1] = n - min_length

    return np.array(starts_list, dtype=np.int64), np.array(ends_list, dtype=np.int64)


def _greedy_selection(max_scores, argmax_scores, starts, ends):
    """Greedy changepoint selection."""
    max_scores = max_scores.copy()
    cpts = []
    while np.any(max_scores > 0):
        argmax = max_scores.argmax()
        cpt = int(argmax_scores[argmax])
        cpts.append(cpt)
        max_scores[(cpt >= starts) & (cpt < ends)] = 0.0
    cpts.sort()
    return cpts


def _narrowest_selection(max_scores, argmax_scores, starts, ends):
    """Narrowest-over-threshold changepoint selection."""
    above = max_scores > 0
    candidate_starts = starts[above]
    candidate_ends = ends[above]
    candidate_maximizers = argmax_scores[above]

    cpts = []
    while len(candidate_starts) > 0:
        argmin = np.argmin(candidate_ends - candidate_starts)
        cpt = int(candidate_maximizers[argmin])
        cpts.append(cpt)
        keep = ~((cpt >= candidate_starts) & (cpt < candidate_ends))
        candidate_starts = candidate_starts[keep]
        candidate_ends = candidate_ends[keep]
        candidate_maximizers = candidate_maximizers[keep]

    cpts.sort()
    return cpts


def _score_intervals(penalised_score, X, starts, ends):
    """Find the best split of each interval, using a single ``evaluate`` call.

    Parameters
    ----------
    penalised_score : PenalisedScore
        Penalised change score.
    X : np.ndarray
        2D data array.
    starts, ends : np.ndarray
        Integer index arrays, start and end of each interval.

    Returns
    -------
    max_scores : np.ndarray
        Highest penalised score of each interval.
    argmax_scores : np.ndarray
        Split with the highest penalised score of each interval.
    """
    min_size = penalised_score.min_size
    max_scores = np.zeros(starts.size)
    argmax_scores = np.zeros(starts.size, dtype=np.int64)

    # Put the (start, split, end) candidates of all intervals below each other in one
    # table, so that a single evaluate call scores them all. Interval i owns the rows
    # first_rows[i]:stop_rows[i] of the table, one row per split.
    n_splits = ends - starts - 2 * min_size + 1
    stop_rows = np.cumsum(n_splits)
    first_rows = stop_rows - n_splits
    position = np.arange(stop_rows[-1]) - np.repeat(first_rows, n_splits)
    splits = np.repeat(starts, n_splits) + min_size + position
    intervals = np.column_stack(
        (np.repeat(starts, n_splits), splits, np.repeat(ends, n_splits))
    )
    scores = penalised_score.evaluate(X, intervals)

    for i, (first, stop) in enumerate(zip(first_rows, stop_rows)):
        interval_scores = scores[first:stop]
        argmax = np.argmax(interval_scores)
        max_scores[i] = interval_scores[argmax, 0]
        argmax_scores[i] = splits[first + argmax]

    return max_scores, argmax_scores


def _run_seeded_binseg(
    penalised_score,
    X,
    max_interval_length,
    growth_factor,
    selection_method="greedy",
    max_chunk_size=100_000,
):
    """Run the seeded binary segmentation algorithm.

    Parameters
    ----------
    penalised_score : PenalisedScore
        Penalised change score.
    X : np.ndarray
        2D data array.
    max_interval_length : int
        Maximum interval length.
    growth_factor : float
        Geometric growth factor.
    selection_method : str
        ``"greedy"`` or ``"narrowest"``.
    max_chunk_size : int, default=100_000
        Maximum size of one ``evaluate`` call, to bound the memory use. The size is the
        number of candidate splits times the number of columns of ``X``. A value below
        ``X.size`` is raised to ``X.size``.

    Returns
    -------
    cpts : list[int]
    max_scores : np.ndarray
    argmax_scores : np.ndarray
    starts : np.ndarray
    ends : np.ndarray
    """
    n_samples = X.shape[0]
    min_size = penalised_score.min_size

    starts, ends = make_seeded_intervals(
        n_samples,
        2 * min_size,
        max_interval_length,
        growth_factor,
    )

    max_scores = np.zeros(starts.size)
    argmax_scores = np.zeros(starts.size, dtype=np.int64)

    # The memory use of evaluate grows with the number of candidate splits times the
    # number of columns, so score the intervals in chunks. A chunk takes as many whole
    # intervals as fit into max_chunk_size. This is at least the size of X: every
    # interval then fits, and scorers such as CUSUM go over all of X in each evaluate
    # call, so smaller chunks would mostly repeat that work.
    max_chunk_size = max(max_chunk_size, X.size)
    total_size = np.cumsum(ends - starts - 2 * min_size + 1) * X.shape[1]
    size_done = 0
    first = 0
    while first < starts.size:
        stop = np.searchsorted(total_size, size_done + max_chunk_size, side="right")
        max_scores[first:stop], argmax_scores[first:stop] = _score_intervals(
            penalised_score, X, starts[first:stop], ends[first:stop]
        )
        size_done = total_size[stop - 1]
        first = stop

    if selection_method == "greedy":
        cpts = _greedy_selection(max_scores, argmax_scores, starts, ends)
    else:
        cpts = _narrowest_selection(max_scores, argmax_scores, starts, ends)

    return cpts, max_scores, argmax_scores, starts, ends


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------


class SeededBinarySegmentation(BaseDetector):
    """Seeded binary segmentation algorithm for changepoint detection.

    Tests for changepoints in seeded intervals of exponentially growing
    length [1]_, achieving the same theoretical guarantees as binary
    segmentation but in log-linear time.

    Parameters
    ----------
    change_score : BaseIntervalScorer, optional, default=CUSUM()
        Change score (or cost, which is converted automatically).
    penalty : float, np.ndarray, or None, default=None
        Penalty for declaring a changepoint.
    max_interval_length : int, default=200
        Maximum seeded interval length.
    growth_factor : float, default=1.5
        Growth factor for successive interval lengths.  Must be in (1, 2].
    selection_method : str, default="greedy"
        ``"greedy"`` or ``"narrowest"``.

    References
    ----------
    .. [1] Kovács, S. et al. (2023). Seeded binary segmentation.
       Biometrika, 110(1), 249-256.

    Examples
    --------
    >>> from sktime.detection.seeded_binseg import SeededBinarySegmentation
    >>> import numpy as np
    >>> X = np.concatenate([np.zeros(100), 10*np.ones(100), np.zeros(100)])
    >>> det = SeededBinarySegmentation(penalty=30)
    >>> det.fit(X).predict(X)  # doctest: +SKIP
    """

    _tags = {
        "task": "change_point_detection",
        "learning_type": "unsupervised",
        "fit_is_empty": True,
        "authors": ["Tveten"],
        "maintainers": ["Tveten"],
    }

    def __init__(
        self,
        change_score=None,
        penalty=None,
        max_interval_length=200,
        growth_factor=1.5,
        selection_method="greedy",
    ):
        self.change_score = change_score
        self.penalty = penalty
        self.max_interval_length = max_interval_length
        self.growth_factor = growth_factor
        self.selection_method = selection_method
        super().__init__()

        _score = CUSUM() if change_score is None else change_score
        check_interval_scorer(
            _score,
            "change_score",
            "SeededBinarySegmentation",
            required_tasks=["cost", "change_score"],
            allow_penalised=True,
        )
        _change_score = to_change_score(_score)

        check_penalty(penalty, "penalty", "SeededBinarySegmentation")
        self._penalised_score = (
            _change_score.clone()
            if _change_score.get_tag("is_penalised")
            else PenalisedScore(_change_score, penalty)
        )

        check_in_interval(
            pd.Interval(1.0, 2.0, closed="right"),
            self.growth_factor,
            "growth_factor",
        )
        valid_selection_methods = ["greedy", "narrowest"]
        if self.selection_method not in valid_selection_methods:
            raise ValueError(
                f"selection_method must be one of {valid_selection_methods}."
            )

    def _fit(self, X, y=None):
        return self

    def _predict(self, X):
        X_df = check_data(X, min_length=2, min_length_name="2")
        X_arr = as_2d_array(X_df)

        check_larger_than(
            2 * self._penalised_score.min_size,
            self.max_interval_length,
            "max_interval_length",
        )
        cpts, scores, maximizers, starts, ends = _run_seeded_binseg(
            penalised_score=self._penalised_score,
            X=X_arr,
            max_interval_length=self.max_interval_length,
            growth_factor=self.growth_factor,
            selection_method=self.selection_method,
        )
        return format_changepoints(np.array(cpts))

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        from sktime.detection.costs._l2_cost import L2Cost

        return [
            {"change_score": L2Cost(), "max_interval_length": 100, "penalty": 30},
            {"change_score": L2Cost(), "max_interval_length": 20, "penalty": 10},
            {
                "change_score": L2Cost(),
                "max_interval_length": 20,
                "penalty": 10,
                "selection_method": "narrowest",
            },
        ]
