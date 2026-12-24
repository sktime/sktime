# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for the SeededBinarySegmentation detector."""

import numpy as np
import pytest

from sktime.detection._change_scores._cusum import CUSUM
from sktime.detection._change_scores._from_cost import to_change_score
from sktime.detection._compose import PenalisedScore
from sktime.detection.costs import EmpiricalDistributionCost
from sktime.detection.seeded_binseg import (
    _greedy_selection,
    _narrowest_selection,
    _run_seeded_binseg,
    make_seeded_intervals,
)
from sktime.tests.test_switch import run_test_module_changed


def _make_series(kind):
    """Make a small random series with two changes in mean."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 2))
    X[15:30] += 4
    if kind == "univariate":
        return X[:, [0]]
    if kind == "ties":
        # whole numbers, so that several splits of an interval share the best score
        return X.round()
    if kind == "nan":
        # differences of infinite sums are NaN, so some splits have a NaN score
        X[20, 0] = np.inf
    if kind == "short":
        # too short to fit any interval, unless min_size is 1
        return X[:4]
    return X


def _run_seeded_binseg_loop(
    penalised_score, X, max_interval_length, growth_factor, selection_method
):
    """Run seeded binary segmentation with one ``evaluate`` call per interval.

    Copy of ``_run_seeded_binseg`` from before many intervals were scored in the
    same ``evaluate`` call, kept as the reference to compare against.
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
    for i, (start, end) in enumerate(zip(starts, ends)):
        splits = np.arange(start + min_size, end - min_size + 1)
        intervals = np.column_stack(
            (np.repeat(start, splits.size), splits, np.repeat(end, splits.size))
        )
        scores = penalised_score.evaluate(X, intervals)
        argmax = np.argmax(scores)
        max_scores[i] = scores[argmax, 0]
        argmax_scores[i] = splits[0] + argmax

    if selection_method == "greedy":
        cpts = _greedy_selection(max_scores, argmax_scores, starts, ends)
    else:
        cpts = _narrowest_selection(max_scores, argmax_scores, starts, ends)

    return cpts, max_scores, argmax_scores, starts, ends


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # from the "nan" series
@pytest.mark.parametrize("selection_method", ["greedy", "narrowest"])
@pytest.mark.parametrize(
    "max_interval_length, growth_factor, max_chunk_size",
    # one chunk with all intervals, a few chunks, and many chunks of the size of X
    [(10, 1.5, 100_000), (25, 2.0, 100), (200, 1.2, 1)],
)
@pytest.mark.parametrize(
    "scorer",
    [
        CUSUM(),
        EmpiricalDistributionCost(num_approximation_quantiles=3),
        EmpiricalDistributionCost(num_approximation_quantiles=5),
    ],
    ids=["min_size=1", "min_size=3", "min_size=5"],
)
@pytest.mark.parametrize(
    "series", ["univariate", "multivariate", "ties", "nan", "short"]
)
def test_batched_scores_match_per_interval_loop(
    series,
    scorer,
    max_interval_length,
    growth_factor,
    max_chunk_size,
    selection_method,
):
    """Test that scoring many intervals in one call does not change the result."""
    X = _make_series(series)
    penalised_score = PenalisedScore(to_change_score(scorer), penalty=3.0)
    args = (penalised_score, X, max_interval_length, growth_factor, selection_method)

    result = _run_seeded_binseg(*args, max_chunk_size=max_chunk_size)
    cpts, max_scores, argmax_scores, _, _ = result
    expected = _run_seeded_binseg_loop(*args)
    expected_cpts, expected_max_scores, expected_argmax_scores, _, _ = expected

    # exact comparison, NaN counts as equal to NaN
    np.testing.assert_array_equal(max_scores, expected_max_scores)
    np.testing.assert_array_equal(argmax_scores, expected_argmax_scores)
    assert max_scores.dtype == expected_max_scores.dtype
    assert argmax_scores.dtype == expected_argmax_scores.dtype
    assert cpts == expected_cpts


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
@pytest.mark.parametrize(
    "series, max_chunk_size, max_rows",
    [
        # the size of a call is its number of rows times the number of columns of X
        ("univariate", 100, 100),
        ("multivariate", 100, 50),
        # a limit below the size of X is raised to the size of X, which has 40 rows
        ("univariate", 1, 40),
        ("multivariate", 1, 40),
    ],
)
def test_chunks_are_filled_up_to_the_size_limit(
    monkeypatch, series, max_chunk_size, max_rows
):
    """Test that evaluate calls are filled up to the size limit, but not over it."""
    rows_per_call = []
    evaluate = PenalisedScore.evaluate

    def evaluate_and_record(self, X, cuts):
        rows_per_call.append(len(cuts))
        return evaluate(self, X, cuts)

    monkeypatch.setattr(PenalisedScore, "evaluate", evaluate_and_record)

    penalised_score = PenalisedScore(CUSUM(), penalty=3.0)
    X = _make_series(series)
    _run_seeded_binseg(penalised_score, X, 10, 1.5, max_chunk_size=max_chunk_size)

    assert len(rows_per_call) > 1
    assert max(rows_per_call) <= max_rows
    # an interval has at most 9 splits, so only the last call can have more room left
    assert min(rows_per_call[:-1]) > max_rows - 9
