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

    Copy of ``_run_seeded_binseg`` from before all intervals were scored in a
    single ``evaluate`` call, kept as the reference to compare against.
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
    "max_interval_length, growth_factor", [(10, 1.5), (25, 2.0), (200, 1.2)]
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
    series, scorer, max_interval_length, growth_factor, selection_method
):
    """Test that scoring all intervals in one call does not change the result."""
    X = _make_series(series)
    penalised_score = PenalisedScore(to_change_score(scorer), penalty=3.0)
    args = (penalised_score, X, max_interval_length, growth_factor, selection_method)

    cpts, max_scores, argmax_scores, _, _ = _run_seeded_binseg(*args)
    expected = _run_seeded_binseg_loop(*args)
    expected_cpts, expected_max_scores, expected_argmax_scores, _, _ = expected

    # exact comparison, NaN counts as equal to NaN
    np.testing.assert_array_equal(max_scores, expected_max_scores)
    np.testing.assert_array_equal(argmax_scores, expected_argmax_scores)
    assert max_scores.dtype == expected_max_scores.dtype
    assert argmax_scores.dtype == expected_argmax_scores.dtype
    assert cpts == expected_cpts
