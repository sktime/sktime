from collections import deque

import numpy as np
import pandas as pd
import pytest

from sktime.detection.bs import BinarySegmentation
from sktime.tests.test_switch import run_test_for_class

__author__ = ["Alex-JG3"]


def _reference_find_change_points(
    model, X, threshold, min_cp_distance=0, max_iter=10000
):
    """Scalar reference implementation using BinarySegmentation._cumsum_statistic."""
    change_points = []
    segment_indexes = deque([(0, len(X) - 1)])

    i = 0
    while i < max_iter:
        i += 1
        if len(segment_indexes) == 0:
            return change_points

        start, end = segment_indexes.popleft()
        cp_start = start + min_cp_distance
        cp_end = end - min_cp_distance
        if cp_end <= cp_start:
            continue

        costs = [
            model._cumsum_statistic(X, start, end, cp) for cp in range(cp_start, cp_end)
        ]
        if np.max(costs) > threshold:
            new_cp = cp_start + int(np.argmax(costs))
            change_points.append(new_cp)
            segment_indexes.append((start, new_cp))
            segment_indexes.append((new_cp + 1, end))

    return change_points


@pytest.mark.skipif(
    not run_test_for_class(BinarySegmentation),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "X,expected_change_points",
    [
        (pd.Series([1, 1, 1, 1, 3, 3, 3, 3]), [3]),
        (pd.Series([1, 1, 3, 3, -1, -1, 5, 5]), [1, 3, 5]),
    ],
)
def test_find_change_points(X, expected_change_points):
    """Test the binary segmentation method for finding change points."""
    model = BinarySegmentation(threshold=1)
    change_points = model._find_change_points(X, threshold=1)
    change_points.sort()
    assert change_points == expected_change_points


@pytest.mark.skipif(
    not run_test_for_class(BinarySegmentation),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "X,expected_change_points",
    [
        (pd.Series([1, 1, 1, 1, 3, 3, 3, 3]), [3]),
        (pd.Series([1, 1, 3, 3, -1, -1, 5, 5]), [1, 3, 5]),
    ],
)
def test_fit_predict(X, expected_change_points):
    """Test the fit_predict method for binary segmentation."""
    model = BinarySegmentation(threshold=1, min_cp_distance=1)
    change_points = model.fit_predict(X)
    assert change_points.values.flatten().tolist() == expected_change_points


@pytest.mark.skipif(
    not run_test_for_class(BinarySegmentation),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "X,expected_change_points,min_cp_distance",
    [
        (pd.Series([-5, -5, -5, -5, 5, 5, 3, 3]), [3, 5], 0),
        (pd.Series([-5, -5, -5, -5, 5, 5, 3, 3]), [3, 5], 1),
        (pd.Series([-5, -5, -5, -5, 5, 5, 3, 3]), [3], 2),
        (pd.Series([-5, -5, -5, -5, 5, 5, 3, 3]), [3], 3),
        (pd.Series([-5, -5, -5, -5, 5, 5, 3, 3]), [], 4),
    ],
)
def test_min_seg_length(X, expected_change_points, min_cp_distance):
    """Test the affect of change the minimum distance between change points."""
    model = BinarySegmentation(X)
    change_points = model._find_change_points(X, 1, min_cp_distance=min_cp_distance)
    change_points.sort()
    assert change_points == expected_change_points


@pytest.mark.skipif(
    not run_test_for_class(BinarySegmentation),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("min_cp_distance", [0, 1, 3, 10])
@pytest.mark.parametrize("threshold", [0.5, 2.0, 8.0])
def test_vectorized_matches_scalar_reference(min_cp_distance, threshold):
    """Verify vectorized binary segmentation matches scalar _cumsum_statistic."""
    rng = np.random.default_rng(42)
    X = pd.Series(
        np.concatenate(
            [
                rng.normal(0.0, 0.5, 25),
                rng.normal(4.0, 0.5, 30),
                rng.normal(-2.0, 0.5, 20),
                rng.normal(3.0, 0.5, 25),
            ]
        )
    )
    model = BinarySegmentation(threshold=threshold, min_cp_distance=min_cp_distance)
    actual = sorted(
        model._find_change_points(
            X, threshold=threshold, min_cp_distance=min_cp_distance
        )
    )
    expected = sorted(
        _reference_find_change_points(
            model, X, threshold=threshold, min_cp_distance=min_cp_distance
        )
    )
    assert actual == expected


@pytest.mark.skipif(
    not run_test_for_class(BinarySegmentation),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_edge_cases_and_max_iter():
    """Test constant, short, non-default indexed, NaN, and max_iter-limited series."""
    model = BinarySegmentation(threshold=1.0)

    # Short and constant series produce no change points
    for X in [
        pd.Series([], dtype="float64"),
        pd.Series([1.0]),
        pd.Series([2.0, 2.0, 2.0, 2.0]),
        pd.Series([1.0, 1.0, np.nan, 5.0, 5.0]),
    ]:
        assert model._find_change_points(X, threshold=1.0) == []

    # Non-default index matches scalar reference
    X_indexed = pd.Series([1, 1, 1, 5, 5, 5, -2, -2, -2], index=range(100, 109))
    assert sorted(model._find_change_points(X_indexed, threshold=1.0)) == sorted(
        _reference_find_change_points(model, X_indexed, threshold=1.0)
    )

    # max_iter truncation matches scalar reference
    X_multi = pd.Series([1, 1, 5, 5, -3, -3, 7, 7])
    assert model._find_change_points(
        X_multi, threshold=1.0, max_iter=1
    ) == _reference_find_change_points(model, X_multi, threshold=1.0, max_iter=1)

    # Negative min_cp_distance preserves RuntimeError contract
    with pytest.raises(RuntimeError, match="change point must be within"):
        model._find_change_points(X_multi, threshold=1.0, min_cp_distance=-1)


@pytest.mark.skipif(
    not run_test_for_class(BinarySegmentation),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_large_early_spike_no_cancellation():
    """Ensure a large early spike does not hide later change points via cancellation."""
    X = pd.Series(np.concatenate([[1e16], np.zeros(100), np.ones(100)]))
    model = BinarySegmentation(threshold=2.0, min_cp_distance=5)
    actual = sorted(model._find_change_points(X, threshold=2.0, min_cp_distance=5))
    expected = sorted(
        _reference_find_change_points(model, X, threshold=2.0, min_cp_distance=5)
    )
    assert actual == expected == [5, 100]


@pytest.mark.skipif(
    not run_test_for_class(BinarySegmentation),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "X,threshold,min_cp_distance,max_iter,expected_change_points",
    [
        (
            pd.Series(np.full(10000, 1e12 + 0.1)),
            1.0,
            0,
            1,
            [],
        ),
        (
            pd.Series([2**53, 1, -(2**53), 0, 0, 0], dtype="int64"),
            0.1,
            2,
            1,
            [2],
        ),
    ],
)
def test_cumsum_numerical_stability(
    X, threshold, min_cp_distance, max_iter, expected_change_points
):
    """Constant large offsets must not drift; large integers must stay exact."""
    model = BinarySegmentation(threshold=threshold, min_cp_distance=min_cp_distance)
    actual = sorted(
        model._find_change_points(
            X,
            threshold=threshold,
            min_cp_distance=min_cp_distance,
            max_iter=max_iter,
        )
    )
    expected = sorted(
        _reference_find_change_points(
            model,
            X,
            threshold=threshold,
            min_cp_distance=min_cp_distance,
            max_iter=max_iter,
        )
    )
    assert actual == expected == expected_change_points
