"""Tests for the BaseDetector class."""

__author__ = ["Alex-JG3"]
__all__ = []

import pandas as pd
import pytest
from pandas import testing

from sktime.detection.base import BaseDetector
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.xfail(reason="Changed interface, need to update test")
@pytest.mark.skipif(
    not run_test_for_class(BaseDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "y_sparse, y_dense_expected, index",
    [
        (pd.Series([1, 3]), pd.Series([0, 1, 0, 1]), pd.RangeIndex(0, 4, 1)),
        (pd.Series([1, 3]), pd.Series([0, 1, 0, 1, 0, 0]), pd.RangeIndex(0, 6, 1)),
        (
            pd.Series(
                [1, 2],
                index=pd.IntervalIndex.from_arrays([0, 3], [3, 5], closed="left"),
            ),
            pd.Series([1, 1, 1, 2, 2, -1]),
            pd.RangeIndex(0, 6, 1),
        ),
        (
            pd.Series(
                [1, 2],
                index=pd.IntervalIndex.from_arrays([0, 3], [3, 5], closed="left"),
            ),
            pd.Series([1, 1, 1, 2, 2, -1, -1]),
            pd.RangeIndex(0, 7, 1),
        ),
        (
            pd.Series(
                [1, 2],
                index=pd.IntervalIndex.from_arrays([2, 4], [3, 6], closed="left"),
            ),
            pd.Series([-1, -1, 1, -1, 2, 2, -1]),
            pd.RangeIndex(0, 7, 1),
        ),
    ],
)
def test_sparse_to_dense(y_sparse, y_dense_expected, index):
    """Test converting from sparse to dense."""
    y_dense_actual = BaseDetector.sparse_to_dense(y_sparse, index=index)
    testing.assert_series_equal(y_dense_actual, y_dense_expected)


@pytest.mark.skipif(
    not run_test_for_class(BaseDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "y_dense, y_sparse_expected",
    [
        (pd.Series([0, 1, 0, 1]), pd.Series([1, 3])),
        (pd.Series([0, 1, 0, 1, 0, 0]), pd.Series([1, 3])),
        (
            pd.Series([-1, -1, -1, 1, 1, -1, 2]),
            pd.Series(
                [1, 2],
                index=pd.IntervalIndex.from_arrays([3, 6], [5, 6], closed="left"),
            ),
        ),
        # regression test for bug #9890: DataFrame input was mishandled because
        # the extracted first column was assigned to y_sparse instead of y_dense,
        # leaving y_dense still a DataFrame and causing a ValueError downstream
        (pd.DataFrame({"col": [0, 1, 0, 1]}), pd.Series([1, 3])),
    ],
)
def test_dense_to_sparse(y_dense, y_sparse_expected):
    """Test converting from dense to sparse."""
    y_sparse_actual = BaseDetector.dense_to_sparse(y_dense)
    testing.assert_series_equal(y_sparse_actual, y_sparse_expected)


@pytest.mark.skipif(
    not run_test_for_class(BaseDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "change_points, expected_segments, start, end",
    [
        (
            pd.Series([1, 2, 5]),
            pd.Series(
                [0, 1, 2, 3],
                index=pd.IntervalIndex.from_breaks([-42, 1, 2, 5, 7], closed="left"),
            ),
            -42,
            7,
        ),
        (
            pd.Series([1, 2, 5]),
            pd.Series(
                [0, 1, 2, 3],
                index=pd.IntervalIndex.from_breaks([0, 1, 2, 5, 7], closed="left"),
            ),
            None,
            7,
        ),
        (
            pd.Series([1, 2, 5]),
            pd.Series(
                [0, 1, 2, 3],
                index=pd.IntervalIndex.from_breaks([0, 1, 2, 5, 6], closed="left"),
            ),
            None,
            None,
        ),
    ],
)
def test_change_points_to_segments(change_points, expected_segments, start, end):
    """Test converting change points to segments."""
    actual_segments = BaseDetector.change_points_to_segments(change_points, start, end)
    testing.assert_series_equal(actual_segments, expected_segments)


@pytest.mark.skipif(
    not run_test_for_class(BaseDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "segments, expected_change_points",
    [
        (
            pd.DataFrame(
                {
                    "ilocs": pd.IntervalIndex.from_tuples(
                        [
                            (0, 3),
                            (3, 4),
                            (4, 5),
                            (5, 6),
                            (6, 7),
                            (7, 8),
                            (8, 10),
                            (10, 11),
                            (11, 12),
                            (12, 20),
                        ]
                    ),
                    "labels": [0, 2, 1, 0, 2, 1, 0, 2, 1, 0],
                }
            ),
            pd.Index([0, 3, 4, 5, 6, 7, 8, 10, 11, 12]),
        )
    ],
)
def test_segments_to_change_points(segments, expected_change_points):
    """Test converting change points to segments."""
    actual_change_points = BaseDetector.segments_to_change_points(segments)
    assert actual_change_points.equals(expected_change_points)


@pytest.mark.xfail(reason="Changed interface, need to update test")
@pytest.mark.skipif(
    not run_test_for_class(BaseDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "y_sparse, index, y_dense_expected",
    [
        (
            pd.Series(
                [1, 2, 1],
                index=pd.IntervalIndex.from_arrays([0, 2, 4], [1, 3, 5]),
            ),
            [0, 1, 2, 3, 4, 5, 6],
            pd.Series([-1, 1, -1, 2, -1, 1, -1]),
        )
    ],
)
def test_sparse_segments_to_dense(y_sparse, index, y_dense_expected):
    y_dense_actual = BaseDetector._sparse_segments_to_dense(y_sparse, index)
    testing.assert_series_equal(y_dense_expected, y_dense_actual)


@pytest.mark.skipif(
    not run_test_for_class(BaseDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "y_sparse, index, y_dense_expected",
    [
        (pd.Series([2, 4]), [0, 1, 2, 3, 4, 5, 6], pd.Series([0, 0, 1, 0, 1, 0, 0])),
        (
            pd.DataFrame({"ilocs": [1, 3]}),
            pd.date_range("2024-01-01", periods=5, freq="D"),
            pd.Series(
                [0, 1, 0, 1, 0],
                index=pd.date_range("2024-01-01", periods=5, freq="D"),
                dtype="int64",
            ),
        ),
        (
            pd.DataFrame({"ilocs": [0, 2]}),
            pd.Index([10, 20, 30, 40]),
            pd.Series([1, 0, 1, 0], index=pd.Index([10, 20, 30, 40]), dtype="int64"),
        ),
    ],
)
def test_sparse_points_to_dense(y_sparse, index, y_dense_expected):
    y_dense_actual = BaseDetector._sparse_points_to_dense(y_sparse, index)
    testing.assert_series_equal(y_dense_actual, y_dense_expected)


@pytest.mark.skipif(
    not run_test_for_class(BaseDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "index",
    [
        pd.date_range("2024-01-01", periods=8, freq="D"),
        pd.period_range("2024-01", periods=8, freq="M"),
        pd.Index([10, 11, 12, 13, 14, 15, 16, 17]),
        pd.Index([1, 2, 3, 4, 5, 6, 7, 8]),
    ],
)
def test_transform_and_fit_transform_preserve_index(index):
    """Preserve non-RangeIndex in transform and fit_transform (#12425)."""
    from sktime.detection.dummy import DummyRegularAnomalies

    X = pd.DataFrame({"x": range(len(index))}, index=index)
    detector = DummyRegularAnomalies()

    y_fit_transform = detector.fit_transform(X)
    y_transform = detector.fit(X).transform(X)

    assert y_fit_transform.index.equals(index)
    assert y_transform.index.equals(index)
    testing.assert_frame_equal(y_fit_transform, y_transform)
    # DummyRegularAnomalies flags iloc positions [1, 3, 5, 7]
    expected = pd.DataFrame({"labels": [0, 1, 0, 1, 0, 1, 0, 1]}, index=index)
    testing.assert_frame_equal(y_fit_transform, expected)


@pytest.mark.skipif(
    not run_test_for_class(BaseDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_sparse_segments_to_dense_preserves_index():
    """Verify _sparse_segments_to_dense preserves non-RangeIndex with/without labels."""
    index = pd.date_range("2024-01-01", periods=6, freq="D")
    intervals = pd.IntervalIndex.from_arrays([0, 3], [3, 5], closed="left")

    y_unlabeled = pd.DataFrame({"ilocs": intervals})
    dense_unlabeled = BaseDetector._sparse_segments_to_dense(y_unlabeled, index)
    testing.assert_frame_equal(
        dense_unlabeled,
        pd.DataFrame({"labels": [0, 0, 0, 1, 1, -1]}, index=index),
    )

    y_labeled = pd.DataFrame({"ilocs": intervals, "labels": [10, 20]})
    dense_labeled = BaseDetector._sparse_segments_to_dense(y_labeled, index)
    testing.assert_frame_equal(
        dense_labeled,
        pd.DataFrame({"labels": [10, 10, 10, 20, 20, -1]}, index=index),
    )


@pytest.mark.skipif(
    not run_test_for_class(BaseDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_detector_as_transformer_in_feature_union_datetime_index():
    """Regression test for #12425: DetectorAsTransformer works in FeatureUnion."""
    from sktime.detection.compose import DetectorAsTransformer
    from sktime.detection.dummy import DummyRegularAnomalies
    from sktime.transformations.compose import FeatureUnion, Id

    index = pd.date_range("2024-01-01", periods=8, freq="D")
    X = pd.DataFrame({"x": range(8)}, index=index)
    fu = FeatureUnion(
        [("id", Id()), ("det", DetectorAsTransformer(DummyRegularAnomalies()))]
    )
    out = fu.fit_transform(X)

    assert out.index.equals(index)
    assert list(out.columns) == ["id__x", "det__labels"]
    assert out["det__labels"].tolist() == [0, 1, 0, 1, 0, 1, 0, 1]
