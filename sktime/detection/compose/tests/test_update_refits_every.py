"""Tests for UpdateRefitsEveryDetector."""

import pandas as pd
import pytest

from sktime.detection.compose import UpdateRefitsEveryDetector
from sktime.detection.dummy import DummyRegularAnomalies
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(UpdateRefitsEveryDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_update_refits_on_all_data():
    """Fit and update give the same predictions as one fit on all data."""
    X = pd.DataFrame({"a": range(20)}, dtype=float)

    detector = UpdateRefitsEveryDetector(DummyRegularAnomalies())
    detector.fit(X.iloc[:10])
    detector.update(X.iloc[10:])
    y_pred = detector.predict(X)

    y_expected = DummyRegularAnomalies().fit(X).predict(X)

    pd.testing.assert_frame_equal(y_pred, y_expected)
    # the inner detector is refit on all data seen so far
    pd.testing.assert_frame_equal(detector.detector_._X, X)


@pytest.mark.skipif(
    not run_test_for_class(UpdateRefitsEveryDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_update_appends_chunks_with_restarting_index():
    """Chunks whose index restarts at 0 are appended, not overwritten."""
    X0 = pd.DataFrame({"a": range(10)}, dtype=float)
    X1 = pd.DataFrame({"a": range(10, 20)}, dtype=float)
    X = pd.concat([X0, X1], ignore_index=True)

    detector = UpdateRefitsEveryDetector(DummyRegularAnomalies())
    detector.fit(X0)
    detector.update(X1)

    assert len(detector._X_pool) == 20
    pd.testing.assert_frame_equal(detector._X_pool, X)

    y_pred = detector.predict(X)
    y_expected = DummyRegularAnomalies().fit(X).predict(X)
    pd.testing.assert_frame_equal(y_pred, y_expected)


@pytest.mark.skipif(
    not run_test_for_class(UpdateRefitsEveryDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_update_appends_chunks_with_index_going_back():
    """An integer index that is unique but goes back gets a new RangeIndex."""
    X0 = pd.DataFrame({"a": range(10)}, index=range(10, 20), dtype=float)
    X1 = pd.DataFrame({"a": range(10, 15)}, index=range(5), dtype=float)
    X = pd.concat([X0, X1], ignore_index=True)

    detector = UpdateRefitsEveryDetector(DummyRegularAnomalies())
    detector.fit(X0)
    detector.update(X1)

    pd.testing.assert_frame_equal(detector._X_pool, X)

    y_pred = detector.predict(X)
    y_expected = DummyRegularAnomalies().fit(X).predict(X)
    pd.testing.assert_frame_equal(y_pred, y_expected)


@pytest.mark.skipif(
    not run_test_for_class(UpdateRefitsEveryDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_update_restarting_index_with_other_integer_dtype():
    """A restarting chunk is appended if the two indexes have other integer dtypes."""
    index_old = pd.Index(range(10), dtype="uint64")
    X0 = pd.DataFrame({"a": range(10)}, index=index_old, dtype=float)
    X1 = pd.DataFrame({"a": range(10, 20)}, dtype=float)
    X = pd.concat([X0, X1], ignore_index=True)

    detector = UpdateRefitsEveryDetector(DummyRegularAnomalies())
    detector.fit(X0)
    detector.update(X1)

    pd.testing.assert_frame_equal(detector._X_pool, X)


@pytest.mark.skipif(
    not run_test_for_class(UpdateRefitsEveryDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_update_continuing_index_with_other_integer_dtype():
    """A continuing chunk keeps an integer index if the integer dtypes differ."""
    index_old = pd.Index(range(10), dtype="uint64")
    index_new = pd.Index(range(10, 20), dtype="int64")
    X0 = pd.DataFrame({"a": range(10)}, index=index_old, dtype=float)
    X1 = pd.DataFrame({"a": range(10, 20)}, index=index_new, dtype=float)

    detector = UpdateRefitsEveryDetector(DummyRegularAnomalies())
    detector.fit(X0)
    detector.update(X1)

    index = pd.Index(range(20), dtype="int64")
    X = pd.DataFrame({"a": range(20)}, index=index, dtype=float)
    pd.testing.assert_frame_equal(detector._X_pool, X)


@pytest.mark.skipif(
    not run_test_for_class(UpdateRefitsEveryDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_update_uint64_index_above_int64_max_is_reset():
    """A uint64 index that does not fit in int64 is reset, it does not wrap."""
    index_old = pd.Index([2**63 + i for i in range(10)], dtype="uint64")
    index_new = pd.Index(range(10), dtype="int64")
    X0 = pd.DataFrame({"a": range(10)}, index=index_old, dtype=float)
    X1 = pd.DataFrame({"a": range(10, 20)}, index=index_new, dtype=float)

    detector = UpdateRefitsEveryDetector(DummyRegularAnomalies())
    detector.fit(X0)
    detector.update(X1)

    X = pd.DataFrame({"a": range(20)}, dtype=float)
    pd.testing.assert_frame_equal(detector._X_pool, X)


@pytest.mark.skipif(
    not run_test_for_class(UpdateRefitsEveryDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_update_with_repeated_dates_raises():
    """Dates that come twice raise a clear error, continuing dates are appended."""
    dates = pd.date_range("2020-01-01", periods=6, freq="D")
    X = pd.DataFrame({"a": range(6)}, index=dates, dtype=float)

    detector = UpdateRefitsEveryDetector(DummyRegularAnomalies())
    detector.fit(X.iloc[:3])
    detector.update(X.iloc[3:])
    pd.testing.assert_frame_equal(detector._X_pool, X)

    with pytest.raises(ValueError, match="repeat or go back"):
        detector.update(X.iloc[3:])
