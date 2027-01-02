"""Tests for UpdateRefitsEveryDetector."""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from sktime.detection.base import BaseDetector
from sktime.detection.compose import UpdateRefitsEveryDetector
from sktime.detection.dummy import DummyRegularAnomalies
from sktime.tests.test_switch import run_test_for_class


class _RecordingDetector(BaseDetector):
    """Detector that records the data it gets in fit and update."""

    _tags = {
        "fit_is_empty": False,
        "capability:update": True,
        "task": "anomaly_detection",
        "learning_type": "unsupervised",
    }

    def _fit(self, X, y=None):
        self.fit_X_ = X
        self.fit_y_ = y
        self.updates_ = []
        return self

    def _update(self, X, y=None):
        self.updates_.append((X, y))
        return self

    def _predict(self, X):
        return pd.Series([], dtype="int64")


class _FailsAbove12Rows(_RecordingDetector):
    """Detector where fit fails if X has more than 12 rows."""

    def _fit(self, X, y=None):
        if len(X) > 12:
            raise RuntimeError("too many rows")
        return super()._fit(X, y)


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


@pytest.mark.skipif(
    not run_test_for_class(UpdateRefitsEveryDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_refit_interval_zero_refits_every_update():
    """With the default refit_interval=0, every update refits."""
    X = pd.DataFrame({"a": range(16)}, dtype=float)

    detector = UpdateRefitsEveryDetector(_RecordingDetector())
    detector.fit(X.iloc[:10])

    for n_rows in [13, 16]:
        inner_before = detector.detector_
        detector.update(X.iloc[n_rows - 3 : n_rows])

        assert detector.detector_ is not inner_before
        pd.testing.assert_frame_equal(detector.detector_.fit_X_, X.iloc[:n_rows])
        assert detector.detector_.updates_ == []
        assert detector.n_rows_last_refit_ == n_rows


@pytest.mark.skipif(
    not run_test_for_class(UpdateRefitsEveryDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_int_refit_interval_updates_then_refits():
    """An int refit_interval refits only after that many new rows."""
    X = pd.DataFrame({"a": range(19)}, dtype=float)

    detector = UpdateRefitsEveryDetector(_RecordingDetector(), refit_interval=5)
    detector.fit(X.iloc[:10])
    inner = detector.detector_

    # 3 rows since the last refit, 3 < 5, so detector_ is updated
    detector.update(X.iloc[10:13])
    assert detector.detector_ is inner
    assert len(inner.updates_) == 1
    pd.testing.assert_frame_equal(inner.fit_X_, X.iloc[:10])

    # 6 rows since the last refit, 6 >= 5, so it refits on all 16 rows
    detector.update(X.iloc[13:16])
    assert detector.detector_ is not inner
    pd.testing.assert_frame_equal(detector.detector_.fit_X_, X.iloc[:16])
    assert detector.n_rows_last_refit_ == 16

    # 3 rows since the last refit again, so detector_ is updated
    inner = detector.detector_
    detector.update(X.iloc[16:19])
    assert detector.detector_ is inner
    assert len(inner.updates_) == 1


@pytest.mark.skipif(
    not run_test_for_class(UpdateRefitsEveryDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_refit_at_exact_interval():
    """It refits when exactly refit_interval rows came in since the last refit."""
    X = pd.DataFrame({"a": range(14)}, dtype=float)

    detector = UpdateRefitsEveryDetector(_RecordingDetector(), refit_interval=4)
    detector.fit(X.iloc[:10])
    inner = detector.detector_

    detector.update(X.iloc[10:12])
    assert detector.detector_ is inner

    detector.update(X.iloc[12:14])
    assert detector.detector_ is not inner
    pd.testing.assert_frame_equal(detector.detector_.fit_X_, X)


@pytest.mark.skipif(
    not run_test_for_class(UpdateRefitsEveryDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_update_between_refits_gets_new_rows_with_stored_index():
    """Between refits, a chunk that restarts at 0 gets the stored index labels."""
    X0 = pd.DataFrame({"a": range(10)}, dtype=float)
    X1 = pd.DataFrame({"a": range(10, 13)}, dtype=float)

    detector = UpdateRefitsEveryDetector(_RecordingDetector(), refit_interval=5)
    detector.fit(X0)
    detector.update(X1)

    X_passed, _ = detector.detector_.updates_[0]
    X_expected = pd.DataFrame({"a": range(10, 13)}, index=range(10, 13), dtype=float)
    pd.testing.assert_frame_equal(X_passed, X_expected)


@pytest.mark.skipif(
    not run_test_for_class(UpdateRefitsEveryDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_update_between_refits_passes_y_and_refit_gets_all_events():
    """Between refits y is passed as given, the next refit gets all events."""
    X = pd.DataFrame({"a": range(16)}, dtype=float)
    y0 = pd.DataFrame({"ilocs": [2]})
    y1 = pd.DataFrame({"ilocs": [1]})
    y2 = pd.DataFrame({"ilocs": [0]})

    detector = UpdateRefitsEveryDetector(_RecordingDetector(), refit_interval=5)
    detector.fit(X.iloc[:10], y0)

    # ilocs of y1 point into the new chunk, so they are not shifted
    detector.update(X.iloc[10:13], y1)
    _, y_passed = detector.detector_.updates_[0]
    pd.testing.assert_frame_equal(y_passed, y1)

    # 6 rows since the last refit, the refit gets all events, shifted
    detector.update(X.iloc[13:16], y2)
    y_expected = pd.DataFrame({"ilocs": [2, 11, 13]})
    pd.testing.assert_frame_equal(detector.detector_.fit_y_, y_expected)


@pytest.mark.skipif(
    not run_test_for_class(UpdateRefitsEveryDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_timedelta_refit_interval_with_dates():
    """A pd.Timedelta refit_interval refits after that much time."""
    dates = pd.date_range("2020-01-01", periods=13, freq="h")
    X = pd.DataFrame({"a": range(13)}, index=dates, dtype=float)

    refit_interval = pd.Timedelta("3h")
    detector = UpdateRefitsEveryDetector(
        _RecordingDetector(), refit_interval=refit_interval
    )
    detector.fit(X.iloc[:10])
    inner = detector.detector_

    # 2 hours since the last refit, 2h < 3h, so detector_ is updated
    detector.update(X.iloc[10:12])
    assert detector.detector_ is inner

    # 3 hours since the last refit, so it refits on all 13 rows
    detector.update(X.iloc[12:13])
    assert detector.detector_ is not inner
    pd.testing.assert_frame_equal(detector.detector_.fit_X_, X, check_freq=False)


@pytest.mark.skipif(
    not run_test_for_class(UpdateRefitsEveryDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_int_refit_interval_with_dates_counts_rows():
    """With dates, an int refit_interval counts rows, not time."""
    dates = pd.to_datetime(
        [
            "2020-01-01",
            "2020-01-02",
            "2020-01-03",
            "2020-01-04",
            "2020-01-05",
            "2020-06-01",
            "2020-12-01",
            "2021-01-01",
        ]
    )
    X = pd.DataFrame({"a": range(8)}, index=dates, dtype=float)

    detector = UpdateRefitsEveryDetector(_RecordingDetector(), refit_interval=3)
    detector.fit(X.iloc[:5])
    inner = detector.detector_

    # months passed, but only 2 rows, 2 < 3, so detector_ is updated
    detector.update(X.iloc[5:7])
    assert detector.detector_ is inner

    # 3 rows since the last refit, so it refits
    detector.update(X.iloc[7:8])
    assert detector.detector_ is not inner


@pytest.mark.skipif(
    not run_test_for_class(UpdateRefitsEveryDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_timedelta_refit_interval_with_integer_index_raises():
    """A pd.Timedelta refit_interval needs a DatetimeIndex."""
    X = pd.DataFrame({"a": range(10)}, dtype=float)

    refit_interval = pd.Timedelta("3h")
    detector = UpdateRefitsEveryDetector(
        _RecordingDetector(), refit_interval=refit_interval
    )
    with pytest.raises(ValueError, match="DatetimeIndex"):
        detector.fit(X)


@pytest.mark.skipif(
    not run_test_for_class(UpdateRefitsEveryDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_np_timedelta64_refit_interval_is_time_span():
    """A np.timedelta64 refit_interval is a time span, not a row count."""
    dates = pd.date_range("2020-01-01", periods=16, freq="30min")
    X = pd.DataFrame({"a": range(16)}, index=dates, dtype=float)

    detector = UpdateRefitsEveryDetector(
        _RecordingDetector(), refit_interval=np.timedelta64(3, "h")
    )
    detector.fit(X.iloc[:10])
    inner = detector.detector_

    # 4 rows, but only 2 hours since the last refit, so detector_ is updated
    detector.update(X.iloc[10:14])
    assert detector.detector_ is inner

    # 3 hours since the last refit, so it refits on all 16 rows
    detector.update(X.iloc[14:16])
    assert detector.detector_ is not inner
    pd.testing.assert_frame_equal(detector.detector_.fit_X_, X, check_freq=False)

    # same as pd.Timedelta, it needs a DatetimeIndex
    with pytest.raises(ValueError, match="DatetimeIndex"):
        detector.fit(X.reset_index(drop=True))


@pytest.mark.skipif(
    not run_test_for_class(UpdateRefitsEveryDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("refit_interval", [-1, 2.5, "3", True])
def test_invalid_refit_interval_raises(refit_interval):
    """A negative, float, string or bool refit_interval raises in fit."""
    X = pd.DataFrame({"a": range(10)}, dtype=float)

    detector = UpdateRefitsEveryDetector(
        _RecordingDetector(), refit_interval=refit_interval
    )
    with pytest.raises(ValueError, match="refit_interval"):
        detector.fit(X)


@pytest.mark.skipif(
    not run_test_for_class(UpdateRefitsEveryDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_fit_resets_refit_counter():
    """A new fit starts counting rows since the last refit again."""
    X = pd.DataFrame({"a": range(23)}, dtype=float)

    detector = UpdateRefitsEveryDetector(_RecordingDetector(), refit_interval=5)
    detector.fit(X.iloc[:10])
    detector.update(X.iloc[10:13])

    detector.fit(X.iloc[:20])
    assert detector.n_rows_last_refit_ == 20
    inner = detector.detector_

    # 3 rows since the new fit, 3 < 5, so detector_ is updated
    detector.update(X.iloc[20:23])
    assert detector.detector_ is inner


@pytest.mark.skipif(
    not run_test_for_class(UpdateRefitsEveryDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_renumbered_stored_index_forces_refit():
    """If the stored rows are renumbered, it refits instead of updating."""
    X0 = pd.DataFrame({"a": range(10)}, index=range(10, 20), dtype=float)
    X1 = pd.DataFrame({"a": range(10, 13)}, dtype=float)

    detector = UpdateRefitsEveryDetector(_RecordingDetector(), refit_interval=5)
    detector.fit(X0)
    inner = detector.detector_

    # the index goes back, so labels 10..19 become 0..9 and would clash
    # with the new rows 10..12 in detector_, so it refits on all 13 rows
    detector.update(X1)
    assert detector.detector_ is not inner
    X_expected = pd.DataFrame({"a": range(13)}, dtype=float)
    pd.testing.assert_frame_equal(detector.detector_.fit_X_, X_expected)


@pytest.mark.skipif(
    not run_test_for_class(UpdateRefitsEveryDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_failed_refit_keeps_old_detector_and_data():
    """If a refit fails, the old fitted detector and the old data are kept."""
    X = pd.DataFrame({"a": range(13)}, dtype=float)
    y0 = pd.DataFrame({"ilocs": [2]})
    y1 = pd.DataFrame({"ilocs": [1]})

    detector = UpdateRefitsEveryDetector(_FailsAbove12Rows())
    detector.fit(X.iloc[:10], y0)
    inner = detector.detector_

    with pytest.raises(RuntimeError, match="too many rows"):
        detector.update(X.iloc[10:13], y1)

    assert detector.detector_ is inner
    assert detector.n_rows_last_refit_ == 10
    pd.testing.assert_frame_equal(detector._X_pool, X.iloc[:10])
    pd.testing.assert_frame_equal(detector._y_pool, y0)
    detector.predict(X)

    # the rows of the failed update were not stored, so they can be sent again
    detector.update(X.iloc[10:12], y1)
    pd.testing.assert_frame_equal(detector.detector_.fit_X_, X.iloc[:12])
    y_expected = pd.DataFrame({"ilocs": [2, 11]})
    pd.testing.assert_frame_equal(detector.detector_.fit_y_, y_expected)


@pytest.mark.skipif(
    not run_test_for_class(UpdateRefitsEveryDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "y0, y_bad",
    [
        (None, pd.Series([0, 1, 0])),
        (None, pd.DataFrame({"a": [1]})),
        (pd.DataFrame({"ilocs": [2]}), pd.DataFrame({"a": [1]})),
    ],
)
def test_y_without_ilocs_raises(y0, y_bad):
    """A y without an ilocs column raises a clear error in fit and update."""
    X = pd.DataFrame({"a": range(13)}, dtype=float)

    detector = UpdateRefitsEveryDetector(_RecordingDetector())
    with pytest.raises(ValueError, match="'ilocs' column"):
        detector.fit(X.iloc[:10], y_bad)

    detector.fit(X.iloc[:10], y0)
    with pytest.raises(ValueError, match="'ilocs' column"):
        detector.update(X.iloc[10:13], y_bad)
    pd.testing.assert_frame_equal(detector._X_pool, X.iloc[:10])


@pytest.mark.skipif(
    not run_test_for_class(UpdateRefitsEveryDetector),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_datetime_timedelta_refit_interval_is_time_span():
    """A datetime.timedelta refit_interval works like a pd.Timedelta."""
    dates = pd.date_range("2020-01-01", periods=13, freq="h")
    X = pd.DataFrame({"a": range(13)}, index=dates, dtype=float)

    detector = UpdateRefitsEveryDetector(
        _RecordingDetector(), refit_interval=timedelta(hours=3)
    )
    detector.fit(X.iloc[:10])
    inner = detector.detector_

    # 2 hours since the last refit, 2h < 3h, so detector_ is updated
    detector.update(X.iloc[10:12])
    assert detector.detector_ is inner

    # 3 hours since the last refit, so it refits
    detector.update(X.iloc[12:13])
    assert detector.detector_ is not inner
