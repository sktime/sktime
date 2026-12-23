# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for expanding cutoff splitter."""

import numpy as np
import pandas as pd
import pytest

from sktime.forecasting.base import ForecastingHorizon
from sktime.split import ExpandingCutoffSplitter, ExpandingWindowSplitter
from sktime.split.tests.test_split import _check_cv
from sktime.tests.test_switch import run_test_for_class
from sktime.utils._testing.hierarchical import _make_hierarchical
from sktime.utils._testing.series import _make_series


@pytest.mark.skipif(
    not run_test_for_class(ExpandingCutoffSplitter),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_expandingcutoff_datelike_index_001():
    """Test datetime index with _check_cv"""
    y = _make_series(n_timepoints=10, random_state=42)
    cutoff = y.index[3]
    fh = ForecastingHorizon([1, 2, 3], freq=y.index.freq)
    cv = ExpandingCutoffSplitter(cutoff=cutoff, fh=fh, step_length=1)
    train_windows, test_windows, cutoffs, n_splits = _check_cv(cv, y)
    np.testing.assert_array_equal(cutoffs, cv.get_cutoffs(y))


@pytest.mark.skipif(
    not run_test_for_class(ExpandingCutoffSplitter),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_expandingcutoff_int_index_002():
    """Test int index with _check_cv"""
    y = _make_series(n_timepoints=10, index_type="int", random_state=42)
    cutoff = y.index[3]
    fh = ForecastingHorizon([1, 2, 3])
    cv = ExpandingCutoffSplitter(cutoff=cutoff, fh=fh, step_length=1)
    train_windows, test_windows, cutoffs, n_splits = _check_cv(cv, y)
    np.testing.assert_array_equal(cutoffs, cv.get_cutoffs(y))


@pytest.mark.skipif(
    not run_test_for_class(ExpandingCutoffSplitter),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_expandingcutoff_ytype_cutofftype_combos_003a():
    """Test invalid param combo"""
    # Datetime cutoff
    i = 3
    y1 = _make_series(n_timepoints=10, index_type="datetime", random_state=42)
    fh = ForecastingHorizon([1, 2, 3])
    cutoffs = [-7, y1.index[i], 5]
    step_lengths = [1, 2, 3]
    for cutoff in cutoffs:
        for step_length in step_lengths:
            cv1 = ExpandingCutoffSplitter(cutoff=cutoff, fh=fh, step_length=step_length)
            _check_cv(cv1, y1)


@pytest.mark.skipif(
    not run_test_for_class(ExpandingCutoffSplitter),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_expandingcutoff_ytype_cutofftype_combos_003b():
    """Test invalid param combo"""
    # Datetime cutoff
    y1 = _make_series(n_timepoints=10, index_type="int", random_state=42)
    fh = ForecastingHorizon([1, 2, 3])
    cutoffs = [-7, y1.index[3]]
    step_lengths = [1, 2, 3]
    for cutoff in cutoffs:
        for step_length in step_lengths:
            cv1 = ExpandingCutoffSplitter(cutoff=cutoff, fh=fh, step_length=step_length)
            _check_cv(cv1, y1)


@pytest.mark.skipif(
    not run_test_for_class(ExpandingCutoffSplitter),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_expandingcutoff_ytype_cutofftype_combos_003c():
    """Test invalid param combo"""
    # Datetime cutoff
    y1 = _make_series(n_timepoints=10, index_type="int", random_state=42)
    fh = ForecastingHorizon([1, 2, 3])
    # Y-index is int but cutoff is datetime
    with pytest.raises(TypeError):
        cv1 = ExpandingCutoffSplitter(
            cutoff=pd.Timestamp("2000-01-01"), fh=fh, step_length=1
        )
        _check_cv(cv1, y1)


@pytest.mark.skipif(
    not run_test_for_class(ExpandingCutoffSplitter),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_expandingcutoff_splitloc_004():
    """Test split loc"""
    y = _make_series(n_timepoints=10, random_state=42)
    cutoff = y.index[3]
    fh = ForecastingHorizon([1, 2, 3], freq=y.index.freq)
    cv = ExpandingCutoffSplitter(cutoff=cutoff, fh=fh, step_length=1)
    train_test_values = list(cv.split_loc(y))
    last_train, last_test = train_test_values[-1]
    expected_last_train = y.index[0:7]
    expected_last_test = y.index[7:]
    test_cases = [(expected_last_train, last_train), (expected_last_test, last_test)]
    for expected, actual in test_cases:
        np.testing.assert_array_equal(expected.values, actual.values)


@pytest.mark.skipif(
    not run_test_for_class(ExpandingCutoffSplitter),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_expandingcutoff_hierarchical_splitloc_005():
    """Test hierarchical splitloc with datetime"""
    y = _make_hierarchical(
        min_timepoints=6,
        max_timepoints=10,
        same_cutoff=True,
        hierarchy_levels=(1, 2),
        index_type="datetime",
        random_state=42,
    )
    y_index = y.index.get_level_values(-1)
    cutoff_index = -4
    cutoff = y_index[cutoff_index]
    fh = ForecastingHorizon([1, 2, 3])
    cv = ExpandingCutoffSplitter(cutoff=cutoff, fh=fh, step_length=1)

    train_test = list(cv.split_loc(y))

    y_train_expected = (
        y.groupby(level=-2)
        .apply(lambda row: row[0:cutoff_index])
        .index.get_level_values(-1)
    )
    y_test_expected = (
        y.groupby(level=-2)
        .apply(lambda row: row[cutoff_index : cutoff_index + fh[-1]])
        .index.get_level_values(-1)
    )
    pd.testing.assert_index_equal(
        y_train_expected, train_test[0][0].get_level_values(-1)
    )
    pd.testing.assert_index_equal(
        y_test_expected, train_test[0][1].get_level_values(-1)
    )


@pytest.mark.skipif(
    not run_test_for_class(ExpandingCutoffSplitter),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_expandingcutoff_hierarchical_forecastbylevel_006():
    """Test hierarchical with forecast by level"""
    from sktime.forecasting.compose import ForecastByLevel
    from sktime.forecasting.model_selection import ForecastingGridSearchCV
    from sktime.forecasting.naive import NaiveForecaster
    from sktime.utils._testing.hierarchical import _make_hierarchical

    y = _make_hierarchical(
        min_timepoints=6,
        max_timepoints=10,
        same_cutoff=True,
        hierarchy_levels=(1, 2),
        index_type="datetime",
        random_state=42,
    )
    y_index = y.index.get_level_values(-1)
    last_date = y_index.max()
    cutoff_index = -4
    cutoff = y_index[cutoff_index]
    fh = ForecastingHorizon([1, 2, 3])
    cv = ExpandingCutoffSplitter(cutoff=cutoff, fh=fh, step_length=1)
    forecaster = NaiveForecaster()
    param_grid = {"strategy": ["last", "mean", "drift"]}
    gscv = ForecastByLevel(
        ForecastingGridSearchCV(forecaster=forecaster, param_grid=param_grid, cv=cv)
    )
    gscv.fit(y, fh=fh)
    y_pred = gscv.predict()
    expected_last_forecast_date = last_date + pd.Timedelta(days=fh[-1])
    actual_last_forecast_date = y_pred.index.max()
    assert expected_last_forecast_date, actual_last_forecast_date


@pytest.mark.skipif(
    not run_test_for_class(ExpandingCutoffSplitter),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_expandingcutoff_fh_list_007():
    """Test fh as list with _check_cv"""
    y = _make_series(n_timepoints=10, random_state=42)
    cutoff = y.index[3]
    fh = [1, 2, 3]
    cv = ExpandingCutoffSplitter(cutoff=cutoff, fh=fh, step_length=1)
    train_windows, test_windows, cutoffs, n_splits = _check_cv(cv, y)
    np.testing.assert_array_equal(cutoffs, cv.get_cutoffs(y))


@pytest.mark.skipif(
    not run_test_for_class(ExpandingCutoffSplitter),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_expanding_cutoff_period_008():
    date_range = pd.date_range(
        start=pd.Timestamp("2020-Q1"), end=pd.Timestamp("2021-Q4"), freq="QS"
    )
    y = pd.DataFrame({"date": date_range})
    y = y.reset_index()
    y = y.set_index("date")
    y.index = pd.PeriodIndex(y.index, freq="Q")

    cutoff = pd.Period("2021-Q1")
    fh = ForecastingHorizon([1, 2, 3])
    cv = ExpandingCutoffSplitter(cutoff=cutoff, fh=fh, step_length=2)
    _check_cv(cv, y)

    # pandas periods and timestamps are both datelike but don't work directly
    cutoff = pd.Timestamp("2021-Q1")
    with pytest.raises(TypeError):
        cv = ExpandingCutoffSplitter(cutoff=cutoff, fh=fh, step_length=1)
        _check_cv(cv, y)


def _make_splits_listlike(splits):
    splits_new = []
    for train, test in splits:
        splits_new.append([train.tolist(), test.tolist()])
    return splits_new


@pytest.mark.skipif(
    not run_test_for_class(ExpandingCutoffSplitter),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_expanding_cutoff_docstring_examples():
    date_range = pd.date_range(start="2020-Q1", end="2021-Q3", freq="QS")
    y = pd.DataFrame(index=pd.PeriodIndex(date_range, freq="Q"))
    cv1 = ExpandingCutoffSplitter(cutoff=pd.Period("2021-Q1"), fh=[1, 2], step_length=1)
    splits1 = list(cv1.split(y))

    cv2 = ExpandingCutoffSplitter(cutoff=4, fh=[1, 2], step_length=1)
    splits2 = list(cv2.split(y))

    cv3 = ExpandingCutoffSplitter(cutoff=-3, fh=[1, 2], step_length=1)
    splits3 = list(cv3.split(y))

    assert (
        _make_splits_listlike(splits1)
        == _make_splits_listlike(splits2)
        == _make_splits_listlike(splits3)
    )


@pytest.mark.skipif(
    not run_test_for_class(ExpandingCutoffSplitter),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_expandingcutoff_fh():
    """Test different forecast horizon configurations"""
    # Datetime cutoff
    y = _make_series(n_timepoints=10, index_type="period", random_state=42)
    fh_configs = ([1], [1, 2, 3], [4], [2, 4])
    for _fh in fh_configs:
        fh = ForecastingHorizon(_fh)
        index_num = 3
        cutoff = y.index[index_num]

        # Behavior of cutoff and window splitter should be identical in this scenario
        cv1 = ExpandingCutoffSplitter(cutoff=cutoff, fh=fh, step_length=1)
        cv2 = ExpandingWindowSplitter(initial_window=index_num, fh=fh, step_length=1)

        splits1 = list(cv1.split(y))
        splits2 = list(cv2.split(y))

        for (split_train_a, split_test_a), (split_train_b, split_test_b) in zip(
            splits1, splits2
        ):
            np.testing.assert_array_equal(split_train_a, split_train_b)
            np.testing.assert_array_equal(split_test_a, split_test_b)


@pytest.mark.skipif(
    not run_test_for_class(ExpandingCutoffSplitter),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_expandingcutoff_step_length():
    """Test step_length as list with _check_cv"""

    y = _make_series(n_timepoints=20, random_state=42, index_type="period")
    cutoff = y.index[10]
    fhs = [[1], [2], [1, 2], [3, 5]]
    step_lengths = [1, 2, 3]
    for fh in fhs:
        for step_length in step_lengths:
            cv = ExpandingCutoffSplitter(cutoff=cutoff, fh=fh, step_length=step_length)
            list(cv.split_series(y))


@pytest.mark.skipif(
    not run_test_for_class(ExpandingCutoffSplitter),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "fh_int, fh_list", [(1, [1]), (3, [1, 2, 3]), (np.int64(2), [1, 2])]
)
def test_expandingcutoff_fh_int(fh_int, fh_list):
    """Test that int fh=k gives the same splits as fh=[1, ..., k]."""
    y = _make_series(n_timepoints=10, random_state=42)
    cutoff = y.index[3]
    cv_int = ExpandingCutoffSplitter(cutoff=cutoff, fh=fh_int, step_length=1)
    cv_list = ExpandingCutoffSplitter(cutoff=cutoff, fh=fh_list, step_length=1)

    np.testing.assert_array_equal(cv_int.get_cutoffs(y), cv_list.get_cutoffs(y))
    assert cv_int.get_n_splits(y) == cv_list.get_n_splits(y)

    splits_int = list(cv_int.split(y))
    splits_list = list(cv_list.split(y))
    assert len(splits_int) == len(splits_list)
    for (train_a, test_a), (train_b, test_b) in zip(splits_int, splits_list):
        np.testing.assert_array_equal(train_a, train_b)
        np.testing.assert_array_equal(test_a, test_b)


@pytest.mark.skipif(
    not run_test_for_class(ExpandingCutoffSplitter),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("index_type", ["int", "datetime", "period"])
@pytest.mark.parametrize("negative_cutoff", [True, False])
def test_expandingcutoff_first_window_exceeds_y(index_type, negative_cutoff):
    """Test error if first test window does not fit in y, see #12424."""
    y = _make_series(n_timepoints=10, index_type=index_type, random_state=42)

    # test window of length 2 starting at the second to last index fits exactly
    cutoff = -2 if negative_cutoff else y.index[-2]
    cv = ExpandingCutoffSplitter(cutoff=cutoff, fh=[1, 2], step_length=1)
    splits = list(cv.split(y))
    assert len(splits) == 1
    np.testing.assert_array_equal(splits[0][1], [8, 9])

    # one step later, it does not
    cutoff = -1 if negative_cutoff else y.index[-1]
    cv = ExpandingCutoffSplitter(cutoff=cutoff, fh=[1, 2], step_length=1)
    with pytest.raises(ValueError, match="`fh` is incompatible"):
        list(cv.split(y))
    with pytest.raises(ValueError, match="`fh` is incompatible"):
        cv.get_n_splits(y)


@pytest.mark.skipif(
    not run_test_for_class(ExpandingCutoffSplitter),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_expandingcutoff_cutoff_not_usable():
    """Test informative errors if cutoff is missing or first in y, see #12424."""
    y_int = pd.Series(np.arange(10.0))
    y_dt = _make_series(n_timepoints=10, index_type="datetime", random_state=42)

    for y, cutoff in [(y_int, 50), (y_dt, y_dt.index[-1] + pd.Timedelta(days=99))]:
        cv = ExpandingCutoffSplitter(cutoff=cutoff, fh=[1], step_length=1)
        with pytest.raises(ValueError, match="not found in index"):
            cv.get_cutoffs(y)

    for y, cutoff in [(y_int, 0), (y_dt, y_dt.index[0]), (y_dt, 0)]:
        cv = ExpandingCutoffSplitter(cutoff=cutoff, fh=[1], step_length=1)
        with pytest.raises(ValueError, match="training window would be empty"):
            cv.get_cutoffs(y)


@pytest.mark.skipif(
    not run_test_for_class(ExpandingCutoffSplitter),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_expandingcutoff_in_sample_fh():
    """Test that training windows stay within y for negative fh, see #12424."""
    y = _make_series(n_timepoints=10, index_type="datetime", random_state=42)

    cv = ExpandingCutoffSplitter(cutoff=5, fh=[-3], step_length=1)
    splits = list(cv.split(y))
    assert len(splits) == 6
    np.testing.assert_array_equal(splits[-1][0], np.arange(10))
    np.testing.assert_array_equal(splits[-1][1], [6])

    cv = ExpandingCutoffSplitter(cutoff=12, fh=[-5], step_length=1)
    with pytest.raises(ValueError, match="`fh` is incompatible"):
        list(cv.split(y))
