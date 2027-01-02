"""Tests for TimeSince transformer."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file).

__author__ = ["KishManani"]


import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.time_since import TimeSince
from sktime.utils._testing.hierarchical import _make_hierarchical


@pytest.fixture
def df_int_idx():
    """Create timeseries with integer index, unequally spaced."""
    return pd.DataFrame(data={"y": [1, 1, 1, 1, 1]}, index=[1, 2, 3, 5, 9])


@pytest.fixture
def df_datetime_15mins_idx():
    """Create timeseries with Datetime index, 15 minute frequency."""
    return pd.DataFrame(
        data={"y": [1, 1, 1, 1, 1]},
        index=pd.date_range(start="2000-01-01", freq="15min", periods=5),
    )


@pytest.fixture
def df_datetime_weekly_wed_idx():
    """Create timeseries with Datetime index, weekly with Wed start frequency."""
    return pd.DataFrame(
        data={"y": [1, 1, 1, 1, 1]},
        index=pd.date_range(start="2000-01-05", freq="W-WED", periods=5),
    )


@pytest.fixture
def df_datetime_monthly_idx():
    """Create timeseries with Datetime index, month start frequency."""
    return pd.DataFrame(
        data={"y": [1, 1, 1, 1, 1]},
        index=pd.date_range(start="2000-01-01", freq="MS", periods=5),
    )


@pytest.fixture
def df_period_monthly_idx():
    """Create timeseries with Period index, monthly frequency."""
    return pd.DataFrame(
        data={"y": [1, 1, 1, 1, 1]},
        index=pd.period_range(start="2000-01-01", freq="M", periods=5),
    )


@pytest.fixture()
def df_datetime_daily_idx_panel():
    """Create panel data of two time series using pd-multiindex mtype."""
    return _make_hierarchical(hierarchy_levels=(2,), min_timepoints=3, max_timepoints=3)


@pytest.mark.skipif(
    not run_test_for_class(TimeSince),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_fit_transform_int_idx_output(df_int_idx):
    """Tests that we get the expected outputs."""
    transformer = TimeSince(
        start=None, to_numeric=True, keep_original_columns=False, positive_only=False
    )

    Xt = transformer.fit_transform(df_int_idx)

    expected = pd.DataFrame(
        data={"time_since_1": [0, 1, 2, 4, 8]}, index=df_int_idx.index
    )
    assert_frame_equal(Xt, expected)


@pytest.mark.skipif(
    not run_test_for_class(TimeSince),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_fit_transform_datetime_15mins_idx_numeric_output(df_datetime_15mins_idx):
    """Tests that we get the expected outputs."""
    transformer = TimeSince(
        start=None, to_numeric=True, keep_original_columns=False, positive_only=False
    )

    Xt = transformer.fit_transform(df_datetime_15mins_idx)

    expected = pd.DataFrame(
        data={"time_since_2000-01-01 00:00:00": [0, 15, 30, 45, 60]},
        index=df_datetime_15mins_idx.index,
    )
    assert_frame_equal(Xt, expected)


@pytest.mark.skipif(
    not run_test_for_class(TimeSince),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_fit_transform_datetime_weekly_wed_idx_numeric_output(
    df_datetime_weekly_wed_idx,
):
    """Tests that we get the expected outputs."""
    transformer = TimeSince(
        start=None, to_numeric=True, keep_original_columns=False, positive_only=False
    )

    Xt = transformer.fit_transform(df_datetime_weekly_wed_idx)

    expected = pd.DataFrame(
        data={"time_since_2000-01-05 00:00:00": [0, 1, 2, 3, 4]},
        index=df_datetime_weekly_wed_idx.index,
    )
    assert_frame_equal(Xt, expected)


@pytest.mark.skipif(
    not run_test_for_class(TimeSince),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_fit_transform_datetime_monthly_idx_numeric_output(df_datetime_monthly_idx):
    """Tests that we get the expected outputs."""
    transformer = TimeSince(
        start=None, to_numeric=True, keep_original_columns=False, positive_only=False
    )

    Xt = transformer.fit_transform(df_datetime_monthly_idx)
    expected = pd.DataFrame(
        data={"time_since_2000-01-01 00:00:00": [0, 1, 2, 3, 4]},
        index=df_datetime_monthly_idx.index,
    )
    assert_frame_equal(Xt, expected)


@pytest.mark.skipif(
    not run_test_for_class(TimeSince),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_fit_transform_datetime_monthly_idx_datetime_output(df_datetime_monthly_idx):
    """Tests that we get the expected outputs."""
    transformer = TimeSince(
        start=None, to_numeric=False, keep_original_columns=False, positive_only=False
    )

    Xt = transformer.fit_transform(df_datetime_monthly_idx)
    expected = pd.DataFrame(
        data={
            "time_since_2000-01-01 00:00:00": (
                df_datetime_monthly_idx.index - df_datetime_monthly_idx.index[0]
            )
        },
        index=df_datetime_monthly_idx.index,
    )
    assert_frame_equal(Xt, expected)


@pytest.mark.skipif(
    not run_test_for_class(TimeSince),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_fit_transform_period_monthly_idx_numeric_output(df_period_monthly_idx):
    """Tests that we get the expected outputs."""
    transformer = TimeSince(
        start=None, to_numeric=True, keep_original_columns=False, positive_only=False
    )

    Xt = transformer.fit_transform(df_period_monthly_idx)
    expected = pd.DataFrame(
        data={"time_since_2000-01": [0, 1, 2, 3, 4]}, index=df_period_monthly_idx.index
    )
    assert_frame_equal(Xt, expected)


@pytest.mark.skipif(
    not run_test_for_class(TimeSince),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_fit_transform_period_monthly_idx_period_output(df_period_monthly_idx):
    """Tests that we get the expected outputs."""
    transformer = TimeSince(
        start=None, to_numeric=False, keep_original_columns=False, positive_only=False
    )

    transformer.fit(df_period_monthly_idx)
    # Temporary solution to get this test to pass
    # See: https://github.com/sktime/sktime/pull/3810#issuecomment-1320969799
    transformer.set_config(**{"output_conversion": "off"})
    Xt = transformer.transform(df_period_monthly_idx)
    expected = pd.DataFrame(
        data={
            "time_since_2000-01": [i * pd.offsets.MonthEnd() for i in (0, 1, 2, 3, 4)]
        },
        index=df_period_monthly_idx.index,
    )
    assert_frame_equal(Xt, expected)


@pytest.mark.skipif(
    not run_test_for_class(TimeSince),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_fit_transform_datetime_monthly_idx_multiple_starts_output(
    df_datetime_monthly_idx,
):
    """Tests that we get the expected outputs."""
    transformer = TimeSince(
        start=["2000-01-01", "2000-02-01"],
        to_numeric=True,
        keep_original_columns=False,
        positive_only=False,
    )

    Xt = transformer.fit_transform(df_datetime_monthly_idx)
    expected = pd.DataFrame(
        data={
            "time_since_2000-01-01 00:00:00": [0, 1, 2, 3, 4],
            "time_since_2000-02-01 00:00:00": [-1, 0, 1, 2, 3],
        },
        index=df_datetime_monthly_idx.index,
    )
    assert_frame_equal(Xt, expected)


@pytest.mark.skipif(
    not run_test_for_class(TimeSince),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_fit_transform_datetime_monthly_idx_multiple_starts_positive_only_output(
    df_datetime_monthly_idx,
):
    """Tests that we get the expected outputs."""
    transformer = TimeSince(
        start=["2000-01-01", "2000-02-01"],
        to_numeric=True,
        keep_original_columns=False,
        positive_only=True,
    )

    Xt = transformer.fit_transform(df_datetime_monthly_idx)
    expected = pd.DataFrame(
        data={
            "time_since_2000-01-01 00:00:00": [0, 1, 2, 3, 4],
            "time_since_2000-02-01 00:00:00": [0, 0, 1, 2, 3],
        },
        index=df_datetime_monthly_idx.index,
    )
    assert_frame_equal(Xt, expected)


@pytest.mark.skipif(
    not run_test_for_class(TimeSince),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_fit_transform_datetime_daily_idx_panel_output(
    df_datetime_daily_idx_panel,
):
    """Tests that we get the expected outputs when input is panel data."""
    transformer = TimeSince(
        start=None,
        freq="D",
        to_numeric=True,
        keep_original_columns=False,
        positive_only=False,
    )

    Xt = transformer.fit_transform(df_datetime_daily_idx_panel)

    expected = pd.DataFrame(
        data={
            "time_since_2000-01-01 00:00:00": [0, 1, 2, 0, 1, 2],
        },
        index=df_datetime_daily_idx_panel.index,
    )
    assert_frame_equal(Xt, expected)


@pytest.mark.skipif(
    not run_test_for_class(TimeSince),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_fit_transform_datetime_daily_idx_panel_multiple_starts_output(
    df_datetime_daily_idx_panel,
):
    """Tests that we get the expected outputs when input is panel data."""
    transformer = TimeSince(
        start=["2000-01-01", "2000-01-02"],
        freq="D",
        to_numeric=True,
        keep_original_columns=False,
        positive_only=False,
    )

    Xt = transformer.fit_transform(df_datetime_daily_idx_panel)

    expected = pd.DataFrame(
        data={
            "time_since_2000-01-01 00:00:00": [0, 1, 2, 0, 1, 2],
            "time_since_2000-01-02 00:00:00": [-1, 0, 1, -1, 0, 1],
        },
        index=df_datetime_daily_idx_panel.index,
    )
    assert_frame_equal(Xt, expected)


def _make_panel(*indices):
    """Create panel data with one series per time index, without known frequency."""
    dfs = [pd.DataFrame({"y": 1}, index=pd.DatetimeIndex(ix)) for ix in indices]
    return pd.concat(dfs, keys=range(len(dfs)), names=["instances", "timepoints"])


@pytest.mark.skipif(
    not run_test_for_class(TimeSince),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "indices, expected",
    [
        pytest.param(
            [
                pd.date_range("2000-01-01", freq="D", periods=3),
                pd.date_range("2000-01-01", freq="D", periods=3),
            ],
            [0, 1, 2, 0, 1, 2],
            id="same_index",
        ),
        pytest.param(
            [
                pd.date_range("2000-01-01", freq="D", periods=4),
                pd.date_range("2000-01-02", freq="D", periods=2),
            ],
            [0, 1, 2, 3, 1, 2],
            id="unequal_length",
        ),
        pytest.param(
            [
                pd.date_range("2000-01-01", freq="MS", periods=3),
                pd.date_range("2000-06-01", freq="MS", periods=3),
            ],
            [0, 1, 2, 5, 6, 7],
            id="gap_between_series",
        ),
        pytest.param(
            [
                pd.date_range("2000-01-01", freq="D", periods=3),
                ["2000-01-01", "2000-01-04", "2000-01-09"],
            ],
            [0, 1, 2, 0, 3, 8],
            id="irregular_series",
        ),
        pytest.param(
            [
                pd.date_range("2000-01-01", freq="2D", periods=3),
                pd.date_range("2000-01-02", freq="2D", periods=3),
            ],
            [0, 2, 4, 1, 3, 5],
            id="multiple_of_unit_shifted",
        ),
        pytest.param(
            [
                pd.date_range("2000-01-01", freq="D", periods=3),
                pd.date_range("2000-01-01", freq="h", periods=3),
            ],
            [0, 24, 48, 0, 1, 2],
            id="daily_and_hourly",
        ),
        # five business days look like daily data, the weekend should not be counted
        pytest.param(
            [
                pd.date_range("2000-01-03", freq="D", periods=5),
                pd.date_range("2000-01-03", freq="B", periods=7),
            ],
            [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 6],
            id="business_days",
        ),
        # worked before panel data was treated separately, and should not change
        pytest.param(
            [
                pd.date_range("2000-01-01", freq="D", periods=2),
                pd.date_range("2000-01-03", freq="D", periods=2),
            ],
            [0, 1, 2, 3],
            id="consecutive_short_series",
        ),
        # ten months later is past the last possible timestamp
        pytest.param(
            [
                pd.date_range("2261-08-01", freq="MS", periods=6).astype(
                    "datetime64[ns]"
                ),
                pd.date_range("2261-09-01", freq="MS", periods=3).astype(
                    "datetime64[ns]"
                ),
            ],
            [0, 1, 2, 3, 4, 5, 1, 2, 3],
            id="end_of_timestamp_range",
        ),
    ],
)
def test_fit_transform_datetime_panel_inferred_freq(indices, expected):
    """Tests that the frequency is inferred from panel data if it is not given."""
    X = _make_panel(*indices)

    Xt = TimeSince().fit_transform(X)

    col_name = f"time_since_{indices[0][0]}"
    assert_frame_equal(Xt, pd.DataFrame({col_name: expected}, index=X.index))


@pytest.mark.skipif(
    not run_test_for_class(TimeSince),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_fit_transform_datetime_hierarchical_inferred_freq():
    """Tests that the frequency is inferred from data with more than two levels."""
    X = _make_hierarchical(hierarchy_levels=(2, 2), min_timepoints=3, max_timepoints=3)

    Xt = TimeSince().fit_transform(X)

    expected = pd.DataFrame(
        data={"time_since_2000-01-01 00:00:00": [0, 1, 2] * 4}, index=X.index
    )
    assert_frame_equal(Xt, expected)


@pytest.mark.skipif(
    not run_test_for_class(TimeSince),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "indices",
    [
        pytest.param(
            [
                pd.date_range("2000-01-03", freq="W-MON", periods=3),
                pd.date_range("2000-01-04", freq="W-TUE", periods=3),
            ],
            id="different_weekdays",
        ),
        pytest.param(
            [
                pd.date_range("2000-01-01 00:00", freq="h", periods=3),
                pd.date_range("2000-01-01 00:30", freq="h", periods=3),
            ],
            id="hourly_shifted_by_30_minutes",
        ),
    ],
)
def test_fit_datetime_panel_no_common_freq_raises(indices):
    """Tests that series without a common frequency are not silently rounded."""
    with pytest.raises(ValueError, match="do not fit the time stamps of all series"):
        TimeSince().fit(_make_panel(*indices))


@pytest.mark.skipif(
    not run_test_for_class(TimeSince),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_fit_datetime_panel_short_series_raises():
    """Tests that an error is raised if all series are too short to infer freq."""
    index = pd.date_range("2000-01-01", freq="D", periods=2)
    with pytest.raises(ValueError, match="no known frequency and none is supplied"):
        TimeSince().fit(_make_panel(index, index))
