"""Slope transformer test code."""

import math

import numpy as np
import pandas as pd
import pytest

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.slope import SlopeTransformer
from sktime.utils._testing.panel import _make_nested_from_array


# Check that exception is raised for bad num levels.
# input types - string, float, negative int, negative float, empty dict.
# correct input is meant to be a positive integer of 1 or more.
@pytest.mark.skipif(
    not run_test_for_class(SlopeTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("bad_num_intervals", ["str", 1.2, -1.2, -1, {}, 0])
def test_bad_input_args(bad_num_intervals):
    """Test that exception is raised for bad num levels."""
    X = _make_nested_from_array(np.ones(10), n_instances=10, n_columns=1)

    if not isinstance(bad_num_intervals, int):
        with pytest.raises(TypeError):
            SlopeTransformer(num_intervals=bad_num_intervals).fit(X).transform(X)
    else:
        with pytest.raises(ValueError):
            SlopeTransformer(num_intervals=bad_num_intervals).fit(X).transform(X)


@pytest.mark.skipif(
    not run_test_for_class(SlopeTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_output_of_transformer():
    """Test that the transformer has changed the data correctly."""
    X = _make_nested_from_array(
        np.array([4, 6, 10, 12, 8, 6, 5, 5]), n_instances=1, n_columns=1
    )

    s = SlopeTransformer(num_intervals=2).fit(X)
    res = s.transform(X)
    orig = convert_list_to_dataframe(
        [[(5 + math.sqrt(41)) / 4, (1 + math.sqrt(101)) / -10]]
    )
    orig.columns = X.columns
    assert check_if_dataframes_are_equal(res, orig)

    X = _make_nested_from_array(
        np.array([-5, 2.5, 1, 3, 10, -1.5, 6, 12, -3, 0.2]), n_instances=1, n_columns=1
    )
    s = s.fit(X)
    res = s.transform(X)
    orig = convert_list_to_dataframe(
        [
            [
                (104.8 + math.sqrt(14704.04)) / 61,
                (143.752 + math.sqrt(20790.0775)) / -11.2,
            ]
        ]
    )
    orig.columns = X.columns
    assert check_if_dataframes_are_equal(res, orig)


@pytest.mark.skipif(
    not run_test_for_class(SlopeTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("num_intervals,corr_series_length", [(2, 2), (5, 5), (8, 8)])
def test_output_dimensions(num_intervals, corr_series_length):
    """Test output dimensions."""
    X = _make_nested_from_array(np.ones(13), n_instances=10, n_columns=1)

    s = SlopeTransformer(num_intervals=num_intervals).fit(X)
    res = s.transform(X)

    # get the dimension of the generated dataframe.
    act_time_series_length = res.iloc[0, 0].shape[0]
    num_rows = res.shape[0]
    num_cols = res.shape[1]

    assert act_time_series_length == corr_series_length
    assert num_rows == 10
    assert num_cols == 1


@pytest.mark.skipif(
    not run_test_for_class(SlopeTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_slope_performs_correctly_along_each_dim():
    """Test that Slope produces the same result along each dimension."""
    X = _make_nested_from_array(
        np.array([4, 6, 10, 12, 8, 6, 5, 5]), n_instances=1, n_columns=2
    )

    s = SlopeTransformer(num_intervals=2).fit(X)
    res = s.transform(X)
    orig = convert_list_to_dataframe(
        [
            [(5 + math.sqrt(41)) / 4, (1 + math.sqrt(101)) / -10],
            [(5 + math.sqrt(41)) / 4, (1 + math.sqrt(101)) / -10],
        ]
    )
    orig.columns = X.columns
    assert check_if_dataframes_are_equal(res, orig)


@pytest.mark.skipif(
    not run_test_for_class(SlopeTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "series_length,num_intervals",
    [
        (1, 1),
        (2, 1),
        (2, 2),
        (8, 6),
        (8, 7),
        (8, 8),
        (11, 10),
        (13, 6),
        (16, 6),
        (30, 7),
        (30, 22),
        (30, 26),
    ],
)
def test_output_dimensions_no_float_drift(series_length, num_intervals):
    """Test output length equals num_intervals even when division is inexact."""
    X = _make_nested_from_array(
        np.arange(series_length, dtype=float), n_instances=3, n_columns=2
    )
    res = SlopeTransformer(num_intervals=num_intervals).fit_transform(X)

    assert res.shape == (3, 2)
    for row in range(3):
        for col in range(2):
            vals = res.iloc[row, col]
            assert vals.shape == (num_intervals,)
            assert np.all(np.isfinite(vals))


@pytest.mark.skipif(
    not run_test_for_class(SlopeTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_split_time_series_exact_partition():
    """Test _split_time_series produces num_intervals balanced contiguous slices."""
    for series_length in range(1, 41):
        x = np.arange(series_length, dtype=float)
        for num_intervals in range(1, series_length + 1):
            segments = SlopeTransformer(num_intervals=num_intervals)._split_time_series(
                x
            )
            lengths = [len(seg) for seg in segments]
            assert len(segments) == num_intervals
            assert min(lengths) >= 1
            assert max(lengths) - min(lengths) <= 1
            assert np.array_equal(np.concatenate(segments), x)


@pytest.mark.skipif(
    not run_test_for_class(SlopeTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_slope_drift_exact_values():
    """Test exact slopes when length=8 and num_intervals=7."""
    X = _make_nested_from_array(np.arange(8.0), n_instances=1, n_columns=1)
    res = SlopeTransformer(num_intervals=7).fit_transform(X)

    expected = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    np.testing.assert_allclose(res.iloc[0, 0].to_numpy(), expected)


def convert_list_to_dataframe(list_to_convert):
    """Convert a Python list to a Pandas dataframe."""
    df = pd.DataFrame()
    for i in range(len(list_to_convert)):
        inst = list_to_convert[i]
        data = []
        data.append(pd.Series(inst))
        df[i] = data

    return df


def check_if_dataframes_are_equal(df1, df2):
    """Check that pandas DataFrames are equal."""
    from pandas.testing import assert_frame_equal

    try:
        assert_frame_equal(df1, df2)
        return True
    except AssertionError:
        return False
