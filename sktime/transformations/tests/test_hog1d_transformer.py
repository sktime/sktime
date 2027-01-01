"""HOG1D transformer test code."""

import numbers

import numpy as np
import pandas as pd
import pytest

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.hog1d import HOG1DTransformer
from sktime.utils._testing.panel import _make_nested_from_array


# Check that exception is raised for bad num intervals.
# input types - string, float, negative int, negative float, empty dict
# and an int that is larger than the time series length.
# correct input is meant to be a positive integer of 1 or more.
@pytest.mark.skipif(
    not run_test_for_class(HOG1DTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("bad_num_intervals", ["str", 1.2, -1.2, -1, {}, 11, 0])
def test_bad_num_intervals(bad_num_intervals):
    """Test that exception is raised for bad num intervals."""
    X = _make_nested_from_array(np.ones(10), n_instances=10, n_columns=1)

    if not isinstance(bad_num_intervals, int):
        with pytest.raises(TypeError):
            HOG1DTransformer(num_intervals=bad_num_intervals).fit(X).transform(X)
    else:
        with pytest.raises(ValueError):
            HOG1DTransformer(num_intervals=bad_num_intervals).fit(X).transform(X)


# Check that exception is raised for bad num bins.
# input types - string, float, negative float,
# negative int, empty dict and zero.
# correct input is meant to be a positive integer of 1 or more.
@pytest.mark.skipif(
    not run_test_for_class(HOG1DTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("bad_num_bins", ["str", 1.2, -1.2, -1, {}, 0])
def test_bad_num_bins(bad_num_bins):
    """Test that exception is raised for bad num bins."""
    X = _make_nested_from_array(np.ones(10), n_instances=10, n_columns=1)

    if not isinstance(bad_num_bins, int):
        with pytest.raises(TypeError):
            HOG1DTransformer(num_bins=bad_num_bins).fit(X).transform(X)
    else:
        with pytest.raises(ValueError):
            HOG1DTransformer(num_bins=bad_num_bins).fit(X).transform(X)


# Check that exception is raised for bad scaling factor.
# input types - string, float, negative float, negative int,
# empty dict and zero.
# correct input is meant to be any number (so the floats and
# ints shouldn't raise an error).
@pytest.mark.skipif(
    not run_test_for_class(HOG1DTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("bad_scaling_factor", ["str", 1.2, -1.2, -1, {}, 0])
def test_bad_scaling_factor(bad_scaling_factor):
    """Test that exception is raised for bad scaling factor."""
    X = _make_nested_from_array(np.ones(10), n_instances=10, n_columns=1)

    if not isinstance(bad_scaling_factor, numbers.Number):
        with pytest.raises(TypeError):
            HOG1DTransformer(scaling_factor=bad_scaling_factor).fit(X).transform(X)
    else:
        HOG1DTransformer(scaling_factor=bad_scaling_factor).fit(X).transform(X)


@pytest.mark.skipif(
    not run_test_for_class(HOG1DTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_output_of_transformer():
    """Test that the transformer has changed the data correctly."""
    X = _make_nested_from_array(
        np.array([4, 6, 10, 12, 8, 6, 5, 5]), n_instances=1, n_columns=1
    )

    h = HOG1DTransformer().fit(X)
    res = h.transform(X)
    orig = convert_list_to_dataframe([[0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0]])
    orig.columns = X.columns
    assert check_if_dataframes_are_equal(res, orig)

    X = _make_nested_from_array(
        np.array([-5, 2.5, 1, 3, 10, -1.5, 6, 12, -3, 0.2]), n_instances=1, n_columns=1
    )
    h = h.fit(X)
    res = h.transform(X)
    orig = convert_list_to_dataframe([[0, 0, 0, 0, 4, 1, 0, 0, 0, 0, 2, 0, 2, 1, 0, 0]])
    orig.columns = X.columns
    assert check_if_dataframes_are_equal(res, orig)


# (num_intervals is 2 by default)
@pytest.mark.skipif(
    not run_test_for_class(HOG1DTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("num_bins,corr_series_length", [(4, 8), (8, 16), (12, 24)])
def test_output_dimensions(num_bins, corr_series_length):
    """Test that the time series length should always be num_bins*num_intervals."""
    X = _make_nested_from_array(np.ones(13), n_instances=10, n_columns=1)

    h = HOG1DTransformer(num_bins=num_bins).fit(X)
    res = h.transform(X)

    # get the dimension of the generated dataframe.
    act_time_series_length = res.iloc[0, 0].shape[0]
    num_rows = res.shape[0]
    num_cols = res.shape[1]

    assert act_time_series_length == corr_series_length
    assert num_rows == 10
    assert num_cols == 1


@pytest.mark.skipif(
    not run_test_for_class(HOG1DTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_hog1d_performs_correctly_along_each_dim():
    """Test that HOG1D produces the same result along each dimension."""
    X = _make_nested_from_array(
        np.array([4, 6, 10, 12, 8, 6, 5, 5]), n_instances=1, n_columns=2
    )

    h = HOG1DTransformer().fit(X)
    res = h.transform(X)
    orig = convert_list_to_dataframe(
        [
            [0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0],
            [0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0],
        ]
    )
    orig.columns = X.columns
    assert check_if_dataframes_are_equal(res, orig)


@pytest.mark.skipif(
    not run_test_for_class(HOG1DTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "series_length,num_intervals,num_bins",
    [
        (1, 1, 4),
        (2, 1, 4),
        (2, 2, 4),
        (8, 6, 8),
        (8, 7, 8),
        (8, 8, 4),
        (11, 10, 16),
        (13, 6, 4),
        (16, 6, 8),
        (30, 7, 8),
        (30, 22, 4),
        (30, 26, 4),
    ],
)
def test_output_dimensions_no_float_drift(series_length, num_intervals, num_bins):
    """Test output length equals num_intervals * num_bins without float drift."""
    X = _make_nested_from_array(
        np.arange(series_length, dtype=float), n_instances=3, n_columns=2
    )
    res = HOG1DTransformer(
        num_intervals=num_intervals, num_bins=num_bins
    ).fit_transform(X)

    assert res.shape == (3, 2)
    for row in range(3):
        for col in range(2):
            vals = res.iloc[row, col]
            assert vals.shape == (num_intervals * num_bins,)
            assert vals.sum() == pytest.approx(float(series_length))


@pytest.mark.skipif(
    not run_test_for_class(HOG1DTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_split_time_series_exact_partition():
    """Test _split_time_series produces num_intervals balanced contiguous slices."""
    for series_length in range(1, 41):
        x = np.arange(series_length, dtype=float)
        for num_intervals in range(1, series_length + 1):
            segments = HOG1DTransformer(num_intervals=num_intervals)._split_time_series(
                x
            )
            lengths = [len(seg) for seg in segments]
            assert len(segments) == num_intervals
            assert min(lengths) >= 1
            assert max(lengths) - min(lengths) <= 1
            assert np.array_equal(np.concatenate(segments), x)


@pytest.mark.skipif(
    not run_test_for_class(HOG1DTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_hog1d_drift_exact_values():
    """Test exact histogram values when length=8, num_intervals=7, num_bins=4."""
    X = _make_nested_from_array(np.arange(8.0), n_instances=1, n_columns=1)
    res = HOG1DTransformer(
        num_intervals=7, num_bins=4, scaling_factor=1.0
    ).fit_transform(X)

    expected = np.array(
        [0.0, 1.0, 0.0, 0.0] * 6 + [0.0, 0.0, 2.0, 0.0],
        dtype=float,
    )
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
