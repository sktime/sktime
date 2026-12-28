"""Tests for estimator checking utilities."""

import pandas as pd
import pytest

from sktime.utils._testing.estimator_checks import (
    _assert_array_almost_equal,
    _assert_array_equal,
)


@pytest.mark.parametrize("compare", [_assert_array_equal, _assert_array_almost_equal])
def test_equal_dataframes(compare):
    """Test that identical DataFrames compare equal."""
    x = pd.DataFrame({"a": [1.0, 2.0, 3.0]})

    compare(x, x.copy())


@pytest.mark.parametrize("compare", [_assert_array_equal, _assert_array_almost_equal])
def test_unequal_dataframes(compare):
    """Test that unequal DataFrames raise AssertionError."""
    x = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    y = pd.DataFrame({"a": [100.0, 200.0, 300.0]})

    with pytest.raises(AssertionError):
        compare(x, y)


@pytest.mark.parametrize("compare", [_assert_array_equal, _assert_array_almost_equal])
def test_dataframe_shape_mismatch(compare):
    """Test that different DataFrame shapes raise AssertionError."""
    x = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    y = pd.DataFrame({"a": [1.0, 2.0]})

    with pytest.raises(AssertionError):
        compare(x, y)


def test_dataframe_approximate_equality():
    """Test that small numerical differences are tolerated."""
    x = pd.DataFrame({"a": [1.0, 2.0]})
    y = pd.DataFrame({"a": [1.0000001, 2.0000001]})

    _assert_array_almost_equal(x, y, decimal=6)


def test_dataframe_exact_equality():
    """Test that exact comparison rejects small differences."""
    x = pd.DataFrame({"a": [1.0, 2.0]})
    y = pd.DataFrame({"a": [1.0000001, 2.0000001]})

    with pytest.raises(AssertionError):
        _assert_array_equal(x, y)


def test_mixed_dataframe_comparison():
    """Test approximate comparison of mixed-type DataFrames."""
    x = pd.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"]})

    _assert_array_almost_equal(x, x.copy())


def test_unequal_string_dataframe():
    """Test that different string values raise AssertionError."""
    x = pd.DataFrame({"a": ["x", "y"]})
    y = pd.DataFrame({"a": ["x", "z"]})

    with pytest.raises(AssertionError):
        _assert_array_almost_equal(x, y)


def test_interval_dataframe_comparison():
    """Test comparison of pandas Interval values."""
    x = pd.DataFrame({"a": [pd.Interval(0, 1)]})

    _assert_array_almost_equal(x, x.copy())


@pytest.mark.parametrize(
    "compare",
    [_assert_array_equal, _assert_array_almost_equal],
)
@pytest.mark.parametrize(
    "dtype, values",
    [
        ("Int64", [1, pd.NA]),
        ("Float64", [1.5, pd.NA]),
        ("boolean", [True, pd.NA]),
    ],
)
def test_nullable_dataframe_comparison(compare, dtype, values):
    """Test comparison of nullable numeric columns."""
    x = pd.DataFrame({"a": pd.Series(values, dtype=dtype)})

    compare(x, x.copy())

    y = x.fillna(values[0])

    with pytest.raises(AssertionError):
        compare(x, y)


def test_object_float_dataframe_comparison():
    """Preserve numerical tolerance for object-dtype floats."""
    x = pd.DataFrame({"a": pd.Series([1.0, 2.0], dtype=object)})
    y = pd.DataFrame({"a": pd.Series([1.0000001, 2.0000001], dtype=object)})

    _assert_array_almost_equal(x, y, decimal=6)

    with pytest.raises(AssertionError):
        _assert_array_equal(x, y)


@pytest.mark.parametrize(
    "compare",
    [_assert_array_equal, _assert_array_almost_equal],
)
def test_nullable_integer_precision(compare):
    """Ensure large nullable integers retain their precision."""
    x = pd.DataFrame({"a": pd.Series([2**60, pd.NA], dtype="Int64")})
    y = pd.DataFrame({"a": pd.Series([2**60 + 1, pd.NA], dtype="Int64")})

    with pytest.raises(AssertionError):
        compare(x, y)
