"""Tests for the comparison utilities used in estimator tests."""

import numpy as np
import pandas as pd
import pytest

from sktime.tests.test_switch import run_test_module_changed
from sktime.utils._testing.estimator_checks import (
    _assert_array_almost_equal,
    _assert_array_equal,
)

df_num = pd.DataFrame({"a": [1.0, 2.0, np.nan], "b": [4, 5, 6]})
df_str = pd.DataFrame({"a": ["x", "y", "z"], "b": [4, 5, 6]})
df_missing = pd.DataFrame(
    {
        "object": pd.Series(["x", np.nan], dtype="object"),
        "string": pd.Series(["x", pd.NA], dtype="string"),
        "category": pd.Series(["x", np.nan], dtype="category"),
        "boolean": pd.Series([True, pd.NA], dtype="boolean"),
        "Int64": pd.Series([1, pd.NA], dtype="Int64"),
    }
)
df_nested = pd.DataFrame({"a": [pd.Series([1.0, 2.0]), pd.Series([3.0, 4.0])]})


@pytest.mark.skipif(
    not run_test_module_changed("sktime.utils._testing"),
    reason="run test only if anything in sktime.utils._testing has changed",
)
@pytest.mark.parametrize("func", [_assert_array_almost_equal, _assert_array_equal])
@pytest.mark.parametrize("df", [df_num, df_str, df_missing, df_nested])
def test_assert_array_equal_same_frame(func, df):
    """Test that equal data frames pass the comparison."""
    func(df, df.copy())


@pytest.mark.skipif(
    not run_test_module_changed("sktime.utils._testing"),
    reason="run test only if anything in sktime.utils._testing has changed",
)
@pytest.mark.parametrize("func", [_assert_array_almost_equal, _assert_array_equal])
@pytest.mark.parametrize(
    "x, y",
    [
        (df_num, df_num + 1),
        (df_num, df_num.fillna(0)),
        (df_num, df_num.iloc[:2]),
        (df_num, df_num[["a"]]),
        (df_num[["b"]].iloc[:1], df_num[["b"]].iloc[[0, 0]]),
        (df_str, df_str.replace("x", "w")),
        (df_missing[["object"]], df_missing[["object"]].fillna("y")),
        (df_missing[["boolean"]], df_missing[["boolean"]].fillna(False)),
        (df_missing[["string"]], df_missing[["string"]].replace("x", "w")),
        (df_nested, df_nested.iloc[::-1]),
    ],
)
def test_assert_array_equal_different_frame(func, x, y):
    """Test that different values or shapes of data frames raise an error."""
    with pytest.raises(AssertionError):
        func(x, y)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.utils._testing"),
    reason="run test only if anything in sktime.utils._testing has changed",
)
@pytest.mark.parametrize("dtype", [object, "float64"])
def test_object_float_dataframe_comparison(dtype):
    """Preserve numerical tolerance for object-dtype floats."""
    x = pd.DataFrame({"a": pd.Series([1.0, 2.0, np.inf, np.nan], dtype=object)})
    y = pd.DataFrame(
        {"a": pd.Series([1.0000001, 2.0000001, np.inf, np.nan], dtype=dtype)}
    )

    _assert_array_almost_equal(x, y, decimal=6)

    with pytest.raises(AssertionError):
        _assert_array_equal(x, y)

    y.iloc[0, 0] = 1.1

    with pytest.raises(AssertionError):
        _assert_array_almost_equal(x, y, decimal=6)
