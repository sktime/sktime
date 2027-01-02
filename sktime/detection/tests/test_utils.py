# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for detection utility functions."""

import numpy as np
import pandas as pd
import pytest

from sktime.detection._utils import check_data


@pytest.mark.parametrize("bad_value", [np.inf, -np.inf])
def test_check_data_rejects_infinite_values(bad_value):
    """Test that check_data raises ValueError on inf and -inf."""
    X = pd.Series([1.0, bad_value, 3.0])
    with pytest.raises(ValueError, match="infinite values"):
        check_data(X, min_length=2)


def test_check_data_rejects_inf_even_when_missing_allowed():
    """Test that inf is still rejected when allow_missing_values=True."""
    X = pd.Series([1.0, np.inf, 3.0])
    with pytest.raises(ValueError, match="infinite values"):
        check_data(X, min_length=2, allow_missing_values=True)


def test_check_data_allows_nan_when_missing_allowed():
    """Test that NaN is allowed when allow_missing_values=True."""
    X = pd.Series([1.0, np.nan, 3.0])
    result = check_data(X, min_length=2, allow_missing_values=True)
    assert isinstance(result, pd.DataFrame)
    assert result.shape == (3, 1)


@pytest.mark.parametrize(
    "X",
    [
        pd.DataFrame({"x": [1.0, pd.NA, 3.0]}),
        pd.DataFrame({"x": pd.array([1.0, pd.NA, 3.0], dtype="Float64")}),
        pd.DataFrame({"x": pd.array([1, pd.NA, 3], dtype="Int64")}),
        pd.DataFrame({"x": pd.Series([1.0, pd.NaT, 3.0], dtype=object)}),
    ],
)
def test_check_data_allows_pd_na_when_missing_values_allowed(X):
    """Test check_data preserves pd.NA when allow_missing_values=True."""
    out = check_data(X, min_length=1, allow_missing_values=True)
    pd.testing.assert_frame_equal(out, X)


@pytest.mark.parametrize(
    "X",
    [
        pd.DataFrame({"x": [1.0, pd.NA, np.inf]}),
        pd.DataFrame({"x": pd.array([1.0, pd.NA, np.inf], dtype="Float64")}),
        pd.DataFrame({"x": pd.Series([1.0, pd.NaT, np.inf], dtype=object)}),
    ],
)
def test_check_data_rejects_inf_alongside_pd_na(X):
    """Test check_data raises ValueError for inf even when pd.NA is allowed."""
    with pytest.raises(ValueError, match="infinite"):
        check_data(X, min_length=1, allow_missing_values=True)
