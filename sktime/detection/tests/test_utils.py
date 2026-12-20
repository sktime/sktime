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