"""Tests for FABBA transformer."""

import numpy as np
import pandas as pd
import pytest

from sktime.transformations.fabba import FABBA


def test_fabba_raises_on_non_finite():
    """FABBA should raise ValueError on NaN or Inf instead of hanging."""
    X = pd.DataFrame({"a": [1.0, 2.0, np.inf, 4.0]})
    with pytest.raises(ValueError, match="non-finite"):
        FABBA().fit_transform(X)

    X = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0]})
    with pytest.raises(ValueError, match="non-finite"):
        FABBA().fit_transform(X)


def test_fabba_raises_on_short_series():
    """FABBA should raise ValueError on series shorter than 2 points."""
    X = pd.DataFrame({"a": [1.0]})
    with pytest.raises(ValueError, match="at least 2"):
        FABBA().fit_transform(X)
