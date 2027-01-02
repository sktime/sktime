#!/usr/bin/env python3 -u
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for HurstExponentTransformer."""

import warnings

import pandas as pd
import pytest

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.hurst import HurstExponentTransformer


@pytest.mark.skipif(
    not run_test_for_class(HurstExponentTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("n", [4, 5, 6])
def test_hurst_rs_short_series_raises_without_warnings(n):
    """Test method='rs' raises ValueError cleanly on short series (#12189)."""
    s = pd.Series([float(i) for i in range(n)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="fewer than 2|Fewer than 2"):
            HurstExponentTransformer(method="rs").fit_transform(s)
    runtime_warnings = [
        w for w in caught if issubclass(w.category, (RuntimeWarning, UserWarning))
    ]
    assert not runtime_warnings
