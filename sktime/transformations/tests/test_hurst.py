# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for HurstExponentTransformer."""

import numpy as np
import pandas as pd
import pytest

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.hurst import HurstExponentTransformer


@pytest.mark.skipif(
    not run_test_for_class(HurstExponentTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("n_obs", [4, 5, 6])
def test_hurst_rs_short_series_raises(n_obs):
    """Test that HurstExponentTransformer(method='rs') raises on short series.

    Series of length 4-6 yield fewer than 2 valid positive R/S lag values,
    so linear regression cannot be performed and a ValueError should be raised
    instead of silently returning NaN.
    """
    s = pd.Series([float(i) for i in range(n_obs)])
    tx = HurstExponentTransformer(method="rs")
    with pytest.raises(ValueError, match="at least 2 valid lags"):
        tx.fit_transform(s)


@pytest.mark.skipif(
    not run_test_for_class(HurstExponentTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_hurst_rs_valid_series():
    """Test that HurstExponentTransformer(method='rs') returns finite values."""
    rng = np.random.default_rng(42)
    s = pd.Series(np.cumsum(rng.standard_normal(50)) + 100.0)
    res = HurstExponentTransformer(method="rs").fit_transform(s)
    assert res.shape == (1, 3)
    assert np.isfinite(res["hurst_exponent"].iloc[0])
