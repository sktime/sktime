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


@pytest.mark.skipif(
    not run_test_for_class(HurstExponentTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("method", ["rs", "dfa"])
def test_hurst_retains_paired_lags_and_values(monkeypatch, method):
    """Test that filtering non-finite lag values preserves lag-to-value pairing."""
    tx = HurstExponentTransformer(method=method)
    tx._effective_lags = [2, 3, 4, 5]

    values_by_lag = {2: 1.0, 3: np.nan, 4: 4.0, 5: 8.0}
    calc_attr = "_calculate_rs" if method == "rs" else "_calculate_dfa"
    monkeypatch.setattr(tx, calc_attr, lambda ts, lag: values_by_lag[lag])

    captured = {}

    def fake_fit_hurst(lags, tau):
        captured["lags"] = lags
        captured["tau"] = tau
        tx.confidence_interval_ = (0.0, 1.0)
        return 0.5

    monkeypatch.setattr(tx, "_fit_hurst", fake_fit_hurst)

    ts = pd.Series(np.arange(10, dtype=float))
    result = tx._hurst_exponent(ts)

    assert result == 0.5
    assert captured["lags"] == [2, 4, 5]
    assert captured["tau"] == [1.0, 4.0, 8.0]
