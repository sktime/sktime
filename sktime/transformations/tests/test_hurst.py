"""Tests for HurstExponentTransformer."""

import numpy as np
import pandas as pd
import pytest

from sktime.transformations.hurst import HurstExponentTransformer


def test_rs_matches_classical_rescaled_range():
    """R/S estimate should match classical non-overlapping R/S analysis."""
    x = np.random.default_rng(42).normal(size=8192)
    scales = [4, 8, 16, 32, 64, 128, 256, 512]

    model = HurstExponentTransformer(method="rs", lags=scales).fit(pd.Series(x))

    # classical reference
    rs = []
    for n in scales:
        windows = x.reshape(-1, n)
        centered = windows - windows.mean(axis=1, keepdims=True)
        cumulative = np.cumsum(centered, axis=1)
        cumulative = np.column_stack([np.zeros(len(windows)), cumulative])
        rs.append(np.mean(np.ptp(cumulative, axis=1) / windows.std(axis=1, ddof=1)))
    reference = np.polyfit(np.log(scales), np.log(rs), 1)[0]

    assert model.hurst_estimate_ == pytest.approx(reference, rel=1e-6)


def test_rs_simple_window():
    """Single-window classical example: [4,4,4,0,0,0]."""
    # mean 2, cumdev path [0,2,4,6,4,2,0], range 6
    # sample std of window = sqrt(24/5) ≈ 2.19089, R/S ≈ 2.7386
    x = np.array([4.0, 4.0, 4.0, 0.0, 0.0, 0.0])
    model = HurstExponentTransformer(method="rs")
    rs = model._calculate_rs(pd.Series(x), 6)
    expected = 6.0 / np.std(x, ddof=1)
    assert rs == pytest.approx(expected, rel=1e-9)


def test_rs_preserves_lags_when_a_scale_has_no_valid_windows():
    """Fit each finite R/S value against the lag that produced it."""
    X = pd.Series([0.0] * 14 + [1.0])
    model = HurstExponentTransformer(method="rs", lags=[2, 3, 5])

    # Lag 2 discards the final value. At lags 3 and 5, the lone varying
    # window ends with 1, yielding R/S = (lag - 1) / sqrt(lag).
    rs_3 = 2 / np.sqrt(3)
    rs_5 = 4 / np.sqrt(5)
    expected = np.log(rs_5 / rs_3) / np.log(5 / 3)

    assert model.fit(X).hurst_estimate_ == pytest.approx(expected)


@pytest.mark.parametrize("lags", [[2, 3], [2, 2]])
def test_rs_requires_two_distinct_valid_lags(lags):
    """Reject degenerate regressions after dropping invalid scales."""
    # Lag 3 discards the final observation, so only lag 2 has usable data.
    X = pd.Series([0.0] * 9 + [1.0])
    model = HurstExponentTransformer(method="rs", lags=lags)

    with pytest.raises(ValueError, match="at least two distinct valid R/S lags"):
        model.fit(X)
