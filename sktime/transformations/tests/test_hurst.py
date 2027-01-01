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
        rs.append(
            np.mean(np.ptp(cumulative, axis=1) / windows.std(axis=1, ddof=1))
        )
    reference = np.polyfit(np.log(scales), np.log(rs), 1)[0]

    assert model.hurst_estimate_ == pytest.approx(reference, rel=1e-6)


def test_rs_simple_window():
    """Single-window classical example: [4,4,4,0,0,0]."""
    # mean 2, cumdev path [0,2,4,6,4,2,0], range 6
    # sample std of window = sqrt(24/5) ≈ 2.19089, R/S ≈ 2.7386
    x = np.array([4.0, 4.0, 4.0, 0.0, 0.0, 0.0])
    # use lag equal to series length so one window
    model = HurstExponentTransformer(method="rs", lags=[6]).fit(pd.Series(x))
    # with one lag the slope fit is degenerate; check the internal R/S value
    rs = model._calculate_rs(pd.Series(x), 6)
    expected = 6.0 / np.std(x, ddof=1)
    assert rs == pytest.approx(expected, rel=1e-9)
