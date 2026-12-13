"""Tests for Hurst exponent estimation."""

import numpy as np
import pandas as pd
import pytest

from sktime.transformations.hurst import HurstExponentTransformer


def test_rescaled_range_uses_all_overlapping_windows():
    """Use the cumulative range within each of three overlapping windows."""
    y = pd.Series([4, 4, 4, 0, 0, 0])
    expected = (1.5 + np.sqrt(3) + 1.5) / 3
    assert HurstExponentTransformer()._calculate_rs(y, lag=4) == pytest.approx(expected)


def test_rescaled_range_hurst_estimate():
    """Fit the slope from hand-calculated R/S values at three scales."""
    y = pd.Series([4, 4, 0, 0, 4, 4, 0, 0])
    lags = [2, 3, 4]
    # At lag 2, constant windows are excluded from the average.
    rs = [1 / np.sqrt(2), 2 / np.sqrt(3), np.sqrt(3)]
    expected = np.polyfit(np.log(lags), np.log(rs), 1)[0]

    result = HurstExponentTransformer(method="rs", lags=lags).fit_transform(y)

    assert result["hurst_exponent"].iloc[0] == pytest.approx(expected)


def test_rescaled_range_across_window_batches():
    """Include windows in the final partial batch in the average."""
    lag = 100
    y = np.repeat([0.0, 1.0, 0.0, 1.0], [900, 800, 1000, 300])
    expected = []
    for start in range(len(y) - lag + 1):
        window = y[start : start + lag]
        std = window.std(ddof=1)
        if std > 0:
            path = np.cumsum(window - window.mean())
            expected.append((path.max(initial=0) - path.min(initial=0)) / std)

    result = HurstExponentTransformer()._calculate_rs(pd.Series(y), lag)

    assert result == pytest.approx(np.mean(expected))
