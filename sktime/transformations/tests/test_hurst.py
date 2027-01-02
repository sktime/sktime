"""Tests for the Hurst exponent transformer."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from sktime.transformations.hurst import HurstExponentTransformer
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(HurstExponentTransformer),
    reason="run test only if requested by the incremental test switch",
)
@pytest.mark.parametrize("length", [128, 131])
def test_dfa_matches_segmentwise_reference(length):
    """Batching keeps the estimate and its confidence interval unchanged."""
    series = pd.Series(
        np.random.default_rng(7).normal(size=length).cumsum(),
        index=pd.date_range("2026-01-01", periods=length, freq="h"),
    )
    lags = [4, 7, 11, 16]
    profile = series.cumsum().to_numpy() - series.mean()
    fluctuations = []
    for lag in lags:
        positions = np.arange(lag)
        per_segment = []
        for start in range(0, length - lag + 1, lag):
            segment = profile[start : start + lag]
            trend = np.polyval(np.polyfit(positions, segment, 1), positions)
            per_segment.append(np.sqrt(np.mean((segment - trend) ** 2)))
        fluctuations.append(np.mean(per_segment))

    expected = stats.linregress(np.log(lags), np.log(fluctuations))
    margin = stats.t.ppf(0.975, len(lags) - 2) * expected.stderr
    result = HurstExponentTransformer(method="dfa", lags=lags).fit_transform(series)
    np.testing.assert_allclose(
        result.iloc[0],
        [expected.slope, expected.slope - margin, expected.slope + margin],
        rtol=1e-10,
    )
