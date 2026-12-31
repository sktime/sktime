"""Regression tests for absolute horizons that are absent from the data."""

import pandas as pd
import pytest

from sktime.forecasting.base import ForecastingHorizon
from sktime.split import ForecastingHorizonSplitter, temporal_train_test_split


def _index(kind):
    if kind == "datetime":
        return pd.date_range("2024-01-01", periods=8, freq="D")
    if kind == "period":
        return pd.period_range("2024-01", periods=8, freq="M")
    return pd.RangeIndex(8)


@pytest.mark.parametrize("kind", ["integer", "datetime", "period"])
@pytest.mark.parametrize("method", ["split", "split_loc", "split_series", "temporal"])
@pytest.mark.parametrize("all_missing", [False, True])
def test_absolute_horizon_rejects_missing_labels(kind, method, all_missing):
    """Splitting must not silently shorten an absolute test horizon."""
    index = _index(kind)
    y = pd.Series(range(7), index=index.delete(5))
    requested = index[[5]] if all_missing else index[[5, 7]]
    fh = ForecastingHorizon(requested, is_relative=False)
    with pytest.raises(ValueError, match="absolute.*missing"):
        if method == "temporal":
            temporal_train_test_split(y, fh=fh)
        else:
            list(getattr(ForecastingHorizonSplitter(fh), method)(y))


@pytest.mark.parametrize("kind", ["integer", "datetime", "period"])
def test_absolute_horizon_keeps_noncontiguous_test_labels(kind):
    """Valid sparse horizons retain every requested test label."""
    index = _index(kind)
    y = pd.Series(range(8), index=index)
    fh = ForecastingHorizon(index[[5, 7]], is_relative=False)
    train, test = temporal_train_test_split(y, fh=fh)
    pd.testing.assert_series_equal(train, y.iloc[:5])
    pd.testing.assert_series_equal(test, y.iloc[[5, 7]])
