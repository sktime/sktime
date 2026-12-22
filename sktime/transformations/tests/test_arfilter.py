# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for autoregressive filtering and inversion."""

__author__ = ["JohnsonLiu-2035"]

import numpy as np
import pandas as pd
import pytest

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.arfilter import ARFilter

pytestmark = pytest.mark.skipif(
    not run_test_for_class(ARFilter),
    reason="run test only if softdeps are present and incrementally (if requested)",
)


@pytest.mark.parametrize("start", [0, 1, 2, 3, 4])
def test_second_order_filter(start):
    """Use only earlier outputs, including when the block overlaps training."""
    index = pd.period_range("2020-01", periods=6, freq="M", name="month")
    x = pd.Series([4.0, 2.0, 3.0, 0.0, 1.0, 2.0], index=index, name="value")
    # z[t] = x[t] + z[t-1]/2 - z[t-2]/4, with both initial lags zero.
    expected = pd.Series([4.0, 4.0, 4.0, 1.0, 0.5, 2.0], index=index, name="value")
    ar = ARFilter([0.5, -0.25]).fit(x.iloc[:4])
    block = x.iloc[start:]
    actual = ar.transform(block)
    pd.testing.assert_series_equal(actual, expected.iloc[start:])
    pd.testing.assert_series_equal(ar.inverse_transform(actual), block)
    pd.testing.assert_series_equal(ar.transform(block), actual)


def test_alternate_overlap():
    """Values in the transformed block replace the fitted suffix."""
    x = pd.Series([2, 1, 100, 200])
    ar = ARFilter([0.5]).fit(x)
    alternative = pd.Series([1, 3], index=[2, 3])
    pd.testing.assert_series_equal(
        ar.transform(alternative), pd.Series([2.0, 4.0], index=[2, 3])
    )


@pytest.mark.parametrize("split", [1, 3, 5])
def test_multivariate_continuation(split):
    """Carry separate state for each named column, even with short history."""
    index = pd.date_range("2025-01-01", periods=6, freq="D")
    x = pd.DataFrame(
        {"a": [1, 3, 5, 7, 9, 11], "b": [20, -4, 7, 8, -1, 0]}, index=index
    )
    ar = ARFilter(np.array([1, 0, 0], dtype=np.uint8))
    train = x.iloc[:split]
    test = x.iloc[split:][["b", "a"]]
    pd.testing.assert_frame_equal(ar.fit_transform(train), train.cumsum().astype(float))
    actual = ar.transform(test)
    expected = x.cumsum().loc[test.index, test.columns].astype(float)
    pd.testing.assert_frame_equal(actual, expected)
    pd.testing.assert_frame_equal(ar.inverse_transform(actual), test.astype(float))


def test_updates_and_revision():
    """Recompute downstream filter state after correcting an earlier input."""
    x = pd.DataFrame({"a": [1, 2, 4, 3, 5], "b": [0, 10, 8, 6, 1]}, dtype=float)
    ar = ARFilter([0.75, -0.25]).fit(x.iloc[:1])
    ar.update(x.iloc[1:2])
    ar.update(x.iloc[2:4][["b", "a"]])
    expected = ARFilter(ar.ar_coeff).fit_transform(x)
    pd.testing.assert_frame_equal(ar.transform(x.iloc[4:]), expected.iloc[4:])
    x.loc[1, "a"] = 8
    ar.update(x.iloc[1:2])
    expected = ARFilter(ar.ar_coeff).fit_transform(x)
    pd.testing.assert_frame_equal(ar.transform(x.iloc[4:]), expected.iloc[4:])
    pd.testing.assert_frame_equal(ar.transform(x.iloc[2:]), expected.iloc[2:])


def test_panel_state():
    """Initialize each instance from its own filtered observations."""
    idx = pd.MultiIndex.from_product(
        [["east", "west"], [0, 1, 2]], names=["region", "t"]
    )
    x = pd.DataFrame({"value": [4.0, 2.0, 1.0, 20.0, 8.0, 3.0]}, index=idx)
    ar = ARFilter([0.5]).fit(x.iloc[[0, 1, 3, 4]])
    test = x.iloc[[2, 5]]
    expected = pd.DataFrame({"value": [3.0, 12.0]}, index=test.index)
    actual = ar.transform(test)
    pd.testing.assert_frame_equal(actual, expected)
    pd.testing.assert_frame_equal(ar.inverse_transform(actual), test)


@pytest.mark.parametrize("coeff", [[], [[1]], 1, [np.nan], [np.inf], ["x"], [1j]])
def test_invalid_coefficients(coeff):
    """Reject incompatible coefficient vectors."""
    with pytest.raises(ValueError, match="ar_coeff"):
        ARFilter(coeff).fit(pd.Series([1, 2]))


@pytest.mark.parametrize("method", ["fit", "transform", "inverse_transform", "update"])
def test_invalid_values(method):
    """Reject missing values before they can propagate through the recursion."""
    x = pd.Series([1, 2, None], dtype="Int64")
    ar = ARFilter([0.5]).fit(x.iloc[:2])
    with pytest.raises(ValueError, match="finite"):
        getattr(ar, method)(x)


@pytest.mark.parametrize("method", ["transform", "inverse_transform", "update"])
def test_unknown_channel(method):
    """Reject channels without a matching fitted history."""
    ar = ARFilter([1]).fit(pd.DataFrame({"a": [1], "b": [2]}))
    with pytest.raises(ValueError, match="columns"):
        getattr(ar, method)(pd.DataFrame({"a": [1], "c": [2]}, index=[1]))


def test_overflow_preserves_state():
    """Reject a divergent update and keep the last finite filter state."""
    ar = ARFilter([2.0]).fit(pd.Series([1.0]))
    with pytest.raises(ValueError, match="overflowed"):
        ar.update(pd.Series([np.finfo(float).max], index=[1]))
    pd.testing.assert_series_equal(
        ar.transform(pd.Series([0.0], index=[2])), pd.Series([2.0], index=[2])
    )


def test_forecast_inversion():
    """Return last-value forecasts on the original scale in a pipeline."""
    from sktime.forecasting.naive import NaiveForecaster

    x = pd.Series(
        [4.0, 2.0, 1.0], index=pd.period_range("2024-01", periods=3, freq="M")
    )
    forecaster = ARFilter([0.5, -0.25]) * NaiveForecaster()
    actual = forecaster.fit(x).predict(fh=[1, 2, 3])
    # Filtered observations [4, 4, 2] give a flat forecast of 2.
    expected = pd.Series(
        [2.0, 1.5, 1.5], index=pd.period_range("2024-04", periods=3, freq="M")
    )
    pd.testing.assert_series_equal(actual, expected)
