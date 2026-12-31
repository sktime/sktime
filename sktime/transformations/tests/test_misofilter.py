"""Tests for the multiple-input, single-output filter."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

__author__ = ["JohnsonLiu-2035"]

import numpy as np
import pandas as pd
import pytest

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.misofilter import MISOFilter

pytestmark = pytest.mark.skipif(
    not run_test_for_class(MISOFilter),
    reason="run only if MISOFilter or its dependencies have changed",
)


def test_lags_and_initial_history():
    """An asymmetric polynomial checks both lag order and channel order."""
    idx = pd.period_range("2025-03", periods=3, freq="M", name="month")
    X = pd.DataFrame({"z": [1, 2, 0], "a": [3, 4, 1]}, index=idx)
    ar = np.array([2.0, -1, 0.5])
    ma = np.array([[2, 4], [1, -2]])
    initial = np.array([6.0, 2])
    filt = MISOFilter(ar=ar, ma=ma, initial=initial)

    # Inputs combine to [14, 15, -2]. Each output solves
    # 2*y[t] = input[t] + y[t-1] - 0.5*y[t-2].
    expected = pd.DataFrame({"miso": [9.5, 10.75, 2.0]}, index=idx)
    pd.testing.assert_frame_equal(filt.fit_transform(X), expected)
    pd.testing.assert_frame_equal(filt.transform(X), expected)
    np.testing.assert_array_equal(ar, [2, -1, 0.5])
    np.testing.assert_array_equal(ma, [[2, 4], [1, -2]])
    np.testing.assert_array_equal(initial, [6, 2])


def test_shared_weights_and_defaults():
    """A 1D lag polynomial acts on the sum, including on the first row."""
    X = np.array([[1, 3], [5, 7], [9, 11]])
    total = MISOFilter().fit_transform(X)
    np.testing.assert_array_equal(total, [[4], [12], [20]])
    shared = MISOFilter(ma=[1, -0.5]).fit_transform(X)
    per_channel = MISOFilter(ma=[[1, 1], [-0.5, -0.5]]).fit_transform(X)
    np.testing.assert_array_equal(shared, [[4], [10], [14]])
    np.testing.assert_array_equal(per_channel, shared)


def test_impulses():
    """Each channel's impulse response is its column of input weights."""
    ma = np.array([[1.0, -5], [0, 4], [3, -2]])
    X = np.zeros((2, 2, 5))
    X[0, 0, 0] = 1
    X[1, 1, 1] = 1
    expected = np.array([[[1, 0, 3, 0, 0]], [[0, -5, 4, -2, 0]]])
    np.testing.assert_array_equal(MISOFilter(ma=ma).fit_transform(X), expected)


def test_short_series():
    """Zero padding covers pre-sample inputs even for long polynomials."""
    X = pd.Series([2.0], name="signal", index=pd.DatetimeIndex(["2025-01-01"]))
    filt = MISOFilter(ar=[1, -0.5, 0, -0.25], ma=[1, 2, 3, 4], initial=[4, 8, 12])
    pd.testing.assert_series_equal(filt.fit_transform(X), X * 3.5)


def test_panel_history_is_independent():
    """Start from the same output history for each unequal-length instance."""
    idx = pd.MultiIndex.from_tuples(
        [("b", 0), ("b", 1), ("a", 1), ("a", 2), ("a", 3)],
        names=["site", "time"],
    )
    X = pd.DataFrame({"p": [1, 2, 5, 4, 3], "q": [3, 9, 2, 6, 0]}, index=idx)
    filt = MISOFilter(ar=[1, -0.5], ma=[[1, 0], [0, 1]], initial=[2])
    expected = pd.DataFrame({"miso": [2.0, 6, 6, 9, 13.5]}, index=idx)
    pd.testing.assert_frame_equal(filt.fit_transform(X), expected)


def test_causal_and_stateless():
    """The fitted data and later observations cannot change an output prefix."""
    X = pd.DataFrame({"p": [1, 3, 5], "q": [2, 4, 6]}, dtype="Int64")
    filt = MISOFilter(ar=[1, -1], ma=[[1, 2], [0, -1]]).fit(100 * X)
    before = X.copy()
    actual = filt.transform(X)
    pd.testing.assert_frame_equal(filt.transform(X.iloc[:2]), actual.iloc[:2])
    np.testing.assert_array_equal(actual["miso"], [5, 14, 27])
    pd.testing.assert_frame_equal(X, before)


@pytest.mark.parametrize(
    "name, value",
    [
        ("ar", []),
        ("ar", 1),
        ("ar", [0, 1]),
        ("ar", [[1, 2]]),
        ("ar", [1, np.inf]),
        ("ma", []),
        ("ma", [1, np.nan]),
        ("ma", [[1, 2], [3]]),
        ("ma", [[[1]]]),
        ("ma", [1j]),
        ("ma", ["1"]),
        ("initial", [1, 2]),
        ("initial", [[1]]),
        ("initial", [np.nan]),
    ],
)
def test_invalid_coefficients(name, value):
    """Validate dimensions, initial conditions and real, finite values."""
    params = {"ar": [1, -0.5]}
    params[name] = value
    with pytest.raises(ValueError, match=name):
        MISOFilter(**params)


def test_channel_count():
    """Use an explicit matrix with one column per input channel."""
    filt = MISOFilter(ma=[[1], [2]])
    with pytest.raises(ValueError, match="one column per input"):
        filt.fit_transform(np.ones((3, 2)))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, pd.NA])
def test_nonfinite_input(bad):
    """Reject missing and infinite values before they propagate through feedback."""
    X = pd.DataFrame({"x": pd.array([1, bad, 2], dtype="Float64")})
    with pytest.raises(ValueError, match="finite"):
        MISOFilter(ar=[1, -0.5]).fit_transform(X)


def test_scaling_and_overflow():
    """Normalize equivalent filters before accumulating large input products."""
    X = np.array([[2.0], [4.0]])
    result = MISOFilter(ar=[1e308, -5e307], ma=[1e308]).fit_transform(X)
    np.testing.assert_array_equal(result, [[2], [5]])
    with pytest.raises(ValueError, match="finite"):
        MISOFilter(ma=[1e308]).fit_transform(X)
    with pytest.raises(ValueError, match="finite"):
        MISOFilter(ar=[1e-300, 1e300])


def test_empty_axes():
    """An empty time index is preserved, but there must be an input channel."""
    X = pd.DataFrame({"x": []}, index=pd.RangeIndex(0, name="time"))
    filt = MISOFilter(ar=[1, -0.5], initial=[4])
    pd.testing.assert_frame_equal(
        filt.fit_transform(X), X.rename(columns={"x": "miso"})
    )
    with pytest.raises(ValueError, match="at least one input"):
        filt.transform(pd.DataFrame(index=range(3)))


@pytest.mark.parametrize("ar, ma", [([1e308], [1e-100]), ([1e308, -1e-100], [0.0])])
def test_normalization_underflow(ar, ma):
    """A nonzero lag must never become an exact zero during normalization."""
    with pytest.raises(ValueError, match="underflow"):
        MISOFilter(ar=ar, ma=ma)


def test_representable_small_weights():
    """Genuine zeros and small representable weights remain usable."""
    filt = MISOFilter(ar=[1e200, 0], ma=[[1e-110, 0]])
    actual = filt.fit_transform(np.array([[1e200, 1e200]]))
    np.testing.assert_allclose(actual, [[1e-110]], atol=0, rtol=1e-12)
