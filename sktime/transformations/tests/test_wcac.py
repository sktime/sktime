# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for the weighted chained arc curve."""

__author__ = ["JohnsonLiu-2035"]

import numpy as np
import pandas as pd
import pytest

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.matrix_profile import WeightedChainedArcCurve
from sktime.transformations.matrix_profile._wcac import _chain_arcs, _nearest_neighbors

pytestmark = pytest.mark.skipif(
    not run_test_for_class(WeightedChainedArcCurve),
    reason="run test only if softdeps are present and incrementally (if requested)",
)


@pytest.mark.parametrize("m", [3, 8, 15])
def test_neighbor_profile(m):
    """Compare a multi-batch search with a dense z-normalized distance matrix."""
    x = np.random.RandomState(0).normal(size=155)
    windows = np.array([x[i : i + m] for i in range(len(x) - m + 1)])
    windows -= windows.mean(axis=1, keepdims=True)
    windows /= windows.std(axis=1, keepdims=True)
    distances = np.linalg.norm(windows[:, None] - windows, axis=2)
    starts = np.arange(len(windows))
    distances[abs(starts[:, None] - starts) <= m / 2] = np.inf

    profile, neighbors = _nearest_neighbors(x, m)
    np.testing.assert_array_equal(neighbors, distances.argmin(axis=1))
    np.testing.assert_allclose(profile, distances.min(axis=1), atol=1e-12)


@pytest.mark.parametrize(
    "threshold, extra", [(0, 0), (3, 0), (3.1, 0.75), (None, 0.75)]
)
def test_chain_arcs(threshold, extra):
    """Follow 0 -> 2 -> 4 -> 2, counting inclusive arcs until a repeat."""
    profile = np.array([2, np.inf, 1, np.inf, 1])
    neighbors = np.array([2, -1, 4, -1, 2])
    # The direct arcs each contribute 1 in total to [0, 2] and [2, 4].
    # The additional arc [0, 4] has distance 2 + 1 and temporal length 4.
    expected = np.array([1, 1, 2, 1, 1]) + extra
    actual = _chain_arcs(profile, neighbors, 3, threshold)
    np.testing.assert_array_equal(actual, expected)


def test_curve_from_known_arcs():
    """Check equation 1 on five windows with a chain and two mutual pairs."""
    x = pd.Series([0, 0, 0, 1, 0, 2, 0])
    # 0 -> 2 has weight sqrt(3)/2. Windows 2 and 4 normalize identically,
    # so the chain 0 -> 2 -> 4 adds sqrt(3)/4 to every position.
    # The two directions of 1 <-> 3 together contribute their distance.
    a = np.sqrt(3) / 2
    b = np.sqrt(6 - 3 * np.sqrt(3))
    direct = np.array([a, a + b, a + b, b, 0])
    wcac = WeightedChainedArcCurve(distance_threshold=0)
    np.testing.assert_allclose(wcac.fit_transform(x), direct, atol=1e-14)
    np.testing.assert_allclose(
        WeightedChainedArcCurve().fit_transform(x), direct + a / 2
    )


def test_constant_windows_and_ties():
    """Flat windows tie with all nonconstant windows, even after rounding."""
    x = np.array([0, 0, 0, 1, 3, 5, 4, 1])
    profile, neighbors = _nearest_neighbors(x, 3)
    assert neighbors[0] == 2
    assert profile[0] == np.sqrt(3)
    curve = WeightedChainedArcCurve().fit_transform(np.ones(16))
    np.testing.assert_array_equal(curve, 0)


@pytest.mark.parametrize("n", [4, 5, 6])
def test_short_series(n):
    """Return a zero at each complete window when every match is excluded."""
    curve = WeightedChainedArcCurve(4).fit_transform(pd.Series(range(n)))
    pd.testing.assert_series_equal(curve, pd.Series(np.zeros(n - 3)))


def test_multivariate_curve():
    """Each column has its own neighbors and retains its window start index."""
    index = pd.period_range("2020-01", periods=30, freq="M", name="month")
    x = pd.DataFrame(np.random.RandomState(4).normal(size=(30, 2)), index, ["b", "a"])
    wcac = WeightedChainedArcCurve(window_length=6)
    actual = wcac.fit_transform(x)
    expected = pd.concat([wcac.fit_transform(x[col]) for col in x], axis=1)
    pd.testing.assert_frame_equal(actual, expected)
    pd.testing.assert_index_equal(actual.index, index[:25])


def test_change_of_period():
    """A transition between periodic signals gives a minimum near the join."""
    t = np.arange(200)
    x = np.r_[np.sin(2 * np.pi * t / 8), np.cos(2 * np.pi * t / 23)]
    x += np.random.RandomState(42).normal(scale=0.04, size=len(x))
    m = 16
    curve = WeightedChainedArcCurve(m).fit_transform(pd.Series(x))
    # Ignore the edges, which inherently have fewer arcs crossing them.
    assert 200 - m < curve.iloc[40:-40].idxmin() <= 200


@pytest.mark.parametrize(
    "offset, dtype",
    [
        (2**60, "int64"),
        (2**60, "Int64"),
        (2**63, "uint64"),
        (2**63, "UInt64"),
        (1e12, "float64"),
        (1e6, "Float32"),
    ],
)
def test_high_offset(offset, dtype):
    """Large sensor baselines preserve the local shape of each window."""
    values = [3, 2, 7, 4, 9, 2, 8, 3, 1, 4, 8]
    wcac = WeightedChainedArcCurve(4)
    expected = wcac.fit_transform(pd.Series(values))
    actual = wcac.fit_transform(pd.Series([offset + v for v in values], dtype=dtype))
    np.testing.assert_allclose(actual, expected, atol=1e-12)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_non_finite_data(value):
    """Report non-finite observations before computing any distances."""
    with pytest.raises(ValueError, match="finite"):
        WeightedChainedArcCurve().fit_transform(np.array([0, 1, 2, value, 3]))


@pytest.mark.parametrize("scale", [1e-250, 1e250, np.finfo(np.longdouble).max / 16])
def test_rescaling(scale):
    """Z-normalization remains stable when squaring would underflow or overflow."""
    x = np.array([3.0, -2, 7, 4, 9, 2, 8, -3, 1, 4, 8])
    wcac = WeightedChainedArcCurve(4)
    scaled = x.astype(np.longdouble) * scale
    np.testing.assert_allclose(wcac.fit_transform(scaled), wcac.fit_transform(x))


@pytest.mark.parametrize("m", [True, 2, 3.5, 10])
def test_window_length(m):
    """Validate the requested window length against the input."""
    with pytest.raises(ValueError, match="window_length"):
        WeightedChainedArcCurve(m).fit_transform(np.arange(9))


@pytest.mark.parametrize("threshold", [True, -1, np.inf, np.nan, "auto"])
def test_threshold(threshold):
    """Only finite nonnegative thresholds and None are meaningful."""
    with pytest.raises(ValueError, match="distance_threshold"):
        WeightedChainedArcCurve(3, threshold).fit_transform(np.arange(9))
