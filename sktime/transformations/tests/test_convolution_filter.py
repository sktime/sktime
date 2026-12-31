# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for ConvolutionFilter."""

__author__ = ["JohnsonLiu-2035"]

import numpy as np
import pandas as pd
import pytest

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.convolution_filter import ConvolutionFilter

pytestmark = pytest.mark.skipif(
    not run_test_for_class(ConvolutionFilter),
    reason="run test only if softdeps are present and incrementally (if requested)",
)


@pytest.mark.parametrize(
    "filt, nsides, expected",
    [
        ([2], 2, [2, 4, 6, 8, 10]),
        ([1, -1], 1, [np.nan, 1, 1, 1, 1]),
        ([1, -1], 2, [1, 1, 1, 1, np.nan]),
        ([1, 2, 3], 1, [np.nan, np.nan, 10, 16, 22]),
        ([1, 2, 3], 2, [np.nan, 10, 16, 22, np.nan]),
        ([1, 2, 3, 4], 2, [np.nan, 20, 30, np.nan, np.nan]),
        ([1] * 5, 1, [np.nan] * 4 + [15]),
        ([1] * 6, 2, [np.nan] * 5),
    ],
)
def test_convolution_alignment(filt, nsides, expected):
    """Apply the first coefficient to the newest value in each complete window."""
    index = pd.period_range("2022-01", periods=5, freq="M", name="month")
    x = pd.Series([1, 2, 3, 4, 5], index=index, name="a")
    result = ConvolutionFilter(filt, nsides=nsides).fit_transform(x)
    expected = pd.Series(expected, index=index, name="a", dtype=float)
    pd.testing.assert_series_equal(result, expected)


@pytest.mark.parametrize("filt", [[0.5, 0.5], [[0.5], [0.5]]])
def test_convolution_shared_weights(filt):
    """A single filter acts column by column, including across missing data."""
    x = pd.DataFrame(
        {"a": pd.array([1, 3, None, 5, 7], dtype="Int64"), "b": [8, 6, 4, 2, 0]},
        index=pd.date_range("2025-03-01", periods=5, freq="D"),
    )
    original = x.copy()
    result = ConvolutionFilter(filt, nsides=1).fit_transform(x)
    pd.testing.assert_frame_equal(result, x.rolling(2).mean())
    pd.testing.assert_frame_equal(x, original)


@pytest.mark.parametrize("nsides", [1, 2])
def test_convolution_per_column(nsides):
    """Difference the first column and smooth the second column independently."""
    x = pd.DataFrame({"z": [1, 4, 9, 16], "a": [2, 6, 7, 1]})
    x.columns.name = "channel"
    result = ConvolutionFilter([[1, 0.5], [-1, 0.5]], nsides).fit_transform(x)
    expected = x.astype(float)
    expected["z"] = x["z"].diff()
    expected["a"] = x["a"].rolling(2).mean()
    if nsides == 2:
        expected = expected.shift(-1)
    pd.testing.assert_frame_equal(result, expected)


def test_convolution_per_column_scaling():
    """A single row of coefficients scales each channel at the current time."""
    x = np.array([[2, 3], [4, 5]])
    actual = ConvolutionFilter([[0.5, -1]]).fit_transform(x)
    np.testing.assert_array_equal(actual, [[1, -3], [2, -5]])


def test_convolution_unequal_panel():
    """Start a new window at each instance boundary, including short series."""
    index = pd.MultiIndex.from_tuples(
        [("a", 0), ("a", 3), ("a", 7), ("b", 0), ("c", 0), ("c", 1)],
        names=["id", "time"],
    )
    x = pd.DataFrame({"value": [0, 2, 5, 1, 40, 36]}, index=index)
    result = ConvolutionFilter([1, -1], nsides=1).fit_transform(x)
    pd.testing.assert_frame_equal(result, x.groupby(level="id").diff())


@pytest.mark.parametrize("nsides", [True, 0, 3, 1.0, "2"])
def test_convolution_invalid_nsides(nsides):
    """Only integer one-sided and centered alignments are supported."""
    with pytest.raises(ValueError, match="nsides"):
        ConvolutionFilter([1], nsides=nsides).fit_transform(pd.Series([1, 2]))


@pytest.mark.parametrize(
    "filt",
    [
        1,
        [],
        [[]],
        [[1], [1, 2]],
        [[[1]]],
        [np.inf],
        [np.nan, 1],
        [1j],
        ["a"],
        [[1, 2, 3]],
    ],
)
def test_convolution_invalid_weights(filt):
    """Require finite real coefficients with a compatible shape."""
    with pytest.raises(ValueError, match="filt"):
        ConvolutionFilter(filt).fit_transform(pd.DataFrame([[1, 2], [3, 4]]))
