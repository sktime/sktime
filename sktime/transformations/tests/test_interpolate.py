"""Tests for TSInterpolator."""

import pandas as pd
import pytest

from sktime.datasets import load_basic_motions
from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.interpolate import TSInterpolator


def cut_X_ts(X):
    """Cut X values to different lengths across variables."""
    # copy: recent pandas may return a read-only view from ``.values``
    arr = X.to_numpy(copy=True, dtype=object)
    for row_i in range(X.shape[0]):
        for dim_i in range(X.shape[1]):
            ts = X.iloc[row_i, dim_i]
            arr[row_i, dim_i] = pd.Series(ts.tolist()[: len(ts) - dim_i - 1])
    return pd.DataFrame(arr, index=X.index, columns=X.columns)


@pytest.mark.skipif(
    not run_test_for_class(TSInterpolator),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_resizing():
    """Test TSInterpolator resizing.

    Test that:
    1) all lengths are equal
    2) cut lengths and check that they are really different
    3) use transformer for resizing to resize time series to equal length
    4) result lengths are equal to length that was set for transformer
    """
    X, _ = load_basic_motions(split="train", return_X_y=True)

    # 1) Check that lengths of all time series (all via the axis=1 - for
    # all dims in first row) are equal.
    ts_lens_before = [len(X.iloc[0].iloc[i]) for i in range(len(X.iloc[0]))]
    # all lengths are equal to first length in array
    assert all([length == ts_lens_before[0] for length in ts_lens_before])

    # 2) cutting each time series in each cell of X to make lengths different
    X = cut_X_ts(X)
    # get lengths to ensure that they are really different
    ts_lens_after_cut = [len(X.iloc[0].iloc[i]) for i in range(len(X.iloc[0]))]
    assert not all(
        [length == ts_lens_after_cut[0] for length in ts_lens_after_cut]
    )  # are different

    # 3) make transformer, set target length `target_len` and apply it
    target_len = 50
    Xt = TSInterpolator(target_len).fit_transform(X)

    # 4) check that result time series have lengths equal to `target_len
    #       that we set above
    ts_lens_after_resize = [len(Xt.iloc[0].iloc[i]) for i in range(len(Xt.iloc[0]))]
    assert all([length == target_len for length in ts_lens_after_resize])


@pytest.mark.skipif(
    not run_test_for_class(TSInterpolator),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_resizing_shortest_column_first():
    """Longer nested columns must be preserved when the first column is shorter."""
    # shortest column first: conversion must keep all observations of ``b``
    X = pd.DataFrame(
        {
            "a": [pd.Series([1.0, 2.0]), pd.Series([3.0, 4.0])],
            "b": [
                pd.Series([10.0, 20.0, 30.0, 40.0]),
                pd.Series([50.0, 60.0, 70.0, 80.0]),
            ],
        }
    )
    Xt = TSInterpolator(length=4).fit_transform(X)
    # longer column should resample from the full [10,20,30,40], not truncated [10,20]
    b0 = list(Xt.iloc[0, 1])
    assert len(b0) == 4
    assert b0[0] == pytest.approx(10.0)
    assert b0[-1] == pytest.approx(40.0)


@pytest.mark.skipif(
    not run_test_for_class(TSInterpolator),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_resizing_keeps_instance_order():
    """Output rows must follow the input instance order (positional alignment)."""
    X = pd.DataFrame(
        {
            "a": [pd.Series([0.0, 1.0]) + 100 * i for i in range(4)],
            "b": [pd.Series([0.0, 1.0, 2.0, 3.0]) + 100 * i for i in range(4)],
        },
        index=[2, 0, 3, 1],
    )
    Xt = TSInterpolator(length=2).fit_transform(X)
    assert list(Xt.index) == [2, 0, 3, 1]
    assert [s.iloc[0] for s in Xt["b"]] == [0.0, 100.0, 200.0, 300.0]
