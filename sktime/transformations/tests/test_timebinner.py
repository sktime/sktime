"""Tests for TimeBinner."""

import numpy as np
import pandas as pd
import pytest

from sktime.datasets import load_basic_motions
from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.reduce import TimeBinner


@pytest.mark.skipif(
    not run_test_for_class(TimeBinner),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_timebinner():
    """Test TimeBinner."""
    X, y = load_basic_motions(return_X_y=True)

    aggfunc = np.sum
    freq = 8
    idx = pd.interval_range(start=0, end=100, freq=freq, closed="left")
    tb = TimeBinner(idx=idx, aggfunc=aggfunc)
    tb.fit(X)
    row = 1
    Xtb = tb.transform(X)
    assert np.isclose(np.sum(X.iloc[row, 0][freq : (2 * freq)]), Xtb.iloc[row, 1])


@pytest.mark.skipif(
    not run_test_for_class(TimeBinner),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_timebinner2():
    """Test TimeBinner."""
    X, y = load_basic_motions(return_X_y=True)

    aggfunc = np.max
    freq = 10
    idx = pd.interval_range(start=0, end=100, freq=freq, closed="right")
    tb = TimeBinner(idx=idx, aggfunc=aggfunc)
    tb.fit(X)
    row = 3
    Xtb = tb.transform(X)
    assert np.isclose(
        np.max(X.iloc[row, 5][8 * 10 + 1 : 9 * 10 + 1]), Xtb.iloc[row, 58]
    )


@pytest.mark.skipif(
    not run_test_for_class(TimeBinner),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_timebinner3():
    """Test TimeBinner."""
    X, y = load_basic_motions(return_X_y=True)

    def aggfunc(series):
        return np.quantile(series, q=0.25)

    freq = 5
    idx = pd.interval_range(start=0, end=100, freq=freq, closed="right")
    tb = TimeBinner(idx=idx, aggfunc=aggfunc)
    row = 1
    col = 3
    tb.fit(X)
    Xtb = tb.transform(X)
    assert np.isclose(
        np.quantile(X.iloc[row, 0][col * freq + 1 : ((col + 1) * freq) + 1], q=0.25),
        Xtb.iloc[row, col],
    )


@pytest.mark.skipif(
    not run_test_for_class(TimeBinner),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_timebinner_unequal_length():
    """TimeBinner aggregates each series on its own index when lengths differ."""
    idx = pd.interval_range(start=0, end=20, freq=5, closed="left")
    short = pd.Series(np.arange(8, dtype=float))
    long = pd.Series(np.arange(16, dtype=float))
    X = pd.DataFrame({"series": [short, long]})

    tb = TimeBinner(idx=idx, aggfunc=np.sum)
    Xtb = tb.fit_transform(X)

    assert Xtb.shape == (2, 4)
    assert np.isclose(Xtb.iloc[0, 0], np.sum(short.iloc[0:5]))
    assert np.isclose(Xtb.iloc[0, 1], np.sum(short.iloc[5:8]))
    assert np.isclose(Xtb.iloc[0, 2], 0.0)
    assert np.isclose(Xtb.iloc[1, 2], np.sum(long.iloc[10:15]))
    assert np.isclose(Xtb.iloc[1, 3], np.sum(long.iloc[15:16]))


@pytest.mark.skipif(
    not run_test_for_class(TimeBinner),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_timebinner_multivariate_longer_later_variable():
    """A longer later variable keeps observations outside the first index."""
    X = pd.DataFrame(
        {
            "a": [pd.Series([1.0, 2.0])],
            "b": [pd.Series([10.0, 20.0, 30.0, 40.0])],
        }
    )
    idx = pd.IntervalIndex.from_tuples([(0, 2), (2, 4)], closed="left")
    Xtb = TimeBinner(idx=idx, aggfunc=np.sum).fit_transform(X)

    assert np.isclose(Xtb.iloc[0, 0], 3.0)
    assert np.isclose(Xtb.iloc[0, 1], 0.0)
    assert np.isclose(Xtb.iloc[0, 2], 30.0)
    assert np.isclose(Xtb.iloc[0, 3], 70.0)


@pytest.mark.skipif(
    not run_test_for_class(TimeBinner),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_timebinner_shifted_variable_quantile():
    """Quantile uses each variable's own timestamps, not alignment padding."""
    X = pd.DataFrame(
        {
            "a": [pd.Series([1.0, 2.0, 3.0, 4.0], index=[0, 1, 2, 3])],
            "b": [pd.Series([10.0, 20.0, 30.0, 40.0], index=[1, 2, 3, 4])],
        }
    )
    idx = pd.IntervalIndex.from_tuples([(0, 2), (2, 5)], closed="left")

    def aggfunc(values):
        return np.quantile(values, 0.25)

    Xtb = TimeBinner(idx=idx, aggfunc=aggfunc).fit_transform(X)
    # b has only 10 in [0, 2); padding must not turn that quantile into NaN
    assert np.isclose(Xtb.iloc[0, 2], 10.0)


@pytest.mark.skipif(
    not run_test_for_class(TimeBinner),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_timebinner_empty_bin_quantile():
    """An aggregate that rejects empty input does not abort on a short series."""
    idx = pd.interval_range(start=0, end=20, freq=5, closed="left")
    short = pd.Series(np.arange(8, dtype=float))
    long = pd.Series(np.arange(16, dtype=float))
    X = pd.DataFrame({"series": [short, long]})

    def aggfunc(values):
        return np.quantile(values, 0.25)

    Xtb = TimeBinner(idx=idx, aggfunc=aggfunc).fit_transform(X)
    assert Xtb.shape == (2, 4)
    assert np.isfinite(Xtb.iloc[0, 0])
    assert np.isnan(Xtb.iloc[0, 2])
    assert np.isfinite(Xtb.iloc[1, 3])


@pytest.mark.skipif(
    not run_test_for_class(TimeBinner),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_timebinner_repeated_timestamps():
    """Repeated timestamps contribute each observation once."""
    idx = pd.IntervalIndex.from_tuples([(0, 3)], closed="left")
    X = pd.DataFrame(
        {
            "a": [pd.Series([1.0, 2.0, 3.0], index=[0, 0, 1])],
            "b": [pd.Series([10.0, 20.0, 30.0], index=[0, 1, 2])],
        }
    )
    Xtb = TimeBinner(idx=idx, aggfunc=np.sum).fit_transform(X)
    assert np.isclose(Xtb.iloc[0, 0], 6.0)
    assert np.isclose(Xtb.iloc[0, 1], 60.0)

    X_short = pd.DataFrame(
        {
            "a": [pd.Series([1.0, 2.0, 3.0], index=[0, 0, 1])],
            "b": [pd.Series([10.0, 20.0], index=[0, 1])],
        }
    )
    Xtb_short = TimeBinner(idx=idx, aggfunc=np.sum).fit_transform(X_short)
    assert np.isclose(Xtb_short.iloc[0, 0], 6.0)
    assert np.isclose(Xtb_short.iloc[0, 1], 30.0)
