#!/usr/bin/env python3 -u
"""Tests for ClearSky transformer."""
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

__author__ = ["ciaran-g"]

import numpy as np
import pandas as pd
import pytest

from sktime.datasets import load_solar
from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.clear_sky import ClearSky

output_chk = [0.0, 0.0, 0.901, 0.739, 0.618, 0.0]


@pytest.mark.skipif(
    not run_test_for_class(ClearSky),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_clearsky_trafo_vals():
    """Tests clear sky trafo with and without missing values and period index."""
    y = load_solar(api_version=None)
    # only take every 4H for quickness
    y = y.asfreq("4h")
    cs_model = ClearSky()
    y_trafo = cs_model.fit_transform(y)

    msg = "ClearSky not transforming values consistently with stored values."
    assert np.all(output_chk == y_trafo[0:6].round(3).tolist()), msg

    y_missing = y.copy()
    y_missing.iloc[6:12] = np.nan
    cs_model_missing = ClearSky()
    y_trafo_missing = cs_model_missing.fit_transform(y_missing)

    msg = "ClearSky transformer not returning correct number of values."
    assert y.count() == y_trafo.count(), msg
    assert y_missing.count() == y_trafo_missing.count(), msg

    y_period = y.copy()
    y_period.index = y_period.index.to_period()
    cs_model_period = ClearSky()
    y_trafo_period = cs_model_period.fit_transform(y_period)

    msg = "PeriodIndex and DatetimeIndex returning different values"
    assert np.all(y_trafo_period.values == y_trafo.values), msg


@pytest.mark.skipif(
    not run_test_for_class(ClearSky),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_clearsky_trafo_range_exception():
    """Tests clear sky trafo exception with range index."""
    y = load_solar(api_version=None)

    # range index should not work
    y = y.reset_index(drop=True)
    cs_model = ClearSky()
    with pytest.raises(ValueError):
        cs_model.fit_transform(y)


@pytest.mark.skipif(
    not run_test_for_class(ClearSky),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_clearsky_trafo_nofreq_exception():
    """Tests clear sky trafo exception with no set/inferable freq in index."""
    y = load_solar(api_version=None)

    # no set or inferable frequency should not work
    y = y.drop(pd.to_datetime("2021-05-01 00:30:00", utc=True))
    cs_model = ClearSky()
    with pytest.raises(ValueError):
        cs_model.fit_transform(y)


@pytest.mark.skipif(
    not run_test_for_class(ClearSky),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_clearsky_trafo_grdaily_exception():
    """Tests clear sky trafo exception with greater than daily freq in index."""
    y = load_solar(api_version=None)

    # gr daily frequency should not work
    y = y.asfreq("2D")
    cs_model = ClearSky()
    with pytest.raises(ValueError):
        cs_model.fit_transform(y)


def _tod_grid(freq):
    """Return the time of day grid that ClearSky fits for a frequency."""
    tod = pd.timedelta_range(start="0min", end="1D", freq=freq)[:-1]
    return [x.total_seconds() / 3600 for x in tod.to_pytimedelta()]


@pytest.mark.skipif(
    not run_test_for_class(ClearSky),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("freq", ["1min", "20min", "30s"])
def test_clearsky_time_of_day_equals_grid(freq):
    """Tests that the time of day of an index equals the fitted grid exactly."""
    from sktime.transformations.clear_sky import _time_of_day

    grid = _tod_grid(freq)
    idx = pd.date_range("2020-01-02", periods=len(grid), freq=freq)

    np.testing.assert_array_equal(_time_of_day(idx), grid)


@pytest.mark.skipif(
    not run_test_for_class(ClearSky),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("freq", ["20min", "30s"])
def test_clearsky_transform_finds_every_time_of_day(freq):
    """Tests that each point of a day is looked up at its own time of day.

    The fit always smooths over a grid of 366 days, which is slow at high
    frequencies, so the fitted surface is set by hand: a value that identifies
    the grid point, ``yday + tod``.
    """
    grid = _tod_grid(freq)
    cs_model = ClearSky()
    cs_model.freq = freq
    indx = pd.MultiIndex.from_product(
        [pd.RangeIndex(start=1, stop=367), grid], names=["yday", "tod"]
    )
    cs_model.clearskypower = pd.Series(
        indx.get_level_values("yday") + indx.get_level_values("tod"),
        index=indx,
        dtype="float64",
    )

    # 2020-01-02 is day of year 2
    idx = pd.date_range("2020-01-02", periods=len(grid), freq=freq)
    X = pd.Series(1.0, index=idx)
    csp = 2 + np.asarray(grid)

    np.testing.assert_allclose(cs_model._transform(X), 1 / csp, rtol=1e-12)
    np.testing.assert_allclose(cs_model._inverse_transform(X), csp, rtol=1e-12)
