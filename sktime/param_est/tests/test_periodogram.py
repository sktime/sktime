# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for peak selection in the seasonality periodogram."""

import numpy as np
import pytest

from sktime.param_est.seasonality import SeasonalityPeriodogram
from sktime.tests.test_switch import run_test_for_class

pytestmark = pytest.mark.skipif(
    not run_test_for_class(SeasonalityPeriodogram),
    reason="run test only if softdeps are present and incrementally (if requested)",
)


@pytest.mark.parametrize(
    "thresh, expected", [(0, [12, 8, 6]), (0.5, [12, 8, 6]), (1, [12, 8])]
)
def test_peak_order_and_brackets(monkeypatch, thresh, expected):
    """Retain positive finite peaks once, with stable ties and original neighbors."""
    periods = np.array([16, 12, 8, 6, 5, 4])
    power = np.array([0.0, 4.0, 4.0, 2.0, np.nan, np.inf])
    power.setflags(write=False)
    model = SeasonalityPeriodogram()
    monkeypatch.setattr(model, "periodogram", lambda *args: (periods, power))

    peaks = model.periodogram_peaks(np.arange(48), thresh=thresh)

    assert [x[0] for x in peaks] == expected
    assert peaks == [[12, 4.0, 8, 16], [8, 4.0, 6, 12], [6, 2.0, 5, 8]][: len(expected)]


@pytest.mark.parametrize("scale", [1.0, 1e-8])
@pytest.mark.parametrize("thresh", [0.0, 0.1, 1.0])
def test_periodic_signal(scale, thresh):
    """A percentage threshold gives the same dominant period in different units."""
    data = scale * np.sin(2 * np.pi * np.arange(96) / 12)
    model = SeasonalityPeriodogram(thresh=thresh).fit(data)
    assert model.sp_ == 12
    periods, power = model.periodogram(data)
    selected = model.sp_significant_
    assert len(selected) == len(np.unique(selected))
    assert set(selected) == set(periods[(power > 0) & (power >= thresh * power.max())])


@pytest.mark.parametrize(
    "data",
    [
        np.full(96, np.nan),
        np.where(np.arange(96) == 10, np.nan, np.arange(96)),
        np.full(96, 0.1),
        np.zeros(96),
        np.arange(2.0),
        np.arange(6.0),
    ],
    ids=["all-missing", "missing", "constant", "zero", "short", "empty-spectrum"],
)
def test_no_usable_peak(data):
    """An empty or undefined spectrum falls back to no significant period."""
    model = SeasonalityPeriodogram().fit(data)
    assert model.sp_ == 1
    assert model.sp_significant_ == []


@pytest.mark.parametrize("thresh", [-0.1, 1.1, np.nan, np.inf])
def test_invalid_threshold(thresh):
    """The threshold must be a finite fraction of peak power."""
    with pytest.raises(ValueError, match="thresh"):
        SeasonalityPeriodogram(thresh=thresh).fit(np.arange(96.0))
