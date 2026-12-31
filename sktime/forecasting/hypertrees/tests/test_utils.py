"""Tests for Hyper-Trees forecaster utilities."""

import warnings

import pandas as pd
import pytest

from sktime.forecasting.hypertrees._utils import _get_frequency


@pytest.mark.parametrize("freq", ["M", "Q", "Q-DEC", "D"])
def test_get_frequency_period_index_does_not_warn(freq):
    """Frequencies from a PeriodIndex work with date_range without warnings."""
    index = pd.period_range("2000-01-01", periods=5, freq=freq)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        freq_out = _get_frequency(index)
        dates = pd.date_range("2000-01-01", periods=3, freq=freq_out)
    assert len(dates) == 3
