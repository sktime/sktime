# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for financial market holiday indicators."""

import pandas as pd
import pytest

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.holiday.financial_holidays import (
    FinancialHolidaysTransformer,
)


@pytest.mark.skipif(
    not run_test_for_class(FinancialHolidaysTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "index",
    [
        pd.date_range("2024-07-03", periods=3, tz="America/New_York", name="date"),
        pd.period_range("2024-07-03", periods=3, freq="D", name="date"),
    ],
)
def test_financial_holidays_preserve_index(index):
    """Holiday flags should align with the original dates when joined to prices."""
    prices = pd.Series([100, 100, 101], index=index, name="price")
    flags = FinancialHolidaysTransformer("XNYS").fit_transform(prices)
    expected = pd.Series([False, True, False], index=index, name="XNYS_holidays")
    pd.testing.assert_series_equal(flags, expected)
