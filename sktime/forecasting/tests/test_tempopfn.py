# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

"""Tests for TempoPFNForecaster."""

import pytest

from sktime.forecasting.tempopfn import TempoPFNForecaster
from sktime.tests.test_switch import run_test_for_class


# Golden output tests against upstream TempoPFN (see #10672) will be added
# here once the implementation is in. Generic checks run through check_estimator.
@pytest.mark.skipif(
    not run_test_for_class(TempoPFNForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.skip(reason="golden output tests are added with the implementation")
def test_tempopfn_golden_output_placeholder():
    """Placeholder for golden output tests against upstream."""
