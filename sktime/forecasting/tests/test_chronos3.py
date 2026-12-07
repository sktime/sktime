"""Tests for Chronos3Forecaster."""

import pytest

from sktime.forecasting.chronos3 import Chronos3Forecaster
from sktime.tests.test_switch import run_test_for_class


# Golden output tests against chronos.Chronos3Pipeline (see #10672) will be added
# here once the implementation is in. Generic checks run through check_estimator.
@pytest.mark.skipif(
    not run_test_for_class(Chronos3Forecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.skip(reason="golden output tests are added with the implementation")
def test_chronos3_golden_output_placeholder():
    """Placeholder for golden output tests against upstream."""
