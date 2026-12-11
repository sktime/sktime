# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

"""Tests for KumoForecaster."""

import pytest

from sktime.forecasting.kumo import KumoForecaster
from sktime.tests.test_switch import run_test_for_class


# Unit and golden parity tests against upstream NVIDIA/Kumo-TS will be added
# here once the implementation is in. Generic checks run through check_estimator.
@pytest.mark.skipif(
    not run_test_for_class(KumoForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.skip(reason="golden output tests are added with the implementation")
def test_kumo_golden_output_placeholder():
    """Placeholder for golden output tests against upstream."""
