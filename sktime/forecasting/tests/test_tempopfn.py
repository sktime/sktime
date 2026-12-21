# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

"""Tests for TempoPFNForecaster."""

import numpy as np
import pytest

from sktime.datasets import load_airline
from sktime.forecasting.tempopfn import TempoPFNForecaster
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(TempoPFNForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_tempopfn_non_contiguous_fh():
    """Non-contiguous fh selects the same steps as the contiguous forecast."""
    forecaster = TempoPFNForecaster(model_path=None).fit(load_airline())
    full = forecaster.predict(fh=[1, 2, 3, 4, 5])
    sliced = forecaster.predict(fh=[2, 5])
    np.testing.assert_array_equal(sliced.to_numpy(), full.iloc[[1, 4]].to_numpy())
    assert sliced.index.equals(full.index[[1, 4]])


# Golden output tests against upstream TempoPFN (see #10672) will be added
# here once the implementation is in. Generic checks run through check_estimator.
@pytest.mark.skipif(
    not run_test_for_class(TempoPFNForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.skip(reason="golden output tests are added with the implementation")
def test_tempopfn_golden_output_placeholder():
    """Placeholder for golden output tests against upstream."""
