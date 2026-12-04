"""Regression tests for the memory used by VMD."""

import tracemalloc

import numpy as np
import pytest

from sktime.libs.vmdpy import VMD
from sktime.tests.test_switch import run_test_module_changed


@pytest.mark.skipif(
    not run_test_module_changed("sktime.libs.vmdpy"),
    reason="skip test if module not changed",
)
@pytest.mark.parametrize("shape", [(1024,), (32, 32)])
def test_vmd_memory_does_not_include_full_spectral_history(shape):
    """Decompose a signal without storing spectra for all 500 iterations."""
    if tracemalloc.is_tracing():
        pytest.skip("test requires its own allocation trace")

    signal = np.ones(shape)
    tracemalloc.start()
    try:
        modes, spectra, _ = VMD(signal, 2000, 0.0, 3, True, 1, 1e-5)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 8 * 1024**2
    assert spectra.shape == (signal.size, 3)
    np.testing.assert_allclose(modes.sum(axis=0), 1.0)
