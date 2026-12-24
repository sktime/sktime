"""Tests for vmdpy package - readme example."""

import pytest
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.tests.test_switch import run_test_module_changed


@pytest.mark.skipif(
    not run_test_module_changed("sktime.libs.vmdpy"),
    reason="skip test if module not changed",
)
def test_readme_example():
    """Tests the example from the README.md"""
    import numpy as np

    from sktime.libs.vmdpy import VMD

    # Sample one second at 1000 Hz
    T = 1000
    sampling_rate_hz = 1000
    t = np.arange(1, T + 1) / sampling_rate_hz

    # center frequencies of components
    f_1 = 2
    f_2 = 24
    f_3 = 288

    # modes
    v_1 = np.cos(2 * np.pi * f_1 * t)
    v_2 = 1 / 4 * (np.cos(2 * np.pi * f_2 * t))
    v_3 = 1 / 16 * (np.cos(2 * np.pi * f_3 * t))

    f = v_1 + v_2 + v_3 + 0.1 * np.random.randn(v_1.size)

    # some sample parameters for VMD
    alpha = 2000  # moderate bandwidth constraint
    tau = 0.0  # noise-tolerance (no strict fidelity enforcement)
    K = 3  # 3 modes
    DC = 0  # no DC part imposed
    init = 1  # initialize omegas uniformly
    tol = 1e-7

    # Run VMD
    u, u_hat, omega = VMD(f, alpha, tau, K, DC, init, tol)

    if not _check_soft_dependencies("matplotlib", severity="none"):
        return None

    import matplotlib.pyplot as plt

    # Visualize decomposed modes
    plt.figure()
    plt.subplot(2, 1, 1)
    plt.plot(f)
    plt.title("Original signal")
    plt.xlabel("time (s)")
    plt.subplot(2, 1, 2)
    plt.plot(u.T)
    plt.title("Decomposed modes")
    plt.xlabel("time (s)")
    plt.legend(["Mode %d" % m_i for m_i in range(u.shape[0])])
    plt.tight_layout()


@pytest.mark.skipif(
    not run_test_module_changed("sktime.libs.vmdpy"),
    reason="skip test if module not changed",
)
def test_center_frequency_in_hz():
    """Recover a known frequency from the last row of omega."""
    import numpy as np

    from sktime.libs.vmdpy import VMD

    sampling_rate_hz = 1024
    t = np.arange(2 * sampling_rate_hz) / sampling_rate_hz
    signal = np.cos(2 * np.pi * 64 * t)
    _, _, omega = VMD(signal, alpha=2000, tau=0, K=1, DC=0, init=1, tol=1e-7)

    np.testing.assert_allclose(omega[-1] * sampling_rate_hz, [64], atol=1)
