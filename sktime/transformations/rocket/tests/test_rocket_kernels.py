"""Unit tests for Rocket, MiniRocket, and MultiRocket Numba kernel optimizations."""

import numpy as np
import pytest

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.rocket import (
    MultiRocket,
    MultiRocketMultivariate,
    Rocket,
)
from sktime.utils.numba.njit import njit


def _reference_multirocket_pool(C, biases):
    """Reference scalar pooling matching upstream MultiRocket semantics."""
    n_c = len(C)
    nf = len(biases)
    out = np.empty((4, nf), dtype=np.float32)
    for fi in range(nf):
        b = biases[fi]
        ppv = 0
        last_val = 0
        max_stretch = 0
        mean_index = 0
        mean = 0.0
        for j in range(n_c):
            v = float(C[j])
            if v > b:
                ppv += 1
                mean_index += j
                mean += v + float(b)
            elif v < b:
                stretch = j - last_val
                if stretch > max_stretch:
                    max_stretch = stretch
                last_val = j
        stretch = n_c - 1 - last_val
        if stretch > max_stretch:
            max_stretch = stretch
        out[0, fi] = np.float32(ppv / n_c)
        out[1, fi] = np.float32(max_stretch)
        out[2, fi] = np.float32(mean / ppv if ppv > 0 else 0.0)
        out[3, fi] = np.float32(mean_index / ppv if ppv > 0 else -1.0)
    return out


@pytest.mark.skipif(
    not run_test_for_class(MultiRocket),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "C",
    [
        np.random.RandomState(0).normal(size=500).astype(np.float32),
        np.zeros(500, dtype=np.float32),
        (-np.random.RandomState(1).uniform(0.1, 50.0, size=500)).astype(np.float32),
        np.random.RandomState(2).uniform(0.1, 50.0, size=500).astype(np.float32),
        np.random.RandomState(3).randint(-3, 4, size=500).astype(np.float32),
        np.array([1.0], dtype=np.float32),
        np.array([1.0, 2.0], dtype=np.float32),
        np.random.RandomState(4).normal(size=9).astype(np.float32),
        np.random.RandomState(5).normal(size=2000).astype(np.float32),
    ],
)
@pytest.mark.parametrize("nf", [4, 28])
def test_pool_multirocket_radix_dll_matches_reference(C, nf):
    """Both direct and radix+backward-DLL pooling paths match scalar reference."""
    from sktime.transformations.rocket._multirocket_numba import _pool_multirocket

    biases = np.quantile(C, np.linspace(0.01, 0.99, nf)).astype(np.float32)
    if nf >= 6:
        biases[2] = biases[0]
        biases[4] = np.float32(0.0)
        biases[5] = C[0]
    else:
        biases[0] = biases[-1]

    ref = _reference_multirocket_pool(C, biases)

    @njit
    def _run(C_arr, b_arr, n_f):
        n_c = len(C_arr)
        o0 = np.empty(n_f, dtype=np.float32)
        o1 = np.empty(n_f, dtype=np.float32)
        o2 = np.empty(n_f, dtype=np.float32)
        o3 = np.empty(n_f, dtype=np.float32)
        _pool_multirocket(
            C_arr,
            0,
            n_c,
            b_arr,
            0,
            n_f,
            o0,
            o1,
            o2,
            o3,
            np.empty(n_c, dtype=np.uint32),
            np.empty(n_c, dtype=np.uint32),
            np.empty(n_c, dtype=np.int32),
            np.empty(n_c, dtype=np.int32),
            np.empty(n_c, dtype=np.float32),
            np.empty(n_f, dtype=np.int32),
            np.empty(n_c, dtype=np.float64),
            np.empty(n_c, dtype=np.int64),
            np.empty(256, dtype=np.int32),
            np.empty(n_c + 1, dtype=np.int32),
            np.empty(n_c + 1, dtype=np.int32),
            np.empty(n_c + 1, dtype=np.int32),
            np.empty(n_f, dtype=np.int32),
        )
        return o0, o1, o2, o3

    o0, o1, o2, o3 = _run(C, biases, nf)
    np.testing.assert_array_equal(o0, ref[0])
    np.testing.assert_array_equal(o1, ref[1])
    np.testing.assert_allclose(o2, ref[2], rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(o3, ref[3])


@pytest.mark.skipif(
    not run_test_for_class(MultiRocket),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("nf", [5, 24])
def test_pool_multirocket_nan_and_inf_handling(nf):
    """NaNs in C are excluded from both < b and > b; infinities sort cleanly."""
    from sktime.transformations.rocket._multirocket_numba import _pool_multirocket

    C = np.array(
        [np.nan, -np.inf, -1.0, -0.0, 0.0, 1.0, np.inf, np.nan, -2.0, 2.0],
        dtype=np.float32,
    )
    base_biases = np.array([-np.inf, -1.5, 0.0, 1.5, np.inf], dtype=np.float32)
    biases = np.resize(base_biases, nf).astype(np.float32)
    ref = _reference_multirocket_pool(C, biases)

    @njit
    def _run(C_arr, b_arr):
        n_c = len(C_arr)
        n_f = len(b_arr)
        o0 = np.empty(n_f, dtype=np.float32)
        o1 = np.empty(n_f, dtype=np.float32)
        o2 = np.empty(n_f, dtype=np.float32)
        o3 = np.empty(n_f, dtype=np.float32)
        _pool_multirocket(
            C_arr,
            0,
            n_c,
            b_arr,
            0,
            n_f,
            o0,
            o1,
            o2,
            o3,
            np.empty(n_c, dtype=np.uint32),
            np.empty(n_c, dtype=np.uint32),
            np.empty(n_c, dtype=np.int32),
            np.empty(n_c, dtype=np.int32),
            np.empty(n_c, dtype=np.float32),
            np.empty(n_f, dtype=np.int32),
            np.empty(n_c, dtype=np.float64),
            np.empty(n_c, dtype=np.int64),
            np.empty(256, dtype=np.int32),
            np.empty(n_c + 1, dtype=np.int32),
            np.empty(n_c + 1, dtype=np.int32),
            np.empty(n_c + 1, dtype=np.int32),
            np.empty(n_f, dtype=np.int32),
        )
        return o0, o1, o2, o3

    o0, o1, o2, o3 = _run(C, biases)
    np.testing.assert_array_equal(o0, ref[0])
    np.testing.assert_array_equal(o1, ref[1])
    np.testing.assert_allclose(o2, ref[2], rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(o3, ref[3])


@pytest.mark.skipif(
    not run_test_for_class(MultiRocket),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("nf", [5, 24])
def test_pool_multirocket_inf_and_neg_zero_radix_path(nf):
    """Finite slice with -inf, +inf, and -0.0 matches reference on radix+DLL path."""
    from sktime.transformations.rocket._multirocket_numba import _pool_multirocket

    C = np.array(
        [-np.inf, -2.0, -1.0, -0.0, 0.0, 1.0, 2.0, np.inf, -np.inf, np.inf],
        dtype=np.float32,
    )
    biases = np.array([-np.inf, -1.5, 0.0, 1.5, np.inf], dtype=np.float32)
    biases = np.resize(biases, nf).astype(np.float32)
    ref = _reference_multirocket_pool(C, biases)

    @njit
    def _run(C_arr, b_arr):
        n_c = len(C_arr)
        n_f = len(b_arr)
        o0 = np.empty(n_f, dtype=np.float32)
        o1 = np.empty(n_f, dtype=np.float32)
        o2 = np.empty(n_f, dtype=np.float32)
        o3 = np.empty(n_f, dtype=np.float32)
        _pool_multirocket(
            C_arr,
            0,
            n_c,
            b_arr,
            0,
            n_f,
            o0,
            o1,
            o2,
            o3,
            np.empty(n_c, dtype=np.uint32),
            np.empty(n_c, dtype=np.uint32),
            np.empty(n_c, dtype=np.int32),
            np.empty(n_c, dtype=np.int32),
            np.empty(n_c, dtype=np.float32),
            np.empty(n_f, dtype=np.int32),
            np.empty(n_c, dtype=np.float64),
            np.empty(n_c, dtype=np.int64),
            np.empty(256, dtype=np.int32),
            np.empty(n_c + 1, dtype=np.int32),
            np.empty(n_c + 1, dtype=np.int32),
            np.empty(n_c + 1, dtype=np.int32),
            np.empty(n_f, dtype=np.int32),
        )
        return o0, o1, o2, o3

    o0, o1, o2, o3 = _run(C, biases)
    np.testing.assert_array_equal(o0, ref[0])
    np.testing.assert_array_equal(o1, ref[1])
    np.testing.assert_array_equal(o2, ref[2])
    np.testing.assert_array_equal(o3, ref[3])


@pytest.mark.skipif(
    not run_test_for_class(Rocket),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_rocket_univariate_and_multivariate_edge_cases():
    """Rocket padded SIMD kernels handle zero padding, negative max, constants."""
    rng = np.random.RandomState(123)
    X_uni = rng.normal(size=(12, 1, 64)).astype(np.float64)
    X_uni[0, 0, :] = 0.0
    X_uni[1, 0, :] = -5.0
    X_mv = rng.normal(size=(12, 5, 64)).astype(np.float64)
    X_mv[2, :, :] = -3.0

    for X in (X_uni, X_mv):
        trf = Rocket(num_kernels=200, random_state=0, n_jobs=1).fit(X)
        Xt = trf.transform(X).to_numpy()
        assert Xt.shape == (12, 400)
        assert np.all(np.isfinite(Xt))
        # Constant series must produce finite, deterministic features across calls
        Xt2 = trf.transform(X).to_numpy()
        np.testing.assert_array_equal(Xt, Xt2)


@pytest.mark.skipif(
    not run_test_for_class(MultiRocketMultivariate),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_multirocket_nonfinite_sanitization():
    """Parallel _nan_to_num_inplace matches np.nan_to_num on MultiRocket outputs."""
    rng = np.random.RandomState(9)
    X = rng.normal(size=(8, 1, 64)).astype(np.float64)
    X[0, 0, 5] = np.nan
    X[1, 0, 10] = np.inf
    X[2, 0, 15] = -np.inf
    X[3, 0, :] = 0.0

    trf = MultiRocket(num_kernels=336, random_state=0, n_jobs=1).fit(X)
    Xt = trf.transform(X).to_numpy()
    assert np.all(np.isfinite(Xt))
    np.testing.assert_array_equal(Xt, np.nan_to_num(Xt))

    X_mv = rng.normal(size=(8, 3, 64)).astype(np.float64)
    X_mv[0, 1, 5] = np.nan
    X_mv[1, 2, 10] = np.inf
    X_mv[2, 0, :] = 0.0
    trf_mv = MultiRocketMultivariate(num_kernels=336, random_state=0, n_jobs=1).fit(
        X_mv
    )
    Xt_mv = trf_mv.transform(X_mv).to_numpy()
    assert np.all(np.isfinite(Xt_mv))
    np.testing.assert_array_equal(Xt_mv, np.nan_to_num(Xt_mv))
