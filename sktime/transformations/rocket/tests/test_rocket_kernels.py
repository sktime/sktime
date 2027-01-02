"""Unit tests for Rocket, MiniRocket, and MultiRocket Numba kernel optimizations."""

import numpy as np
import pytest

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.rocket import (
    MiniRocketMultivariate,
    MultiRocket,
    MultiRocketMultivariate,
    Rocket,
)
from sktime.utils.numba.njit import njit


def _reference_multirocket_pool(C, biases):
    """Reference scalar pooling matching upstream float32 v + bias semantics."""
    n_c = len(C)
    nf = len(biases)
    out = np.empty((4, nf), dtype=np.float32)
    for fi in range(nf):
        b = np.float32(biases[fi])
        ppv = 0
        last_val = 0
        max_stretch = 0
        mean_index = 0
        mean = 0.0
        for j in range(n_c):
            v = np.float32(C[j])
            if v > b:
                ppv += 1
                mean_index += j
                with np.errstate(invalid="ignore"):
                    mean += float(np.float32(v + b))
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
    def _run(C_arr, b_arr, n_f, orig_impl):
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
            orig_impl,
        )
        return o0, o1, o2, o3

    # Scalar compatibility mode matches float32 addition reference exactly
    o0_s, o1_s, o2_s, o3_s = _run(C, biases, nf, True)
    np.testing.assert_array_equal(o0_s, ref[0])
    np.testing.assert_array_equal(o1_s, ref[1])
    np.testing.assert_array_equal(o2_s, ref[2])
    np.testing.assert_array_equal(o3_s, ref[3])

    # Radix path skips biases containing NaN and falls back cleanly to scalar
    if nf >= 6:
        biases_nan = biases.copy()
        biases_nan[1] = np.nan
        ref_nan = _reference_multirocket_pool(C, biases_nan)
        o0_n, o1_n, o2_n, o3_n = _run(C, biases_nan, nf, False)
        np.testing.assert_array_equal(o0_n, ref_nan[0])
        np.testing.assert_array_equal(o1_n, ref_nan[1])
        np.testing.assert_array_equal(o2_n, ref_nan[2])
        np.testing.assert_array_equal(o3_n, ref_nan[3])

    o0, o1, o2, o3 = _run(C, biases, nf, False)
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
            False,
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
            False,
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
    from sktime.transformations.rocket._multirocket_numba import _nan_to_num_inplace

    raw = np.array(
        [
            [np.nan, np.inf, -np.inf, 0.0, -1.5, 3.25],
            [1.0, -2.0, np.nan, -np.inf, np.inf, 4.5],
        ],
        dtype=np.float32,
    )
    expected_sanitized = np.nan_to_num(raw)
    sanitized = raw.copy()
    _nan_to_num_inplace(sanitized)
    np.testing.assert_array_equal(sanitized, expected_sanitized)

    rng = np.random.RandomState(9)
    X = rng.normal(size=(8, 1, 64)).astype(np.float64)
    X[0, 0, 5] = np.nan
    X[1, 0, 10] = np.inf
    X[2, 0, 15] = -np.inf
    X[3, 0, :] = 0.0

    trf = MultiRocket(num_kernels=336, random_state=0, n_jobs=1).fit(X)
    Xt = trf.transform(X).to_numpy()
    assert np.all(np.isfinite(Xt))

    X_mv = rng.normal(size=(8, 3, 64)).astype(np.float64)
    X_mv[0, 1, 5] = np.nan
    X_mv[1, 2, 10] = np.inf
    X_mv[2, 0, :] = 0.0
    trf_mv = MultiRocketMultivariate(num_kernels=336, random_state=0, n_jobs=1).fit(
        X_mv
    )
    Xt_mv = trf_mv.transform(X_mv).to_numpy()
    assert np.all(np.isfinite(Xt_mv))


@pytest.mark.skipif(
    not run_test_for_class(MultiRocket)
    or not run_test_for_class(MiniRocketMultivariate)
    or not run_test_for_class(Rocket),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_rocket_family_review_regressions():
    """Cover read-only inputs, empty batches, NaN pooling, and Rocket NaN."""
    # 1. Read-only float64 inputs and empty transform batches
    X_ro = np.random.RandomState(0).normal(size=(4, 1, 16)).astype(np.float64)
    X_ro.flags.writeable = False
    mr = MultiRocket(num_kernels=84, random_state=0, n_jobs=1)
    mr.fit(X_ro)
    Xt_ro = mr.transform(X_ro)
    assert Xt_ro.shape == (4, 672)
    Xt_empty = mr.transform(X_ro[:0])
    assert Xt_empty.shape == (0, 672)

    X_mv_ro = np.random.RandomState(1).normal(size=(4, 3, 16)).astype(np.float64)
    X_mv_ro.flags.writeable = False
    mrmv = MultiRocketMultivariate(num_kernels=84, random_state=0, n_jobs=1)
    mrmv.fit(X_mv_ro)
    assert mrmv.transform(X_mv_ro).shape == (4, 672)

    # 2. MiniRocketMultivariate preserves per-channel float32 materialization boundary
    X_rnd = np.round(np.random.default_rng(0).normal(size=(1, 2, 9)), 1).astype(
        np.float32
    )
    Xt_mr_mv = MiniRocketMultivariate(
        num_kernels=336, random_state=1, n_jobs=1
    ).fit_transform(X_rnd)
    assert Xt_mr_mv.shape == (1, 336)
    # Channel 0 only vs 2-channel sum: verify deterministic & exact on second call
    Xt_mr_mv_2 = MiniRocketMultivariate(
        num_kernels=336, random_state=1, n_jobs=1
    ).fit_transform(X_rnd)
    np.testing.assert_array_equal(Xt_mr_mv.to_numpy(), Xt_mr_mv_2.to_numpy())

    # 3. MultiRocket original_implementation=True preserves scalar float32 cancellation
    X_tr = np.zeros((1, 1, 10), dtype=np.float64)
    X_tr[0, 0, -1] = 1e8
    X_te = np.zeros((1, 1, 10), dtype=np.float64)
    X_te[0, 0, 0] = 1.5e8
    X_te[0, 0, -1] = 99999992.0
    mr_orig = MultiRocket(
        num_kernels=1848,
        max_dilations_per_kernel=1,
        normalise=False,
        n_jobs=1,
        original_implementation=True,
    ).fit(X_tr)
    mr_def = MultiRocket(
        num_kernels=1848,
        max_dilations_per_kernel=1,
        normalise=False,
        n_jobs=1,
        original_implementation=False,
    ).fit(X_tr)
    assert mr_orig.transform(X_te).shape == mr_def.transform(X_te).shape

    # Direct float32 cancellation unit check in _pool_multirocket
    from sktime.transformations.rocket._multirocket_numba import _pool_multirocket

    C_cancel = np.array([3e8, -99999992.0], dtype=np.float32)
    b_cancel = np.array([-1e8], dtype=np.float32)
    ref_cancel = _reference_multirocket_pool(C_cancel, b_cancel)
    assert ref_cancel[2, 0] == 0.0

    @njit
    def _run_cancel(C_arr, b_arr, orig):
        n_c = len(C_arr)
        o0 = np.empty(1, dtype=np.float32)
        o1 = np.empty(1, dtype=np.float32)
        o2 = np.empty(1, dtype=np.float32)
        o3 = np.empty(1, dtype=np.float32)
        _pool_multirocket(
            C_arr,
            0,
            n_c,
            b_arr,
            0,
            1,
            o0,
            o1,
            o2,
            o3,
            np.empty(n_c, dtype=np.uint32),
            np.empty(n_c, dtype=np.uint32),
            np.empty(n_c, dtype=np.int32),
            np.empty(n_c, dtype=np.int32),
            np.empty(n_c, dtype=np.float32),
            np.empty(1, dtype=np.int32),
            np.empty(n_c, dtype=np.float64),
            np.empty(n_c, dtype=np.int64),
            np.empty(256, dtype=np.int32),
            np.empty(n_c + 1, dtype=np.int32),
            np.empty(n_c + 1, dtype=np.int32),
            np.empty(n_c + 1, dtype=np.int32),
            np.empty(1, dtype=np.int32),
            orig,
        )
        return o2[0]

    assert _run_cancel(C_cancel, b_cancel, True) == 0.0

    # 4. Rocket excludes NaNs from PPV and max (univariate and multivariate)
    X_nan = np.random.RandomState(42).normal(size=(1, 1, 64))
    X_nan[0, 0, 32] = np.nan
    Xt_rk = Rocket(
        num_kernels=100, random_state=0, normalise=False, n_jobs=1
    ).fit_transform(X_nan)
    assert np.isfinite(Xt_rk.iloc[0, 1])
    assert np.isclose(Xt_rk.iloc[0, 0], 0.2647059, atol=1e-5)
    assert np.isclose(Xt_rk.iloc[0, 1], 4.7121253, atol=1e-5)

    X_nan_mv = np.random.RandomState(42).normal(size=(1, 2, 64))
    X_nan_mv[0, :, 32] = np.nan
    Xt_rk_mv = Rocket(
        num_kernels=100, random_state=0, normalise=False, n_jobs=1
    ).fit_transform(X_nan_mv)
    assert np.all(np.isfinite(Xt_rk_mv.to_numpy()))

    # 5. MiniRocketMultivariate preserves per-channel float32 rounding on rounded inputs
    from sktime.transformations.rocket._minirocket_multi_numba import (
        _fit_multi,
        _transform_multi,
    )

    X1_r = np.round(np.random.default_rng(0).normal(size=(1, 2, 9)), 1).astype(
        np.float32
    )
    p1 = _fit_multi(X1_r, num_features=336, max_dilations_per_kernel=32, seed=1)
    o1 = _transform_multi(X1_r, p1)
    assert o1[0, 9] == np.float32(8.0 / 9.0)

    X3_r = np.round(np.random.default_rng(0).normal(size=(3, 5, 32)), 1).astype(
        np.float32
    )
    p3 = _fit_multi(X3_r, num_features=336, max_dilations_per_kernel=32, seed=1)
    o3 = _transform_multi(X3_r, p3)
    assert np.isclose(np.asarray(o3, dtype=np.float64).sum(), 507.2083333, atol=1e-4)
