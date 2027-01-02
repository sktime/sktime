"""Tests for the signature kernel module and SeqKernelizer."""

__author__ = ["Technetiumly"]

from functools import partial
from itertools import product
from math import factorial, prod

import numpy as np
import pytest

from sktime.dists_kernels.signature_kernel import (
    SeqKernelizer,
    SignatureKernel,
    cumsum_shift_mult,
    k_euclid,
    k_gauss,
    sqize_kernel,
    sqize_kernel_ho,
    time_series_reshaper,
)

X_UNIVARIATE = np.array([[0.0, 1.0, 2.0, 3.0], [3.0, 2.0, 1.0, 0.0]])
X_NONCONSTANT = np.array([[0.0, 1.0, 3.0, 6.0], [0.0, 2.0, 5.0, 9.0]])
Y_NONCONSTANT = np.array([[0.0, 1.0, 2.0, 4.0], [1.0, 1.0, 2.0, 5.0]])


def _expand_multiplicities(counts):
    """Expand run-length multiplicities to a list of increment indices."""
    indices = []
    for index, count in enumerate(counts):
        indices.extend([index] * count)
    return indices


def _higher_order_reference(K, level, order, theta=1.0, normalize=False):
    """Brute-force evaluation of the higher-order sequential kernel definition."""
    K = np.asarray(K, dtype=float)
    n_rows, n_cols = K.shape
    base = 1.0 / (1.0 + theta) if normalize else 1.0
    if n_rows == 0 or n_cols == 0:
        return base

    normfac = K.size

    def level_weight(degree):
        if normalize:
            return (theta / normfac) ** degree / (1.0 + theta) ** min(degree + 1, level)
        return theta**degree

    result = base
    alphas = [
        counts
        for counts in product(range(order + 1), repeat=n_rows)
        if 1 <= sum(counts) <= level
    ]
    betas = [
        counts
        for counts in product(range(order + 1), repeat=n_cols)
        if 1 <= sum(counts) <= level
    ]
    for alpha in alphas:
        ix = _expand_multiplicities(alpha)
        weight_x = prod(factorial(count) for count in alpha)
        for beta in betas:
            if sum(beta) != len(ix):
                continue
            jy = _expand_multiplicities(beta)
            weight_y = prod(factorial(count) for count in beta)
            kernel_product = 1.0
            for i, j in zip(ix, jy):
                kernel_product *= K[i, j]
            result += level_weight(len(ix)) * kernel_product / (weight_x * weight_y)
    return result


def _pairwise_increment_kernel(X_diff):
    """Compute pairwise increment kernel matrix between series in a 3D array."""
    n_instances = X_diff.shape[0]
    return np.array(
        [
            [np.outer(X_diff[a, 0, :], X_diff[b, 0, :]) for b in range(n_instances)]
            for a in range(n_instances)
        ]
    )


def test_time_series_reshaper_flattened_series():
    """Reshaping valid flattened series works with integer dimensions."""
    X_3d = time_series_reshaper(
        X_UNIVARIATE, numfeatures=1, subsample=1, differences=False
    )
    assert X_3d.shape == (2, 1, 4)
    np.testing.assert_allclose(X_3d, X_UNIVARIATE.reshape(2, 1, 4))

    X_diff = time_series_reshaper(
        X_UNIVARIATE, numfeatures=1, subsample=1, differences=True
    )
    assert X_diff.shape == (2, 1, 3)
    np.testing.assert_allclose(X_diff[:, 0, :], [[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]])


def test_time_series_reshaper_multivariate_subsample():
    """Reshaping handles multiple features and temporal subsampling."""
    X_flat = np.arange(24, dtype=float).reshape(2, 12)
    X_3d = time_series_reshaper(X_flat, numfeatures=3, subsample=2, differences=False)
    expected = X_flat.reshape(2, 3, 4)[:, :, ::2]
    assert X_3d.shape == (2, 3, 2)
    np.testing.assert_allclose(X_3d, expected)


def test_seqkernelizer_fit_transform_flattened_series():
    """SeqKernelizer.fit_transform works on valid flattened time series."""
    model = SeqKernelizer(numfeatures=1, subsample=1)
    K = model.fit_transform(X_UNIVARIATE)
    expected = np.array([[19.0, 1.0], [1.0, 19.0]])
    assert K.shape == (2, 2)
    np.testing.assert_allclose(K, expected)
    np.testing.assert_allclose(model.transform(X_UNIVARIATE), expected)


def test_seqkernelizer_matches_signature_kernel():
    """SeqKernelizer output matches SignatureKernel for shared parameters."""
    X_diff = time_series_reshaper(
        X_UNIVARIATE, numfeatures=1, subsample=1, differences=True
    )
    for params in (
        {"level": 3, "degree": 1},
        {"level": 2, "degree": 2},
        {"level": 2, "degree": 2, "theta": 0.5, "normalize": True},
        {"level": 2, "degree": 1, "theta": 0.5, "normalize": True},
    ):
        expected = SignatureKernel(**params).transform(X_diff)
        actual = SeqKernelizer(numfeatures=1, subsample=1, **params).fit_transform(
            X_UNIVARIATE
        )
        np.testing.assert_allclose(actual, expected)


def test_seqkernelizer_uses_updated_params():
    """SeqKernelizer reads parameters updated via set_params."""
    model = SeqKernelizer(numfeatures=1, subsample=1)
    model.set_params(level=3)
    actual = model.fit_transform(X_UNIVARIATE)
    expected = SeqKernelizer(numfeatures=1, subsample=1, level=3).fit_transform(
        X_UNIVARIATE
    )
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(actual, [[20.0, 0.0], [0.0, 20.0]])


def test_cumsum_shift_mult_scalar_dims():
    """cumsum_shift_mult accepts a scalar dimension argument."""
    array = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    actual = cumsum_shift_mult(array, 1)
    expected = cumsum_shift_mult(array, [1])
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(actual, [[0.0, 1.0, 3.0], [0.0, 4.0, 9.0]])


def test_cumsum_shift_mult_empty_axis():
    """cumsum_shift_mult handles arrays with an empty axis."""
    array = np.zeros((1, 0, 1))
    actual = cumsum_shift_mult(array, 1)
    assert actual.shape == array.shape
    np.testing.assert_allclose(actual, array)


def test_sqize_kernel_ho_matches_reference():
    """Higher-order kernel matches brute-force reference and symmetry."""
    K = np.array([[0.5, -1.0, 2.0], [1.5, 0.3, -0.7]])
    for level in (1, 2, 3):
        for order in (1, 2):
            for theta in (1.0, 0.5):
                for normalize in (False, True):
                    actual = sqize_kernel_ho(
                        K, level, order, theta=theta, normalize=normalize
                    )
                    expected = _higher_order_reference(
                        K, level, order, theta=theta, normalize=normalize
                    )
                    np.testing.assert_allclose(actual, expected)
                    transposed = sqize_kernel_ho(
                        K.T, level, order, theta=theta, normalize=normalize
                    )
                    np.testing.assert_allclose(actual, transposed)


def test_sqize_kernel_ho_d1_matches_sqize_kernel():
    """Order-1 higher-order kernel is consistent with sqize_kernel."""
    K = np.array([[0.5, -1.0, 2.0], [1.5, 0.3, -0.7]])
    for level in (1, 2, 3):
        for theta in (0.5, 1.0, 2.0):
            np.testing.assert_allclose(
                sqize_kernel_ho(K, level, D=1, theta=theta),
                sqize_kernel(K, level, theta=theta),
            )
            np.testing.assert_allclose(
                sqize_kernel_ho(K, level, D=1, theta=theta, normalize=True),
                sqize_kernel(K, level, theta=theta, normalize=True),
            )


def test_sqize_kernel_ho_level_one_independent_of_order():
    """Level 1 includes the top level and does not depend on degree."""
    K = np.ones((3, 3))
    np.testing.assert_allclose(
        sqize_kernel_ho(K, L=1, D=2), sqize_kernel_ho(K, L=1, D=1)
    )
    np.testing.assert_allclose(sqize_kernel_ho(K, L=1, D=2), 10.0)

    X_diff = time_series_reshaper(
        X_UNIVARIATE, numfeatures=1, subsample=1, differences=True
    )
    degree_one = SignatureKernel(level=1, degree=1).transform(X_diff)
    degree_two = SignatureKernel(level=1, degree=2).transform(X_diff)
    np.testing.assert_allclose(degree_two, degree_one)


def test_sqize_kernel_ho_applies_theta_and_normalize():
    """theta and normalize affect higher-order kernel values."""
    K = np.array([[0.5, -1.0, 2.0], [1.5, 0.3, -0.7]])
    base = sqize_kernel_ho(K, L=2, D=2)
    weighted = sqize_kernel_ho(K, L=2, D=2, theta=0.5)
    normalized = sqize_kernel_ho(K, L=2, D=2, normalize=True)
    weighted_normalized = sqize_kernel_ho(K, L=2, D=2, theta=0.5, normalize=True)
    assert not np.allclose(base, weighted)
    assert not np.allclose(base, normalized)
    assert not np.allclose(weighted, weighted_normalized)


def test_higher_order_kernel_symmetry_and_reference():
    """Higher-order kernels at level>=4 are symmetric and match reference."""
    X_diff = time_series_reshaper(
        X_NONCONSTANT, numfeatures=1, subsample=1, differences=True
    )
    Y_diff = time_series_reshaper(
        Y_NONCONSTANT, numfeatures=1, subsample=1, differences=True
    )
    order = 2
    level = 4
    theta = 0.75

    expected = np.array(
        [
            [
                _higher_order_reference(K_pair, level, order, theta=theta)
                for K_pair in row
            ]
            for row in _pairwise_increment_kernel(X_diff)
        ]
    )
    np.testing.assert_allclose(expected, expected.T)

    actual_seq = SeqKernelizer(
        numfeatures=1,
        subsample=1,
        level=level,
        degree=order,
        theta=theta,
    ).fit_transform(X_NONCONSTANT)
    np.testing.assert_allclose(actual_seq, expected)
    np.testing.assert_allclose(actual_seq, actual_seq.T)

    actual_sig = SignatureKernel(level=level, degree=order, theta=theta).transform(
        X_diff
    )
    np.testing.assert_allclose(actual_sig, expected)

    expected_xy = np.array(
        [
            [
                _higher_order_reference(K_pair, level, order, theta=theta)
                for K_pair in row
            ]
            for row in _pairwise_increment_kernel(
                np.concatenate([X_diff, Y_diff], axis=0)
            )[:2, 2:]
        ]
    )
    actual_xy = SignatureKernel(level=level, degree=order, theta=theta).transform(
        X_diff, Y_diff
    )
    np.testing.assert_allclose(actual_xy, expected_xy)
    np.testing.assert_allclose(
        actual_xy,
        SignatureKernel(level=level, degree=order, theta=theta)
        .transform(Y_diff, X_diff)
        .T,
    )

    model = SeqKernelizer(
        numfeatures=1,
        subsample=1,
        level=level,
        degree=order,
        theta=theta,
    ).fit(X_NONCONSTANT)
    np.testing.assert_allclose(model.transform(Y_NONCONSTANT), expected_xy.T)


def test_seqkernelizer_lowrank_empty_time_axis():
    """Low-rank path handles zero increments from short series."""
    X_one = np.array([[0.0, 1.0, 2.0, 3.0]])
    for lowrank in (False, True):
        K_one = SeqKernelizer(numfeatures=1, lowrank=lowrank).fit_transform(X_one)
        assert K_one.shape == (1, 1)
        np.testing.assert_allclose(K_one, [[1.0]])

        K_two = SeqKernelizer(numfeatures=1, lowrank=lowrank).fit_transform(
            X_UNIVARIATE
        )
        np.testing.assert_allclose(K_two, np.ones((2, 2)))


def test_theta_unnormalized_level_one_degree_paths():
    """Unnormalized theta semantics coincide for degree one and higher order."""
    K = np.array([[1.0]])
    np.testing.assert_allclose(sqize_kernel(K, L=1, theta=0.5), 1.5)
    np.testing.assert_allclose(sqize_kernel_ho(K, L=1, D=1, theta=0.5), 1.5)

    X = np.array([[0.0, 1.0]])
    degree_one = SeqKernelizer(
        numfeatures=1, subsample=1, level=1, degree=1, theta=0.5
    ).fit_transform(X)
    degree_two = SeqKernelizer(
        numfeatures=1, subsample=1, level=1, degree=2, theta=0.5
    ).fit_transform(X)
    np.testing.assert_allclose(degree_one, [[1.5]])
    np.testing.assert_allclose(degree_two, degree_one)

    X_diff = np.array([[[1.0]]])
    sig_one = SignatureKernel(level=1, degree=1, theta=0.5).transform(X_diff)
    sig_two = SignatureKernel(level=1, degree=2, theta=0.5).transform(X_diff)
    np.testing.assert_allclose(sig_one, [[1.5]])
    np.testing.assert_allclose(sig_two, sig_one)


def test_seqkernelizer_lowrank_matches_full():
    """Low-rank path without rank cap matches the full sequential kernel."""
    X = X_NONCONSTANT
    for level in (1, 2, 3):
        for theta in (1.0, 0.5):
            for normalize in (False, True):
                params = {
                    "numfeatures": 1,
                    "subsample": 1,
                    "level": level,
                    "theta": theta,
                    "normalize": normalize,
                }
                full = SeqKernelizer(lowrank=False, **params).fit_transform(X)
                fast = SeqKernelizer(lowrank=True, **params).fit_transform(X)
                np.testing.assert_allclose(fast, full)

    X_diff = time_series_reshaper(
        X_NONCONSTANT, numfeatures=1, subsample=1, differences=True
    )
    Y_diff = time_series_reshaper(
        Y_NONCONSTANT, numfeatures=1, subsample=1, differences=True
    )
    for level in (1, 2, 3):
        for normalize in (False, True):
            params = {
                "level": level,
                "theta": 0.5,
                "normalize": normalize,
            }
            full = SignatureKernel(lowrank=False, **params).transform(X_diff, Y_diff)
            fast = SignatureKernel(lowrank=True, **params).transform(X_diff, Y_diff)
            np.testing.assert_allclose(fast, full)


def test_seqkernelizer_lowrank_batch_and_normalized_constant():
    """Low-rank normalization is batch-independent and keeps constant weight."""
    X = np.array([[0.0, 1.0, 2.0, 3.0]])
    model = SeqKernelizer(
        numfeatures=1,
        subsample=1,
        level=1,
        lowrank=True,
        normalize=True,
    ).fit(X)
    single = model.transform(X)
    batched = model.transform(np.repeat(X, 2, axis=0))
    np.testing.assert_allclose(single, [[1.0]])
    np.testing.assert_allclose(batched, [[1.0], [1.0]])

    X_zero = np.array([[0.0, 0.0]])
    for lowrank in (False, True):
        K_zero = SeqKernelizer(
            numfeatures=1,
            subsample=1,
            level=2,
            lowrank=lowrank,
            normalize=True,
        ).fit_transform(X_zero)
        np.testing.assert_allclose(K_zero, [[0.5]])


def test_seqkernelizer_lowrank_rankbound_shared_coordinates():
    """Capped low-rank path shares feature coordinates across operands."""
    X = np.array(
        [
            [0.0, 1.0, 2.0, 0.0, 2.0, 4.0],
            [0.0, 3.0, 6.0, 0.0, 4.0, 8.0],
        ]
    )
    params = {
        "numfeatures": 2,
        "subsample": 1,
        "level": 1,
        "lowrank": True,
        "rankbound": 1,
    }
    np.random.seed(0)
    K_seed_0 = SeqKernelizer(**params).fit_transform(X)
    np.random.seed(1)
    K_seed_1 = SeqKernelizer(**params).fit_transform(X)
    np.testing.assert_allclose(K_seed_0, K_seed_1)
    np.testing.assert_allclose(K_seed_0, K_seed_0.T)

    X_diff = time_series_reshaper(
        X_NONCONSTANT, numfeatures=1, subsample=1, differences=True
    )
    Y_diff = time_series_reshaper(
        Y_NONCONSTANT, numfeatures=1, subsample=1, differences=True
    )
    sig_params = {
        "level": 2,
        "lowrank": True,
        "rankbound": 1,
        "normalize": True,
    }
    self_kernel = SignatureKernel(**sig_params).transform(X_diff)
    np.testing.assert_allclose(self_kernel, self_kernel.T)
    forward = SignatureKernel(**sig_params).transform(X_diff, Y_diff)
    backward = SignatureKernel(**sig_params).transform(Y_diff, X_diff)
    np.testing.assert_allclose(forward, backward.T)

    model_x = SeqKernelizer(
        numfeatures=1,
        subsample=1,
        level=2,
        lowrank=True,
        rankbound=1,
        normalize=True,
    ).fit(X_NONCONSTANT)
    model_y = SeqKernelizer(
        numfeatures=1,
        subsample=1,
        level=2,
        lowrank=True,
        rankbound=1,
        normalize=True,
    ).fit(Y_NONCONSTANT)
    np.testing.assert_allclose(
        model_x.transform(Y_NONCONSTANT),
        model_y.transform(X_NONCONSTANT).T,
    )


def test_sqize_kernel_normalized_empty_increments():
    """Normalized kernel with zero increments returns 1 / (1 + theta)."""
    np.testing.assert_allclose(
        sqize_kernel(np.zeros((0, 0)), L=2, theta=0.5, normalize=True), 2.0 / 3.0
    )
    np.testing.assert_allclose(
        sqize_kernel(np.zeros((0, 3)), L=3, theta=1.0, normalize=True), 0.5
    )

    X = np.array([[0.0, 1.0, 2.0, 3.0]])
    for kwargs in (
        {"level": 2, "degree": 1},
        {"level": 2, "degree": 2},
        {"level": 2, "degree": 1, "lowrank": True},
        {"level": 2, "degree": 1, "theta": 0.5},
    ):
        expected = 1.0 / (1.0 + kwargs.get("theta", 1.0))
        actual = SeqKernelizer(numfeatures=1, normalize=True, **kwargs).fit_transform(X)
        np.testing.assert_allclose(actual, [[expected]])


def test_lowrank_preserves_linear_kernel_scale():
    """Low-rank path applies the configured linear kernel scale."""
    X = np.array([[0.0, 1.0, 2.0, 3.0]])
    for kwargs in (
        {"level": 1, "scale": 4},
        {"level": 2, "scale": 4},
        {"level": 2, "scale": 0.25},
        {"level": 2, "scale": 4, "normalize": True},
        {"level": 2, "scale": 4, "theta": 0.5},
    ):
        params = {"numfeatures": 1, "subsample": 1, **kwargs}
        full = SeqKernelizer(lowrank=False, **params).fit_transform(X)
        fast = SeqKernelizer(lowrank=True, **params).fit_transform(X)
        np.testing.assert_allclose(fast, full)
        if kwargs.get("level") == 1 and kwargs.get("scale") == 4:
            np.testing.assert_allclose(fast, [[37.0]])

    X_diff = time_series_reshaper(
        X_NONCONSTANT, numfeatures=1, subsample=1, differences=True
    )
    Y_diff = time_series_reshaper(
        Y_NONCONSTANT, numfeatures=1, subsample=1, differences=True
    )
    for level in (1, 2):
        for normalize in (False, True):
            kernel = partial(k_euclid, scale=4)
            full = SignatureKernel(
                kernel=kernel, level=level, normalize=normalize, lowrank=False
            ).transform(X_diff, Y_diff)
            fast = SignatureKernel(
                kernel=kernel, level=level, normalize=normalize, lowrank=True
            ).transform(X_diff, Y_diff)
            np.testing.assert_allclose(fast, full)


def test_signature_kernel_scaled_self_kernel():
    """Scaled linear inner kernel works for self kernels in both paths."""
    X_diff = time_series_reshaper(
        X_NONCONSTANT, numfeatures=1, subsample=1, differences=True
    )
    kernel = partial(k_euclid, scale=4)
    for params in (
        {"level": 1},
        {"level": 2},
        {"level": 2, "normalize": True},
        {"level": 2, "theta": 0.5},
        {"level": 2, "normalize": True, "theta": 0.5},
    ):
        full_model = SignatureKernel(kernel=kernel, lowrank=False, **params)
        fast_model = SignatureKernel(kernel=kernel, lowrank=True, **params)
        full = full_model.transform(X_diff)
        fast = fast_model.transform(X_diff)
        fitted_full = full_model.fit(X_diff).transform(X_diff)
        fitted_fast = fast_model.fit(X_diff).transform(X_diff)
        explicit_self = fast_model.transform(X_diff, X_diff)

        np.testing.assert_allclose(fast, full)
        np.testing.assert_allclose(fitted_full, full)
        np.testing.assert_allclose(fitted_fast, full)
        np.testing.assert_allclose(explicit_self, full)
        np.testing.assert_allclose(full, full.T)
        np.testing.assert_allclose(fast, fast.T)
        if params == {"level": 1}:
            np.testing.assert_allclose(full, [[145.0, 217.0], [217.0, 325.0]])
        if params == {"level": 2, "normalize": True, "theta": 0.5}:
            expected = np.array(
                [
                    [5014.0 / 729.0, 8950.0 / 729.0],
                    [8950.0 / 729.0, 17134.0 / 729.0],
                ]
            )
            np.testing.assert_allclose(full, expected)
            np.testing.assert_allclose(fast, expected)


def test_lowrank_rejects_nonlinear_kernels():
    """Low-rank path raises a clear error for non-linear inner kernels."""
    X = np.array([[0.0, 1.0, 2.0, 3.0]])
    for kernel in ("Gauss", "Laplace", "poly"):
        with pytest.raises(ValueError, match="linear kernel"):
            SeqKernelizer(
                numfeatures=1,
                subsample=1,
                level=1,
                lowrank=True,
                kernel=kernel,
            ).fit_transform(X)

    X_3d = np.array([[[0.0, 1.0, 2.0, 3.0]]])
    with pytest.raises(ValueError, match="linear kernel"):
        SignatureKernel(kernel=partial(k_gauss, scale=1.0), lowrank=True).transform(
            X_3d
        )
