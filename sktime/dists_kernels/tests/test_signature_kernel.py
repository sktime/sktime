"""Tests for the signature kernel module and SeqKernelizer."""

__author__ = ["Technetiumly"]

import numpy as np

from sktime.dists_kernels.signature_kernel import (
    SeqKernelizer,
    SignatureKernel,
    cumsum_shift_mult,
    time_series_reshaper,
)

X_UNIVARIATE = np.array([[0.0, 1.0, 2.0, 3.0], [3.0, 2.0, 1.0, 0.0]])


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
