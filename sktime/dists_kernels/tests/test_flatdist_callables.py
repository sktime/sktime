# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Regression tests for unary and binary FlatDist callables."""

import numpy as np
import pytest
from scipy.spatial.distance import cdist
from sklearn.gaussian_process.kernels import RBF

from sktime.datatypes import convert_to
from sktime.dists_kernels import FlatDist, ScipyDist


@pytest.mark.parametrize("explicit_second", [False, True])
def test_flatdist_accepts_documented_binary_callable(explicit_second):
    """Self distances must accept the advertised (X, X2) callable signature."""
    X = np.array([[[1.0, 2.0]], [[3.0, 4.0]]])
    X2 = X.copy() if explicit_second else None
    expected = cdist(X.reshape(2, -1), X.reshape(2, -1))
    np.testing.assert_allclose(FlatDist(cdist).transform(X, X2), expected)


def test_flatdist_binary_callable_cross_distance_control():
    """The same callable works when the panels are unequal."""
    X = np.array([[[1.0, 2.0]], [[3.0, 4.0]]])
    X2 = X + 1.0
    np.testing.assert_allclose(
        FlatDist(cdist).transform(X, X2), cdist(X.reshape(2, -1), X2.reshape(2, -1))
    )


def test_flatdist_sktime_transformer_control():
    """The equivalent sktime distance works for the identical input."""
    X = np.array([[[1.0, 2.0]], [[3.0, 4.0]]])
    np.testing.assert_allclose(
        FlatDist(ScipyDist()).transform(X), cdist(X.reshape(2, -1), X.reshape(2, -1))
    )


@pytest.mark.parametrize("mtype", ["numpy3D", "df-list", "pd-multiindex"])
def test_flatdist_callable_handles_rectangular_panels(mtype):
    """Binary callables retain the correct orientation for multivariate panels."""
    rng = np.random.default_rng(9)
    X, X2 = rng.normal(size=(2, 3, 4)), rng.normal(size=(5, 3, 4))
    actual = FlatDist(cdist).transform(
        convert_to(X, to_type=mtype), convert_to(X2, to_type=mtype)
    )
    np.testing.assert_allclose(actual, cdist(X.reshape(2, -1), X2.reshape(5, -1)))


def test_flatdist_keeps_unary_self_distance_callables():
    """Existing one-argument self-distance callables remain supported."""

    def unary(A):
        return cdist(A, A)

    X = np.arange(8.0, dtype=float).reshape(2, 1, 4)
    np.testing.assert_allclose(FlatDist(unary).transform(X), cdist(X[:, 0], X[:, 0]))


def test_flatdist_keeps_optional_second_argument_self_semantics():
    """An optional second argument remains omitted for a self-distance call."""

    def optional(A, B=None):
        assert B is None
        return cdist(A, A)

    X = np.arange(8.0, dtype=float).reshape(2, 1, 4)
    np.testing.assert_allclose(
        FlatDist(optional).transform(X, X.copy()), cdist(X[:, 0], X[:, 0])
    )


def test_flatdist_sklearn_kernel_still_matches_self_kernel():
    """The original sklearn-kernel use case retains its values."""
    X = np.arange(12.0, dtype=float).reshape(3, 1, 4)
    kernel = RBF(length_scale=3.0)
    np.testing.assert_allclose(FlatDist(kernel).transform(X), kernel(X[:, 0]))


def test_flatdist_does_not_retry_internal_typeerror():
    """Callable failures propagate once without being mistaken for binding errors."""
    calls = []

    def failing(A, B=None):
        calls.append(B)
        raise TypeError("internal distance failure")

    X = np.ones((2, 1, 4))
    with pytest.raises(TypeError, match="internal distance failure"):
        FlatDist(failing).transform(X)
    assert len(calls) == 1


def test_flatdist_binary_callable_without_inspectable_signature():
    """Opaque callables use the documented binary protocol."""

    class OpaqueDistance:
        @property
        def __signature__(self):
            raise ValueError("signature unavailable")

        def __call__(self, A, B):
            return cdist(A, B)

    X = np.arange(8.0, dtype=float).reshape(2, 1, 4)
    np.testing.assert_allclose(
        FlatDist(OpaqueDistance()).transform(X), cdist(X[:, 0], X[:, 0])
    )
