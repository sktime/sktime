# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Regression tests for zero median absolute deviation in ScaledAsinhTransformer."""

import numpy as np
import pytest

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.scaledasinh import ScaledAsinhTransformer

pytestmark = pytest.mark.skipif(
    not run_test_for_class(ScaledAsinhTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)


def test_scaledasinh_zero_mad():
    """Constant and sparse columns use unit scale without changing other columns."""
    X = np.array([[3, 3, 3, 3, 3], [3, 3, 3, 3, 8], [1, 2, 3, 4, 5]]).T
    transformer = ScaledAsinhTransformer(mad_normalization_factor=2)

    Xt = transformer.fit_transform(X)

    np.testing.assert_allclose(Xt, np.arcsinh((X - 3) / [1, 1, 2]))
    np.testing.assert_allclose(transformer.inverse_transform(Xt), X)


@pytest.mark.parametrize("values, expected", [([3, 1, 2], 2.0), ([3, 3, 3], 1.0)])
def test_scaledasinh_scalar_scale(values, expected):
    """The fitted scale remains a scalar for a one-dimensional array."""
    transformer = ScaledAsinhTransformer(mad_normalization_factor=2)

    transformer.fit(np.array(values, dtype=float))

    assert np.isscalar(transformer.scale_parameter_asinh_)
    assert transformer.scale_parameter_asinh_ == expected
