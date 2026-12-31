"""Regression tests for callable independent distances and component tags."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from sktime.dists_kernels.dummy import ConstantPwTrafoPanel
from sktime.dists_kernels.indep import IndepDist


def _constant_distance(X, X2):
    """A callable with the same panel contract as a pairwise transformer."""
    return ConstantPwTrafoPanel(2).transform(X, X2)


@pytest.mark.parametrize("aggfun, expected", [("sum", 4), ("mean", 2), ("max", 2)])
@pytest.mark.parametrize("cross_distance", [False, True])
@pytest.mark.parametrize("callable_distance", [False, True])
def test_independent_distance_callable(
    aggfun, expected, cross_distance, callable_distance
):
    """Both component forms produce the same multivariate distance matrix."""
    X = np.arange(24, dtype=float).reshape(3, 2, 4)
    X2 = np.arange(16, dtype=float).reshape(2, 2, 4) if cross_distance else None
    dist = _constant_distance if callable_distance else ConstantPwTrafoPanel(2)
    actual = IndepDist(dist, aggfun=aggfun).transform(X, X2)
    expected_shape = (3, 2 if cross_distance else 3)
    assert actual.shape == expected_shape
    assert_allclose(actual, np.full(expected_shape, expected))


@pytest.mark.parametrize("unequal_length", [False, True])
@pytest.mark.parametrize("pwtrafo_type", ["distance", "kernel"])
def test_independent_distance_component_tags(unequal_length, pwtrafo_type):
    """The distance type must not overwrite the unequal-length capability."""
    component = ConstantPwTrafoPanel().set_tags(
        **{"capability:unequal_length": unequal_length, "pwtrafo_type": pwtrafo_type}
    )
    dist = IndepDist(component)
    assert dist.get_tag("capability:unequal_length") is unequal_length
    assert dist.get_tag("pwtrafo_type") == pwtrafo_type
