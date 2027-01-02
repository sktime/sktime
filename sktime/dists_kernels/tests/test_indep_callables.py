"""Regression tests for callable independent distances and component tags."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from sktime.datatypes import convert_to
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


def _mean_distance(X, X2):
    """Compute pairwise differences of means, requiring univariate panel inputs."""
    assert X.shape[1] == 1
    assert X2.shape[1] == 1
    left = convert_to(X, to_type="numpy3D", as_scitype="Panel")
    right = convert_to(X2, to_type="numpy3D", as_scitype="Panel")
    left_means = left[:, 0, :].mean(axis=1)
    right_means = right[:, 0, :].mean(axis=1)
    return np.abs(left_means[:, None] - right_means[None, :])


@pytest.mark.parametrize("aggfun", ["sum", "mean", "max"])
@pytest.mark.parametrize("cross_distance", [False, True])
def test_independent_distance_data_dependent_callable(aggfun, cross_distance):
    """Each variable is selected separately and the requested reducer is used."""
    X = np.array([[[0, 0], [10, 10]], [[1, 1], [20, 20]], [[3, 3], [40, 40]]])
    if cross_distance:
        X2 = np.array([[[2, 2], [12, 12]], [[5, 5], [55, 55]]])
        expected = {
            "sum": [[4, 50], [9, 39], [29, 17]],
            "mean": [[2, 25], [4.5, 19.5], [14.5, 8.5]],
            "max": [[2, 45], [8, 35], [28, 15]],
        }
    else:
        X2 = None
        expected = {
            "sum": [[0, 11, 33], [11, 0, 22], [33, 22, 0]],
            "mean": [[0, 5.5, 16.5], [5.5, 0, 11], [16.5, 11, 0]],
            "max": [[0, 10, 30], [10, 0, 20], [30, 20, 0]],
        }
    result = IndepDist(_mean_distance, aggfun=aggfun).transform(X, X2)
    assert_allclose(result, expected[aggfun])
