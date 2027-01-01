# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Regression tests for integer arithmetic in absolute-deviation costs."""

import numpy as np
import pytest

from sktime.detection.costs import L1Cost, LaplaceCost


@pytest.mark.parametrize(
    "values,location,dtype",
    [
        ([0, 255, 1], 128, np.uint8),
        ([2**30] * 3, -(2**30), np.int32),
        ([2**62] * 3, -(2**62), np.int64),
        ([2**62 + 1, 2**62 + 2, 2**62 + 3], 2**62, np.int64),
        ([2**64 - 1, 2**64 - 2, 2**64 - 3], 2**64 - 4, np.uint64),
    ],
)
@pytest.mark.parametrize("cost_class", [L1Cost, LaplaceCost])
@pytest.mark.parametrize("array_param", [False, True])
def test_integer_fixed_absolute_cost_matches_python_integers(
    values, location, dtype, cost_class, array_param
):
    """Neither subtraction, absolute value, nor summation may wrap integers."""
    X = np.array(values, dtype=dtype).reshape(-1, 1)
    original = X.copy()
    loc = np.array([location], dtype=dtype) if array_param else location
    param = (loc, 1.0) if cost_class is LaplaceCost else loc
    cuts = [[0, 2], [0, 3], [1, 3]]
    expected = []
    for start, end in cuts:
        distance = sum(abs(int(v) - location) for v in values[start:end])
        expected.append(
            2 * distance + 2 * (end - start) * np.log(2.0)
            if cost_class is LaplaceCost
            else distance
        )
    actual = cost_class(param=param).evaluate(X, cuts)
    np.testing.assert_allclose(actual.ravel(), np.asarray(expected, dtype=float))
    assert np.all(actual >= 0)
    np.testing.assert_array_equal(X, original)


@pytest.mark.parametrize("cost_class", [L1Cost, LaplaceCost])
@pytest.mark.parametrize("param", [None, 1.5])
def test_float_absolute_costs_are_unchanged(cost_class, param):
    """Float inputs and MLE costs still match their direct definitions."""
    X = np.array([[0.0, 2.0], [2.0, 5.0], [4.0, 8.0]])
    loc = np.median(X, axis=0) if param is None else param
    deviations = np.abs(X - loc)
    if cost_class is LaplaceCost:
        scale = deviations.mean(axis=0) if param is None else 2.0
        expected = 2 * len(X) * np.log(2 * scale) + 2 * deviations.sum(axis=0) / scale
        param = None if param is None else (param, 2.0)
    else:
        expected = deviations.sum(axis=0)
    np.testing.assert_allclose(
        cost_class(param=param).evaluate(X, [[0, 3]])[0], expected
    )
