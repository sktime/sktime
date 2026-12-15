# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for interval cost functions."""

import numpy as np
import pytest
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.detection.costs import GaussianCost, L2Cost
from sktime.tests.test_switch import run_test_module_changed


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
@pytest.mark.parametrize("cost_class", [GaussianCost, L2Cost])
@pytest.mark.parametrize("shift", [1e6, 1e8])
@pytest.mark.parametrize("n_features", [1, 3])
def test_cost_shift_invariance(cost_class, shift, n_features):
    """Test that optimal costs are invariant to constant data shifts."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, n_features))
    cuts = [[0, 100], [100, 200], [0, 200], [50, 150]]

    expected = cost_class().evaluate(X, cuts)
    actual = cost_class().evaluate(X + shift, cuts)

    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-7)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
@pytest.mark.parametrize("cost_class", [GaussianCost, L2Cost])
@pytest.mark.parametrize("shift", [1e6, 1e8])
@pytest.mark.parametrize("n_features", [1, 3])
def test_fixed_cost_shift_invariance(cost_class, shift, n_features):
    """Test fixed costs when data and means are shifted together."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, n_features))
    cuts = [[0, 100], [100, 200], [0, 200], [50, 150]]
    mean = np.linspace(0.5, 1.5, n_features)

    if cost_class is GaussianCost:
        param = (mean, 2.0)
        shifted_param = (mean + shift, 2.0)
    else:
        param = mean
        shifted_param = mean + shift

    expected = cost_class(param=param).evaluate(X, cuts)
    actual = cost_class(param=shifted_param).evaluate(X + shift, cuts)

    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-7)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
@pytest.mark.parametrize("cost_class", [GaussianCost, L2Cost])
def test_pelt_shift_invariance(cost_class):
    """Test that large offsets do not introduce false change points."""
    if not _check_soft_dependencies("numba", severity="none"):
        pytest.skip("PELT requires numba.")

    from sktime.detection.pelt import PELT

    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 1))

    expected = PELT(cost=cost_class(), min_segment_length=5).fit_predict(X)

    actual = PELT(cost=cost_class(), min_segment_length=5).fit_predict(X + 1e8)

    assert len(expected) == 0
    assert len(actual) == 0


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
@pytest.mark.parametrize(
    "cost, expected",
    [
        (GaussianCost(), 4 * (np.log(2 * np.pi * 0.25) + 1)),
        (GaussianCost(param=(0.0, 1.0)), 4 * np.log(2 * np.pi) + 2),
        (L2Cost(), 1.0),
        (L2Cost(param=0.0), 2.0),
    ],
)
@pytest.mark.parametrize("large_level_first", [False, True])
def test_cost_mixed_levels(cost, expected, large_level_first):
    """Test that unrelated large values do not corrupt interval costs."""
    segment = np.array([0.0, 1.0, 0.0, 1.0])
    large = np.full(4, 1e8)

    if large_level_first:
        X = np.concatenate([large, segment])[:, None]
        cuts = [[4, 8]]
    else:
        X = np.concatenate([segment, large])[:, None]
        cuts = [[0, 4]]

    actual = cost.evaluate(X, cuts)

    np.testing.assert_allclose(actual, [[expected]], rtol=1e-7, atol=1e-7)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
@pytest.mark.parametrize("cost_class", [GaussianCost, L2Cost])
@pytest.mark.parametrize("large_first", [False, True])
def test_cost_overflow_in_unrelated_interval(cost_class, large_first):
    """Test that overflow outside an interval does not corrupt its cost."""
    small = np.array([0.0, 1.0, 0.0, 1.0])
    large = np.full(4, 1e200)

    if large_first:
        X = np.concatenate([large, small])[:, None]
        cuts = [[4, 8]]
    else:
        X = np.concatenate([small, large])[:, None]
        cuts = [[0, 4]]

    expected = cost_class().evaluate(small[:, None], [[0, 4]])

    with np.errstate(over="ignore", invalid="ignore"):
        actual = cost_class().evaluate(X, cuts)

    np.testing.assert_allclose(actual, expected)
