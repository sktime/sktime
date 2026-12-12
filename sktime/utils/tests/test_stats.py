"""Tests for sktime.utils.stats."""

import numpy as np
import pytest

from sktime.utils.stats import _weighted_geometric_mean


@pytest.mark.parametrize(
    "y, weights, axis, expected",
    [
        # 1D input with 1D weights
        (
            np.array([2.0, 4.0, 8.0]),
            np.array([1.0, 1.0, 2.0]),
            0,
            np.exp(np.sum(np.array([1.0, 1.0, 2.0]) * np.log([2.0, 4.0, 8.0])) / 4.0),
        ),
        # 2D single-column input with 1D weights along axis=0
        (
            np.array([[2.0], [4.0], [8.0]]),
            np.array([1.0, 1.0, 2.0]),
            0,
            np.array(
                [
                    np.exp(
                        np.sum(np.array([1.0, 1.0, 2.0]) * np.log([2.0, 4.0, 8.0]))
                        / 4.0
                    )
                ]
            ),
        ),
        # 2D multi-column input with 1D weights along axis=0
        (
            np.array([[2.0, 3.0], [4.0, 5.0], [8.0, 9.0]]),
            np.array([1.0, 1.0, 2.0]),
            0,
            np.array(
                [
                    np.exp(
                        np.sum(np.array([1.0, 1.0, 2.0]) * np.log([2.0, 4.0, 8.0]))
                        / 4.0
                    ),
                    np.exp(
                        np.sum(np.array([1.0, 1.0, 2.0]) * np.log([3.0, 5.0, 9.0]))
                        / 4.0
                    ),
                ]
            ),
        ),
        # 2D multi-column input with 1D weights along axis=1
        (
            np.array([[2.0, 8.0], [4.0, 16.0]]),
            np.array([1.0, 3.0]),
            1,
            np.array(
                [
                    np.exp((1.0 * np.log(2.0) + 3.0 * np.log(8.0)) / 4.0),
                    np.exp((1.0 * np.log(4.0) + 3.0 * np.log(16.0)) / 4.0),
                ]
            ),
        ),
        # 2D input with 2D weights
        (
            np.array([[2.0, 3.0], [4.0, 5.0]]),
            np.array([[1.0, 2.0], [3.0, 2.0]]),
            0,
            np.array(
                [
                    np.exp((1.0 * np.log(2.0) + 3.0 * np.log(4.0)) / 4.0),
                    np.exp((2.0 * np.log(3.0) + 2.0 * np.log(5.0)) / 4.0),
                ]
            ),
        ),
    ],
)
def test_weighted_geometric_mean(y, weights, axis, expected):
    """Test _weighted_geometric_mean with 1D/2D inputs and weights."""
    result = _weighted_geometric_mean(y, weights=weights, axis=axis)
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    "y, weights, axis",
    [
        (np.array([[2.0, 3.0], [4.0, 5.0]]), np.array([1.0, 2.0, 3.0]), 0),
        (np.array([[2.0, 3.0], [4.0, 5.0]]), np.array([1.0, 2.0, 3.0]), 1),
        (np.array([[2.0, 3.0], [4.0, 5.0]]), np.array([[1.0, 2.0]]), 0),
    ],
)
def test_weighted_geometric_mean_invalid_shapes(y, weights, axis):
    """Test _weighted_geometric_mean raises ValueError on mismatched shapes."""
    with pytest.raises(ValueError):
        _weighted_geometric_mean(y, weights=weights, axis=axis)
