"""Tests for moving-window changepoint selection."""

import numpy as np

from sktime.detection.moving_window import _select_by_bottom_up


def test_bottom_up_no_candidates():
    """Return no change points when all scores are zero."""
    scores = np.zeros((50, 2))

    assert _select_by_bottom_up(scores, [4, 10], 0.4) == []


def test_bottom_up_preserves_selection_order():
    """Preserve selection order and minimum distance constraints."""
    scores = np.zeros((50, 2))
    scores[[10, 30], 0] = 10.0
    scores[[3, 7, 14, 27, 34, 38], 1] = 10.0

    result = _select_by_bottom_up(scores, [4, 10], 0.4)

    assert result == [10, 30, 3, 14, 34, 38]


def test_bottom_up_zero_minimum_distance():
    """Preserve duplicate change points when the distance is zero."""
    scores = np.zeros((50, 2))
    scores[[10, 30], :] = 10.0

    result = _select_by_bottom_up(scores, [2, 4], 0.1)

    assert result == [10, 30, 10, 30]


def test_bottom_up_single_candidate():
    """Handle a single candidate change point."""
    scores = np.zeros((50, 2))
    scores[20, 0] = 10.0

    assert _select_by_bottom_up(scores, [4, 10], 0.4) == [20]


def test_bottom_up_rejects_close_left_neighbor():
    """Reject candidates that are too close to a left neighbor."""
    scores = np.zeros((50, 2))
    scores[[10, 30], 0] = 10.0
    scores[[13, 33], 1] = 10.0

    result = _select_by_bottom_up(scores, [4, 10], 0.4)

    assert result == [10, 30]
