# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Regression tests for original channel identities in elbow selection."""

import numpy as np
import pytest

from sktime.transformations.channel_selection import (
    ElbowClassPairwise,
    _detect_knee_point,
)


@pytest.mark.parametrize("seed", [0, 4, 7])
def test_elbow_pairwise_fallback_keeps_original_channel_identity(seed):
    """A sorted-array position must not become an original channel index."""
    X = np.random.default_rng(seed).normal(size=(12, 2, 4))
    labels = np.repeat([0, 1], 6)
    X[:, 1, :] += labels[:, None] * 10.0
    fitted = ElbowClassPairwise().fit(X, labels)
    scores = fitted.distance_frame_.iloc[:, 0].to_numpy()
    assert scores[1] > 10 * scores[0]
    assert fitted.channels_selected_ == [1]


def test_knee_fallback_maps_sorted_position_back_to_index():
    """Two scores give a deterministic regression independent of classifier fitting."""
    assert _detect_knee_point(np.array([3.0, 1.0]), np.array([1, 0]))[0] == [1]


def test_knee_identity_order_control():
    """The current fallback happens to be correct without a permutation."""
    assert _detect_knee_point(np.array([3.0, 1.0]), np.array([0, 1]))[0] == [0]


@pytest.mark.parametrize("indices", [[7, 2], ["signal", "noise"], np.array([9, 3])])
def test_knee_fallback_retains_supplied_index_labels(indices):
    """Fallback returns the identity of the chosen score, including nonnumeric IDs."""
    selected = _detect_knee_point(np.array([3.0, 1.0]), indices)[0]
    assert selected == [indices[0]]


def test_single_channel_keeps_its_supplied_identity():
    """A single score can also have a nonzero original index."""
    assert _detect_knee_point(np.array([5.0]), np.array([8]))[0] == [8]


def test_nonfallback_selection_is_unchanged():
    """The usual knee branch continues selecting scores above the knee."""
    selected = _detect_knee_point(np.array([10.0, 1.0, 0.0]), np.array([5, 3, 8]))[0]
    assert selected == [5]
