# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Regression tests for class-centroid channel scores."""

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestCentroid

from sktime.datatypes import convert_to
from sktime.transformations.channel_selection import (
    ElbowClassSum,
)


def _class_sum_data():
    X = np.empty((4, 3, 5))
    X[:, 0, :] = np.array([-100.0, 100.0, -99.0, 99.0])[:, None]
    X[:, 1, :] = np.array([0.0, 0.1, 3.0, 3.1])[:, None]
    X[:, 2, :] = np.array([0.03, 0.11, 0.08, -0.02])[:, None]
    return X


def test_elbow_class_sum_scores_depend_on_class_partition():
    """Changing genuine class membership must change class-centroid scores."""
    X = _class_sum_data()
    first = ElbowClassSum().fit(X, np.array([0, 0, 1, 1]))
    second = ElbowClassSum().fit(X, np.array([0, 1, 0, 1]))
    assert not np.allclose(first.distance_frame_, second.distance_frame_)


def test_elbow_class_sum_does_not_prefer_pure_within_class_spread():
    """The channel with identical class centroids has zero class separation."""
    X = _class_sum_data()
    labels = np.array([0, 0, 1, 1])
    means = np.stack([X[labels == label].mean(axis=0) for label in [0, 1]])
    assert np.linalg.norm(means[0, 0] - means[1, 0]) == 0.0
    assert np.linalg.norm(means[0, 1] - means[1, 1]) > 6.0
    fitted = ElbowClassSum().fit(X, labels)
    assert fitted.distance_frame_.iloc[1] > fitted.distance_frame_.iloc[0]


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("mtype", ["numpy3D", "nested_univ", "pd-multiindex"])
@pytest.mark.parametrize("distance", [None, "euclidean", "callable"])
def test_centroid_scores_match_independent_reference(n_classes, mtype, distance):
    """Compare each channel with separately fitted sklearn centroid distances."""
    rng = np.random.default_rng(42)
    y = np.repeat(np.arange(n_classes), 5)
    X = rng.normal(size=(len(y), 4, 6))
    X += y[:, None, None] * np.array([0.0, 3.0, 1.0, 2.0])[None, :, None]
    expected = []
    for channel in range(X.shape[1]):
        centroids = (
            NearestCentroid(shrink_threshold=1e-5).fit(X[:, channel, :], y).centroids_
        )
        expected.append(cdist(centroids, centroids).sum())
    panel = convert_to(X, to_type=mtype)
    if distance == "callable":

        def panel_distance(A):
            flat = convert_to(A, to_type="numpy3D")[:, 0, :]
            return cdist(flat, flat)

        distance = panel_distance
    estimator = ElbowClassSum(distance=distance)
    estimator.fit(panel, y)
    np.testing.assert_allclose(estimator.distance_frame_, expected, atol=1e-12)


def test_class_label_names_do_not_affect_centroid_scores():
    """Renaming class IDs preserves the partition and must preserve scores."""
    X = _class_sum_data()
    numeric = ElbowClassSum().fit(X, np.array([0, 0, 1, 1]))
    named = ElbowClassSum().fit(X, np.array(["b", "b", "a", "a"]))
    np.testing.assert_allclose(numeric.distance_frame_, named.distance_frame_)


def test_centroid_selection_preserves_named_columns_and_input():
    """The selected channel is transformed correctly with user column labels."""
    X = convert_to(_class_sum_data(), to_type="nested_univ")
    X.columns = ["noise", "signal", "small"]
    original = X.copy(deep=True)
    estimator = ElbowClassSum().fit(X, np.array([0, 0, 1, 1]))
    assert estimator.channels_selected_idx_ == ["signal"]
    pd.testing.assert_frame_equal(estimator.transform(X), original[["signal"]])
    pd.testing.assert_frame_equal(X, original)
