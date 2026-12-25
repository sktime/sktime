"""Tests for time series k-shapes."""

import numpy as np
import pytest

from sktime.clustering.k_shapes import TimeSeriesKShapes
from sktime.datasets import load_basic_motions
from sktime.datatypes import convert_to
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(TimeSeriesKShapes),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_kshapes():
    """Test that k-shapes gives the same results as direct use of tslearn."""
    from tslearn.clustering import KShape

    X_train, _ = load_basic_motions(split="train")
    X_test, _ = load_basic_motions(split="test")

    kshapes = TimeSeriesKShapes(random_state=1, n_clusters=3, n_init=2)
    kshapes.fit(X_train)
    test_shape_result = kshapes.predict(X_test)
    score = kshapes.score(X_test)
    proba = kshapes.predict_proba(X_test)

    # tslearn expects (instance, time, dimension)
    X_train_tslearn = convert_to(X_train, "numpy3D").transpose(0, 2, 1)
    X_test_tslearn = convert_to(X_test, "numpy3D").transpose(0, 2, 1)
    expected = KShape(random_state=1, n_clusters=3, n_init=2)
    expected.fit(X_train_tslearn)

    assert np.array_equal(test_shape_result, expected.predict(X_test_tslearn))
    np.testing.assert_almost_equal(score, expected.inertia_)
    assert kshapes.n_iter_ == expected.n_iter_
    assert np.array_equal(kshapes.labels_, expected.labels_)
    assert proba.shape == (40, 3)

    for val in proba:
        assert np.count_nonzero(val == 1.0) == 1
