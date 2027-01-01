"""ProbabilityThresholdEarlyClassifier test code."""

import numpy as np
import pytest
from numpy import testing

from sktime.classification.dummy import DummyClassifier
from sktime.classification.early_classification import (
    ProbabilityThresholdEarlyClassifier,
)
from sktime.classification.interval_based import TimeSeriesForestClassifier
from sktime.datasets import load_unit_test
from sktime.datatypes._panel._convert import from_nested_to_3d_numpy
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(ProbabilityThresholdEarlyClassifier),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("length, points", [(8, []), (8, [1, 2]), (2, None)])
def test_full_length_without_early_points(length, points):
    """The full series remains usable when no early classification points remain."""
    X = np.arange(6 * length, dtype=float).reshape(6, 1, length)
    y = np.array([0, 1, 0, 0, 1, 0])
    clf = ProbabilityThresholdEarlyClassifier(
        classification_points=points, estimator=DummyClassifier(), random_state=42
    )
    clf.fit(X, y)

    probabilities = clf.predict_proba(X)
    testing.assert_allclose(probabilities, np.tile([2 / 3, 1 / 3], (len(y), 1)))
    decisions, state = clf.decide_prediction_safety(X, probabilities, None)
    assert decisions == [True] * len(y)
    assert state is None


@pytest.mark.skipif(
    not run_test_for_class(
        [ProbabilityThresholdEarlyClassifier, TimeSeriesForestClassifier]
    ),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_prob_threshold_on_unit_test_data():
    """Test of ProbabilityThresholdEarlyClassifier on unit test data."""
    # load unit test data
    X_train, y_train = load_unit_test(split="train", return_X_y=True)
    X_test, y_test = load_unit_test(split="test", return_X_y=True)
    indices = np.random.RandomState(0).choice(len(y_train), 10, replace=False)

    # train probability threshold
    pt = ProbabilityThresholdEarlyClassifier(
        random_state=0,
        classification_points=[6, 16, 24],
        probability_threshold=1,
        estimator=TimeSeriesForestClassifier(n_estimators=10, random_state=0),
    )
    pt.fit(X_train, y_train)

    final_probas = np.zeros((10, 2))
    final_decisions = np.zeros(10)

    X_test = from_nested_to_3d_numpy(X_test)
    states = None
    for i in pt.classification_points:
        X = X_test[indices, :, :i]
        probas = pt.predict_proba(X)
        decisions, states = pt.decide_prediction_safety(X, probas, states)

        for n in range(10):
            if decisions[n] and final_decisions[n] == 0:
                final_probas[n] = probas[n]
                final_decisions[n] = i

    testing.assert_array_equal(final_probas, pt_unit_test_probas)


pt_unit_test_probas = np.array(
    [
        [
            0.0,
            1.0,
        ],
        [
            0.7,
            0.3,
        ],
        [
            0.0,
            1.0,
        ],
        [
            1.0,
            0.0,
        ],
        [
            1.0,
            0.0,
        ],
        [
            1.0,
            0.0,
        ],
        [
            1.0,
            0.0,
        ],
        [
            0.0,
            1.0,
        ],
        [
            1.0,
            0.0,
        ],
        [
            1.0,
            0.0,
        ],
    ]
)
