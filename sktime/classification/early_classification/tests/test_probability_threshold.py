"""ProbabilityThresholdEarlyClassifier test code."""

import numpy as np
import pytest
from numpy import testing

from sktime.classification.early_classification import (
    ProbabilityThresholdEarlyClassifier,
)
from sktime.classification.interval_based import TimeSeriesForestClassifier
from sktime.datasets import load_unit_test
from sktime.datatypes._panel._convert import from_nested_to_3d_numpy
from sktime.tests.test_switch import run_test_for_class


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



def test_classification_points_beyond_series_length_are_ignored():
    """Points beyond the fitted series length should not create invalid states."""
    from sktime.classification.dummy import DummyClassifier

    X = np.arange(48, dtype=float).reshape(6, 1, 8)
    y = np.array([0, 1, 0, 0, 1, 0])
    clf = ProbabilityThresholdEarlyClassifier(
        classification_points=[3, 8, 10],
        estimator=DummyClassifier(),
        random_state=42,
    ).fit(X, y)

    assert clf._classification_points == [3, 8]
    _, state = clf.decide_prediction_safety(
        X[:, :, :3], clf.predict_proba(X[:, :, :3]), None
    )
    decisions, final_state = clf.decide_prediction_safety(
        X, clf.predict_proba(X), state
    )
    assert decisions == [True] * len(y)
    assert final_state is None
