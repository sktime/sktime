"""Tests for the base class of early classifiers."""

import numpy as np
import pytest

from sktime.classification.early_classification.base import BaseEarlyClassifier
from sktime.tests.test_switch import run_test_module_changed
from sktime.utils._testing.panel import make_classification_problem


class _DummyEarlyClassifier(BaseEarlyClassifier):
    """Predicts the first class for every instance, all decisions are safe."""

    def _fit(self, X, y):
        return self

    def _predict(self, X):
        n_instances = X.shape[0]
        y_pred = np.repeat(self.classes_[0], n_instances)
        return y_pred, np.ones(n_instances, dtype=bool)


# BaseEarlyClassifier uses methods of BaseClassifier without inheriting from it.
# Changes to BaseClassifier hence do not trigger the tests of concrete early
# classifiers, this test covers the shared logic in that case.
@pytest.mark.skipif(
    not run_test_module_changed(["sktime.base", "sktime.classification"]),
    reason="run only if base or classification module has changed",
)
def test_early_classifier_fit_predict_state():
    """Test that fit, refit and predict work and set the estimator state."""
    X, y = make_classification_problem()

    clf = _DummyEarlyClassifier()
    assert clf.state == "new"
    assert not clf.is_fitted

    # the second pass checks refitting of a fitted classifier
    for _ in range(2):
        clf.fit(X, y)
        assert clf.state == "fitted"
        assert clf.is_fitted

        y_pred, decisions = clf.predict(X)
        assert len(y_pred) == len(y)
        assert decisions.all()
