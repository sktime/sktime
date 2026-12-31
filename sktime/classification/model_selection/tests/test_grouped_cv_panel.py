"""Tests for grouped cross-validation with TSCGridSearchCV."""

__author__ = ["JeyanthRavi"]

import numpy as np
import pytest
from sklearn.model_selection import LeaveOneGroupOut

from sktime.classification.dummy import DummyClassifier
from sktime.classification.model_selection import TSCGridSearchCV
from sktime.tests.test_switch import run_test_for_class

pytestmark = pytest.mark.skipif(
    not run_test_for_class(TSCGridSearchCV),
    reason="run test only if softdeps are present and incrementally (if requested)",
)


def test_leave_one_group_out_no_group_leakage():
    """No group seen by the estimator overlaps between train and test in any fold."""
    rng = np.random.default_rng(0)
    n_groups = 4
    windows_per_group = 5
    n_samples = n_groups * windows_per_group

    X = rng.normal(size=(n_samples, 1, 16))
    X[:, 0, 0] = np.arange(n_samples)
    y = np.tile([0, 1], n_samples // 2)
    groups = np.repeat(np.arange(n_groups), windows_per_group)

    splits = list(LeaveOneGroupOut().split(X, y, groups=groups))
    assert len(splits) == n_groups

    for train_idx, test_idx in splits:
        assert set(groups[train_idx]).isdisjoint(set(groups[test_idx]))

    fold_calls = []

    class RecordingDummyClassifier(DummyClassifier):
        def _fit(self, X, y):
            self._train_groups = {groups[int(np.asarray(s)[0])] for s in X.iloc[:, 0]}
            return super()._fit(X, y)

        def _predict(self, X):
            test_groups = {groups[int(np.asarray(s)[0])] for s in X.iloc[:, 0]}
            fold_calls.append((self._train_groups, test_groups))
            return super()._predict(X)

    gscv = TSCGridSearchCV(
        estimator=RecordingDummyClassifier(),
        cv=splits,
        param_grid={"strategy": ["most_frequent", "prior"]},
        scoring="accuracy",
        refit=False,
    )
    gscv.fit(X, y)
    assert gscv.n_splits_ == n_groups

    assert len(fold_calls) == 2 * n_groups
    for train_groups, test_groups in fold_calls:
        assert train_groups.isdisjoint(test_groups)
