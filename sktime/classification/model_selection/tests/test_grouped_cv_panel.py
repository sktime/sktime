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
    rng = np.random.default_rng(0)
    n_groups = 4
    windows_per_group = 5
    n_samples = n_groups * windows_per_group

    X = rng.normal(size=(n_samples, 1, 16))
    y = np.tile([0, 1], n_samples // 2)
    groups = np.repeat(np.arange(n_groups), windows_per_group)

    splits = list(LeaveOneGroupOut().split(X, y, groups=groups))
    assert len(splits) == n_groups

    for train_idx, test_idx in splits:
        assert set(groups[train_idx]).isdisjoint(set(groups[test_idx]))

    gscv = TSCGridSearchCV(
        estimator=DummyClassifier(),
        cv=splits,
        param_grid={"strategy": ["most_frequent", "prior"]},
        scoring="accuracy",
    )
    gscv.fit(X, y)
    assert gscv.n_splits_ == n_groups
