# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Regression tests for shared pretrain state transitions."""

import pytest

from sktime.base import BaseEstimator
from sktime.base._pretrain._mixin import _PretrainMixin
from sktime.tests.test_switch import run_test_module_changed

pytestmark = pytest.mark.skipif(
    not run_test_module_changed("sktime.base._pretrain"),
    reason="run only if pretrain module has changed",
)


class _IncrementalEstimator(_PretrainMixin, BaseEstimator):
    """Estimator whose pretrain update requires existing learned state."""

    _tags = {"capability:pretrain": True}

    def __init__(self):
        self._state = "new"
        self._batches = []
        super().__init__()

    def pretrain(self, value):
        return self._pretrain_and_track(value=value)

    def _pretrain(self, value):
        self.total_ = value
        self._batches.append(value)

    def _pretrain_update(self, value):
        self.total_ += value
        self._batches.append(value)
        self.updated_ = True

    def fit(self):
        self.fitted_value_ = 10
        self._state = "fitted"
        return self


class _TaggedEstimator(_IncrementalEstimator):
    """Estimator with a pretrained attribute initialized in the constructor."""

    _tags = {"pretrain:fitted_params": ["total_"]}

    def __init__(self):
        self.total_ = 0
        super().__init__()


@pytest.mark.parametrize("pretrained", [False, True])
def test_pretrain_after_fit(pretrained):
    """Pretraining clears fitted state and initializes or updates learned state."""
    estimator = _IncrementalEstimator()
    if pretrained:
        estimator.pretrain(1)
    estimator.fit()

    result = estimator.pretrain(2)

    assert result is estimator
    assert estimator.state == "pretrained"
    assert not estimator.is_fitted
    assert not hasattr(estimator, "fitted_value_")
    assert estimator.total_ == (3 if pretrained else 2)
    expected_params = {"total_": 3, "updated_": True} if pretrained else {"total_": 2}
    assert estimator.get_pretrained_params() == expected_params


@pytest.mark.parametrize("pretrained", [False, True])
def test_pretrain_after_fit_preserves_tagged_attributes(pretrained):
    """A tagged constructor attribute survives only after actual pretraining."""
    estimator = _TaggedEstimator()
    if pretrained:
        estimator.pretrain(1)
        assert estimator.get_pretrained_params() == {}
    estimator.fit()

    estimator.pretrain(2)

    assert estimator.total_ == (3 if pretrained else 2)
    assert hasattr(estimator, "updated_") == pretrained
    assert not hasattr(estimator, "fitted_value_")


def test_pretrain_update_preserves_existing_state():
    """Repeated pretraining preserves state needed by incremental updates."""
    estimator = _IncrementalEstimator().pretrain(1)

    estimator.pretrain(2)

    assert estimator.state == "pretrained"
    assert estimator.total_ == 3
    assert estimator._batches == [1, 2]
    assert estimator.get_pretrained_params() == {"total_": 3, "updated_": True}


class _TaggedPrivateEstimator(_IncrementalEstimator):
    """Estimator with both public and private protected pretrained state."""

    _tags = {"pretrain:fitted_params": ["total_", "_token"]}

    def _pretrain(self, value):
        super()._pretrain(value)
        self._token = value

    def _pretrain_update(self, value):
        assert self._token is not None
        super()._pretrain_update(value)


@pytest.mark.parametrize("fitted", [False, True])
def test_clone_preserves_tagged_pretrained_state(fitted):
    """A clone retains tagged private state after fresh or repeated pretraining."""
    estimator = _TaggedPrivateEstimator().pretrain(1)
    if fitted:
        estimator.fit()
        estimator.pretrain(2)

    cloned = estimator.clone()

    assert cloned.state == "pretrained"
    assert cloned._token == 1
    assert cloned.total_ == (3 if fitted else 1)
    expected = {"total_": cloned.total_}
    if fitted:
        expected["updated_"] = True
    assert cloned.get_pretrained_params() == expected
    cloned.pretrain(4)
    assert cloned.total_ == (7 if fitted else 5)
