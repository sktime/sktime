# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Regression tests for the Mantis classifier."""

import pickle
from unittest.mock import patch

import numpy as np
import pytest

from sktime.classification.foundation_models.mantis import MantisClassifier
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(MantisClassifier),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("fine_tuning_type", ["head", "full"])
@pytest.mark.parametrize("device", ["auto", "cuda"])
def test_model_saved_on_gpu_loads_on_cpu(device, fine_tuning_type):
    """A classifier pickled on a GPU machine must predict on a CPU-only machine.

    CI has no GPU, so the model is fitted on the CPU and its pickle is made to look
    like one from a GPU: the weights are tagged as CUDA tensors and the resolved
    device is ``"cuda"``.
    """
    X = np.random.default_rng(0).normal(size=(8, 1, 64)).astype("float32")
    y = np.array([0, 1] * 4)
    params = {
        **MantisClassifier.get_test_params()[0],
        "num_epochs": 1,
        "fine_tuning_type": fine_tuning_type,
    }
    clf = MantisClassifier(**params).fit(X, y)
    expected = clf.predict_proba(X)

    clf.device = device
    clf._device_ = "cuda"
    with patch("torch.serialization.location_tag", return_value="cuda:0"):
        pickled = pickle.dumps(clf)

    with patch("torch.cuda.is_available", return_value=False):
        restored = pickle.loads(pickled)
        np.testing.assert_allclose(restored.predict_proba(X), expected, atol=1e-5)
    assert restored._device_ == "cpu"
