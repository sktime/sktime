# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for MantisClassifier."""

import numpy as np
import pytest

from sktime.classification.foundation_models.mantis import MantisClassifier
from sktime.tests.test_switch import run_test_for_class


def _flat_weights(network):
    """Return all weights of a torch network as one 1D numpy array."""
    return np.concatenate([p.detach().numpy().ravel() for p in network.parameters()])


@pytest.mark.skipif(
    not run_test_for_class(MantisClassifier),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("model_version", ["v1", "v2"])
def test_mantis_scratch_ignores_checkpoint(model_version, tmp_path):
    """Test that "scratch" starts from new random weights, not the checkpoint."""
    from mantis.architecture import MantisV1, MantisV2

    # a local checkpoint, so that the test does not download any weights
    if model_version == "v1":
        checkpoint_network = MantisV1(seq_len=64, device="cpu")
    else:
        checkpoint_network = MantisV2(device="cpu")
    checkpoint_network.save_pretrained(tmp_path)
    checkpoint_weights = _flat_weights(checkpoint_network)

    X = np.random.default_rng(0).normal(size=(4, 1, 64))
    y = np.array([0, 1, 0, 1])

    def _start_weights(fine_tuning_type, checkpoint=tmp_path):
        clf = MantisClassifier(
            checkpoint=str(checkpoint),
            model_version=model_version,
            fine_tuning_type=fine_tuning_type,
            seq_len=64,
            num_epochs=0,  # keeps the weights that training would start from
            device="cpu",
        )
        clf.fit(X, y)
        return _flat_weights(clf._trainer_.network)

    np.testing.assert_array_equal(_start_weights("full"), checkpoint_weights)

    scratch_weights = _start_weights("scratch")
    assert not np.array_equal(scratch_weights, checkpoint_weights)
    # each fit draws its own random weights
    assert not np.array_equal(scratch_weights, _start_weights("scratch"))
    # this would raise an error if "scratch" tried to load the checkpoint
    _start_weights("scratch", checkpoint=tmp_path / "missing")
