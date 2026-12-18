"""Tests for MomentFMClassifier."""

import copy
import pickle

import numpy as np
import pytest

from sktime.classification.foundation_models.momentfm import MomentFMClassifier
from sktime.datasets import load_unit_test
from sktime.tests.test_switch import run_test_for_class

pytestmark = pytest.mark.skipif(
    not run_test_for_class(MomentFMClassifier),
    reason="run test only if softdeps are present and incrementally (if requested)",
)


def _make_checkpoint(path):
    """Save a tiny randomly initialized MOMENT checkpoint, nothing is downloaded."""
    from sktime.libs.momentfm import MOMENTPipeline

    config = MomentFMClassifier.get_test_params()[0]["config"]
    config = {**config, "task_name": "reconstruction"}
    model = MOMENTPipeline(config, model_kwargs={"task_name": "reconstruction"})
    model.save_pretrained(path)
    return str(path)


@pytest.mark.parametrize("copy_method", ["pickle", "deepcopy"])
@pytest.mark.parametrize("from_checkpoint", [False, True])
def test_momentfm_keeps_fitted_weights_after_copy(
    copy_method, from_checkpoint, tmp_path
):
    """Fitted weights survive pickle and deepcopy, in a model of their own."""
    params = MomentFMClassifier.get_test_params()[0]
    if from_checkpoint:
        params = {**params, "pretrained_model_name_or_path": _make_checkpoint(tmp_path)}
        params.pop("config")

    X, y = load_unit_test("train", return_type="numpy3D")
    idx = np.r_[np.where(y == y[0])[0][:4], np.where(y != y[0])[0][:4]]
    X, y = X[idx], y[idx]

    clf = MomentFMClassifier(**params).fit(X, y)
    weights = {k: v.clone() for k, v in clf.model.state_dict().items()}

    if copy_method == "pickle":
        clf_copy = pickle.loads(pickle.dumps(clf))
    else:
        clf_copy = copy.deepcopy(clf)
    clf_copy.predict(X)

    assert clf_copy.model is not clf.model
    copy_weights = clf_copy.model.state_dict()
    assert copy_weights.keys() == weights.keys()
    for name, value in weights.items():
        np.testing.assert_array_equal(
            copy_weights[name].cpu().numpy(), value.cpu().numpy(), err_msg=name
        )
