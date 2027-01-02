"""Tests for compound ShapeDTW weight selection."""

import numpy as np
import pytest

from sktime.classification.distance_based import ShapeDTW
from sktime.datasets import load_unit_test
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(ShapeDTW),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_compound_weight_selection():
    """The tuned classifier should predict like one fitted with the chosen weight."""
    X, y = load_unit_test(split="train", return_type="numpy3D")
    X_test, _ = load_unit_test(split="test", return_type="numpy3D")
    params = {
        "shape_descriptor_function": "compound",
        "shape_descriptor_functions": ["paa", "dwt"],
        "n_splits": 2,
    }
    tuned = ShapeDTW(**params).fit(X, y)
    assert tuned.weighting_factor > 0
    fixed = ShapeDTW(
        **params, metric_params={"weighting_factor": tuned.weighting_factor}
    ).fit(X, y)
    np.testing.assert_array_equal(tuned.predict(X_test), fixed.predict(X_test))
