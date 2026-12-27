"""Default distance of ElbowClassSum must match the explicit sktime distance."""

import numpy as np
import pytest

from sktime.datatypes import convert
from sktime.dists_kernels import FlatDist, ScipyDist
from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.channel_selection import ElbowClassSum


@pytest.mark.skipif(
    not run_test_for_class(ElbowClassSum),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("dtype", ["float64", "float32", "int64"])
def test_default_distance_matches_sktime_distance(dtype):
    """Fitted distances and selected channels are exactly the same."""
    rng = np.random.default_rng(42)
    X_np = (rng.normal(size=(30, 6, 50)) * 10).astype(dtype)
    X = convert(X_np, "numpy3D", "nested_univ")
    y = np.resize(np.array([0, 1, 2]), 30)

    fast = ElbowClassSum().fit(X, y)
    reference = ElbowClassSum(distance=FlatDist(ScipyDist())).fit(X, y)

    np.testing.assert_array_equal(fast.distance_frame_, reference.distance_frame_)
    assert fast.channels_selected_ == reference.channels_selected_
