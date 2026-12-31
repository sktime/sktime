"""Numerical tests for the radial basis function transformer."""

import numpy as np
import pandas as pd
import pytest

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.basisfunction import RBFTransformer

pytestmark = pytest.mark.skipif(
    not run_test_for_class(RBFTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)


@pytest.mark.parametrize(
    "rbf_type, expected",
    [
        ("gaussian", np.exp(-0.4)),
        ("multiquadric", np.sqrt(1.4)),
        ("inverse_multiquadric", 1 / np.sqrt(1.4)),
    ],
)
def test_integer_squared_distance(rbf_type, expected):
    """Squaring a distance of 200 must not overflow int16."""
    X = pd.DataFrame({"x": [0, 200]}, dtype="int16")
    transformer = RBFTransformer(
        centers=np.array([0], dtype="int16"),
        gamma=1e-5,
        rbf_type=rbf_type,
        apply_to="values",
    )
    result = transformer.fit_transform(X)
    np.testing.assert_allclose(result["RBF_0_0"], [1, expected])


@pytest.mark.parametrize("dtype", ["int64", "uint64"])
def test_integer_distance_at_limits(dtype):
    """Resolve adjacent large integers and the full range of the dtype."""
    limits = np.iinfo(dtype)
    X = pd.DataFrame({"x": [limits.min, limits.max - 1, limits.max]}, dtype=dtype)
    transformer = RBFTransformer(
        centers=np.array([limits.max], dtype=dtype), apply_to="values"
    )
    result = transformer.fit_transform(X)
    np.testing.assert_allclose(result["RBF_0_0"], [0, np.exp(-1), 1])


def test_integer_timestamp_distances():
    """One and two days from the center give squared distances of 1 and 4 days²."""
    index = pd.DatetimeIndex(
        ["2025-01-01", "2025-01-02", "2025-01-03"], dtype="datetime64[ns]"
    )
    X = pd.DataFrame({"x": [1, 2, 3]}, index=index)
    day = pd.Timedelta(days=1).value
    result = RBFTransformer(centers=[index[0].value], gamma=1 / day**2).fit_transform(X)
    expected = pd.DataFrame({"RBF_0_0": np.exp([0, -1, -4])}, index=index)
    pd.testing.assert_frame_equal(result, expected)
