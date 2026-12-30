"""Tests for the kinematic transformers."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file).

__author__ = ["fkiraly"]

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.kinematic import KinematicFeatures


@pytest.mark.skipif(
    not run_test_for_class(KinematicFeatures),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_kinematic_expected_output():
    """Test expected output in docstring example."""
    traj3d = pd.DataFrame(columns=["x", "y", "z"])
    traj3d["x"] = pd.Series(np.sin(np.arange(200) / 100))
    traj3d["y"] = pd.Series(np.cos(np.arange(200) / 100))
    traj3d["z"] = pd.Series(np.arange(200) / 100)

    t = KinematicFeatures()
    Xt = t.fit_transform(traj3d)

    assert np.allclose(np.sqrt(2) / 100, Xt["v_abs"][1:])
    assert np.allclose(1e-4, Xt["a_abs"][2:])
    assert np.allclose(0.5, Xt["curv"][2:], atol=1e-5)


@pytest.mark.parametrize("dtype", ["float32", "float64", "int64"])
@pytest.mark.parametrize("n_dimensions", [1, 3, 8, 20])
@pytest.mark.parametrize("index_type", ["range", "datetime"])
def test_kinematic_row_reductions(dtype, n_dimensions, index_type):
    """Match individual Series reductions, including their floating-point order."""
    values = np.random.default_rng(11375).normal(size=(30, n_dimensions))
    X = pd.DataFrame((values * 10).astype(dtype).cumsum(axis=0))
    if index_type == "datetime":
        X.index = pd.date_range("2020-01-01", periods=len(X), name="time")

    velocity = X.diff()
    acceleration = velocity.diff()

    def squared_norms(frame):
        return pd.Series([(row**2).sum() for _, row in frame.iterrows()], index=X.index)

    vsq = squared_norms(velocity)
    asq = squared_norms(acceleration)
    cross_term = (velocity.to_numpy() * acceleration.to_numpy()).sum(axis=1) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        curvature = np.sqrt(
            np.abs((vsq.to_numpy() * asq.to_numpy() - cross_term) / vsq.to_numpy() ** 3)
        )
    expected = pd.DataFrame(
        {"v_abs": vsq**0.5, "a_abs": asq**0.5, "curv": curvature}, index=X.index
    )
    expected.iloc[0, 0] = np.nan
    expected.iloc[:2, 1] = np.nan

    actual = KinematicFeatures().fit_transform(X)
    assert_frame_equal(actual, expected, check_exact=True)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_kinematic_stationary_trajectory(dtype):
    """Preserve zero speed/acceleration and undefined curvature for stationary data."""
    X = pd.DataFrame(np.ones((5, 3), dtype=dtype))
    expected = pd.DataFrame(
        {
            "v_abs": [np.nan, 0, 0, 0, 0],
            "a_abs": [np.nan, np.nan, 0, 0, 0],
            "curv": [np.nan] * 5,
        },
        dtype=dtype,
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        actual = KinematicFeatures().fit_transform(X)
    assert_frame_equal(actual, expected, check_exact=True)


@pytest.mark.skipif(
    not run_test_for_class(KinematicFeatures),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("dtype", ["uint8", "uint16", "uint32", "uint64"])
def test_kinematic_unsigned_integer_no_wraparound(dtype):
    """Avoid unsigned integer wraparound when computing differences."""
    data = {"x": [200, 180, 210, 170], "y": [100, 120, 90, 130]}
    features = ["v", "v_abs", "a", "a_abs", "curv"]

    X_unsigned = pd.DataFrame(data, dtype=dtype)
    X_signed = pd.DataFrame(data, dtype="int64")

    actual = KinematicFeatures(features=features).fit_transform(X_unsigned)
    expected = KinematicFeatures(features=features).fit_transform(X_signed)
    assert_frame_equal(actual, expected, check_exact=True)


@pytest.mark.skipif(
    not run_test_for_class(KinematicFeatures),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_kinematic_large_uint64_preserves_differences():
    """Keep exact differences for uint64 series above int64 max."""
    base = 2**63 + 100
    features = ["v", "v_abs", "a", "a_abs", "curv"]
    X_large = pd.DataFrame(
        {"x": [base, base - 20, base + 10, base - 30], "y": [100, 120, 90, 130]},
        dtype="uint64",
    )
    X_signed = pd.DataFrame(
        {"x": [200, 180, 210, 170], "y": [100, 120, 90, 130]}, dtype="int64"
    )

    actual = KinematicFeatures(features=features).fit_transform(X_large)
    expected = KinematicFeatures(features=features).fit_transform(X_signed)
    assert_frame_equal(actual, expected, check_exact=True)


@pytest.mark.skipif(
    not run_test_for_class(KinematicFeatures),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("dtype", ["UInt8", "UInt16", "UInt32", "UInt64"])
def test_kinematic_nullable_unsigned_integer_no_wraparound(dtype):
    """Avoid wraparound for nullable pandas unsigned integer dtypes."""
    data = {"x": [200, 180, 210, 170], "y": [100, 120, 90, 130]}
    features = ["v", "v_abs", "a", "a_abs", "curv"]

    actual = KinematicFeatures(features=features).fit_transform(
        pd.DataFrame(data, dtype=dtype)
    )
    expected = KinematicFeatures(features=features).fit_transform(
        pd.DataFrame(data, dtype="int64")
    )

    for col in expected.columns:
        assert np.allclose(
            actual[col].astype("Float64").to_numpy(dtype=float, na_value=np.nan),
            expected[col].to_numpy(dtype=float, na_value=np.nan),
            equal_nan=True,
        )


@pytest.mark.skipif(
    not run_test_for_class(KinematicFeatures),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("dtype", ["UInt32", "UInt64"])
def test_kinematic_nullable_magnitude_no_overflow(dtype):
    """Avoid Int64 overflow when summing squared nullable derivatives."""
    X = pd.DataFrame({"x": [0, 0, 2**31], "y": [0, 0, 2**31]}, dtype=dtype)
    actual = KinematicFeatures(features=["v_abs", "a_abs"]).fit_transform(X)
    expected_mag = np.sqrt(2.0) * (2**31)

    assert np.isclose(float(actual["v_abs"].iloc[2]), expected_mag)
    assert np.isclose(float(actual["a_abs"].iloc[2]), expected_mag)


@pytest.mark.skipif(
    not run_test_for_class(KinematicFeatures),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("dtype", ["uint64", "UInt64"])
def test_kinematic_wide_span_uint64_preserves_adjacent_diff(dtype):
    """Preserve exact adjacent differences even when total span exceeds int64 max."""
    raw = np.array([0, 2**63, 2**63 + 1], dtype=np.uint64)
    X = pd.DataFrame({"x": pd.Series(raw, dtype=dtype)})
    actual = KinematicFeatures(features=["v"]).fit_transform(X)

    assert pd.isna(actual["v__x"].iloc[0])
    assert actual["v__x"].iloc[1] == float(2**63)
    assert actual["v__x"].iloc[2] == 1.0
