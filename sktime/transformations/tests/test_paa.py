"""PAA transformer test code."""

import numpy as np
import pytest

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.paa import PAA


# Check that exception is raised for bad frames values.
# input types - string, float, negative int, negative float, empty dict.
# correct input is an integer of 1 or more, but less than or equal to series length.
@pytest.mark.skipif(
    not run_test_for_class(PAA),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("bad_frames", ["str", 1.2, -1.2, -1, {}, 0, 11])
def test_bad_input_args(bad_frames):
    """Test that exception is raised for bad num levels."""
    X = np.arange(10).T

    if not isinstance(bad_frames, int):
        for attribute in ["frames", "frame_size"]:
            with pytest.raises(TypeError):
                PAA(**{attribute: bad_frames}).fit(X).transform(X)
    else:
        with pytest.raises(ValueError):
            PAA(bad_frames).fit(X).transform(X)


@pytest.mark.skipif(
    not run_test_for_class(PAA),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "frames,frame_size,expected",
    [
        (1, 0, [4.5]),
        (2, 0, [2, 7]),
        (3, 0, [1.2, 4.5, 7.8]),
        (10, 0, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
        (0, 1, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
        (0, 2, [0.5, 2.5, 4.5, 6.5, 8.5]),
        (0, 3, [1, 4, 7, 9]),
        (0, 10, [4.5]),
    ],
)
def test_output_of_transformer(frames, frame_size, expected):
    """Test that the transformer has changed the data correctly."""
    X = np.arange(10).T
    paa = PAA(frames, frame_size)
    res = paa.fit_transform(X)
    want = np.array(expected, dtype=np.float64).T
    np.testing.assert_array_equal(res, want)


@pytest.mark.skipif(
    not run_test_for_class(PAA),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("n, frames", [(10, 4), (7, 6)])
def test_fractional_frames_match_overlap_weights(n, frames):
    """Test fractional and exact boundaries against explicit overlap weights."""
    X = np.arange(n, dtype=np.float32) ** 2
    expected = []
    for start in range(0, n * frames, n):
        weights = [
            max(0, min(start + n, (i + 1) * frames) - max(start, i * frames))
            for i in range(n)
        ]
        expected.append(np.dot(X, weights) / n)

    result = PAA(frames=frames).fit_transform(X)
    np.testing.assert_allclose(result, expected)
    assert result.dtype == X.dtype


@pytest.mark.skipif(
    not run_test_for_class(PAA),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_fractional_frames_do_not_overflow_integers():
    """Compute fractional frame means even when the integer sum exceeds int64."""
    value = 2_000_000_000_000_000_000
    X = np.full((5, 1), value, dtype=np.int64)
    result = PAA(frames=2).fit_transform(X)
    np.testing.assert_array_equal(result, np.full((2, 1), float(value)))


@pytest.mark.skipif(
    not run_test_for_class(PAA),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "values, dtype, frames",
    [
        ([2**54, 1, -(2**55), 0, 0], np.int64, 2),
        ([2**62, 1, -(2**63), 0, 0], np.int64, 2),
        ([2**64 - 1, 0, 2**63, 1, 0, 5], np.uint64, 4),
        ([0, 3, 2, 0, 4, 1], np.uint64, 4),
        ([-9, 3, -8, 0, -2, 7], np.int16, 4),
    ],
)
def test_fractional_frames_preserve_exact_integer_sums(values, dtype, frames):
    """Use exact overlap sums for both signed and unsigned inputs."""
    n = len(values)
    expected = []
    for start in range(0, n * frames, n):
        total = 0
        for i, value in enumerate(values):
            overlap = max(0, min(start + n, (i + 1) * frames) - max(start, i * frames))
            total += overlap * value
        expected.append(total / n)

    X = np.array(values, dtype=dtype)
    result = PAA(frames=frames).fit_transform(X)
    np.testing.assert_array_equal(result, np.array(expected, dtype=np.float64))
    assert result.dtype == np.float64


@pytest.mark.skipif(
    not run_test_for_class(PAA),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "values, expected",
    [
        ([0, 0, -8e307, 4e307, 6e307], [-1.6e307, 2.4e307]),
        ([np.finfo(float).max] * 5, [np.finfo(float).max] * 2),
        ([5e-324, 5e-324, 0, 1e308, 1e308], [5e-324, 8e307]),
    ],
)
def test_fractional_frames_avoid_floating_point_overflow(values, expected):
    """Average very large floats without scaling down unrelated tiny frames."""
    with np.errstate(over="raise"):
        result = PAA(frames=2).fit_transform(np.array(values, dtype=np.float64))
    np.testing.assert_allclose(result, expected, rtol=1e-15, atol=0)


@pytest.mark.skipif(
    not run_test_for_class(PAA),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_fractional_frames_preserve_complex_dtype(dtype):
    """Keep the dtype and fractional weights for ordinary complex observations."""
    X = np.arange(5, dtype=dtype).reshape(-1, 1) * (1 + 2j)
    result = PAA(frames=2).fit_transform(X)
    expected = np.array([[0.8 + 1.6j], [3.2 + 6.4j]], dtype=dtype)
    np.testing.assert_allclose(result, expected)
    assert result.dtype == dtype


@pytest.mark.skipif(
    not run_test_for_class(PAA),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_fractional_frames_avoid_complex_overflow():
    """Normalize the imaginary contributions before adding them."""
    X = np.array([0, 0, -8e307j, 4e307j, 6e307j], dtype=np.complex128)
    with np.errstate(over="raise", invalid="raise"):
        result = PAA(frames=2).fit_transform(X)
    np.testing.assert_allclose(result, [-1.6e307j, 2.4e307j], rtol=1e-15, atol=0)
    assert result.dtype == X.dtype


@pytest.mark.skipif(
    not run_test_for_class(PAA),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_fractional_frames_scale_complex_components_independently():
    """Keep a subnormal component alongside a component at the float limit."""
    max_value = np.finfo(float).max
    tiny = np.nextafter(0.0, 1.0)
    X = np.full(5, complex(max_value, tiny), dtype=np.complex128)
    with np.errstate(over="raise", invalid="raise"):
        result = PAA(frames=2).fit_transform(X)
    np.testing.assert_allclose(result.real, [max_value] * 2, rtol=1e-15, atol=0)
    np.testing.assert_array_equal(result.imag, [tiny] * 2)
    assert result.dtype == X.dtype


@pytest.mark.skipif(
    not run_test_for_class(PAA),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("unit, sign", [("s", 1), ("ms", -1)])
def test_fractional_frames_preserve_timedelta_dtype(unit, sign):
    """Keep the timedelta unit and round fractional ticks toward zero."""
    dtype = f"timedelta64[{unit}]"
    X = (sign * np.arange(5)).astype(dtype)
    result = PAA(frames=2).fit_transform(X)
    np.testing.assert_array_equal(result, np.array([0, sign * 3], dtype=dtype))
    assert result.dtype == X.dtype


@pytest.mark.skipif(
    not run_test_for_class(PAA),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "values, expected",
    [
        ([0, 1, -(2**62)], [0, -3074457345618258602]),
        ([2**63 - 1] * 3, [2**63 - 1] * 2),
        ([0, "NaT", -4], ["NaT", "NaT"]),
        (["NaT", 1, -4], ["NaT", -2]),
    ],
)
def test_fractional_frames_accumulate_timedelta_ticks_exactly(values, expected):
    """Avoid intermediate overflow and propagate only actual missing durations."""
    dtype = "timedelta64[ns]"
    result = PAA(frames=2).fit_transform(np.array(values, dtype=dtype))
    np.testing.assert_array_equal(result, np.array(expected, dtype=dtype))
    assert result.dtype == np.dtype(dtype)
