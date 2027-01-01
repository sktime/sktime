"""Testing weighted statistics utilities."""

import numpy as np
import pytest

from sktime.tests.test_switch import run_test_module_changed
from sktime.utils.stats import _weighted_percentile


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.utils"]),
    reason="Run if utils module has changed.",
)
@pytest.mark.parametrize("n", [1, 2, 7, 8])
def test_weighted_percentile_median(n):
    """Test that the weighted median agrees with np.median.

    With equal weights, the result must equal ``np.median``, also for even ``n``.
    With integer weights, the result must equal ``np.median`` of the values
    repeated as often as their weight.
    """
    rng = np.random.default_rng(42)
    x = rng.normal(size=n)
    k = rng.integers(1, 4, size=n)

    assert np.isclose(_weighted_percentile(x, np.ones(n)), np.median(x))
    assert np.isclose(_weighted_percentile(x, k), np.median(np.repeat(x, k)))

    X = rng.normal(size=(n, 3))
    assert np.allclose(_weighted_percentile(X, np.ones(n)), np.median(X, axis=0))

    assert np.isclose(_weighted_percentile(x, np.ones(n), 0), x.min())
    assert np.isclose(_weighted_percentile(x, np.ones(n), 100), x.max())


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.utils"]),
    reason="Run if utils module has changed.",
)
@pytest.mark.parametrize("scale", [0.1, 1 / 3, 1 / 7])
@pytest.mark.parametrize("percentile", [10, 25, 50, 75, 90])
def test_weighted_percentile_scaled_weights(scale, percentile):
    """Test that scaling equal weights does not change the percentile.

    The cumulative sum of non-integer weights has rounding error, which must
    not move a value that lies exactly on the percentile.
    """
    x = np.arange(8.0)
    expected = _weighted_percentile(x, np.ones(8), percentile)
    assert np.isclose(_weighted_percentile(x, np.full(8, scale), percentile), expected)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.utils"]),
    reason="Run if utils module has changed.",
)
@pytest.mark.parametrize("dtype", [np.uint8, np.int8, np.uint64])
def test_weighted_percentile_integer_dtypes(dtype):
    """Test that integer input, including unsigned, gives np.median."""
    values = [0, 5, 9, 2] if dtype != np.int8 else [-128, 5, 9, 2]
    x = np.array(values, dtype=dtype)
    assert np.isclose(_weighted_percentile(x, np.ones(4)), np.median(values))


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.utils"]),
    reason="Run if utils module has changed.",
)
def test_weighted_percentile_edge_values():
    """Test that extrema stay exact, and boolean and large values work."""
    x = np.array([0.0, 1.0])
    assert _weighted_percentile(x, [1.0, 5e-16], 100) == 1.0
    assert _weighted_percentile(x, [5e-16, 1.0], 0) == 0.0

    big = 2**53 + 1
    assert int(_weighted_percentile(np.array([big]), [1.0], 0)) == big
    assert int(_weighted_percentile(np.array([big]), [1.0], 100)) == big

    assert _weighted_percentile(np.array([False, True]), [1, 1]) == 0.5
    assert _weighted_percentile(np.array([1e308, 1e308]), [1, 1]) == 1e308

    tiny = np.nextafter(0.0, 1.0)
    assert _weighted_percentile(np.array([tiny, 2 * tiny]), [1, 1]) == np.median(
        [tiny, 2 * tiny]
    )
    # exact integer weights: repeating the values gives an odd count, median 10
    assert _weighted_percentile(np.array([0.0, 10.0]), [2**50, 2**50 + 1]) == 10.0
