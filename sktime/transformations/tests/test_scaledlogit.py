# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""ScaledLogit transform unit tests."""

__author__ = ["ltsaprounis"]

import numpy as np
import pytest

from sktime.datasets import load_airline
from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.scaledlogit import ScaledLogitTransformer
from sktime.utils.warnings import warn

TEST_SERIES = np.array([30, 40, 60])


@pytest.mark.skipif(
    not run_test_for_class(ScaledLogitTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "lower, upper, output",
    [
        (10, 70, np.log((TEST_SERIES - 10) / (70 - TEST_SERIES))),
        (None, 70, -np.log(70 - TEST_SERIES)),
        (10, None, np.log(TEST_SERIES - 10)),
        (None, None, TEST_SERIES),
    ],
)
def test_scaledlogit_transform(lower, upper, output):
    """Test that we get the right output."""
    transformer = ScaledLogitTransformer(lower, upper)
    y_transformed = transformer.fit_transform(TEST_SERIES)
    assert np.all(output == y_transformed)


@pytest.mark.skipif(
    not run_test_for_class(ScaledLogitTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "lower, upper, message",
    [
        (
            0,
            300,
            (
                "X in ScaledLogitTransformer should not have values greater"
                "than upper_bound"
            ),
        ),
        (
            300,
            700,
            "X in ScaledLogitTransformer should not have values lower than lower_bound",
        ),
    ],
)
def test_scaledlogit_bound_errors(lower, upper, message):
    """Tests all exceptions."""
    y = load_airline()
    with pytest.warns(RuntimeWarning):
        ScaledLogitTransformer(lower, upper).fit_transform(y)
        warn(message, RuntimeWarning)


@pytest.mark.skipif(
    not run_test_for_class(ScaledLogitTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_scaledlogit_inverse_transform_extreme_values():
    """inverse_transform stays finite and within bounds on extreme values."""
    transformer = ScaledLogitTransformer(lower_bound=10, upper_bound=70)
    transformer.fit(np.array([30.0, 40.0, 60.0]))
    out = transformer.inverse_transform(np.array([-1000.0, 0.0, 1000.0]))
    np.testing.assert_allclose(out, np.array([10.0, 40.0, 70.0]))

    wide = ScaledLogitTransformer(lower_bound=-1e20, upper_bound=-1.0)
    wide.fit(np.array([-10.0, -5.0]))
    wide_out = wide.inverse_transform(np.array([40.0]))
    assert np.isfinite(wide_out).all()
    assert wide_out[0] <= -1.0

    extreme = ScaledLogitTransformer(lower_bound=-1e308, upper_bound=1e308)
    extreme.fit(np.array([-1.0, 1.0]))
    extreme_out = extreme.inverse_transform(np.array([0.0]))
    assert extreme_out[0] == 0.0

    uint_out = transformer.inverse_transform(np.array([[2]], dtype=np.uint8))
    np.testing.assert_allclose(
        uint_out, transformer.inverse_transform(np.array([[2.0]]))
    )
