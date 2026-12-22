# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for strtobool utility."""

import pytest

from sktime.tests.test_switch import run_test_for_class
from sktime.utils.strtobool import strtobool


@pytest.mark.skipif(
    not run_test_for_class(strtobool),
    reason="run test incrementally (if requested)",
)
@pytest.mark.parametrize(
    "val",
    ["y", "yes", "t", "true", "on", "1", "Y", "YES", "True", "On"],
)
def test_strtobool_true_values(val):
    """Test that valid truthy strings coerce to int 1."""
    result = strtobool(val)
    assert result == 1
    assert type(result) is int


@pytest.mark.skipif(
    not run_test_for_class(strtobool),
    reason="run test incrementally (if requested)",
)
@pytest.mark.parametrize(
    "val",
    ["n", "no", "f", "false", "off", "0", "N", "NO", "False", "Off"],
)
def test_strtobool_false_values(val):
    """Test that valid falsy strings coerce to int 0."""
    result = strtobool(val)
    assert result == 0
    assert type(result) is int


@pytest.mark.skipif(
    not run_test_for_class(strtobool),
    reason="run test incrementally (if requested)",
)
@pytest.mark.parametrize(
    "val",
    ["", "maybe", "2", "-1", "yes ", " true", "true!"],
)
def test_strtobool_invalid_values_raise(val):
    """Test that invalid truth strings raise ValueError."""
    with pytest.raises(ValueError, match="invalid truth value"):
        strtobool(val)
