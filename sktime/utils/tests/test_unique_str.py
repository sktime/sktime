# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for unique_str utility."""

import pytest

from sktime.utils.unique_str import _make_strings_unique


@pytest.mark.parametrize(
    "strlist,new_str,expected",
    [
        ([], "a", "a"),
        (["a", "b"], "c", "c"),
        (("a", "b"), "c", "c"),
        (["a", "b"], "a", "a_2"),
        (("a", "b"), "a", "a_2"),
        (["a", "a_2"], "a", "a_4"),
        (["a", "a_2", "a_4"], "a", "a_6"),
        (["my_col"], "my_col", "my_col_2"),
        (["my_col", "my_col_2"], "my_col", "mycol_4"),
    ],
)
def test_make_strings_unique(strlist, new_str, expected):
    """Test that _make_strings_unique returns a unique string for given inputs."""
    result = _make_strings_unique(strlist, new_str)
    assert result == expected
    assert result not in strlist


def test_make_strings_unique_non_unique_list_raises():
    """Test that a non-unique strlist raises AssertionError."""
    with pytest.raises(AssertionError, match="strlist must be unique"):
        _make_strings_unique(["a", "a"], "b")
