"""Tests for unique string utilities."""

__author__ = ["SaifullahFayyaz12300"]

from sktime.utils.unique_str import _make_strings_unique


def test_make_strings_unique_preserves_underscores():
    """Underscores in the base name are kept and no suffix is skipped."""
    assert _make_strings_unique(["a_b", "a_b_2"], "a_b") == "a_b_3"
    assert _make_strings_unique(["a", "a_2"], "a") == "a_3"
    assert _make_strings_unique(["a", "a_2", "a_3"], "a") == "a_4"
    assert _make_strings_unique(["a"], "a") == "a_2"
    assert _make_strings_unique([], "x") == "x"
    assert _make_strings_unique(["a", "b"], "c") == "c"
