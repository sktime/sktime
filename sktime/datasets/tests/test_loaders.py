"""Test functions for loose loaders."""

__author__ = ["fkiraly"]

__all__ = []


import pytest
from skbase.utils.dependencies import _check_soft_dependencies


@pytest.mark.skipif(
    not _check_soft_dependencies("statsmodels", severity="none"),
    reason="skip test if required soft dependency not available",
)
def test_load_macroeconomic():
    """Test that load_macroeconomic runs."""
    from sktime.datasets import load_macroeconomic

    load_macroeconomic()


@pytest.mark.parametrize("use_custom_folder", [False, True])
def test_load_fpp3_temp_folder(monkeypatch, tmp_path, use_custom_folder):
    """Check that load_fpp3 forwards its temporary directory to the loader."""
    from sktime.datasets import _fpp3_loaders, load_fpp3

    result = object()
    expected_folder = str(tmp_path) if use_custom_folder else None

    def load(dataset, *, temp_folder, robust):
        assert dataset == "olympic_running"
        assert temp_folder == expected_folder
        assert robust is True
        return result

    monkeypatch.setattr(_fpp3_loaders, "_load_fpp3", load)
    kwargs = {"temp_folder": expected_folder} if use_custom_folder else {}
    assert load_fpp3("olympic_running", **kwargs) is result
