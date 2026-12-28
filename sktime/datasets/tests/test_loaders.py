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
    """Check that the dimension tag matches the loaded data."""
    from sktime.datasets import load_macroeconomic
    from sktime.datasets.forecasting import Macroeconomic

    y = load_macroeconomic()
    assert y.shape[1] == 12
    assert Macroeconomic.get_class_tag("n_dimensions") == y.shape[1]
    
