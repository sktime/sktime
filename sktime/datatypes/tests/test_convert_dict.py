"""Tests for the converter registry, get_convert_dict and BaseConverter entries."""

__author__ = ["PragnyaKhandelwal"]

import pytest

from sktime.datatypes._base import BaseConverter
from sktime.datatypes._convert import get_convert_dict
from sktime.tests.test_switch import run_test_module_changed
from sktime.utils.dependencies import _check_soft_dependencies

SCITYPES = ["Series", "Panel", "Hierarchical", "Table", "Proba"]


@pytest.mark.skipif(
    not run_test_module_changed("sktime.datatypes"),
    reason="Test only if sktime.datatypes or utils.parallel has been changed",
)
def test_get_convert_dict_returns_copy():
    """Test that get_convert_dict returns a copy, not the cached dict."""
    convert_dict = get_convert_dict()
    convert_dict.clear()
    assert len(get_convert_dict()) > 0


@pytest.mark.skipif(
    not run_test_module_changed("sktime.datatypes"),
    reason="Test only if sktime.datatypes or utils.parallel has been changed",
)
@pytest.mark.parametrize("soft_deps", ["present", "all"])
def test_convert_dict_keys_and_values(soft_deps):
    """Test that keys are (mtype_from, mtype_to, scitype) and values callable."""
    convert_dict = get_convert_dict(soft_deps=soft_deps)
    for key, converter in convert_dict.items():
        assert isinstance(key, tuple) and len(key) == 3
        assert callable(converter)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.datatypes"),
    reason="Test only if sktime.datatypes or utils.parallel has been changed",
)
@pytest.mark.parametrize("scitype", SCITYPES)
def test_conversions_are_baseconverters(scitype):
    """Test that conversions are BaseConverter matching their key."""
    convert_dict = get_convert_dict(soft_deps="all")
    keys = [k for k in convert_dict if k[2] == scitype]
    assert len(keys) > 0

    for key in keys:
        converter = convert_dict[key]
        mtype_from, mtype_to, _ = key
        assert isinstance(converter, BaseConverter), f"{key} is not a BaseConverter"
        assert converter.get_tag("mtype_from") == mtype_from
        assert converter.get_tag("mtype_to") == mtype_to
        assert converter._get_key() == key


@pytest.mark.skipif(
    not run_test_module_changed("sktime.datatypes"),
    reason="Test only if sktime.datatypes or utils.parallel has been changed",
)
def test_soft_dep_conversions_included_with_all():
    """Test that soft dependency conversions are included with soft_deps="all"."""
    convert_dict = get_convert_dict(soft_deps="all")
    expected = [
        ("dask_hierarchical", "pd_multiindex_hier", "Hierarchical"),
        ("pd_multiindex_hier", "dask_hierarchical", "Hierarchical"),
        ("polars_hierarchical", "pd_multiindex_hier", "Hierarchical"),
        ("pd_multiindex_hier", "polars_hierarchical", "Hierarchical"),
        ("dask_hierarchical", "polars_hierarchical", "Hierarchical"),
        ("polars_hierarchical", "dask_hierarchical", "Hierarchical"),
    ]
    for key in expected:
        assert key in convert_dict


@pytest.mark.skipif(
    not run_test_module_changed("sktime.datatypes")
    or not _check_soft_dependencies(["dask", "polars"], severity="none"),
    reason="Test only if sktime.datatypes changed, and if dask and polars present",
)
def test_extend_conversions():
    """Test _extend_conversions adds conversions via the anchor, in one place.

    Conversions already defined are not overwritten, and triples whose mtype is not
    inter-convertible with the anchor are skipped.
    """
    from sktime.datatypes._convert import _extend_conversions
    from sktime.datatypes._convert_utils._convert import _ConverterConcat
    from sktime.datatypes._hierarchical._convert import (
        HierarchicalDaskToPdMultiIndex,
        HierarchicalPdMultiIndexToDask,
        HierarchicalPdMultiIndexToPolars,
        HierarchicalPolarsToPdMultiIndex,
    )

    sc = "Hierarchical"
    converters = [
        HierarchicalDaskToPdMultiIndex(),
        HierarchicalPdMultiIndexToDask(),
        HierarchicalPolarsToPdMultiIndex(),
        HierarchicalPdMultiIndexToPolars(),
    ]
    convert_dict = {c._get_key(): c for c in converters}
    n_before = len(convert_dict)

    sequence = [
        ("dask_hierarchical", "pd_multiindex_hier", sc),
        ("polars_hierarchical", "pd_multiindex_hier", sc),
        ("not_an_mtype", "pd_multiindex_hier", sc),
    ]
    convert_dict = _extend_conversions(convert_dict, sequence)

    assert len(convert_dict) == n_before + 2
    for key in [
        ("dask_hierarchical", "polars_hierarchical", sc),
        ("polars_hierarchical", "dask_hierarchical", sc),
    ]:
        converter = convert_dict[key]
        assert isinstance(converter, _ConverterConcat)
        assert converter._get_key() == key
    for converter in converters:
        assert convert_dict[converter._get_key()] is converter


@pytest.mark.skipif(
    not run_test_module_changed("sktime.datatypes")
    or not _check_soft_dependencies("xarray", severity="none"),
    reason="Test only if sktime.datatypes changed, and if xarray is present",
)
def test_xarray_to_pandas_does_not_mutate_input():
    """Test xr.DataArray to pd.DataFrame removes default names, not in the input."""
    import numpy as np
    import xarray as xr

    from sktime.datatypes import convert

    coords = {"dim_0": [0, 1, 2], "dim_1": ["a", "b"]}
    X = xr.DataArray(np.arange(6.0).reshape(3, 2), coords=coords)

    Xt = convert(X, "xr.DataArray", "pd.DataFrame", "Series")

    assert Xt.index.name is None and Xt.columns.name is None
    assert X.indexes["dim_0"].name == "dim_0"
    assert X.indexes["dim_1"].name == "dim_1"
