# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Machine type converters for scitypes.

Exports
-------
convert_to(obj, to_type: str, as_scitype: str, store=None)
    converts object "obj" to type "to_type", considered as "as_scitype"

convert(obj, from_type: str, to_type: str, as_scitype: str, store=None)
    same as convert_to, without automatic identification of "from_type"

mtype(obj, as_scitype: str)
    returns "from_type" of obj, considered as "as_scitype"
---

Function signature of convert

Parameters
----------
obj : object to convert - any type, should comply with mtype spec for as_scitype
from_type : str - the type to convert "obj" to, a valid mtype string
to_type : str - the type to convert "obj" to, a valid mtype string
as_scitype : str - name of scitype the object "obj" is considered as
store : reference of storage for lossy conversions, default=None (no store)

Returns
-------
converted_obj : to_type - object obj converted to to_type

---

Function signature of convert_to

Parameters
----------
obj : object to convert - any type, should comply with mtype spec for as_scitype
to_type : str - the type to convert "obj" to, a valid mtype string
as_scitype : str - name of scitype the object "obj" is considered as
store : reference of storage for lossy conversions, default=None (no store)

Returns
-------
converted_obj : to_type - object obj converted to to_type

---

Function signature of mtype

Parameters
----------
obj : object to convert - any type, should comply with mtype spec for as_scitype
as_scitype : str - name of scitype the object "obj" is considered as

Returns
-------
str - the type to convert "obj" to, a valid mtype string
    or None, if obj is None
"""

__author__ = ["fkiraly"]

__all__ = [
    "convert",
    "convert_to",
]

from copy import deepcopy
from functools import lru_cache

import numpy as np
import pandas as pd

from sktime.datatypes._check import mtype as infer_mtype
from sktime.datatypes._panel import convert_dict_Panel
from sktime.datatypes._registry import mtype_to_scitype
from sktime.datatypes._series import convert_dict_Series
from sktime.datatypes._table import convert_dict_Table

# conversions obtained via an anchor mtype, applied in this order
# triples (mtype, anchor_mtype, scitype): conversions from and to mtype are
# obtained via anchor_mtype, for all mtypes of scitype, if not defined directly
_EXTENSION_SEQUENCE = [
    ("dask_hierarchical", "pd_multiindex_hier", "Hierarchical"),
    ("polars_hierarchical", "pd_multiindex_hier", "Hierarchical"),
]

# conversions not yet migrated to BaseConverter classes,
# these are function based and merged into the generated convert_dict
_convert_dict_legacy = dict()
_convert_dict_legacy.update(convert_dict_Series)
_convert_dict_legacy.update(convert_dict_Panel)
_convert_dict_legacy.update(convert_dict_Table)


def get_convert_dict(soft_deps="present"):
    """Retrieve convert_dict, caches the first time it is requested.

    This is to avoid repeated, time consuming crawling in generate_convert_dict,
    which would otherwise be called every time convert_dict is requested.

    Parameters
    ----------
    soft_deps : str, optional - one of "present", "all"
        "present" - only conversions with soft dependencies present are included
        "all" - all conversions are included

    Returns
    -------
    convert_dict : dict of (str, str, str) : callable
        dictionary of converters, with keys being tuples of
        (mtype_from, mtype_to, scitype), and values being converters in
        converter signature ``converter(obj, store=None)``
    """
    if soft_deps not in ["present", "all"]:
        raise ValueError(
            "Error in get_convert_dict, soft_deps argument must be 'present' or "
            f"'all', found {soft_deps}"
        )
    convert_dict = generate_convert_dict(soft_deps=soft_deps)
    return convert_dict.copy()


@lru_cache(maxsize=2)
def generate_convert_dict(soft_deps="present"):
    """Generate convert_dict using lookup of BaseConverter classes.

    Collects all ``BaseConverter`` subclasses in ``sktime.datatypes``,
    and adds the function based conversions not yet migrated to classes.
    """
    from skbase.utils.dependencies import _check_estimator_deps

    from sktime.datatypes._base import BaseConverter
    from sktime.utils.retrieval import _all_classes

    classes = _all_classes("sktime.datatypes")
    classes = [x[1] for x in classes]
    classes = [x for x in classes if issubclass(x, BaseConverter)]
    classes = [x for x in classes if not x.__name__.startswith(("Base", "_"))]

    # subset only to converters with soft dependencies present
    if soft_deps == "present":
        classes = [x for x in classes if _check_estimator_deps(x, severity="none")]

    convert_dict = dict(_convert_dict_legacy)
    for cls in classes:
        if not cls.get_class_tag("multiple_conversions", False):
            converters = [cls()]
        else:
            converters = [cls(*pair) for pair in cls.get_conversions()]
        for converter in converters:
            convert_dict[converter._get_key()] = converter

    return _extend_conversions(convert_dict, _EXTENSION_SEQUENCE)


def _extend_conversions(convert_dict, extension_sequence):
    """Add conversions via anchor mtypes to convert_dict.

    For each triple ``(mtype, anchor_mtype, scitype)`` in ``extension_sequence``,
    in order, conversions from and to ``mtype`` and all other mtypes of ``scitype``
    not in ``convert_dict`` are added, as concatenation of the conversion to
    ``anchor_mtype`` and the conversion from ``anchor_mtype``.
    The mtypes of ``scitype`` are looked up in the mtype register.

    Triples are skipped if ``mtype`` and ``anchor_mtype`` are not inter-convertible,
    e.g., if soft dependencies are not present.

    Parameters
    ----------
    convert_dict : dict, with keys (mtype_from, mtype_to, scitype), mutated
    extension_sequence : list of triples (mtype, anchor_mtype, scitype)

    Returns
    -------
    reference to convert_dict, with conversions added
    """
    from sktime.datatypes._convert_utils._convert import _ConverterConcat
    from sktime.datatypes._registry import generate_mtype_list

    for mtype, anchor, scitype in extension_sequence:
        to_anchor = convert_dict.get((mtype, anchor, scitype))
        from_anchor = convert_dict.get((anchor, mtype, scitype))
        if to_anchor is None or from_anchor is None:
            continue

        mtypes = generate_mtype_list(scitype=scitype, soft_deps="all")
        for tp in [x for x in mtypes if x not in (mtype, anchor)]:
            anchor_to_tp = convert_dict.get((anchor, tp, scitype))
            if anchor_to_tp is not None and (mtype, tp, scitype) not in convert_dict:
                convert_dict[(mtype, tp, scitype)] = _ConverterConcat(
                    to_anchor, anchor_to_tp
                )
            tp_to_anchor = convert_dict.get((tp, anchor, scitype))
            if tp_to_anchor is not None and (tp, mtype, scitype) not in convert_dict:
                convert_dict[(tp, mtype, scitype)] = _ConverterConcat(
                    tp_to_anchor, from_anchor
                )

    return convert_dict


def _extend_key_set(keys, mtype, anchor, scitype, mtype_universe):
    """Add conversion keys reachable via anchor mtype to ``keys``."""
    if (mtype, anchor, scitype) not in keys or (anchor, mtype, scitype) not in keys:
        return
    for tp in mtype_universe:
        if tp in (mtype, anchor):
            continue
        if (anchor, tp, scitype) in keys:
            keys.add((mtype, tp, scitype))
        if (tp, anchor, scitype) in keys:
            keys.add((tp, mtype, scitype))


@lru_cache(maxsize=1)
def _get_all_supported_conversion_keys():
    """Return all conversion keys supported when all soft dependencies are present."""
    from sktime.datatypes._registry import generate_mtype_list

    legacy_soft_dep_mtypes = {
        "xr.DataArray",
        "dask_series",
        "pl.DataFrame",
        "pl.LazyFrame",
        "gluonts_ListDataset_series",
        "gluonts_PandasDataset_series",
        "dask_panel",
        "polars_panel",
        "gluonts_ListDataset_panel",
        "gluonts_PandasDataset_panel",
        "polars_eager_table",
        "polars_lazy_table",
    }
    keys = {
        k
        for k in generate_convert_dict(soft_deps="all")
        if k[0] not in legacy_soft_dep_mtypes and k[1] not in legacy_soft_dep_mtypes
    }

    series_mtypes = generate_mtype_list(scitype="Series", soft_deps="all")
    panel_mtypes = generate_mtype_list(scitype="Panel", soft_deps="all")
    table_mtypes = generate_mtype_list(scitype="Table", soft_deps="all")

    for mtype in ("xr.DataArray", "dask_series"):
        keys.add((mtype, "pd.DataFrame", "Series"))
        keys.add(("pd.DataFrame", mtype, "Series"))
        _extend_key_set(keys, mtype, "pd.DataFrame", "Series", series_mtypes)

    keys.update(
        {
            ("pl.DataFrame", "pd.Series", "Series"),
            ("pl.DataFrame", "pd.DataFrame", "Series"),
            ("pd.DataFrame", "pl.DataFrame", "Series"),
            ("pd.Series", "pl.DataFrame", "Series"),
            ("pl.LazyFrame", "pd.DataFrame", "Series"),
            ("pd.DataFrame", "pl.LazyFrame", "Series"),
        }
    )

    for mtype in ("gluonts_ListDataset_series", "gluonts_PandasDataset_series"):
        keys.add(("pd.DataFrame", mtype, "Series"))
        keys.add((mtype, "pd.DataFrame", "Series"))
    for mtype in ("gluonts_ListDataset_series", "gluonts_PandasDataset_series"):
        _extend_key_set(keys, mtype, "pd.DataFrame", "Series", series_mtypes)

    for mtype in ("dask_panel", "polars_panel"):
        keys.add((mtype, "pd-multiindex", "Panel"))
        keys.add(("pd-multiindex", mtype, "Panel"))
        _extend_key_set(keys, mtype, "pd-multiindex", "Panel", panel_mtypes)
    for mtype in ("gluonts_ListDataset_panel", "gluonts_PandasDataset_panel"):
        keys.add(("pd-multiindex", mtype, "Panel"))
        keys.add((mtype, "pd-multiindex", "Panel"))
    for mtype in ("gluonts_ListDataset_panel", "gluonts_PandasDataset_panel"):
        _extend_key_set(keys, mtype, "pd-multiindex", "Panel", panel_mtypes)

    keys.update(
        {
            ("pd_DataFrame_Table", "polars_eager_table", "Table"),
            ("pd_DataFrame_Table", "polars_lazy_table", "Table"),
            ("polars_eager_table", "pd_DataFrame_Table", "Table"),
            ("polars_lazy_table", "pd_DataFrame_Table", "Table"),
            ("polars_lazy_table", "polars_eager_table", "Table"),
            ("polars_eager_table", "polars_lazy_table", "Table"),
        }
    )
    for mtype in ("polars_eager_table", "polars_lazy_table"):
        _extend_key_set(keys, mtype, "pd_DataFrame_Table", "Table", table_mtypes)

    return frozenset(keys)


def convert(
    obj,
    from_type: str,
    to_type: str | list[str],
    as_scitype: str = None,
    store=None,
    store_behaviour: str = None,
    return_to_mtype: bool = False,
):
    """Convert objects between different machine representations, subject to scitype.

    Parameters
    ----------
    obj : object to convert - any type, should comply with mtype spec for as_scitype
    from_type : str - the type to convert "obj" to, a valid mtype string
        valid mtype strings, with explanation, are in datatypes.MTYPE_REGISTER
    to_type : str - the mtype to convert "obj" to, a valid mtype string
        or list of str, this specifies admissible types for conversion to;
        if list, will convert to first mtype of the same scitype as from_mtype
    as_scitype : str, optional - name of scitype the object "obj" is considered as
        default = inferred from from_type
        valid scitype strings, with explanation, are in datatypes.SCITYPE_REGISTER
    store : optional, reference of storage for lossy conversions, default=None (no ref)
        is updated by side effect if not None and store_behaviour="reset" or "update"
    store_behaviour : str, optional, one of None (default), "reset", "freeze", "update"
        "reset" - store is emptied and then updated from conversion
        "freeze" - store is read-only, may be read/used by conversion but not changed
        "update" - store is updated from conversion and retains previous contents
        None - automatic: "update" if store is empty and not None; "freeze", otherwise
    return_to_mtype: bool, optional (default=False)
        if True, also returns the str of the mtype converted to

    Returns
    -------
    converted_obj : to_type - object ``obj`` converted to mtype ``to_type``
        if ``obj`` was ``None``, is ``None``
    to_type : str, only returned if ``return_to_mtype=True``
        mtype of ``converted_obj`` - useful of ``to_type`` was a list

    Raises
    ------
    KeyError if conversion is not implemented
    TypeError or ValueError if inputs do not match specification
    """
    if obj is None:
        return None

    # if to_type is a list, we do the following:
    # if on the list, then don't do a conversion (convert to from_type)
    # if not on the list, we find and convert to first mtype that has same scitype
    to_type = _get_first_mtype_of_same_scitype(
        from_mtype=from_type, to_mtypes=to_type, varname="to_type"
    )

    # input type checks
    if not (
        isinstance(to_type, list) and all(isinstance(item, str) for item in to_type)
    ) and not isinstance(to_type, str):
        raise TypeError("to_type must be a str or list of str")
    if not isinstance(from_type, str):
        raise TypeError("from_type must be a str")
    if as_scitype is None:
        as_scitype = mtype_to_scitype(to_type)
    elif not isinstance(as_scitype, str):
        raise TypeError("as_scitype must be str or None")
    if store is not None and not isinstance(store, dict):
        raise TypeError("store must be a dict or None")
    if store_behaviour not in [None, "reset", "freeze", "update"]:
        raise ValueError(
            'store_behaviour must be one of "reset", "freeze", "update", or None'
        )
    if store_behaviour is None and store == {}:
        store_behaviour = "update"
    if store_behaviour is None and store != {}:
        store_behaviour = "freeze"

    key = (from_type, to_type, as_scitype)
    convert_dict = generate_convert_dict()

    if key not in convert_dict.keys():
        if key in _get_all_supported_conversion_keys():
            from skbase.utils.dependencies import _check_estimator_deps

            from sktime.datatypes._registry import _generate_mtype_cls_list

            for cls in _generate_mtype_cls_list(soft_deps="all"):
                if cls.get_class_tag("name") in (from_type, to_type):
                    _check_estimator_deps(cls, severity="error")

        raise NotImplementedError(
            "no conversion defined from type " + str(from_type) + " to " + str(to_type)
        )
    if store_behaviour == "freeze":
        store = deepcopy(store)
    elif store_behaviour == "reset":
        # note: this is a side effect on store
        store.clear()
    elif store_behaviour == "update":
        # store is passed to convert_obj by reference, unchanged
        # this "elif" is here for clarity, to cover all three values
        pass
    else:
        raise RuntimeError(
            "bug: unreachable condition error, store_behaviour has unexpected value"
        )

    converted_obj = convert_dict[key](obj, store=store)

    if return_to_mtype:
        return converted_obj, to_type
    else:
        return converted_obj


# conversion based on queryable type to specified target
def convert_to(
    obj,
    to_type: str | list[str],
    as_scitype: str | list[str] = None,
    store=None,
    store_behaviour: str = None,
    return_to_mtype: bool = False,
):
    """Convert object to a different machine representation, subject to scitype.

    Parameters
    ----------
    obj : object to convert - any type, should comply with mtype spec for as_scitype
    to_type : str - the mtype to convert "obj" to, a valid mtype string
        or list of str, this specifies admissible types for conversion to;
        if list, will convert to first mtype of the same scitype as obj
        valid mtype strings, with explanation, are in datatypes.MTYPE_REGISTER
    as_scitype : str, optional - name of scitype the object "obj" is considered as
        pre-specifying the scitype reduces the number of checks done in type inference
        valid scitype strings, with explanation, are in datatypes.SCITYPE_REGISTER
        default = inferred from mtype of obj, which is in turn inferred internally
    store : reference of storage for lossy conversions, default=None (no store)
        is updated by side effect if not None and store_behaviour="reset" or "update"
    store_behaviour : str, optional, one of None (default), "reset", "freeze", "update"
        "reset" - store is emptied and then updated from conversion
        "freeze" - store is read-only, may be read/used by conversion but not changed
        "update" - store is updated from conversion and retains previous contents
        None - automatic: "update" if store is empty and not None; "freeze", otherwise
    return_to_mtype: bool, optional (default=False)
        if True, also returns the str of the mtype converted to

    Returns
    -------
    converted_obj : to_type - object obj, or obj converted to target mtype as follows:
        case 1: mtype of obj is equal to to_type, or a list element of to_type
            no conversion happens, converted_obj = obj
        case 2: to_type is a str, and not equal to mtype of obj
            converted_obj is obj converted to to_type
        case 3: to_type is list of str, and mtype of obj is not in that list
            converted_obj is converted to the first mtype in to_type
                that is of same scitype as obj
        case 4: if obj was None, converted_obj is also None
    to_type : str, only returned if ``return_to_mtype=True``
        mtype of ``converted_obj`` - useful of ``to_type`` was a list

    Raises
    ------
    TypeError if machine type of input "obj" is not recognized
    TypeError if to_type contains no mtype compatible with mtype of obj
    KeyError if conversion that would be conducted is not implemented
    TypeError or ValueError if inputs do not match specification
    """
    if obj is None:
        return None

    # input checks on to_type, as_scitype; coerce to_type, as_scitype to lists
    to_type = _check_str_or_list_of_str(to_type, obj_name="to_type")

    # sub-set a preliminary set of as_scitype from to_type, as_scitype
    if as_scitype is not None:
        # if not None, subset to types compatible between to_type and as_scitype
        as_scitype = _check_str_or_list_of_str(as_scitype, obj_name="as_scitype")
        potential_scitypes = mtype_to_scitype(to_type)
        as_scitype = list(set(potential_scitypes).intersection(as_scitype))
    else:
        # if None, infer from to_type
        as_scitype = mtype_to_scitype(to_type)

    # now further narrow down as_scitype by inference from the obj
    from_type = infer_mtype(obj=obj, as_scitype=as_scitype)
    as_scitype = mtype_to_scitype(from_type)

    converted_obj = convert(
        obj=obj,
        from_type=from_type,
        to_type=to_type,
        as_scitype=as_scitype,
        store=store,
        store_behaviour=store_behaviour,
        return_to_mtype=return_to_mtype,
    )

    return converted_obj


def _get_first_mtype_of_same_scitype(from_mtype, to_mtypes, varname="to_mtypes"):
    """Return first mtype in list mtypes that has same scitype as from_mtype.

    Parameters
    ----------
    from_mtype : str - mtype of object to convert from
    to_mtypes : list of str - mtypes to convert to
    varname : str - name of variable to_mtypes, for error message

    Returns
    -------
    to_type : str - first mtype in to_mtypes that has same scitype as from_mtype
    """
    to_mtypes = _check_str_or_list_of_str(to_mtypes, obj_name=varname)

    if not isinstance(to_mtypes, list):
        raise TypeError(f"{varname} must be a str or a list of str")

    # no conversion of from_type is in the list
    if from_mtype in to_mtypes:
        return from_mtype
    # otherwise convert to first element of same scitype
    scitype = mtype_to_scitype(from_mtype)
    same_scitype_mtypes = [
        mtype for mtype in to_mtypes if mtype_to_scitype(mtype) == scitype
    ]
    if len(same_scitype_mtypes) == 0:
        raise TypeError(
            f"{varname} contains no mtype compatible with the scitype of obj, "
            f"which is {scitype}. Value of {varname} is: {to_mtypes}"
        )
    to_type = same_scitype_mtypes[0]
    return to_type


def _conversions_defined(scitype: str):
    """Return an indicator matrix which conversions are defined for scitype.

    Parameters
    ----------
    scitype: str - name of scitype for which conversions are queried
        valid scitype strings, with explanation, are in datatypes.SCITYPE_REGISTER

    Returns
    -------
    conv_df: pd.DataFrame, columns and index is list of mtypes for scitype
            entry of row i, col j is 1 if conversion from i to j is defined,
                                     0 if conversion from i to j is not defined
    """
    convert_dict = generate_convert_dict()
    pairs = [(x[0], x[1]) for x in list(convert_dict.keys()) if x[2] == scitype]
    cols0 = {x[0] for x in list(convert_dict.keys()) if x[2] == scitype}
    cols1 = {x[1] for x in list(convert_dict.keys()) if x[2] == scitype}
    cols = sorted(list(cols0.union(cols1)))

    mat = np.zeros((len(cols), len(cols)), dtype=int)
    nkeys = len(cols)
    for i in range(nkeys):
        for j in range(nkeys):
            if (cols[i], cols[j]) in pairs:
                mat[i, j] = 1

    conv_df = pd.DataFrame(mat, index=cols, columns=cols)

    return conv_df


def _check_str_or_list_of_str(obj, obj_name="obj"):
    """Check whether obj is str or list of str; coerces to list of str."""
    if isinstance(obj, list):
        if not np.all([isinstance(x, str) for x in obj]):
            raise TypeError(f"{obj} must be a str or list of str")
        else:
            return obj
    elif not isinstance(obj, str):
        raise TypeError(f"{obj} must be a str or list of str")
    else:
        return [obj]
