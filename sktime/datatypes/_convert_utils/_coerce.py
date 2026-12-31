"""Coercion utilities for mtypes."""

__author__ = ["fkiraly"]

import pandas as pd


def _is_nullable_numeric(dtype):
    return dtype in ["Int64", "Float64", "boolean"]


def _non_nullable_dtype(series):
    """Keep complete integer columns exact outside float64's safe integer range."""
    if series.dtype == "Int64" and series.size and not series.hasnans:
        if series.min() < -(2**53) or series.max() > 2**53:
            return "int64"
    return "float"


def _coerce_df_dtypes(obj):
    """Coerce pandas objects to non-nullable column types.

    Returns shallow copy and does not mutate input `obj`.

    Parameters
    ----------
    obj: pandas Series or DataFrame, or any object

    Returns
    -------
    obj unchanged, if obj is not pandas Series or DataFrame
    if obj is pandas Series or DataFrame,
        coerces nullable numeric columns to float, using int64 for complete
        Int64 columns containing values outside the exact float64 integer range
    """
    if isinstance(obj, pd.Series):
        if _is_nullable_numeric(obj.dtype):
            return obj.astype(_non_nullable_dtype(obj))
        return obj

    if isinstance(obj, pd.DataFrame):
        dtypes = {
            col: _non_nullable_dtype(obj[col])
            for col, dtype in obj.dtypes.items()
            if _is_nullable_numeric(dtype)
        }
        if dtypes:
            obj = obj.astype(dtypes)
        return obj

    return obj
