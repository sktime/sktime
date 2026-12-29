"""Tests for labelled three-dimensional xarray panels."""

import numpy as np
import pandas as pd
import pytest

from sktime.datatypes import check_is_mtype, convert_to, mtype

xr = pytest.importorskip("xarray")


@pytest.fixture
def panel():
    """Use unsorted case and feature labels and a shared irregular time axis."""
    return xr.DataArray(
        np.arange(24, dtype=float).reshape(4, 2, 3),
        dims=("case", "channel", "time"),
        coords={"case": [8, 3, 7, 2], "channel": ["b", "a"], "time": [0, 2, 5]},
    )


def test_xarray_panel_fit(panel):
    """Fit and predict without manually stripping the coordinates."""
    from sktime.classification.dummy import DummyClassifier

    y = np.array([0, 1, 0, 0])
    fitted = DummyClassifier(strategy="most_frequent").fit(panel, y)
    np.testing.assert_array_equal(fitted.predict(panel), np.zeros(4))
    np.testing.assert_array_equal(convert_to(panel, "numpy3D"), panel.values)


def test_xarray_panel_metadata(panel):
    """Use actual feature names and spacing, including when values are missing."""
    panel.values[0, 0, 0] = np.nan
    assert mtype(panel) == "xarray_panel"
    valid, _, meta = check_is_mtype(panel, "xarray_panel", return_metadata=True)
    assert valid and meta["has_nans"]
    assert meta["feature_names"] == ["b", "a"]
    assert meta["n_instances"] == 4
    assert not meta["is_equally_spaced"]
    assert meta["is_equal_length"]


def test_xarray_panel_roundtrip(panel):
    """Preserve label order and values even with interleaved rows."""
    frame = convert_to(panel, "pd-multiindex")
    assert list(frame.columns) == ["b", "a"]
    np.testing.assert_array_equal(frame.loc[3, 2], panel.sel(case=3, time=2))
    interleaved = frame.sort_index(level=1, sort_remaining=False)
    result = convert_to(interleaved, "xarray_panel")
    xr.testing.assert_equal(result, panel)
    with pytest.raises(ValueError, match="time index"):
        convert_to(frame.iloc[:-1], "xarray_panel")


def test_xarray_panel_unlabelled():
    """Implicit dimension indexes have the same order as numpy3D."""
    data = np.arange(12).reshape(2, 1, 6)
    arr = xr.DataArray(data)
    assert mtype(arr) == "xarray_panel"
    np.testing.assert_array_equal(convert_to(arr, "numpy3D"), data)
    assert convert_to(arr, "pd-multiindex").shape == (12, 1)
    assert mtype(convert_to(data, "xarray_panel", as_scitype="Panel")) == "xarray_panel"


def test_xarray_panel_validation(panel):
    """Reject ambiguous axes and keep two-dimensional series distinct."""
    assert not check_is_mtype(panel.assign_coords(time=[2, 0, 5]), "xarray_panel")
    assert not check_is_mtype(panel.assign_coords(case=[1, 1, 2, 3]), "xarray_panel")
    dates = pd.date_range("2024", periods=3, freq="D")
    dated = panel.assign_coords(time=dates)
    assert check_is_mtype(dated, "xarray_panel")
    assert mtype(dated.isel(case=0).transpose()) == "xr.DataArray"


def test_xarray_panel_irregular_grid(panel):
    """Different time coordinates are ambiguous even for equal-length cases."""
    frame = convert_to(panel, "pd-multiindex")
    labels = list(frame.index)
    labels[-1] = (2, 6)
    frame.index = pd.MultiIndex.from_tuples(labels)
    with pytest.raises(ValueError, match="time index"):
        convert_to(frame, "xarray_panel")


@pytest.mark.parametrize("metadata", [False, True, "feature_kind", "dtypekind_dfip"])
def test_xarray_panel_unsupported_dtype(panel, metadata):
    """Requesting metadata should not change validation or raise for complex data."""
    result = check_is_mtype(
        panel.astype(complex), "xarray_panel", return_metadata=metadata
    )
    if metadata:
        valid, msg, _ = result
        assert not valid and "complex" in str(msg)
    else:
        assert not result


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
@pytest.mark.parametrize("at_limit", [True, False])
def test_xarray_panel_integer_precision(panel, dtype, at_limit):
    """Accept exact mixed numeric conversions but never silently round counts."""
    frame = convert_to(panel, "pd-multiindex")
    frame["b"] = np.full(len(frame), 2**53, dtype=dtype)
    result = convert_to(frame, "xarray_panel")
    assert int(result.values[0, 0, 0]) == 2**53
    frame.iloc[0, 0] = np.iinfo(dtype).max if at_limit else 2**53 + 1
    with pytest.raises(ValueError, match="precision"):
        convert_to(frame, "xarray_panel")


def test_missing_case_label(panel):
    """Grouping a multi-index by instance would silently omit a missing label."""
    panel = panel.assign_coords(case=[8, np.nan, 7, 2])
    assert not check_is_mtype(panel, "xarray_panel")


@pytest.mark.parametrize("source", ["numpy3D", "pd-multiindex"])
def test_complex_conversion(panel, source):
    """A conversion must not produce an invalid xarray panel."""
    obj = convert_to(panel, source).astype(complex)
    with pytest.raises(ValueError, match="complex"):
        convert_to(obj, "xarray_panel", as_scitype="Panel")


@pytest.mark.parametrize("cases,time", [(0, 3), (4, 0), (0, 0)])
def test_empty_xarray_panel_roundtrip(panel, cases, time):
    """Retain the other axis, including its order, when there are no rows."""
    empty = panel.isel(case=slice(cases), time=slice(time))
    frame = convert_to(empty, "pd-multiindex")
    assert check_is_mtype(frame, "pd-multiindex")
    xr.testing.assert_equal(convert_to(frame, "xarray_panel"), empty)
