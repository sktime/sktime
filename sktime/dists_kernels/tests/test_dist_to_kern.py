"""Tests for KernelFromDist and DistFromKernel."""

__author__ = ["shubham5080"]

import numpy as np
import pandas as pd
import pytest

from sktime.datatypes import convert_to
from sktime.dists_kernels.dist_to_kern import DistFromKernel, KernelFromDist
from sktime.dists_kernels.dtw import DtwDist
from sktime.utils._testing.panel import _make_panel_X


@pytest.mark.parametrize("cls", [KernelFromDist, DistFromKernel])
def test_drops_nested_univ(cls):
    """Estimators should not list nested_univ and should prefer numpy3D."""
    est = cls(DtwDist())
    inner = est.get_tag("X_inner_mtype")
    assert "nested_univ" not in inner
    assert set(inner) == {"numpy3D", "df-list", "pd-multiindex"}
    assert inner[0] == "numpy3D"

    X = convert_to(
        _make_panel_X(n_instances=4, n_columns=2, n_timepoints=5, random_state=0),
        to_type="numpy3D",
    )
    X2 = convert_to(
        _make_panel_X(n_instances=3, n_columns=2, n_timepoints=5, random_state=1),
        to_type="numpy3D",
    )
    mat = est.fit(X).transform(X, X2)
    assert mat.shape == (4, 3)


@pytest.mark.parametrize("cls", [KernelFromDist, DistFromKernel])
def test_nested_distinct_time_index(cls):
    """Nested columns with different time indexes keep positional values."""
    X = pd.DataFrame(
        {
            "a": [
                pd.Series([1.0, 2.0, 3.0], index=[0, 1, 2]),
                pd.Series([4.0, 5.0, 6.0], index=[0, 1, 2]),
            ],
            "b": [
                pd.Series([10.0, 20.0, 30.0], index=[3, 4, 5]),
                pd.Series([40.0, 50.0, 60.0], index=[3, 4, 5]),
            ],
        }
    )
    est = cls(DtwDist())
    mat = est.fit(X).transform(X)
    assert mat.shape == (2, 2)
    assert np.isfinite(mat).all()
    assert mat[0, 0] == mat[1, 1]


@pytest.mark.parametrize("cls", [KernelFromDist, DistFromKernel])
def test_supported_multiindex_keeps_instance_grouping(cls):
    """Interleaved pd-multiindex input is not reshaped into numpy3D."""
    from sktime.dists_kernels.compose_tab_to_panel import AggrDist
    from sktime.dists_kernels.scipy_dist import ScipyDist

    idx = pd.MultiIndex.from_tuples([(0, 0), (1, 0), (0, 1), (1, 1)])
    X = pd.DataFrame({"v": [0.0, 10.0, 1.0, 11.0]}, index=idx)
    est = cls(AggrDist(ScipyDist()))
    mat = est.fit(X).transform(X)
    ref = AggrDist(ScipyDist()).transform(X)
    assert mat.shape == (2, 2)
    # wrapped distance sees the original grouping
    if cls is DistFromKernel:
        np.testing.assert_allclose(mat, ref)
    else:
        # kernel transform is a function of the same distances
        np.testing.assert_allclose(
            est.dist.transform(X),
            ref,
        )


@pytest.mark.parametrize("cls", [KernelFromDist, DistFromKernel])
def test_nested_unequal_length(cls):
    """Nested unequal-length input still works via a ragged representation."""
    from sktime.dists_kernels.dummy import ConstantPwTrafoPanel

    X = pd.DataFrame({"a": [pd.Series([1.0, 2.0]), pd.Series([3.0, 4.0, 5.0])]})
    mat = cls(ConstantPwTrafoPanel(constant=1.0)).fit(X).transform(X)
    assert mat.shape == (2, 2)
