"""Tests for CombinedDistance pairwise panel compositor."""

__author__ = ["shubham5080"]

import numpy as np

from sktime.datatypes import convert_to
from sktime.dists_kernels.algebra import CombinedDistance
from sktime.dists_kernels.dtw import DtwDist
from sktime.utils._testing.panel import _make_panel_X


def test_combined_distance_drops_nested_univ():
    """CombinedDistance should not list nested_univ as an inner mtype."""
    dist = CombinedDistance([DtwDist(), DtwDist(weighted=True)], "+")
    inner = dist.get_tag("X_inner_mtype")
    assert "nested_univ" not in inner
    assert set(inner) == {"pd-multiindex", "df-list", "numpy3D"}

    X = _make_panel_X(
        n_instances=4, n_columns=2, n_timepoints=5, random_state=0, all_positive=True
    )
    X = convert_to(X, to_type="numpy3D")
    X2 = _make_panel_X(
        n_instances=3, n_columns=2, n_timepoints=5, random_state=1, all_positive=True
    )
    X2 = convert_to(X2, to_type="numpy3D")

    mat = dist.fit(X).transform(X, X2)
    assert isinstance(mat, np.ndarray)
    assert mat.shape == (4, 3)
