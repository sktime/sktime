"""Tests for IndepDist pairwise panel transformer."""

__author__ = ["shubham5080"]

import numpy as np

from sktime.datatypes import convert_to
from sktime.dists_kernels.dtw import DtwDist
from sktime.dists_kernels.indep import IndepDist
from sktime.utils._testing.panel import _make_panel_X


def test_indep_pd_multiindex_inner_mtype():
    """IndepDist should use pd-multiindex only (no nested_univ)."""
    dist = IndepDist(DtwDist())
    assert dist.get_tag("X_inner_mtype") == ["pd-multiindex"]

    X = _make_panel_X(
        n_instances=4, n_columns=2, n_timepoints=5, random_state=0, all_positive=True
    )
    X = convert_to(X, to_type="pd-multiindex")
    X2 = _make_panel_X(
        n_instances=3, n_columns=2, n_timepoints=5, random_state=1, all_positive=True
    )
    X2 = convert_to(X2, to_type="pd-multiindex")

    mat = dist.fit(X).transform(X, X2)
    assert isinstance(mat, np.ndarray)
    assert mat.shape == (4, 3)
