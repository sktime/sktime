"""Tests for IndepDist pairwise panel transformer."""

__author__ = ["shubham5080"]

import numpy as np
import pandas as pd

from sktime.datatypes import convert_to
from sktime.dists_kernels.dtw import DtwDist
from sktime.dists_kernels.indep import IndepDist
from sktime.utils._testing.panel import _make_panel_X


def test_indep_drops_nested_univ():
    """IndepDist should not list nested_univ; prefer numpy3D."""
    dist = IndepDist(DtwDist())
    inner = dist.get_tag("X_inner_mtype")
    assert "nested_univ" not in inner
    assert set(inner) == {"numpy3D", "pd-multiindex"}
    assert inner[0] == "numpy3D"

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


def test_indep_nested_distinct_time_index():
    """Nested equal-length panels with distinct time indexes still transform."""
    X = pd.DataFrame(
        {
            "a": [
                pd.Series([1.0, 2.0, 3.0], index=[0, 1, 2]),
                pd.Series([4.0, 5.0, 6.0], index=[10, 11, 12]),
            ]
        }
    )
    mat = IndepDist(DtwDist()).fit(X).transform(X)
    assert mat.shape == (2, 2)
    assert np.isfinite(mat).all()


def test_indep_nested_preserves_per_variable_observations():
    """Variables with different indexes keep all samples via numpy3D path."""
    X = pd.DataFrame(
        {
            "a": [
                pd.Series([1.0, 2.0, 3.0], index=[0, 1, 2]),
                pd.Series([4.0, 5.0, 6.0], index=[0, 1, 2]),
            ],
            "b": [
                pd.Series([10.0, 20.0, 30.0], index=[1, 2, 3]),
                pd.Series([40.0, 50.0, 60.0], index=[1, 2, 3]),
            ],
        }
    )
    mat = IndepDist(DtwDist()).fit(X).transform(X)
    assert mat.shape == (2, 2)
    assert np.isfinite(mat).all()
