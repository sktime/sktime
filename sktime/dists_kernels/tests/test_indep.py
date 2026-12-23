"""Tests for IndepDist pairwise panel transformer."""

__author__ = ["shubham5080"]

import numpy as np
import pandas as pd

from sktime.datatypes import convert_to
from sktime.dists_kernels.dtw import DtwDist
from sktime.dists_kernels.dummy import ConstantPwTrafoPanel
from sktime.dists_kernels.indep import IndepDist
from sktime.utils._testing.panel import _make_panel_X


def test_indep_drops_nested_univ():
    """IndepDist should not list nested_univ; df-list is preferred."""
    inner = IndepDist(DtwDist()).get_tag("X_inner_mtype")
    assert "nested_univ" not in inner
    assert set(inner) == {"df-list", "pd-multiindex"}
    assert inner[0] == "df-list"


def test_indep_numpy3d_input():
    """numpy3D public input still works and matches the pd-multiindex result."""
    X = _make_panel_X(
        n_instances=4, n_columns=2, n_timepoints=5, random_state=0, all_positive=True
    )
    X2 = _make_panel_X(
        n_instances=3, n_columns=2, n_timepoints=5, random_state=1, all_positive=True
    )
    dist = IndepDist(DtwDist())
    mat_np = dist.transform(
        convert_to(X, to_type="numpy3D"), convert_to(X2, to_type="numpy3D")
    )
    mat_mi = dist.transform(
        convert_to(X, to_type="pd-multiindex"), convert_to(X2, to_type="pd-multiindex")
    )
    assert mat_np.shape == (4, 3)
    np.testing.assert_allclose(mat_np, mat_mi)


def test_indep_nested_distinct_time_index():
    """Nested panels keep values when columns use different time indexes."""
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
    # conversion must not drop column-b observations
    X_list = convert_to(X, to_type="df-list")
    assert X_list[0]["b"].dropna().tolist() == [10.0, 20.0, 30.0]
    assert X_list[1]["b"].dropna().tolist() == [40.0, 50.0, 60.0]

    mat = IndepDist(DtwDist()).fit(X).transform(X)
    assert mat.shape == (2, 2)
    assert np.isfinite(mat).all()


def test_indep_keeps_instances_with_missing_values():
    """Genuine NaN observations keep instance identity."""
    from sktime.dists_kernels.dummy import ConstantPwTrafoPanel

    idx = pd.MultiIndex.from_tuples([(0, 0), (0, 1), (1, 0), (1, 1)])
    X = pd.DataFrame({"a": [np.nan, np.nan, 1.0, 2.0]}, index=idx)
    mat = IndepDist(ConstantPwTrafoPanel(constant=1.0)).fit(X).transform(X)
    assert mat.shape == (2, 2)


def test_indep_nested_unequal_length():
    """Unequal-length input is preserved (ragged df-list representation)."""
    X = [
        pd.DataFrame({"a": [1.0, 2.0]}),
        pd.DataFrame({"a": [3.0, 4.0, 5.0]}),
    ]
    mat = IndepDist(ConstantPwTrafoPanel(constant=1.0)).fit(X).transform(X)
    np.testing.assert_allclose(mat, np.ones((2, 2)))


def test_indep_named_variables_aligned_by_label():
    """Variables are paired by name, so reordering X2's columns changes nothing."""
    X = pd.DataFrame(
        {
            "a": [pd.Series([0.0, 0.0, 0.0]), pd.Series([0.0, 0.0, 0.0])],
            "b": [pd.Series([10.0, 10.0, 10.0]), pd.Series([10.0, 10.0, 10.0])],
        }
    )
    dist = IndepDist(DtwDist())
    mat = dist.transform(X, X[["b", "a"]])
    np.testing.assert_allclose(mat, np.zeros((2, 2)))


def test_indep_mixed_input_representations():
    """X and X2 may arrive in different mtypes."""
    X = _make_panel_X(
        n_instances=3, n_columns=2, n_timepoints=5, random_state=0, all_positive=True
    )
    X_mi = convert_to(X, to_type="pd-multiindex")
    X_np = convert_to(X, to_type="numpy3D")
    dist = IndepDist(DtwDist())
    ref = dist.transform(X_mi, X_mi)
    np.testing.assert_allclose(dist.transform(X_np, X_mi), ref)
    np.testing.assert_allclose(dist.transform(X_mi, X_np), ref)

    # custom DataFrame names vs unlabeled numpy columns pair by position
    X_named = X_mi.rename(columns={c: f"named_{i}" for i, c in enumerate(X_mi.columns)})
    ref_named = dist.transform(X_named, X_named)
    np.testing.assert_allclose(dist.transform(X_named, X_np), ref_named)
    np.testing.assert_allclose(dist.transform(X_np, X_named), ref_named)


def test_indep_df_list_different_variable_sets():
    """df-list instances may use different variable names."""
    from sktime.dists_kernels.dummy import ConstantPwTrafoPanel

    X = [pd.DataFrame({"a": [1.0, 2.0]}), pd.DataFrame({"b": [3.0, 4.0]})]
    mat = IndepDist(ConstantPwTrafoPanel(constant=1.0)).fit(X).transform(X)
    assert mat.shape == (2, 2)

