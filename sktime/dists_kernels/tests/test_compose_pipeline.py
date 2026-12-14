"""Tests for PwTrafoPanelPipeline pairwise panel compositor."""

__author__ = ["shubham5080"]

import numpy as np
import pandas as pd

from sktime.datatypes import convert_to
from sktime.dists_kernels.compose import PwTrafoPanelPipeline
from sktime.dists_kernels.dtw import DtwDist
from sktime.transformations.exponent import ExponentTransformer
from sktime.utils._testing.panel import _make_panel_X


def test_pwtrafo_panel_pipeline_drops_nested_univ():
    """PwTrafoPanelPipeline should not list nested_univ as an inner mtype."""
    pipe = PwTrafoPanelPipeline(
        pw_trafo=DtwDist(),
        transformers=[ExponentTransformer()],
    )
    inner = pipe.get_tag("X_inner_mtype")
    assert "nested_univ" not in inner
    assert set(inner) == {"pd-multiindex", "df-list", "numpy3D"}
    assert inner[0] == "df-list"

    X = _make_panel_X(
        n_instances=4, n_columns=2, n_timepoints=5, random_state=0, all_positive=True
    )
    X = convert_to(X, to_type="numpy3D")
    X2 = _make_panel_X(
        n_instances=3, n_columns=2, n_timepoints=5, random_state=1, all_positive=True
    )
    X2 = convert_to(X2, to_type="numpy3D")

    mat = pipe.fit(X).transform(X, X2)
    assert isinstance(mat, np.ndarray)
    assert mat.shape == (4, 3)


def test_pwtrafo_panel_pipeline_nested_distinct_time_index():
    """Nested equal-length panels with distinct time indexes still transform."""
    X = pd.DataFrame(
        {
            "a": [
                pd.Series([1.0, 2.0, 3.0], index=[0, 1, 2]),
                pd.Series([4.0, 5.0, 6.0], index=[10, 11, 12]),
            ]
        }
    )
    pipe = PwTrafoPanelPipeline(
        pw_trafo=DtwDist(),
        transformers=[ExponentTransformer()],
    )
    mat = pipe.fit(X).transform(X)
    assert isinstance(mat, np.ndarray)
    assert mat.shape == (2, 2)
    assert np.isfinite(mat).all()


def test_pwtrafo_panel_pipeline_nested_keeps_column_names():
    """Named nested columns survive conversion, so ColumnSelect finds them."""
    from sktime.transformations.subset import ColumnSelect

    X = pd.DataFrame(
        {
            "a": [pd.Series([1.0, 2.0, 3.0]), pd.Series([4.0, 5.0, 7.0])],
            "b": [pd.Series([9.0, 9.0, 9.0]), pd.Series([1.0, 1.0, 1.0])],
        }
    )
    pipe = PwTrafoPanelPipeline(
        pw_trafo=DtwDist(), transformers=[ColumnSelect(columns=["a"])]
    )
    ref = DtwDist().transform(
        np.stack([[s.to_numpy()] for s in X["a"]]).reshape(2, 1, 3)
    )
    np.testing.assert_allclose(pipe.fit(X).transform(X), ref)
