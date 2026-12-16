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
    assert inner[0] == "numpy3D"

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
    from sktime.transformations.panel.padder import PaddingTransformer

    pipe = PwTrafoPanelPipeline(
        pw_trafo=DtwDist(),
        transformers=[PaddingTransformer(pad_length=3)],
    )
    mat = pipe.fit(X).transform(X)
    assert isinstance(mat, np.ndarray)
    assert mat.shape == (2, 2)
    assert np.isfinite(mat).all()
    assert mat[0, 0] == 0.0


def test_pwtrafo_panel_pipeline_nested_unequal_column_lengths():
    """Unequal nested column lengths keep values through padding."""
    from sktime.transformations.panel.padder import PaddingTransformer

    X = pd.DataFrame(
        {
            "a": [pd.Series([0.0, 0.0]), pd.Series([0.0, 0.0])],
            "b": [pd.Series([0.0, 0.0, 10.0]), pd.Series([0.0, 0.0, 20.0])],
        }
    )
    pipe = PwTrafoPanelPipeline(
        pw_trafo=DtwDist(),
        transformers=[PaddingTransformer(pad_length=3)],
    )
    mat = pipe.fit(X).transform(X)
    assert mat.shape == (2, 2)
    assert np.isfinite(mat).all()
    assert mat[0, 1] > 0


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


def test_pwtrafo_panel_pipeline_nested_datetime_index():
    """Index-dependent transformers keep nested DatetimeIndex values."""
    from sktime.transformations.date import DateTimeFeatures

    idx1 = pd.date_range("2020-01-01", periods=3, freq="D")
    idx2 = pd.date_range("2020-02-10", periods=3, freq="D")
    X = pd.DataFrame(
        {
            "a": [
                pd.Series([1.0, 2.0, 3.0], index=idx1),
                pd.Series([4.0, 5.0, 6.0], index=idx2),
            ]
        }
    )
    pipe = PwTrafoPanelPipeline(
        pw_trafo=DtwDist(),
        transformers=[DateTimeFeatures(manual_selection=["day_of_month"])],
    )
    mat = pipe.fit(X).transform(X)
    assert mat.shape == (2, 2)
    assert np.isfinite(mat).all()
    assert mat[0, 1] > 0

