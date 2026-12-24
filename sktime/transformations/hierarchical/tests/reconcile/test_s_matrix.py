"""Tests for the summation matrix used in hierarchical reconciliation."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.hierarchical.reconcile import Reconciler
from sktime.transformations.hierarchical.reconcile._reconcile import _get_s_matrix


@pytest.mark.skipif(
    not run_test_for_class(Reconciler),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_get_s_matrix_two_levels():
    """Test summation matrix against a manually derived example."""
    nodes = [
        ("__total", "__total"),
        ("A", "__total"),
        ("A", "x"),
        ("A", "y"),
        ("B", "__total"),
        ("B", "z"),
    ]
    index = pd.MultiIndex.from_tuples([(*node, t) for node in nodes for t in range(2)])
    X = pd.DataFrame({"c0": np.arange(len(index), dtype=float)}, index=index)

    expected = pd.DataFrame(
        [
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ],
        index=pd.MultiIndex.from_tuples(nodes),
        columns=pd.MultiIndex.from_tuples([("A", "x"), ("A", "y"), ("B", "z")]),
    )

    assert_frame_equal(_get_s_matrix(X), expected)


@pytest.mark.skipif(
    not run_test_for_class(Reconciler),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_get_s_matrix_missing_aggregate():
    """Test that aggregates not present in the hierarchy are ignored."""
    # node B has a single child, so ("B", "__total") is not present
    nodes = [
        ("__total", "__total"),
        ("A", "__total"),
        ("A", "x"),
        ("A", "y"),
        ("B", "z"),
    ]
    index = pd.MultiIndex.from_tuples([(*node, t) for node in nodes for t in range(2)])
    X = pd.DataFrame({"c0": np.arange(len(index), dtype=float)}, index=index)

    s_matrix = _get_s_matrix(X)

    assert s_matrix.index.to_list() == nodes
    expected = [[1, 1, 1], [1, 1, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    np.testing.assert_array_equal(s_matrix.to_numpy(), expected)


@pytest.mark.skipif(
    not run_test_for_class(Reconciler),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_get_s_matrix_single_level_no_total():
    """Test that a single level index without total gives the identity matrix."""
    index = pd.MultiIndex.from_product([["A", "B", "C"], range(2)])
    X = pd.DataFrame({"c0": np.arange(len(index), dtype=float)}, index=index)

    s_matrix = _get_s_matrix(X)

    assert s_matrix.index.to_list() == ["A", "B", "C"]
    np.testing.assert_array_equal(s_matrix.to_numpy(), np.eye(3))
