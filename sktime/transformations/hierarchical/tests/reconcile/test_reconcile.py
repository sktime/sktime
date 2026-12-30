#!/usr/bin/env python3 -u
"""Tests for hierarchical reconcilers."""
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

__author__ = ["ciaran-g"]

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from sktime.forecasting.naive import NaiveForecaster
from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.hierarchical.aggregate import Aggregator
from sktime.transformations.hierarchical.reconcile import (
    BottomUpReconciler,
    MiddleOutReconciler,
    OptimalReconciler,
    TopdownReconciler,
)
from sktime.transformations.hierarchical.reconcile._optimal import (
    _create_summing_matrix_from_index,
)
from sktime.transformations.hierarchical.reconcile._utils import (
    _get_series_for_each_hierarchical_level,
    _loc_series_idxs,
)
from sktime.utils._testing.hierarchical import _bottom_hier_datagen


def _generate_hier_data(flatten_single_levels, no_levels, no_bottom_nodes=5):
    agg = Aggregator(flatten_single_levels=flatten_single_levels)

    X = _bottom_hier_datagen(
        no_bottom_nodes=no_bottom_nodes,
        no_levels=no_levels,
        random_seed=123,
    )
    # add aggregate levels
    X = agg.fit_transform(X)

    prds = X
    return prds


@pytest.mark.skipif(
    not run_test_for_class(
        [BottomUpReconciler, TopdownReconciler, MiddleOutReconciler]
    ),
    reason="run test only if class has changed and softdeps are present",
)
@pytest.mark.parametrize(
    "reconciler, expected_immutable_level",
    [
        (BottomUpReconciler, -1),
        (TopdownReconciler, 0),
        (MiddleOutReconciler, "middle_level"),
    ],
)
@pytest.mark.parametrize("flatten_single_levels", [True, False])
@pytest.mark.parametrize("no_levels", [2, 3, 4])
def test_reconcilers_keep_immutable_levels(
    reconciler, expected_immutable_level, flatten_single_levels, no_levels
):
    y = _generate_hier_data(
        flatten_single_levels=flatten_single_levels, no_levels=no_levels
    )

    test_params = reconciler.get_test_params()
    if not test_params:
        test_params = [{}]

    for test_param in test_params:
        instance = reconciler(**test_param)

        instance.fit(y)
        yt = instance.transform(y)
        yt = yt + np.random.normal(0, 10, (yt.shape[0], 1))
        y_reconc = instance.inverse_transform(yt)

        hierarchical_level_nodes = _get_series_for_each_hierarchical_level(
            y.index.droplevel(-1).unique()
        )

        _expected_immutable_level = expected_immutable_level
        if isinstance(expected_immutable_level, str):
            _expected_immutable_level = getattr(instance, expected_immutable_level)

        immutable_level_series = hierarchical_level_nodes[_expected_immutable_level]

        # Some reconcilers may change the index levels, by dropping
        # redundant levels, so we need to adjust the immutable level
        levels_droped_at_transform = list(
            set(immutable_level_series.names).difference(yt.index.names)
        )
        immutable_level_series_transformed = immutable_level_series.droplevel(
            levels_droped_at_transform
        )
        y_immutable = _loc_series_idxs(yt, immutable_level_series_transformed)

        y_immutable_reconc = _loc_series_idxs(y_reconc, immutable_level_series)
        y_immutable_reconc = y_immutable_reconc.droplevel(levels_droped_at_transform)

        assert y_immutable_reconc.shape[0] > 0
        assert_frame_equal(y_immutable_reconc, y_immutable)
        # Assert that other levels have changed
        assert not y_reconc.equals(y)


@pytest.mark.skipif(
    not run_test_for_class(OptimalReconciler),
    reason="run test only if class has changed and softdeps are present",
)
def test_optimal_reconciliation_ols():
    """Test optimal reconciliation with OLS.

    Check if the vector from original forecasts to reconciled forecasts
    is orthogonal to the reconciliation plane.
    """

    y = _generate_hier_data(flatten_single_levels=True, no_levels=3)
    # Keep only one timepoint
    y = y.loc[y.index.get_level_values(-1) == y.index.get_level_values(-1).max()]
    reconciler = OptimalReconciler("ols")
    reconciler.fit(y)
    yt = reconciler.transform(y)
    yt = yt + np.random.normal(0, 10, (yt.shape[0], 1))
    y_reconc = reconciler.inverse_transform(yt)

    # We have to assert that the angle between the reconciled series
    # and the reconciliation plane is orthogonal
    diff = y_reconc - yt
    S = _create_summing_matrix_from_index(y.index.droplevel(-1).unique())
    projection = S.T @ diff.droplevel(-1)
    assert np.allclose(projection, 0, atol=1e-10)


@pytest.mark.skipif(
    not run_test_for_class([TopdownReconciler, MiddleOutReconciler]),
    reason="run test only if module has changed",
)
@pytest.mark.parametrize("flatten", [True, False])
@pytest.mark.parametrize(
    "reconciler",
    [
        TopdownReconciler("td_fcst"),
        TopdownReconciler("td_share"),
        MiddleOutReconciler(1, TopdownReconciler("td_fcst")),
        MiddleOutReconciler(1, TopdownReconciler("td_share")),
    ],
)
def test_reconcilers_parent_with_single_child(reconciler, flatten):
    """Test top-down and middle-out if a node of the hierarchy has only one child.

    The last value of coherent data is a coherent forecast,
    so reconciliation must return it unchanged, for all series.
    """
    index = pd.period_range("2024-01", periods=24, freq="M")
    t = np.arange(24.0)
    nodes = {("A", "a1"): 10 + t, ("A", "a2"): 20 + t % 3, ("B", "b1"): 40 + 2 * t}
    y = pd.concat(
        {k: pd.DataFrame({"y": v}, index=index) for k, v in nodes.items()},
        names=["region", "store", "time"],
    )
    y = Aggregator(flatten_single_levels=flatten).fit_transform(y)

    y_pred = (reconciler * NaiveForecaster()).fit(y, fh=[1]).predict()

    expected = y.groupby(level=[0, 1]).last()
    assert_frame_equal(y_pred.droplevel(-1).sort_index(), expected)


@pytest.mark.skipif(
    not run_test_for_class([TopdownReconciler, MiddleOutReconciler]),
    reason="run test only if module has changed",
)
@pytest.mark.parametrize("flatten", [True, False])
@pytest.mark.parametrize("method", ["td_fcst", "td_share"])
def test_middle_out_chain_of_single_children(method, flatten):
    """Test middle-out if a middle-level node has a chain of single children.

    The subtree of A has a redundant level, which top-down reconciliation drops.
    The middle-level forecast must be kept, and split between the children.
    """
    index = pd.period_range("2024-01", periods=24, freq="M")
    t = np.arange(24.0)
    nodes_A = [("A", "a", "x", "i"), ("A", "a", "x", "j")]
    nodes = {
        nodes_A[0]: 10 + t,
        nodes_A[1]: 20 + t % 3,
        ("B", "b", "y", "k"): 40 + 2 * t,
    }
    y = pd.concat(
        {k: pd.DataFrame({"y": v}, index=index) for k, v in nodes.items()},
        names=["country", "region", "store", "product", "time"],
    )
    y = Aggregator(flatten_single_levels=flatten).fit_transform(y)

    reconciler = MiddleOutReconciler(1, TopdownReconciler(method))
    Xt = reconciler.fit_transform(y)
    # double the middle-level series of A, so that the forecasts are not coherent
    Xt[Xt.index.droplevel("time") == ("A", "__total", "__total", "__total")] *= 2
    result = reconciler.inverse_transform(Xt)

    # A and its children double, so the grand total increases by A
    country = y.index.get_level_values("country")
    y_A = (y.loc[nodes_A[0]] + y.loc[nodes_A[1]]).to_numpy()
    expected = y.copy()
    expected[country == "A"] *= 2
    expected[country == "__total"] += y_A
    assert_frame_equal(result, expected)
