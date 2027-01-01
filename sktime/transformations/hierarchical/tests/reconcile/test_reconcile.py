#!/usr/bin/env python3 -u
"""Tests for hierarchical reconcilers."""
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

__author__ = ["ciaran-g"]

import numpy as np
import pytest
from pandas.testing import assert_frame_equal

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
    not run_test_for_class(MiddleOutReconciler),
    reason="run test only if class has changed and softdeps are present",
)
@pytest.mark.parametrize("middle_level", [0, -3])
def test_middle_out_reconciler_top_level_default_reconciler(middle_level):
    """Test MiddleOutReconciler at top level with default middle_bottom_reconciler."""
    y = _generate_hier_data(flatten_single_levels=True, no_levels=2)

    reconciler = MiddleOutReconciler(middle_level=middle_level)
    with pytest.warns(UserWarning, match="Middle level is the first level"):
        yt = reconciler.fit_transform(y)

    rng = np.random.default_rng(42)
    y_noisy = yt + rng.normal(0, 10, (yt.shape[0], 1))
    y_reconc = reconciler.inverse_transform(y_noisy)

    topdown = TopdownReconciler()
    yt_td = topdown.fit_transform(y)
    assert_frame_equal(yt, yt_td)
    y_reconc_td = topdown.inverse_transform(y_noisy)
    assert_frame_equal(y_reconc, y_reconc_td)


@pytest.mark.skipif(
    not run_test_for_class(MiddleOutReconciler),
    reason="run test only if class has changed and softdeps are present",
)
def test_middle_out_reconciler_top_level_custom_reconciler():
    """Test MiddleOutReconciler at top level honors custom middle_bottom_reconciler."""
    y = _generate_hier_data(flatten_single_levels=True, no_levels=2)

    custom = TopdownReconciler(method="td_share")
    reconciler = MiddleOutReconciler(middle_level=0, middle_bottom_reconciler=custom)
    with pytest.warns(UserWarning, match="Middle level is the first level"):
        yt = reconciler.fit_transform(y)

    expected_yt = TopdownReconciler(method="td_share").fit_transform(y)
    assert_frame_equal(yt, expected_yt)
