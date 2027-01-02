# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for EmpiricalDistributionCost."""

import numpy as np
import pytest

from sktime.detection.costs import EmpiricalDistributionCost
from sktime.detection.costs._empirical_distribution_cost import (
    _make_cumulative_edf_cache,
    _make_mle_edf_quantile_points,
    _mle_edf_cost_cached,
)
from sktime.tests.test_switch import run_test_module_changed


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
def test_mle_edf_cost_uses_true_sample_count():
    """Verify _mle_edf_cost_cached excludes the prepended zero row from n_samples."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((12, 1))
    num_q = 4
    n_samples = X.shape[0]

    q_points, _ = _make_mle_edf_quantile_points(X, num_q)
    cache = _make_cumulative_edf_cache(X[:, 0], q_points[:, 0])
    assert cache.shape == (n_samples + 1, num_q)

    starts = np.array([0, 6])
    ends = np.array([6, 12])
    actual = _mle_edf_cost_cached(cache, starts, ends)

    # Reference formula using n_samples = X.shape[0], matching
    # _make_mle_edf_quantile_points.
    edf_scale = -np.log(2 * n_samples - 1)
    lengths = (ends - starts).astype(float)
    seg_edfs = (cache[ends, :] - cache[starts, :]) / lengths.reshape(-1, 1)
    seg_edfs = np.clip(seg_edfs, 1e-10, 1 - 1e-10)
    ll = np.sum(
        seg_edfs * np.log(seg_edfs) + (1.0 - seg_edfs) * np.log(1.0 - seg_edfs),
        axis=1,
    )
    ll *= (-2.0 * edf_scale / num_q) * lengths
    expected = -2.0 * ll

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
@pytest.mark.parametrize(
    "n_param_cols,match",
    [
        pytest.param(2, "1 column or match X.shape\\[1\\]=3", id="fewer_cols"),
        pytest.param(4, "1 column or match X.shape\\[1\\]=3", id="more_cols"),
    ],
)
def test_fixed_param_rejects_column_mismatch(n_param_cols, match):
    """Verify fixed params with mismatched column count raise ValueError."""
    X = np.arange(30, dtype=float).reshape(10, 3)
    samples = np.tile(np.linspace(0.0, 30.0, 5).reshape(-1, 1), (1, n_param_cols))
    quantiles = np.tile(np.linspace(0.1, 0.9, 5).reshape(-1, 1), (1, n_param_cols))
    cost = EmpiricalDistributionCost(param=(samples, quantiles))

    with pytest.raises(ValueError, match=match):
        cost.evaluate(X, [[0, 10]])


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
@pytest.mark.parametrize(
    "fixed_samples,fixed_quantiles",
    [
        pytest.param(1.0, 0.5, id="0d"),
        pytest.param(
            np.zeros((2, 1, 1)),
            np.full((2, 1, 1), 0.5),
            id="3d",
        ),
    ],
)
def test_fixed_param_rejects_invalid_ndim(fixed_samples, fixed_quantiles):
    """Verify fixed params must be 1D or 2D arrays."""
    X = np.arange(10, dtype=float).reshape(10, 1)
    cost = EmpiricalDistributionCost(param=(fixed_samples, fixed_quantiles))

    with pytest.raises(ValueError, match="1D or 2D"):
        cost.evaluate(X, [[0, 10]])
