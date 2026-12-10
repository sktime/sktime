# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for MultivariateGaussianCost."""

import numpy as np
import pytest

from sktime.detection.costs import MultivariateGaussianCost
from sktime.detection.costs._multivariate_gaussian_cost import (
    _gaussian_ll_at_fixed_params,
    _gaussian_ll_at_mle_params,
)
from sktime.tests.test_switch import run_test_module_changed


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
@pytest.mark.parametrize("n_cols", [1, 4])
@pytest.mark.parametrize("offset", [0.0, 1e5])
def test_multivariate_gaussian_cost_optim_parity(n_cols, offset):
    """Batched prefix-sum MLE cost matches interval-by-interval reference."""
    rng = np.random.default_rng(42 + n_cols)
    X = rng.normal(loc=offset, scale=2.0, size=(300, n_cols))
    starts = np.arange(0, 220, 11)
    ends = starts + np.linspace(12, 80, len(starts), dtype=int)
    cuts = np.column_stack([starts, ends])

    got = MultivariateGaussianCost().evaluate(X, cuts)
    expected = np.array([[-2.0 * _gaussian_ll_at_mle_params(X, s, e)] for s, e in cuts])
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
@pytest.mark.parametrize("n_cols", [1, 4])
def test_multivariate_gaussian_cost_fixed_parity(n_cols):
    """Prefix-sum fixed-parameter cost matches interval-by-interval reference."""
    rng = np.random.default_rng(100 + n_cols)
    X = rng.normal(size=(250, n_cols))
    mean = rng.normal(size=n_cols)
    a = rng.normal(size=(n_cols, n_cols))
    cov = a @ a.T + np.eye(n_cols)
    inv_cov = np.linalg.inv(cov)
    _, log_det_cov = np.linalg.slogdet(cov)

    starts = np.arange(0, 200, 10)
    ends = starts + 35
    cuts = np.column_stack([starts, ends])

    got = MultivariateGaussianCost(param=(mean, cov)).evaluate(X, cuts)
    expected = np.array(
        [
            [-2.0 * _gaussian_ll_at_fixed_params(X, s, e, mean, log_det_cov, inv_cov)]
            for s, e in cuts
        ]
    )
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
def test_multivariate_gaussian_cost_fixed_cancellation_and_short_query():
    """Fixed-param cost preserves precision after large outliers and on short cuts."""
    X = np.array([[1e8]] + [[1.0]] * 10, dtype=np.float64)
    mean = np.zeros(1)
    cov = np.eye(1)
    inv_cov = np.eye(1)
    log_det_cov = 0.0

    # Multiple cuts exceeding n_samples exercise the prefix path plus local fallback.
    cuts_prefix = np.array([[0, 11], [1, 11], [1, 11]], dtype=np.intp)
    got_prefix = MultivariateGaussianCost(param=(mean, cov)).evaluate(X, cuts_prefix)
    expected_prefix = np.array(
        [
            [-2.0 * _gaussian_ll_at_fixed_params(X, s, e, mean, log_det_cov, inv_cov)]
            for s, e in cuts_prefix
        ]
    )
    np.testing.assert_allclose(got_prefix, expected_prefix, rtol=1e-12, atol=1e-12)

    # Single short cut uses the direct route without touching the rest of X.
    cuts_short = np.array([[1, 11]], dtype=np.intp)
    got_short = MultivariateGaussianCost(param=(mean, cov)).evaluate(X, cuts_short)
    np.testing.assert_allclose(got_short, expected_prefix[1:2], rtol=1e-12, atol=1e-12)

    # Prefix overflow from an earlier sample should fall back when quad_sums is NaN.
    X_overflow = np.array([1e200] + [1.0] * 10, dtype=np.float64)[:, None]
    got_overflow = MultivariateGaussianCost(param=(mean, cov)).evaluate(
        X_overflow, np.array([[1, 11], [1, 11]], dtype=np.intp)
    )
    np.testing.assert_allclose(
        got_overflow,
        np.repeat(expected_prefix[1:2], 2, axis=0),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
def test_multivariate_gaussian_cost_singular_segments_raise():
    """Constant or collinear segments raise RuntimeError even with large offsets."""
    rng = np.random.default_rng(7)
    X = rng.normal(loc=1e4, size=(120, 2))
    # Constant segment inside a shifted series where prefix cancellation could occur.
    X[40:70] = 1e4
    cuts = np.column_stack([np.arange(0, 80, 10), np.arange(30, 110, 10)])

    cost = MultivariateGaussianCost()
    with pytest.raises(RuntimeError, match="not positive definite"):
        cost.evaluate(X, cuts)

    # Collinear segment with distinct values.
    X_collinear = rng.normal(size=(120, 2))
    X_collinear[50:80, 1] = 2.0 * X_collinear[50:80, 0]
    with pytest.raises(RuntimeError, match="not positive definite"):
        cost.evaluate(X_collinear, cuts)

    # 1D constant segments where prefix cancellation leaves tiny positive variance.
    X_1d_const = np.r_[np.full(30, 10000.1), np.zeros(30)][:, None]
    cuts_1d_a = np.tile([30, 60], (5, 1))
    with pytest.raises(RuntimeError, match="not positive definite"):
        cost.evaluate(X_1d_const, cuts_1d_a)

    X_1d_cancel = np.array([2**30, -(2**30) - 200] + [20] * 10, dtype=np.float64)[
        :, None
    ]
    cuts_1d_b = np.tile([2, 12], (5, 1))
    with pytest.raises(RuntimeError, match="not positive definite"):
        cost.evaluate(X_1d_cancel, cuts_1d_b)

    # 2D rank-1 segment after outliers where covariance diagonals look healthy.
    X_2d_cancel = np.vstack(
        (
            [[1e5, 0.0], [0.0, 1e5]],
            np.tile([[0.0, 0.0], [1.0, 1.0]], (10, 1)),
        )
    )
    cuts_2d_cancel = np.tile([2, 22], (5, 1))
    with pytest.raises(RuntimeError, match="not positive definite"):
        cost.evaluate(X_2d_cancel, cuts_2d_cancel)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
def test_multivariate_gaussian_cost_integer_fixed_params():
    """Integer inputs should match float64 costs on direct and batch routes."""
    X_uint8 = np.zeros((10, 1), dtype=np.uint8)
    mean_uint8 = np.array([255], dtype=np.uint8)
    cov = np.eye(1)
    cost = MultivariateGaussianCost(param=(mean_uint8, cov))

    expected = 2.0 * (np.log(2.0 * np.pi) + 255.0**2)
    single = cost.evaluate(X_uint8, [[0, 2]])
    batch = cost.evaluate(X_uint8, [[0, 2], [0, 10]])

    assert single[0, 0] == pytest.approx(expected)
    assert batch[0, 0] == pytest.approx(expected)

    X_large_int = np.full((10, 1), 2**53 + 1, dtype=np.int64)
    mean_large_int = np.array([2**53], dtype=np.int64)
    cost_large = MultivariateGaussianCost(param=(mean_large_int, cov))

    expected_large = 2.0 * (np.log(2.0 * np.pi) + 1.0)
    assert cost_large.evaluate(X_large_int, [[0, 2]])[0, 0] == pytest.approx(
        expected_large
    )
    assert cost_large.evaluate(X_large_int, [[0, 2], [0, 10]])[0, 0] == pytest.approx(
        expected_large
    )

    X_wide = np.full((10, 2), 2**62, dtype=np.int64)
    mean_wide = np.array([-(2**62), 0], dtype=np.int64)
    cov_wide = np.array([[4.0 / 3.0, -2.0 / 3.0], [-2.0 / 3.0, 4.0 / 3.0]])
    cost_wide = MultivariateGaussianCost(param=(mean_wide, cov_wide))
    expected_wide = cost_wide.evaluate(X_wide.astype(np.float64), [[0, 2]])[0, 0]
    assert cost_wide.evaluate(X_wide, [[0, 2]])[0, 0] == pytest.approx(expected_wide)
    assert cost_wide.evaluate(X_wide, [[0, 2], [0, 10]])[0, 0] == pytest.approx(
        expected_wide
    )

    # Opposing-sign columns whose per-column differences still fit int64.
    X_cols = np.tile(np.array([2**62, -(2**62) + 1], dtype=np.int64), (10, 1))
    mean_cols = np.array([2**62, -(2**62)], dtype=np.int64)
    cost_cols = MultivariateGaussianCost(param=(mean_cols, np.eye(2)))
    expected_cols = 2.0 * (2.0 * np.log(2.0 * np.pi) + 1.0)
    assert cost_cols.evaluate(X_cols, [[0, 2]])[0, 0] == pytest.approx(expected_cols)
    assert cost_cols.evaluate(X_cols, [[0, 2], [0, 10]])[0, 0] == pytest.approx(
        expected_cols
    )

    # Row-shaped (1, p) integer mean works on both direct and batch routes.
    X_row = np.ones((10, 2), dtype=np.int64)
    mean_row = np.array([[0, 0]], dtype=np.int64)
    cost_row = MultivariateGaussianCost(param=(mean_row, np.eye(2)))
    expected_row = 2.0 * (2.0 * np.log(2.0 * np.pi) + 2.0)
    assert cost_row.evaluate(X_row, [[0, 2]])[0, 0] == pytest.approx(expected_row)
    assert cost_row.evaluate(X_row, [[0, 2], [0, 10]])[0, 0] == pytest.approx(
        expected_row
    )

    # An excluded extreme integer row must not degrade precision on selected rows.
    X_excl = np.array([-(2**63)] + [2**53 + 1] * 10, dtype=np.int64)[:, None]
    mean_excl = np.array([2**53], dtype=np.int64)
    cost_excl = MultivariateGaussianCost(param=(mean_excl, np.eye(1)))
    expected_excl = 10.0 * (np.log(2.0 * np.pi) + 1.0)
    assert cost_excl.evaluate(X_excl, [[1, 11]])[0, 0] == pytest.approx(expected_excl)
    np.testing.assert_allclose(
        cost_excl.evaluate(X_excl, [[1, 11], [1, 11]]),
        np.full((2, 1), expected_excl),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
def test_multivariate_gaussian_cost_mle_overflow_outlier_fallback():
    """Prefix product overflow from an earlier outlier still computes finite cost."""
    X = np.array([1e200, 0.0, 1.0, 0.0, 1.0], dtype=np.float64)[:, None]
    cuts = np.tile([1, 5], (5, 1))

    got = MultivariateGaussianCost().evaluate(X, cuts)
    expected = -2.0 * _gaussian_ll_at_mle_params(X, 1, 5)
    np.testing.assert_allclose(got, np.full((5, 1), expected), rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
def test_multivariate_gaussian_cost_high_dim_batch_chunking():
    """High-dimensional MLE batching bounds covariance memory and matches reference."""
    rng = np.random.default_rng(77)
    X = rng.normal(size=(201, 200))
    cuts = np.tile([0, 201], (1024, 1))

    got = MultivariateGaussianCost().evaluate(X, cuts)
    expected = -2.0 * _gaussian_ll_at_mle_params(X, 0, 201)
    np.testing.assert_allclose(got, np.full((1024, 1), expected), rtol=1e-9, atol=1e-9)
