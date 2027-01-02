# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
# Ported from skchange (BSD-3-Clause), original authors: johannvk, Tveten
"""Multivariate Gaussian likelihood cost."""

__author__ = ["johannvk", "Tveten"]

import numpy as np

from sktime.detection._utils import (
    CovType,
    MeanType,
    check_cov,
    check_mean,
    log_det_covariance,
)
from sktime.detection.costs._base import BaseCost


def _gaussian_ll_at_mle_params(X, start, end):
    """Gaussian log-likelihood at MLE parameters for a segment."""
    n = end - start
    p = X.shape[1]
    X_segment = X[start:end]
    log_det = log_det_covariance(X_segment)

    if np.isnan(log_det):
        raise RuntimeError(
            f"Covariance matrix of X[{start}:{end}] is not positive definite."
        )

    twice_ll = -n * p * np.log(2 * np.pi) - n * log_det - p * n
    return twice_ll / 2.0


def _gaussian_cost_mle_params(starts, ends, X):
    """Gaussian twice negative log-likelihood cost at MLE params."""
    starts = np.asarray(starts, dtype=np.intp)
    ends = np.asarray(ends, dtype=np.intp)
    num_starts = len(starts)
    if num_starts == 0:
        return np.zeros((0, 1), dtype=np.float64)

    n_samples, p = X.shape
    if (num_starts <= 4 and int(np.sum(ends - starts)) <= n_samples) or (
        n_samples + 1
    ) * p * p > 16_000_000:
        costs = np.zeros((num_starts, 1), dtype=np.float64)
        for i in range(num_starts):
            ll = _gaussian_ll_at_mle_params(X, starts[i], ends[i])
            costs[i, 0] = -2.0 * ll
        return costs

    X_arr = np.asarray(X, dtype=np.float64)
    # Subtract the global mean before accumulating products so large offsets do
    # not cause catastrophic cancellation when computing segment covariances.
    X_centered = X_arr - np.mean(X_arr, axis=0)

    sums = np.zeros((n_samples + 1, p), dtype=np.float64)
    np.cumsum(X_centered, axis=0, out=sums[1:])
    prods = np.zeros((n_samples + 1, p, p), dtype=np.float64)
    np.cumsum(X_centered[:, :, None] * X_centered[:, None, :], axis=0, out=prods[1:])
    diag_prods = np.diagonal(prods, axis1=1, axis2=2)
    eps = np.finfo(np.float64).eps

    costs = np.empty((num_starts, 1), dtype=np.float64)
    const_term = p * (np.log(2.0 * np.pi) + 1.0)
    # Cap (batch_size, p, p) float64 covariance workspaces (~32 MB per array)
    # while keeping batch_size=4096 for low-dimensional inputs (p <= 31).
    batch_size = min(4096, max(1, 4_000_000 // (p * p)))

    for offset in range(0, num_starts, batch_size):
        s = starts[offset : offset + batch_size]
        e = ends[offset : offset + batch_size]
        lengths = (e - s).astype(np.float64)
        seg_means = (sums[e] - sums[s]) / lengths[:, None]
        covs = (prods[e] - prods[s]) / lengths[:, None, None] - (
            seg_means[:, :, None] * seg_means[:, None, :]
        )
        finite_covs = np.all(np.isfinite(covs), axis=(1, 2))
        batch_covs = (
            covs
            if np.all(finite_covs)
            else np.where(finite_covs[:, None, None], covs, 0.0)
        )
        signs, logdets = np.linalg.slogdet(batch_covs)
        min_eigs = np.linalg.eigvalsh(batch_covs)[:, 0]

        cov_diag = np.diagonal(batch_covs, axis1=1, axis2=2)
        diag_scale = (diag_prods[e] + diag_prods[s]) / lengths[:, None] + seg_means**2
        # Flag segments whose covariance diagonal or smallest eigenvalue sits near
        # prefix-sum rounding noise so exact local recomputation catches cancellation.
        cancel_bound = 32.0 * eps * (e[:, None] + 1.0) * diag_scale
        eig_bound = np.sum(cancel_bound, axis=1)
        mean_var = np.maximum(np.trace(batch_covs, axis1=1, axis2=2) / p, 0.0)
        suspect = (
            (lengths <= p)
            | ~finite_covs
            | (signs <= 0)
            | ~np.isfinite(logdets)
            | np.any(cov_diag <= cancel_bound, axis=1)
            | (min_eigs <= eig_bound)
            | (logdets < p * np.log(np.maximum(mean_var, 1e-300)) - 22.0)
        )
        for idx in np.flatnonzero(suspect):
            start_i, end_i = int(s[idx]), int(e[idx])
            logdet = log_det_covariance(X_arr[start_i:end_i])
            if np.isnan(logdet):
                raise RuntimeError(
                    f"Covariance matrix of X[{start_i}:{end_i}]"
                    " is not positive definite."
                )
            logdets[idx] = logdet

        costs[offset : offset + len(s), 0] = lengths * (const_term + logdets)

    return costs


def _center_rows(X_rows, mean):
    """Subtract mean while avoiding uint wrap and float64 rounding on integers."""
    mean_arr = np.asarray(mean)
    if (
        np.issubdtype(X_rows.dtype, np.integer)
        and np.issubdtype(mean_arr.dtype, np.integer)
        and X_rows.size > 0
        and mean_arr.size > 0
    ):
        i64 = np.iinfo(np.int64)
        if (
            int(X_rows.min()) >= i64.min
            and int(X_rows.max()) <= i64.max
            and int(mean_arr.min()) >= i64.min
            and int(mean_arr.max()) <= i64.max
        ):
            x_min = X_rows.min(axis=0).astype(object)
            x_max = X_rows.max(axis=0).astype(object)
            if mean_arr.ndim <= 1 or mean_arr.shape[0] == 1:
                m_vec = np.broadcast_to(mean_arr, (1, X_rows.shape[1]))[0]
                m_min = m_max = m_vec.astype(object)
            else:
                m_b = np.broadcast_to(mean_arr, X_rows.shape)
                m_min = m_b.min(axis=0).astype(object)
                m_max = m_b.max(axis=0).astype(object)
            if np.all((x_min - m_max >= i64.min) & (x_max - m_min <= i64.max)):
                diff = X_rows.astype(np.int64) - mean_arr.astype(np.int64)
                return diff.astype(np.float64)
        out = np.asarray(X_rows, dtype=np.float64) - np.asarray(
            mean_arr, dtype=np.float64
        )
        x_fits = (
            X_rows <= np.uint64(i64.max)
            if np.issubdtype(X_rows.dtype, np.unsignedinteger)
            else (X_rows >= i64.min) & (X_rows <= i64.max)
        )
        m_fits = (
            mean_arr <= np.uint64(i64.max)
            if np.issubdtype(mean_arr.dtype, np.unsignedinteger)
            else (mean_arr >= i64.min) & (mean_arr <= i64.max)
        )
        x_i64 = np.where(x_fits, X_rows, 0).astype(np.int64)
        m_i64 = np.where(m_fits, mean_arr, 0).astype(np.int64)
        safe_pos_m = np.where(m_i64 >= 0, m_i64, 0)
        safe_neg_m = np.where(m_i64 < 0, m_i64, 0)
        in_range = np.where(
            m_i64 >= 0,
            x_i64 >= i64.min + safe_pos_m,
            x_i64 <= i64.max + safe_neg_m,
        )
        diff_fits = np.broadcast_to(x_fits & m_fits & in_range, out.shape)
        exact = np.zeros(out.shape, dtype=np.int64)
        np.subtract(x_i64, m_i64, where=diff_fits, out=exact)
        return np.where(diff_fits, exact.astype(np.float64), out)
    return np.asarray(X_rows, dtype=np.float64) - np.asarray(mean_arr, dtype=np.float64)


def _gaussian_ll_at_fixed_params(X, start, end, mean, log_det_cov, inv_cov):
    """Gaussian log-likelihood at fixed parameters for a segment."""
    n = end - start
    p = X.shape[1]
    X_centered = _center_rows(X[start:end], mean)
    quadratic_form = np.sum(X_centered @ inv_cov * X_centered, axis=1)
    twice_ll = -n * p * np.log(2 * np.pi) - n * log_det_cov - np.sum(quadratic_form)
    return twice_ll / 2.0


def _gaussian_cost_fixed_params(starts, ends, X, mean, log_det_cov, inv_cov):
    """Gaussian twice negative log-likelihood cost at fixed params."""
    starts = np.asarray(starts, dtype=np.intp)
    ends = np.asarray(ends, dtype=np.intp)
    num_starts = len(starts)
    if num_starts == 0:
        return np.zeros((0, 1), dtype=np.float64)

    n_samples, p = X.shape
    total_len = int(np.sum(ends - starts))
    if total_len < n_samples or (num_starts <= 4 and total_len <= n_samples):
        costs = np.zeros((num_starts, 1), dtype=np.float64)
        for i in range(num_starts):
            ll = _gaussian_ll_at_fixed_params(
                X, starts[i], ends[i], mean, log_det_cov, inv_cov
            )
            costs[i, 0] = -2.0 * ll
        return costs

    X_centered = _center_rows(X, mean)
    sample_quad = np.sum((X_centered @ inv_cov) * X_centered, axis=1)
    cum_quad = np.zeros(n_samples + 1, dtype=np.float64)
    np.cumsum(sample_quad, out=cum_quad[1:])

    n = (ends - starts).astype(np.float64)
    quad_sums = cum_quad[ends] - cum_quad[starts]
    eps = np.finfo(np.float64).eps
    # Fall back to interval-local summation when prefix subtraction loses precision.
    round_bound = (ends + 1.0) * eps * cum_quad[ends]
    suspect = (round_bound > 1e-9 * np.maximum(quad_sums, 0.0)) | ~np.isfinite(
        quad_sums
    )
    for idx in np.flatnonzero(suspect):
        quad_sums[idx] = float(np.sum(sample_quad[int(starts[idx]) : int(ends[idx])]))
    costs = n * (p * np.log(2.0 * np.pi) + log_det_cov) + quad_sums
    return costs.reshape(-1, 1)


class MultivariateGaussianCost(BaseCost):
    """Multivariate Gaussian likelihood cost.

    Parameters
    ----------
    param : 2-tuple of float or np.ndarray, or None (default=None)
        Fixed mean and covariance matrix for the cost calculation.
        If ``None``, the maximum likelihood estimates are used.

    Examples
    --------
    >>> import numpy as np
    >>> from sktime.detection.costs import MultivariateGaussianCost
    >>> X = np.array([[0., 0.], [2., 1.], [0., 1.], [2., 0.],
    ...               [10., 5.], [12., 6.], [10., 6.], [12., 5.]])
    >>> cost = MultivariateGaussianCost()
    >>> cost.evaluate(X, [[0, 4], [4, 8], [0, 8]]).round(2)
    array([[17.16],
           [17.16],
           [65.77]])

    The cost is aggregated over all variables, so the result has a single
    column. The first two intervals are each well described by one multivariate
    Gaussian; the third spans the change in mean and is expensive.

    Passing ``param`` evaluates the cost at a fixed mean and covariance matrix
    instead of the maximum likelihood estimates of the interval:

    >>> cost = MultivariateGaussianCost(param=(1.0, np.eye(2)))
    >>> cost.evaluate(X, [[0, 4], [4, 8], [0, 8]]).round(2)
    array([[ 20.7 ],
           [500.7 ],
           [521.41]])
    """

    _tags = {
        "authors": ["johannvk", "Tveten"],
        "maintainers": "johannvk",
        "supports_fixed_param": True,
        "is_aggregated": True,
    }

    def __init__(self, param: tuple[MeanType, CovType] | None = None):
        super().__init__(param)

    def _evaluate_optim_param(self, X, starts, ends):
        return _gaussian_cost_mle_params(starts, ends, X)

    def _evaluate_fixed_param(self, X, starts, ends, param):
        mean, cov = param
        inv_cov = np.linalg.inv(cov)
        _, log_det_cov = np.linalg.slogdet(cov)
        return _gaussian_cost_fixed_params(starts, ends, X, mean, log_det_cov, inv_cov)

    def _check_fixed_param(self, param, X):
        if not isinstance(param, tuple) or len(param) != 2:
            raise ValueError("Fixed parameters must be (mean, covariance).")
        mean, cov = param
        mean = check_mean(mean, X)
        cov = check_cov(cov, X)
        return mean, cov

    @property
    def min_size(self):
        return None

    def get_model_size(self, p):
        return p + p * (p + 1) // 2

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        return [
            {"param": None},
            {"param": (0.0, 1.0)},
            {"param": (np.zeros(1), np.eye(1))},
        ]
