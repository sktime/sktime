# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Reduced-rank ridge regression for multi-output time series regression."""

__author__ = ["vrindasaluja18"]
__all__ = ["ReducedRankRegressor"]

from numbers import Integral, Real

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from sktime.regression.base import BaseRegressor


def _svd_rrr(Xc, Yc, rank):
    """Minimum-norm reduced-rank solution from a QR/SVD of ``Xc``.

    Forming ``Xc.T @ Xc`` squares the condition number and can drop weak but
    identifiable directions.  A QR of ``Xc`` followed by an SVD of the small
    ``R`` uses the standard ``s_max * max(Xc.shape) * eps`` cutoff instead.
    """
    p, q = Xc.shape[1], Yc.shape[1]
    r_max = min(p, q)
    r = r_max if rank is None else int(max(1, min(int(rank), r_max)))
    Q, R = np.linalg.qr(Xc, mode="reduced")
    U_R, s, Vt = np.linalg.svd(R, full_matrices=False)
    if s.size == 0 or s.max() <= 0.0:
        return (
            np.zeros((p, q)),
            np.zeros((p, r)),
            np.zeros((r, q)),
            np.zeros(0),
        )
    tol = s.max() * max(Xc.shape) * np.finfo(float).eps
    pos = s > tol
    U_p = U_R[:, pos]
    s_p = s[pos]
    Vt_p = Vt[pos, :]
    M = U_p.T @ (Q.T @ Yc)
    Q2, s2, Vt2 = np.linalg.svd(M, full_matrices=False)
    r = min(r, len(s2))
    Qr = Q2[:, :r] * s2[:r]
    encoder = Vt_p.T @ (Qr / s_p[:, None])
    decoder = Vt2[:r, :]
    B = encoder @ decoder
    return B, encoder, decoder, s2


def _svd_rrr_augmented(Xc, Yc, alpha, rank):
    """Stable ridge-RRR solution via a QR/SVD of the augmented design.

    Used when Cholesky fails for ``alpha > 0``.  Unlike the PSD cutoff, this
    preserves every positive ridge eigenvalue and solves the intended
    objective.
    """
    p, q = Xc.shape[1], Yc.shape[1]
    r_max = min(p, q)
    r = r_max if rank is None else int(max(1, min(int(rank), r_max)))
    Xa = np.vstack([Xc, np.sqrt(alpha) * np.eye(p)])
    Ya = np.vstack([Yc, np.zeros((p, q))])
    Q, R = np.linalg.qr(Xa, mode="reduced")
    U_R, s, Vt = np.linalg.svd(R, full_matrices=False)
    if s.size == 0 or s.max() <= 0.0:
        return (
            np.zeros((p, q)),
            np.zeros((p, r)),
            np.zeros((r, q)),
            np.zeros(0),
        )
    M = U_R.T @ (Q.T @ Ya)
    Q2, s2, Vt2 = np.linalg.svd(M, full_matrices=False)
    r = min(r, len(s2))
    Qr = Q2[:, :r] * s2[:r]
    encoder = Vt.T @ (Qr / s[:, None])
    decoder = Vt2[:r, :]
    B = encoder @ decoder
    return B, encoder, decoder, s2


class ReducedRankRegressor(BaseRegressor):
    r"""Reduced-rank ridge regression for multi-output targets.

    Fits a linear map from a (flattened) time series to a multi-output target
    while constraining the coefficient matrix to have rank at most ``rank``.
    The estimator solves

    .. math:: \min_B \|Y - X B\|_F^2 + \alpha \|B\|_F^2
        \quad \text{subject to} \quad \operatorname{rank}(B) \le r

    with the exact singular-value solution of Izenman (1975):

    .. math:: G = (X^T X + \alpha I)^{1/2}, \quad M = G^{-1} X^T Y,
        \quad M = Q \Sigma V^T, \quad B_r = G^{-1} Q_r \Sigma_r V_r^T.

    For ``alpha=0`` the estimator uses a QR/SVD of ``Xc`` directly.  This avoids
    forming ``X^T X`` and the associated condition-number squaring, and uses the
    standard singular-value cutoff.  The result is the minimum-norm reduced-rank
    solution on the numerically identifiable subspace.

    The coefficient matrix is represented as ``B = E D`` with ``E`` of shape
    ``(n_features, r)`` and ``D`` of shape ``(r, n_outputs)``, where ``r`` is
    the factor width (at most ``rank``).  The numerical rank ``rank_`` can be
    smaller than ``r`` when retained singular values are negligible, so
    ``rank_ <= r <= rank``.  When ``E`` has full column rank and
    ``r < n_features``, the encoding ``(X - x_mean_) @ E`` is injective on the
    column space of ``E`` but not on the full feature space: ``ker(E)`` has
    dimension ``n_features - r``, so different inputs can share a latent state.
    For a linear map, local injectivity would imply global injectivity, so this
    is a global statement about the kernel, not a local one.  ``encoder_``,
    ``decoder_``, and ``B_`` expose this factorisation.

    Parameters
    ----------
    rank : int, default=1
        Maximum rank of the coefficient matrix.  ``rank=None`` or a value at
        least ``min(n_features, n_outputs)`` gives the full-rank ridge solution.
    alpha : float, default=0.0
        Ridge penalty.  ``alpha=0`` gives ordinary least squares at full rank.
    fit_intercept : bool, default=True
        Whether to centre the data and fit an intercept.

    Attributes
    ----------
    coef_ : np.ndarray of shape (n_outputs, n_features)
        Fitted coefficient matrix, transposed to the scikit-learn convention.
    intercept_ : np.ndarray of shape (n_outputs,)
        Fitted intercept.
    rank_ : int
        Numerical rank of ``coef_`` after truncation, using NumPy's
        scale-relative tolerance.  ``rank_ <= encoder_.shape[1] <= rank``;
        the factor width ``encoder_.shape[1]`` is not necessarily the
        numerical rank.
    singular_values_ : np.ndarray
        Singular values of the whitened cross-covariance ``M``.
    encoder_ : np.ndarray of shape (n_features, r)
        Encoder matrix with factor width ``r = encoder_.shape[1]``; the fitted
        latent state is ``(X - x_mean_) @ encoder_``.
    decoder_ : np.ndarray of shape (r, n_outputs)
        Decoder matrix with factor width ``r = encoder_.shape[1]``;
        ``encoder_ @ decoder_ == B_``.
    B_ : np.ndarray of shape (n_features, n_outputs)
        Coefficient matrix in the original (feature, output) orientation.
    x_mean_ : np.ndarray of shape (n_features,)
        Feature centring.
    y_mean_ : np.ndarray of shape (n_outputs,)
        Target centring.
    n_channels_ : int
        Number of channels seen during fit.
    n_timepoints_ : int
        Number of time points seen during fit.

    See Also
    --------
    sklearn.linear_model.Ridge
        Full-rank ridge regression; the ``rank=None`` case matches it.
    sklearn.cross_decomposition.PLSRegression
        Latent-factor regression that maximises covariance, not the
        rank-constrained squared-error objective.
    sktime.forecasting.compose.make_reduction
        Reduces forecasting to tabular regression; accepts this estimator.

    Notes
    -----
    For ``alpha=0`` the solution is computed from a QR of ``Xc`` and an SVD of
    the small ``R``; this avoids forming ``X^T X`` and the associated
    condition-number squaring.  For ``alpha>0`` the fast path is a Cholesky
    solve of ``X^T X + alpha I``; if it fails, an exact augmented-SVD solve is
    used instead of the PSD cutoff.

    References
    ----------
    .. [1] Izenman, A. J. (1975). Reduced-rank regression for the multivariate
       linear model. Journal of Multivariate Analysis, 5(2), 248-264.

    Examples
    --------
    >>> import numpy as np
    >>> from sktime.regression.reduced_rank import ReducedRankRegressor
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(50, 2, 6))
    >>> y = X[:, 0, -1] + X[:, 1, -1]
    >>> reg = ReducedRankRegressor(rank=1).fit(X, y)
    >>> reg.predict(X).shape
    (50,)
    """

    _tags = {
        "authors": ["vrindasaluja18"],
        "maintainers": ["vrindasaluja18"],
        "X_inner_mtype": "numpy3D",
        "y_inner_mtype": "numpy2D",
        "capability:multioutput": True,
        "capability:multivariate": True,
        "capability:categorical_in_X": False,
    }

    def __init__(self, rank=1, alpha=0.0, fit_intercept=True):
        self.rank = rank
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        super().__init__()

    def _fit(self, X, y):
        if self.rank is not None:
            if isinstance(self.rank, bool) or not isinstance(self.rank, Integral):
                raise ValueError(f"rank must be an integer or None, got {self.rank!r}")
            if int(self.rank) < 1:
                raise ValueError(
                    f"rank must be a positive integer or None, got {self.rank}"
                )
        if isinstance(self.alpha, bool) or not isinstance(self.alpha, Real):
            raise ValueError(f"alpha must be a real number, got {self.alpha!r}")
        alpha = float(self.alpha)
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be a finite non-negative real number")

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 3:
            raise ValueError(
                f"X must be a 3D array (n, n_channels, n_timepoints), got {X.ndim}D"
            )
        if y.ndim == 1:
            y = y[:, None]
        self.n_channels_ = X.shape[1]
        self.n_timepoints_ = X.shape[2]
        Xf = X.reshape(X.shape[0], -1)

        self.n_features_in_ = Xf.shape[1]
        self.n_outputs_ = y.shape[1]

        if self.fit_intercept:
            x_mean, y_mean = Xf.mean(axis=0), y.mean(axis=0)
        else:
            x_mean, y_mean = np.zeros(self.n_features_in_), np.zeros(self.n_outputs_)
        Xc, Yc = Xf - x_mean, y - y_mean

        if alpha == 0.0:
            B, encoder, decoder, s = _svd_rrr(Xc, Yc, self.rank)
        else:
            A = Xc.T @ Xc + alpha * np.eye(self.n_features_in_)
            XtY = Xc.T @ Yc
            try:
                L = cholesky(A, lower=True)
            except np.linalg.LinAlgError:
                # Exact stable fallback: preserves every positive ridge
                # eigenvalue; unlike the PSD cutoff it does not change the
                # objective.
                B, encoder, decoder, s = _svd_rrr_augmented(Xc, Yc, alpha, self.rank)
            else:
                M = solve_triangular(L, XtY, lower=True)
                Q, s, Vt = np.linalg.svd(M, full_matrices=False)
                if self.rank is None:
                    r = len(s)
                else:
                    r = int(max(1, min(int(self.rank), len(s))))
                Qr = Q[:, :r] * s[:r]
                B = solve_triangular(L.T, Qr @ Vt[:r, :], lower=False)
                encoder = solve_triangular(L.T, Qr, lower=False)
                decoder = Vt[:r, :]

        self.encoder_ = encoder
        self.decoder_ = decoder
        self.B_ = B
        self.coef_ = B.T
        self.intercept_ = y_mean - x_mean @ B
        self.x_mean_ = x_mean
        self.y_mean_ = y_mean
        self.rank_ = int(np.linalg.matrix_rank(B))
        self.singular_values_ = s
        return self

    def _predict(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 3:
            raise ValueError(
                f"X must be a 3D array (n, n_channels, n_timepoints), got {X.ndim}D"
            )
        if X.shape[1] != self.n_channels_ or X.shape[2] != self.n_timepoints_:
            raise ValueError(
                f"X has shape (n, {X.shape[1]}, {X.shape[2]}) but the estimator "
                f"was fitted with (n, {self.n_channels_}, {self.n_timepoints_}); "
                "channels and time points may be swapped."
            )
        Xf = X.reshape(X.shape[0], -1)
        return Xf @ self.B_ + self.intercept_

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the test parameter set to return.

        Returns
        -------
        dict
            Dictionary of test parameters.
        """
        return [
            {"rank": 1},
            {"rank": 2, "alpha": 0.1},
        ]
