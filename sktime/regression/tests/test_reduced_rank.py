"""Tests for the reduced-rank regressor."""

import warnings

import numpy as np
import pytest
from scipy.linalg import null_space
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge

from sktime.regression.reduced_rank import ReducedRankRegressor


def _make_data(n=400, c=3, t=4, q=2, rank=2, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, c, t))
    Xf = X.reshape(n, -1)
    B = rng.normal(size=(Xf.shape[1], rank)) @ rng.normal(size=(rank, q))
    y = Xf @ B + rng.normal(scale=0.05, size=(n, q))
    return X, y, B


def test_full_rank_equals_linear_regression():
    """At full rank and alpha=0 the estimator is ordinary least squares."""
    X, y, _ = _make_data()
    Xf = X.reshape(len(X), -1)
    ours = ReducedRankRegressor(rank=min(Xf.shape[1], y.shape[1]), alpha=0.0)
    ours = ours.fit(X, y)
    ref = LinearRegression().fit(Xf, y)
    np.testing.assert_allclose(ours.predict(X), ref.predict(Xf), atol=1e-9)


def test_rank_shapes_and_monotone():
    """The fitted rank is the requested rank, capped by the output dimension."""
    X, y, _ = _make_data()
    prev = np.inf
    for r in range(1, 5):
        est = ReducedRankRegressor(rank=r).fit(X, y)
        assert est.rank_ == min(r, y.shape[1])
        assert est.coef_.shape == (y.shape[1], X.shape[1] * X.shape[2])
        mse = np.mean((y - est.predict(X)) ** 2)
        assert mse <= prev + 1e-12
        prev = mse


def test_pca_counterexample():
    """PCA on the raw history keeps a high-variance, irrelevant direction."""
    rng = np.random.default_rng(1)
    n = 500
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    x3 = rng.normal(scale=10.0, size=n)
    Xf = np.column_stack([x1, x2, x3])
    z = x1 + x2
    y = np.column_stack([z, 2 * z]) + rng.normal(scale=0.05, size=(n, 2))
    X = Xf[:, :, None]

    est = ReducedRankRegressor(rank=1).fit(X, y)
    mse_rrr = np.mean((y - est.predict(X)) ** 2)

    pca = PCA(n_components=1).fit(Xf)
    score = pca.transform(Xf)
    ridge = Ridge().fit(score, y)
    mse_pca = np.mean((y - ridge.predict(score)) ** 2)

    assert mse_rrr < 0.05 * mse_pca


def test_encoder_kernel_is_discarded():
    """The encoder is injective on col(E), not on R^p; kernel directions vanish.

    For a linear map, local injectivity would imply global injectivity, so the
    precise statement is: E has full column rank, the map x -> xE is injective
    on col(E), and its kernel is the (p-r)-dimensional orthogonal complement.
    """
    X, y, B = _make_data(n=600, c=3, t=4, q=5, rank=3)
    est = ReducedRankRegressor(rank=2).fit(X, y)
    E = est.encoder_
    p, r = E.shape
    assert r == 2
    assert np.linalg.matrix_rank(E) == r
    # E has a left inverse on col(E): the restriction is injective.
    np.testing.assert_allclose(np.linalg.pinv(E) @ E, np.eye(r), atol=1e-12)
    assert null_space(E.T).shape == (p, p - r)

    # A kernel direction that is a true predictive direction is invisible to
    # the latent state and to the fitted forecast, but not to the true future.
    Q, _ = np.linalg.qr(E)
    delta = 3.0 * (B[:, 0] - Q @ (Q.T @ B[:, 0]))
    Xf = X.reshape(len(X), -1)
    np.testing.assert_allclose((Xf + delta) @ E, Xf @ E, atol=1e-10)
    np.testing.assert_allclose((Xf + delta) @ est.B_, Xf @ est.B_, atol=1e-10)
    np.testing.assert_allclose(
        est.predict(X + delta.reshape(1, *X.shape[1:])), est.predict(X), atol=1e-10
    )
    assert np.linalg.norm((Xf + delta) @ B - Xf @ B) > 0.1


def test_rank_validation():
    """Rank must be a positive integer or None."""
    X, y, _ = _make_data(n=50)
    for bad in [0, -1, 1.5, True, "2"]:
        try:
            ReducedRankRegressor(rank=bad).fit(X, y)
        except ValueError:
            pass
        else:
            raise AssertionError(f"rank={bad!r} should raise ValueError")
    ReducedRankRegressor(rank=None).fit(X, y)


def test_alpha_validation():
    """Alpha must be a non-negative real number."""
    X, y, _ = _make_data(n=50)
    for bad in [-1.0, -0.1, True, "0.1"]:
        try:
            ReducedRankRegressor(alpha=bad).fit(X, y)
        except ValueError:
            pass
        else:
            raise AssertionError(f"alpha={bad!r} should raise ValueError")


def test_full_rank_ridge_equals_ridge():
    """At full rank the estimator is ridge regression."""
    X, y, _ = _make_data()
    Xf = X.reshape(len(X), -1)
    alpha = 0.5
    ours = ReducedRankRegressor(rank=min(Xf.shape[1], y.shape[1]), alpha=alpha).fit(
        X, y
    )
    ref = Ridge(alpha=alpha).fit(Xf, y)
    np.testing.assert_allclose(ours.predict(X), ref.predict(Xf), atol=1e-9)


def test_fit_intercept_false():
    """With fit_intercept=False the intercept is zero and OLS is matched."""
    X, y, _ = _make_data()
    Xf = X.reshape(len(X), -1)
    ours = ReducedRankRegressor(
        rank=min(Xf.shape[1], y.shape[1]), alpha=0.0, fit_intercept=False
    ).fit(X, y)
    ref = LinearRegression(fit_intercept=False).fit(Xf, y)
    np.testing.assert_allclose(ours.predict(X), ref.predict(Xf), atol=1e-9)
    np.testing.assert_allclose(ours.intercept_, 0.0, atol=1e-12)


def test_single_output_1d():
    """A 1D target is accepted and predicted as 1D."""
    X, y, _ = _make_data(n=80, q=1)
    y1 = y[:, 0]
    est = ReducedRankRegressor(rank=1).fit(X, y1)
    assert est.coef_.shape == (1, X.shape[1] * X.shape[2])
    assert est.predict(X).shape == (len(X),)


def test_rank_deficient_p_over_n():
    """alpha=0 with p > n returns the minimum-norm OLS solution."""
    X, y, _ = _make_data(n=20, c=2, t=15, q=3)  # p=30 > n=20
    Xf = X.reshape(len(X), -1)
    est = ReducedRankRegressor(rank=min(Xf.shape[1], y.shape[1]), alpha=0.0)
    est = est.fit(X, y)
    Xc = Xf - Xf.mean(axis=0)
    Yc = y - y.mean(axis=0)
    ref = np.linalg.lstsq(Xc, Yc, rcond=None)[0]
    np.testing.assert_allclose(est.B_, ref, atol=1e-7)


def test_duplicate_features():
    """Duplicate columns are unidentifiable but the minimum-norm fit is stable."""
    X, y, _ = _make_data(n=100, c=2, t=4, q=2)
    Xf = X.reshape(len(X), -1)
    Xf_dup = np.column_stack([Xf, Xf[:, 0]])
    X_dup = Xf_dup[:, :, None]
    est = ReducedRankRegressor(rank=min(Xf_dup.shape[1], y.shape[1]), alpha=0.0)
    est = est.fit(X_dup, y)
    Xc = Xf_dup - Xf_dup.mean(axis=0)
    Yc = y - y.mean(axis=0)
    ref = np.linalg.lstsq(Xc, Yc, rcond=None)[0]
    pred_ref = Xc @ ref + y.mean(axis=0)
    np.testing.assert_allclose(est.predict(X_dup), pred_ref, atol=1e-7)
    assert np.all(np.isfinite(est.predict(X_dup)))


def test_constant_feature():
    """A constant column is absorbed by the intercept and handled at alpha=0."""
    X, y, _ = _make_data(n=100, c=2, t=4, q=2)
    Xf = X.reshape(len(X), -1)
    Xf_const = np.column_stack([Xf, np.ones(len(X))])
    X_const = Xf_const[:, :, None]
    est = ReducedRankRegressor(rank=min(Xf_const.shape[1], y.shape[1]), alpha=0.0)
    est = est.fit(X_const, y)
    Xc = Xf_const - Xf_const.mean(axis=0)
    Yc = y - y.mean(axis=0)
    ref = np.linalg.lstsq(Xc, Yc, rcond=None)[0]
    np.testing.assert_allclose(est.B_, ref, atol=1e-7)
    np.testing.assert_allclose(est.B_[-1], 0.0, atol=1e-10)


def test_nearly_collinear():
    """Nearly collinear features do not produce non-finite coefficients."""
    rng = np.random.default_rng(7)
    n = 100
    Xf = rng.normal(size=(n, 5))
    Xf[:, 1] = Xf[:, 0] + 1e-10 * rng.normal(size=n)
    y = 2.0 * Xf[:, 0] + rng.normal(scale=0.01, size=n)
    X = Xf[:, :, None]
    est = ReducedRankRegressor(rank=1, alpha=0.0)
    est = est.fit(X, y)
    assert np.all(np.isfinite(est.B_))
    assert np.all(np.isfinite(est.predict(X)))
    assert np.mean((y - est.predict(X)) ** 2) < 1e-4


def test_feature_scale_invariance():
    """alpha=0 predictions are invariant to a global feature scale."""
    X, y, _ = _make_data(n=100, c=2, t=4, q=2)
    base = ReducedRankRegressor(rank=2, alpha=0.0).fit(X, y)
    pred = base.predict(X)
    for scale in [1e-6, 1e6]:
        est = ReducedRankRegressor(rank=2, alpha=0.0).fit(X * scale, y)
        np.testing.assert_allclose(est.predict(X * scale), pred, rtol=1e-6, atol=1e-6)


def test_alpha_finite():
    """alpha must be finite, not just non-negative."""
    X, y, _ = _make_data(n=50)
    for bad in [np.nan, np.inf, -np.inf]:
        try:
            ReducedRankRegressor(alpha=bad).fit(X, y)
        except ValueError:
            pass
        else:
            raise AssertionError(f"alpha={bad!r} should raise ValueError")


def test_alpha_positive_uses_ridge_on_rank_deficient_design():
    """alpha>0 keeps the ridge objective on a rank-deficient design."""
    X, y, _ = _make_data(n=50, c=2, t=4, q=2)
    Xf = X.reshape(len(X), -1)
    Xf_dup = np.column_stack([Xf, Xf[:, 0]])
    X_dup = Xf_dup[:, :, None]
    alpha = 0.5
    est = ReducedRankRegressor(rank=min(Xf_dup.shape[1], y.shape[1]), alpha=alpha).fit(
        X_dup, y
    )
    ref = Ridge(alpha=alpha).fit(Xf_dup, y)
    np.testing.assert_allclose(est.predict(X_dup), ref.predict(Xf_dup), atol=1e-9)


def test_alpha_positive_cholesky_failure_falls_back(monkeypatch):
    """A Cholesky failure at alpha>0 uses the stable augmented-SVD path.

    A genuine failure requires extreme numerical conditions that are not
    portable across BLAS builds, so the factorisation is monkeypatched; this is
    the only deterministic way to exercise the fallback.
    """
    import sktime.regression.reduced_rank as mod

    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError("simulated failure")

    monkeypatch.setattr(mod, "cholesky", fail)
    X, y, _ = _make_data(n=50)
    Xf = X.reshape(len(X), -1)
    alpha = 0.1
    est = ReducedRankRegressor(rank=min(Xf.shape[1], y.shape[1]), alpha=alpha).fit(X, y)
    ref = Ridge(alpha=alpha).fit(Xf, y)
    np.testing.assert_allclose(est.predict(X), ref.predict(Xf), atol=1e-8)


def test_weak_signal_not_dropped():
    """alpha=0 keeps a weak but identifiable direction.

    Forming X^T X squares the condition number and can drop this weak
    direction. The QR/SVD-of-Xc path keeps it.
    """
    rng = np.random.default_rng(0)
    n = 200
    u = rng.normal(size=n)
    u = u / np.linalg.norm(u) * np.sqrt(n)
    v = rng.normal(size=n)
    v = v - (v @ u) / (u @ u) * u
    v = v / np.linalg.norm(v) * np.sqrt(n)
    Xf = np.column_stack([u, u + 1e-8 * v])
    y = np.column_stack([v, v])
    X = Xf[:, :, None]
    est = ReducedRankRegressor(rank=2, alpha=0.0).fit(X, y)
    mse = np.mean((est.predict(X) - y) ** 2)
    assert mse < 1e-8, mse
    # The true coefficient matrix is rank 1, so rank_ is 1; the factor width
    # is 2 and the weak direction is retained.
    assert est.encoder_.shape[1] == 2
    assert est.rank_ == 1


def test_tiny_alpha_collinear_large_scale_matches_ridge():
    """Tiny alpha with collinear, large-scale features matches sklearn Ridge."""
    rng = np.random.default_rng(0)
    n, p = 100, 5
    base = rng.normal(size=n) * 1e8
    Xf = np.column_stack(
        [
            base,
            base + 1e-10 * rng.normal(size=n),
            rng.normal(size=n),
            rng.normal(size=n),
            rng.normal(size=n),
        ]
    )
    y = rng.normal(size=(n, 2))
    X = Xf[:, :, None]
    alpha = 1e-8
    est = ReducedRankRegressor(rank=min(p, y.shape[1]), alpha=alpha).fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = Ridge(alpha=alpha).fit(Xf, y)
    np.testing.assert_allclose(est.predict(X), ref.predict(Xf), atol=1e-6)


def test_predict_rejects_swapped_axes():
    """Swapping channels and time points raises instead of predicting silently."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 2, 6))
    y = rng.normal(size=(30, 3))
    est = ReducedRankRegressor(rank=2).fit(X, y)
    with pytest.raises(ValueError, match="swapped"):
        est.predict(X.transpose(0, 2, 1))


def test_rank_is_scale_aware():
    """rank_ is invariant to a global rescaling of the coefficient matrix."""
    X, y, _ = _make_data(n=100)
    est = ReducedRankRegressor(rank=2, alpha=0.0).fit(X, y)
    assert est.rank_ == 2
    assert np.linalg.matrix_rank(est.B_ * 1e-12) == 2
    assert np.linalg.matrix_rank(est.B_ * 1e12) == 2


def test_make_reduction_integration():
    """The estimator plugs into multioutput reduction at full rank."""
    import pandas as pd

    from sktime.forecasting.compose import make_reduction

    rng = np.random.default_rng(0)
    n = 200
    Y = np.zeros((n, 2))
    A = np.array([[0.6, 0.2], [0.1, 0.5]])
    for t in range(1, n):
        Y[t] = A @ Y[t - 1] + rng.normal(scale=0.1, size=2)
    df = pd.DataFrame(Y, columns=["a", "b"])
    train = df.iloc[:160]
    fh = [1, 2, 3]

    rrr = make_reduction(
        ReducedRankRegressor(rank=6), window_length=8, strategy="multioutput"
    ).fit(train, fh=fh)
    ref = make_reduction(
        LinearRegression(), window_length=8, strategy="multioutput"
    ).fit(train, fh=fh)
    np.testing.assert_allclose(rrr.predict().values, ref.predict().values, atol=1e-9)


def _rrr_objective(B, Xf, y, alpha):
    residual = y - Xf @ B
    return float(np.sum(residual**2) + alpha * np.sum(B**2))


@pytest.mark.parametrize("rank", [1, 2, 3])
def test_rank_constraint_holds(rank):
    """The fitted coefficient matrix has rank at most the requested rank."""
    X, y, _ = _make_data(n=120, c=3, t=4, q=3)
    est = ReducedRankRegressor(rank=rank).fit(X, y)
    assert np.linalg.matrix_rank(est.B_) <= rank
    assert est.rank_ <= rank
    assert est.encoder_.shape[1] <= rank
    assert est.decoder_.shape[0] <= rank
    np.testing.assert_allclose(est.encoder_ @ est.decoder_, est.B_, atol=1e-12)


@pytest.mark.parametrize("alpha", [0.0, 0.1])
def test_rank_one_objective_matches_independent_grid(alpha):
    """The rank-1 solution is at least as good as a dense grid over u in B=uv^T."""
    rng = np.random.default_rng(0)
    n, p, q = 50, 2, 2
    Xf = rng.normal(size=(n, p))
    y = rng.normal(size=(n, q))
    X = Xf[:, :, None]
    est = ReducedRankRegressor(rank=1, alpha=alpha, fit_intercept=False).fit(X, y)
    obj = _rrr_objective(est.B_, Xf, y, alpha)
    assert np.linalg.matrix_rank(est.B_) <= 1

    best = np.inf
    for theta in np.linspace(0.0, np.pi, 20001):
        u = np.array([np.cos(theta), np.sin(theta)])
        Xu = Xf @ u
        v = (Xu @ y) / (Xu @ Xu + alpha)
        best = min(best, _rrr_objective(np.outer(u, v), Xf, y, alpha))

    assert obj <= best + 1e-10
    assert abs(obj - best) < 1e-6


@pytest.mark.parametrize("alpha", [0.0, 0.1])
def test_rank_one_analytical_orthogonal_design(alpha):
    """With X^T X = I, the rank-1 solution is the truncated SVD of X^T Y/(1+alpha)."""
    rng = np.random.default_rng(1)
    n, p, q = 60, 3, 2
    Q, _ = np.linalg.qr(rng.normal(size=(n, p)))
    y = rng.normal(size=(n, q))
    X = Q[:, :, None]
    est = ReducedRankRegressor(rank=1, alpha=alpha, fit_intercept=False).fit(X, y)

    C = Q.T @ y
    U, s, Vt = np.linalg.svd(C, full_matrices=False)
    B_ref = (U[:, :1] * (s[0] / (1.0 + alpha))) @ Vt[:1, :]
    # Rank-1 SVD is unique up to a sign; compare the sign-invariant outer product.
    np.testing.assert_allclose(est.B_ @ est.B_.T, B_ref @ B_ref.T, atol=1e-12)
    np.testing.assert_allclose(np.abs(est.B_), np.abs(B_ref), atol=1e-12)


def _make_difficult_case(case):
    rng = np.random.default_rng(0)
    if case == "nearly_collinear":
        n, p, q = 80, 4, 2
        Xf = rng.normal(size=(n, p))
        Xf[:, 1] = Xf[:, 0] + 1e-10 * rng.normal(size=n)
        return Xf, rng.normal(size=(n, q)), 1e-6
    if case == "tiny_alpha":
        n, p, q = 80, 4, 2
        return rng.normal(size=(n, p)), rng.normal(size=(n, q)), 1e-12
    if case == "large_scale":
        n, p, q = 80, 4, 2
        return 1e8 * rng.normal(size=(n, p)), rng.normal(size=(n, q)), 1e-6
    if case == "p_gt_n":
        n, p, q = 30, 60, 2
        return rng.normal(size=(n, p)), rng.normal(size=(n, q)), 1e-6
    if case == "combined":
        n, p, q = 30, 60, 2
        Xf = 1e8 * rng.normal(size=(n, p))
        Xf[:, 1] = Xf[:, 0] + 1e-10 * rng.normal(size=n)
        return Xf, rng.normal(size=(n, q)), 1e-12
    raise ValueError(case)


@pytest.mark.parametrize(
    "case", ["nearly_collinear", "tiny_alpha", "large_scale", "p_gt_n", "combined"]
)
def test_augmented_svd_fallback_difficult_cases(monkeypatch, case):
    """The fallback matches an independent augmented-lstsq ridge reference."""
    import sktime.regression.reduced_rank as mod

    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError("simulated failure")

    monkeypatch.setattr(mod, "cholesky", fail)
    Xf, y, alpha = _make_difficult_case(case)
    n, p = Xf.shape
    q = y.shape[1]
    X = Xf[:, :, None]
    est = ReducedRankRegressor(rank=min(p, q), alpha=alpha).fit(X, y)

    x_mean, y_mean = Xf.mean(axis=0), y.mean(axis=0)
    Xc, Yc = Xf - x_mean, y - y_mean
    Xa = np.vstack([Xc, np.sqrt(alpha) * np.eye(p)])
    Ya = np.vstack([Yc, np.zeros((p, q))])
    B_ref, *_ = np.linalg.lstsq(Xa, Ya, rcond=None)
    pred_ref = Xc @ B_ref + y_mean

    pred = est.predict(X)
    assert np.all(np.isfinite(pred))
    np.testing.assert_allclose(pred, pred_ref, rtol=1e-6, atol=1e-8)


def test_clone_and_params():
    """The estimator is cloneable and follows sklearn parameter conventions."""
    from sklearn.base import clone

    est = ReducedRankRegressor(rank=2, alpha=0.1, fit_intercept=False)
    cloned = clone(est)
    assert cloned.get_params() == est.get_params()
    cloned.set_params(rank=1, alpha=0.0)
    assert cloned.rank == 1
    assert cloned.alpha == 0.0


def test_pandas_panel_input_matches_numpy():
    """A pandas panel converts to numpy3D and gives the same fit."""
    import pandas as pd

    rng = np.random.default_rng(0)
    n, c, t, q = 30, 2, 5, 2
    Xnp = rng.normal(size=(n, c, t))
    ynp = rng.normal(size=(n, q))
    index = pd.MultiIndex.from_product([range(n), range(t)], names=["instance", "time"])
    X_df = pd.DataFrame(
        Xnp.transpose(0, 2, 1).reshape(n * t, c),
        index=index,
        columns=[f"c{i}" for i in range(c)],
    )
    y_df = pd.DataFrame(
        ynp, index=pd.Index(range(n), name="instance"), columns=["y0", "y1"]
    )

    est_np = ReducedRankRegressor(rank=1).fit(Xnp, ynp)
    est_df = ReducedRankRegressor(rank=1).fit(X_df, y_df)
    np.testing.assert_allclose(est_np.predict(Xnp), est_df.predict(X_df), atol=1e-12)
    np.testing.assert_allclose(est_np.B_, est_df.B_, atol=1e-12)


@pytest.mark.parametrize("strategy", ["recursive", "direct"])
def test_make_reduction_single_output_strategies(strategy):
    """Single-output reduction works for recursive and direct strategies."""
    import pandas as pd

    from sktime.forecasting.compose import make_reduction

    rng = np.random.default_rng(0)
    n, w = 200, 8
    y = np.zeros(n)
    for i in range(1, n):
        y[i] = 0.7 * y[i - 1] + rng.normal(scale=0.1)
    train = pd.Series(y, name="y").iloc[:160]
    fh = [1, 2, 3]

    rrr = make_reduction(
        ReducedRankRegressor(rank=w), window_length=w, strategy=strategy
    ).fit(train, fh=fh)
    ref = make_reduction(LinearRegression(), window_length=w, strategy=strategy).fit(
        train, fh=fh
    )
    np.testing.assert_allclose(rrr.predict().values, ref.predict().values, atol=1e-9)


def test_make_reduction_reduced_rank_runs():
    """Reduced-rank reduction fits and predicts finite values."""
    import pandas as pd

    from sktime.forecasting.compose import make_reduction

    rng = np.random.default_rng(0)
    n, w = 200, 8
    y = np.zeros(n)
    for i in range(1, n):
        y[i] = 0.7 * y[i - 1] + rng.normal(scale=0.1)
    train = pd.Series(y, name="y").iloc[:160]
    f = make_reduction(
        ReducedRankRegressor(rank=1), window_length=w, strategy="recursive"
    ).fit(train, fh=[1, 2, 3])
    pred = f.predict()
    assert np.all(np.isfinite(pred.values))
