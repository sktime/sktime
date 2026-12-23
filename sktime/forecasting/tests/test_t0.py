"""Tests for T0Forecaster."""

import numpy as np
import pandas as pd
import pytest
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.forecasting.t0 import _RANDOM_MODEL_CONFIG, T0Forecaster
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(T0Forecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.skipif(
    not _check_soft_dependencies(
        "tfc-t0", "torch", "einops", "rotary-embedding-torch", severity="none"
    ),
    reason="skip test if tfc-t0 dependencies are not installed",
)
def test_t0_forecaster_predict_univariate():
    """Test univariate point and quantile forecast with local random model."""
    index = pd.date_range("2020-01-01", periods=20, freq="D")
    y = pd.Series(np.arange(20, dtype=float), index=index, name="val")
    forecaster = T0Forecaster(model_path=None, license_accepted=True)
    forecaster.fit(y)
    y_pred = forecaster.predict(fh=[1, 2, 3])
    assert len(y_pred) == 3

    y_quantiles = forecaster.predict_quantiles(fh=[1, 2, 3], alpha=[0.1, 0.5, 0.9])
    assert y_quantiles.shape == (3, 3)


@pytest.mark.skipif(
    not run_test_for_class(T0Forecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.skipif(
    not _check_soft_dependencies(
        "tfc-t0", "torch", "einops", "rotary-embedding-torch", severity="none"
    ),
    reason="skip test if tfc-t0 dependencies are not installed",
)
def test_t0_forecaster_predict_exogenous():
    """Test forecast with exogenous variables."""
    index = pd.date_range("2020-01-01", periods=20, freq="D")
    y = pd.Series(np.arange(20, dtype=float), index=index, name="val")
    X = pd.DataFrame(
        {"cov1": np.arange(20, dtype=float), "cov2": np.ones(20)}, index=index
    )

    y_tr = y.iloc[:15]
    X_tr, X_te = X.iloc[:15], X.iloc[15:]

    forecaster = T0Forecaster(model_path=None, license_accepted=True)
    forecaster.fit(y_tr, X=X_tr)
    y_pred = forecaster.predict(fh=[1, 2, 3], X=X_te)
    assert len(y_pred) == 3


@pytest.mark.skipif(
    not run_test_for_class(T0Forecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.skipif(
    not _check_soft_dependencies(
        "tfc-t0", "torch", "einops", "rotary-embedding-torch", severity="none"
    ),
    reason="skip test if tfc-t0 dependencies are not installed",
)
def test_t0_forecaster_predict_multivariate():
    """Test multivariate forecast with local random model."""
    index = pd.date_range("2020-01-01", periods=20, freq="D")
    y = pd.DataFrame(
        {
            "a": np.arange(20, dtype=float),
            "b": np.arange(20, dtype=float) * 2,
        },
        index=index,
    )
    forecaster = T0Forecaster(model_path=None, license_accepted=True)
    forecaster.fit(y)
    y_pred = forecaster.predict(fh=[1, 2])
    assert y_pred.shape == (2, 2)


@pytest.mark.skipif(
    not run_test_for_class(T0Forecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.skipif(
    not _check_soft_dependencies(
        "tfc-t0", "torch", "einops", "rotary-embedding-torch", severity="none"
    ),
    reason="skip test if tfc-t0 dependencies are not installed",
)
def test_t0_forecaster_update():
    """Test that _update correctly appends new observations to the context.

    Regression test for issue #11536: without a proper _update, calling
    update() falls back to BaseForecaster's default full refit which breaks
    the update contract for zero-shot foundation models.
    """
    index = pd.date_range("2020-01-01", periods=20, freq="MS")
    y = pd.DataFrame({"a": np.arange(20, dtype=float)}, index=index)
    forecaster = T0Forecaster(model_path=None, license_accepted=True)
    forecaster.fit(y)

    ctx_before = forecaster.context_.shape[1]  # should be 20

    # update with 3 new observations
    y_new = pd.DataFrame(
        {"a": np.arange(3, dtype=float)},
        index=pd.date_range("2021-09-01", periods=3, freq="MS"),
    )
    forecaster.update(y_new)

    assert forecaster.context_.shape[1] == ctx_before + 3, (
        f"context should grow from {ctx_before} to {ctx_before + 3}, "
        f"got {forecaster.context_.shape[1]}"
    )


@pytest.mark.skipif(
    not run_test_for_class(T0Forecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.skipif(
    not _check_soft_dependencies(
        "tfc-t0", "torch", "einops", "rotary-embedding-torch", severity="none"
    ),
    reason="skip test if tfc-t0 dependencies are not installed",
)
def test_t0_forecaster_update_context_length_truncation():
    """Test that _update respects context_length truncation.

    After update, context_ should be capped at context_length time points.
    """
    index = pd.date_range("2020-01-01", periods=20, freq="MS")
    y = pd.DataFrame({"a": np.arange(20, dtype=float)}, index=index)
    # set context_length smaller than what fit+update would produce
    forecaster = T0Forecaster(model_path=None, license_accepted=True, context_length=15)
    forecaster.fit(y)  # context_ is min(20, 15) = 15 after fit

    y_new = pd.DataFrame(
        {"a": np.arange(5, dtype=float)},
        index=pd.date_range("2021-09-01", periods=5, freq="MS"),
    )
    forecaster.update(y_new)

    assert forecaster.context_.shape[1] == 15, (
        f"context_ should be capped at context_length=15, "
        f"got {forecaster.context_.shape[1]}"
    )


@pytest.mark.skipif(
    not run_test_for_class(T0Forecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.skipif(
    not _check_soft_dependencies(
        "tfc-t0", "torch", "einops", "rotary-embedding-torch", severity="none"
    ),
    reason="skip test if tfc-t0 dependencies are not installed",
)
@pytest.mark.skipif(
    not _check_soft_dependencies("skpro>=2.14", severity="none"),
    reason="skip test if skpro>=2.14 is not installed",
)
@pytest.mark.parametrize("multivariate", [False, True])
def test_t0_forecaster_predict_proba_consistent_with_predict_quantiles(multivariate):
    """predict_proba HistogramQPD quantiles match predict_quantiles and predict."""
    from skpro.distributions import HistogramQPD

    index = pd.date_range("2020-01-01", periods=24, freq="D")
    if multivariate:
        rng = np.random.default_rng(42)
        y = pd.DataFrame(rng.normal(size=(24, 2)), index=index, columns=["a", "b"])
    else:
        y = pd.Series(np.arange(24, dtype=float), index=index, name="val")

    forecaster = T0Forecaster(model_path=None, license_accepted=True).fit(y)
    fh = [1, 3, 5]
    alpha = [0.025, 0.1, 0.2, 0.25, 0.5, 0.75, 0.8, 0.9, 0.975]

    y_pred = forecaster.predict(fh=fh)
    q_direct = forecaster.predict_quantiles(fh=fh, alpha=alpha)
    dist = forecaster.predict_proba(fh=fh)
    q_from_proba = dist.quantile(alpha=alpha)
    intervals = forecaster.predict_interval(fh=fh, coverage=0.95)
    pred_var = forecaster.predict_var(fh=fh)

    assert isinstance(dist, HistogramQPD)
    assert dist.tails == "mass"
    assert list(q_direct.index) == list(q_from_proba.index)
    assert list(q_direct.columns) == list(q_from_proba.columns)

    np.testing.assert_allclose(
        q_direct.to_numpy(), q_from_proba.to_numpy(), rtol=1e-6, atol=1e-6
    )

    median_vals = q_direct.xs(0.5, axis=1, level=1).to_numpy()
    point_vals = y_pred.to_numpy().reshape(len(fh), -1)
    np.testing.assert_allclose(point_vals, median_vals, rtol=1e-6, atol=1e-6)

    np.testing.assert_allclose(
        intervals.xs(0.95, axis=1, level=1).to_numpy(),
        q_direct.loc[:, pd.IndexSlice[:, [0.025, 0.975]]].to_numpy(),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        pred_var.to_numpy(), dist.var().to_numpy(), rtol=1e-6, atol=1e-6
    )


@pytest.mark.skipif(
    not run_test_for_class(T0Forecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.skipif(
    not _check_soft_dependencies(
        "tfc-t0", "torch", "einops", "rotary-embedding-torch", severity="none"
    ),
    reason="skip test if tfc-t0 dependencies are not installed",
)
@pytest.mark.skipif(
    not _check_soft_dependencies("skpro>=2.14", severity="none"),
    reason="skip test if skpro>=2.14 is not installed",
)
def test_t0_forecaster_predict_proba_long_horizon_consistent():
    """Long-horizon rollouts (horizon > max_horizon) stay consistent across outputs."""
    from skpro.distributions import HistogramQPD
    from t0 import T0Forecaster as _T0Model

    index = pd.date_range("2020-01-01", periods=32, freq="D")
    y = pd.Series(np.sin(np.arange(32) / 4.0) + 10.0, index=index, name="val")

    forecaster = T0Forecaster(model_path=None, license_accepted=True).fit(y)
    # Use a fresh model instance before lowering max_horizon so the cached model
    # stays clean; horizon=12 > max_horizon=8 forces autoregressive rollout.
    forecaster.model_ = _T0Model(**_RANDOM_MODEL_CONFIG).eval()
    forecaster.model_.max_horizon = 8

    fh = [1, 5, 10, 12]
    alpha = [0.05, 0.2, 0.5, 0.8, 0.95]

    y_pred = forecaster.predict(fh=fh)
    q_direct = forecaster.predict_quantiles(fh=fh, alpha=alpha)
    dist = forecaster.predict_proba(fh=fh)
    q_from_proba = dist.quantile(alpha=alpha)
    intervals = forecaster.predict_interval(fh=fh, coverage=0.9)
    pred_var = forecaster.predict_var(fh=fh)

    assert isinstance(dist, HistogramQPD)
    assert dist.tails == "mass"
    assert list(q_direct.index) == list(q_from_proba.index)
    assert list(q_direct.columns) == list(q_from_proba.columns)

    np.testing.assert_allclose(
        q_direct.to_numpy(), q_from_proba.to_numpy(), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        y_pred.to_numpy().ravel(),
        q_direct.xs(0.5, axis=1, level=1).to_numpy().ravel(),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        intervals.xs(0.9, axis=1, level=1).to_numpy(),
        q_direct.loc[:, pd.IndexSlice[:, [0.05, 0.95]]].to_numpy(),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        pred_var.to_numpy(), dist.var().to_numpy(), rtol=1e-6, atol=1e-6
    )


@pytest.mark.skipif(
    not run_test_for_class(T0Forecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.skipif(
    not _check_soft_dependencies(
        "tfc-t0", "torch", "einops", "rotary-embedding-torch", severity="none"
    ),
    reason="skip test if tfc-t0 dependencies are not installed",
)
@pytest.mark.skipif(
    not _check_soft_dependencies("skpro>=2.14", severity="none"),
    reason="skip test if skpro>=2.14 is not installed",
)
def test_t0_forecaster_predict_proba_with_exogenous_and_update():
    """Exogenous predict_proba and update work under default remember_data=False."""
    index = pd.date_range("2020-01-01", periods=25, freq="D")
    y = pd.Series(np.arange(25, dtype=float), index=index, name="val")
    X = pd.DataFrame(
        {"cov1": np.arange(25, dtype=float), "cov2": np.ones(25)},
        index=index,
    )

    forecaster = T0Forecaster(model_path=None, license_accepted=True, context_length=12)
    forecaster.fit(y.iloc[:15], X=X.iloc[:15])

    dist = forecaster.predict_proba(fh=[1, 2], X=X.iloc[15:17])
    q_direct = forecaster.predict_quantiles(
        fh=[1, 2], X=X.iloc[15:17], alpha=[0.1, 0.9]
    )
    np.testing.assert_allclose(
        dist.quantile(alpha=[0.1, 0.9]).to_numpy(),
        q_direct.to_numpy(),
        rtol=1e-6,
        atol=1e-6,
    )

    forecaster.update(y.iloc[15:20], X=X.iloc[15:20])
    dist_upd = forecaster.predict_proba(fh=[1, 2, 3], X=X.iloc[20:23])
    var_upd = forecaster.predict_var(fh=[1, 2, 3], X=X.iloc[20:23])
    np.testing.assert_allclose(
        var_upd.to_numpy(), dist_upd.var().to_numpy(), rtol=1e-6, atol=1e-6
    )

    # Missing X in fit raises clear error when X is passed in predict
    forecaster_no_x = T0Forecaster(model_path=None, license_accepted=True).fit(
        y.iloc[:15]
    )
    with pytest.raises(ValueError, match="X was not provided in fit"):
        forecaster_no_x.predict_proba(fh=[1, 2], X=X.iloc[15:17])


@pytest.mark.skipif(
    not run_test_for_class(T0Forecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.skipif(
    not _check_soft_dependencies(
        "tfc-t0", "torch", "einops", "rotary-embedding-torch", severity="none"
    ),
    reason="skip test if tfc-t0 dependencies are not installed",
)
def test_t0_forecaster_covariate_alignment():
    """Covariates are matched by column name and to the time index of y."""
    index = pd.date_range("2020-01-01", periods=25, freq="D")
    y = pd.Series(np.arange(25, dtype=float), index=index, name="val")
    X = pd.DataFrame(
        {"b": np.arange(25, dtype=float), "a": np.arange(25, dtype=float) * -10},
        index=index,
    )

    def _covariates(X_fit, X_update, X_pred):
        forecaster = T0Forecaster(model_path=None, license_accepted=True)
        forecaster.fit(y.iloc[:15], X=X_fit)
        forecaster.update(y.iloc[15:20], X=X_update)
        return forecaster._build_future_covariates(X_pred, 1, 20, 3)[0].numpy()

    expected = X.iloc[:23].to_numpy().T
    X_fit, X_update, X_pred = X.iloc[:15], X.iloc[15:20], X.iloc[20:23]

    # column order differing from fit, in update and predict
    swapped = _covariates(X_fit, X_update[["a", "b"]], X_pred[["a", "b"]])
    np.testing.assert_array_equal(swapped, expected)

    # X in fit and update reaching beyond the end of y
    longer = _covariates(X, X.iloc[15:], X_pred)
    np.testing.assert_array_equal(longer, expected)

    # Extra timestamps in X inside the context/horizon windows are ignored by date
    extra_idx = index.union(pd.date_range("2020-01-01 12:00", periods=24, freq="D"))
    X_extra = X.reindex(extra_idx).fillna(-999.0)
    with_extra = _covariates(X_extra, X_extra.loc["2020-01-16":], X_extra)
    np.testing.assert_array_equal(with_extra, expected)

    # Missing context timestamp raises ValueError instead of shifting covariates
    forecaster = T0Forecaster(model_path=None, license_accepted=True)
    forecaster.fit(y.iloc[:15], X=X.iloc[:15].drop(index[5]))
    with pytest.raises(ValueError, match="missing timestamps"):
        forecaster._build_future_covariates(X_pred, 1, 15, 3)

    # Missing horizon timestamp raises ValueError instead of shifting covariates
    forecaster_ok = T0Forecaster(model_path=None, license_accepted=True)
    forecaster_ok.fit(y.iloc[:15], X=X.iloc[:15])
    with pytest.raises(ValueError, match="missing timestamps"):
        forecaster_ok._build_future_covariates(X.iloc[15:20].drop(index[16]), 1, 15, 3)

    # context_length bounds stored _X_fit while preserving rows after cutoff
    forecaster_bounded = T0Forecaster(
        model_path=None, license_accepted=True, context_length=10
    )
    forecaster_bounded.fit(y.iloc[:15], X=X)
    assert forecaster_bounded._X_fit.index[0] == index[5]
    assert forecaster_bounded._X_fit.index[-1] == index[-1]
    forecaster_bounded.update(y.iloc[15:20], X=X.iloc[15:])
    assert forecaster_bounded._X_fit.index[0] == index[10]
    assert forecaster_bounded._X_fit.index[-1] == index[-1]


@pytest.mark.skipif(
    not run_test_for_class(T0Forecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.skipif(
    not _check_soft_dependencies(
        "tfc-t0", "torch", "einops", "rotary-embedding-torch", severity="none"
    ),
    reason="skip test if tfc-t0 dependencies are not installed",
)
def test_t0_forecaster_failed_update_keeps_context():
    """An update with missing covariate columns raises and leaves state unchanged."""
    index = pd.date_range("2020-01-01", periods=20, freq="D")
    y = pd.Series(np.arange(20, dtype=float), index=index, name="val")
    X = pd.DataFrame({"a": np.arange(20.0), "b": np.ones(20)}, index=index)

    forecaster = T0Forecaster(model_path=None, license_accepted=True)
    forecaster.fit(y.iloc[:15], X=X.iloc[:15])
    orig_cutoff = forecaster.cutoff

    with pytest.raises(KeyError):
        forecaster.update(y.iloc[15:], X=X.iloc[15:][["a"]])

    assert forecaster.cutoff == orig_cutoff
    assert forecaster.context_.shape == (1, 15)
    assert forecaster._X_fit.shape == (15, 2)
