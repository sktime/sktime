# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for MCRecursiveProbaReductionForecaster."""

__author__ = ["marrov"]

import numpy as np
import pandas as pd
import pytest

from sktime.datasets import load_airline, load_longley
from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.compose import MCRecursiveProbaReductionForecaster
from sktime.split import temporal_train_test_split
from sktime.tests.test_switch import run_test_for_class
from sktime.utils._testing.hierarchical import _make_hierarchical
from sktime.utils.dependencies import _check_soft_dependencies

SKPRO_INSTALLED = _check_soft_dependencies("skpro", severity="none")


def _make_probabilistic_regressor():
    """Create a simple probabilistic regressor for testing."""
    from sklearn.linear_model import LinearRegression
    from skpro.regression.residual import ResidualDouble

    return ResidualDouble(LinearRegression())


@pytest.mark.skipif(
    not SKPRO_INSTALLED or not run_test_for_class(MCRecursiveProbaReductionForecaster),
    reason="skpro required, and run only if forecaster changed",
)
def test_basic_fit_predict():
    """Test basic fit and predict returns correct output type and shape."""
    y = load_airline()
    y_train, y_test = temporal_train_test_split(y, test_size=12)
    fh = ForecastingHorizon(y_test.index, is_relative=False)

    forecaster = MCRecursiveProbaReductionForecaster(
        estimator=_make_probabilistic_regressor(),
        window_length=12,
        n_samples=20,
        random_state=42,
    )

    forecaster.fit(y_train)
    y_pred = forecaster.predict(fh)

    assert isinstance(y_pred, pd.Series)
    assert len(y_pred) == len(y_test)
    assert y_pred.index.equals(y_test.index)
    assert not y_pred.isna().any()


@pytest.mark.skipif(
    not SKPRO_INSTALLED or not run_test_for_class(MCRecursiveProbaReductionForecaster),
    reason="skpro required, and run only if forecaster changed",
)
def test_predict_proba_returns_distribution():
    """Test predict_proba returns a valid distribution object."""
    y = load_airline()
    y_train, y_test = temporal_train_test_split(y, test_size=6)
    fh = ForecastingHorizon(y_test.index, is_relative=False)

    forecaster = MCRecursiveProbaReductionForecaster(
        estimator=_make_probabilistic_regressor(),
        window_length=6,
        n_samples=50,
        random_state=42,
    )

    forecaster.fit(y_train)
    pred_dist = forecaster.predict_proba(fh)

    # Check distribution has expected interface
    assert hasattr(pred_dist, "sample")
    assert hasattr(pred_dist, "mean")
    assert hasattr(pred_dist, "quantile")

    # Check that sampling works
    samples = pred_dist.sample(n_samples=5)
    assert len(samples) == 5 * len(fh)


@pytest.mark.skipif(
    not SKPRO_INSTALLED or not run_test_for_class(MCRecursiveProbaReductionForecaster),
    reason="skpro required, and run only if forecaster changed",
)
def test_predict_equals_distribution_mean():
    """Test that predict() returns the mean of the distribution."""
    y = load_airline()
    y_train, y_test = temporal_train_test_split(y, test_size=6)
    fh = ForecastingHorizon(y_test.index, is_relative=False)

    forecaster = MCRecursiveProbaReductionForecaster(
        estimator=_make_probabilistic_regressor(),
        window_length=6,
        n_samples=100,
        random_state=42,
    )

    forecaster.fit(y_train)
    y_pred = forecaster.predict(fh)
    pred_dist = forecaster.predict_proba(fh)
    dist_mean = pred_dist.mean()

    # Convert to comparable format
    if isinstance(dist_mean, pd.DataFrame) and dist_mean.shape[1] == 1:
        dist_mean = dist_mean.iloc[:, 0]

    pd.testing.assert_series_equal(y_pred, dist_mean, check_names=False)


@pytest.mark.skipif(
    not SKPRO_INSTALLED or not run_test_for_class(MCRecursiveProbaReductionForecaster),
    reason="skpro required, and run only if forecaster changed",
)
def test_with_exogenous():
    """Test with exogenous variables."""
    y, X = load_longley()
    y_train, y_test, X_train, X_test = temporal_train_test_split(y, X, test_size=3)
    fh = ForecastingHorizon(y_test.index, is_relative=False)

    forecaster = MCRecursiveProbaReductionForecaster(
        estimator=_make_probabilistic_regressor(),
        window_length=2,
        n_samples=20,
        random_state=42,
    )

    forecaster.fit(y_train, X=X_train)
    y_pred = forecaster.predict(fh, X=X_test)

    assert len(y_pred) == len(y_test)
    assert not y_pred.isna().any()


@pytest.mark.skipif(
    not SKPRO_INSTALLED or not run_test_for_class(MCRecursiveProbaReductionForecaster),
    reason="skpro required, and run only if forecaster changed",
)
def test_with_exogenous_missing_first_future_index():
    """Test exogenous fallback when first prediction-time index is missing in X."""
    y, X = load_longley()
    y_train, y_test, X_train, X_test = temporal_train_test_split(y, X, test_size=3)
    fh = ForecastingHorizon(y_test.index, is_relative=False)

    forecaster = MCRecursiveProbaReductionForecaster(
        estimator=_make_probabilistic_regressor(),
        window_length=2,
        n_samples=20,
        random_state=42,
    )

    # Drop first future row to trigger fallback in exogenous slicing logic
    X_test_missing = X_test.iloc[1:]

    forecaster.fit(y_train, X=X_train)
    y_pred = forecaster.predict(fh, X=X_test_missing)

    assert len(y_pred) == len(y_test)
    assert not y_pred.isna().any()


@pytest.mark.skipif(
    not SKPRO_INSTALLED or not run_test_for_class(MCRecursiveProbaReductionForecaster),
    reason="skpro required, and run only if forecaster changed",
)
def test_with_exogenous_missing_first_future_index_hierarchical():
    """Test exogenous fallback for hierarchical data
    with missing first future index."""
    y = _make_hierarchical(
        hierarchy_levels=(2, 2),
        max_timepoints=30,
        min_timepoints=30,
        n_columns=1,
        random_state=42,
    )

    # Create exogenous data with same index structure
    np.random.seed(42)
    X = pd.DataFrame(
        index=y.index,
        data={"exog1": np.random.randn(len(y)), "exog2": np.random.randn(len(y))},
    )

    y_train, y_test, X_train, X_test = temporal_train_test_split(y, X, test_size=5)
    fh = ForecastingHorizon(np.arange(1, 6), is_relative=True)

    forecaster = MCRecursiveProbaReductionForecaster(
        estimator=_make_probabilistic_regressor(),
        window_length=5,
        n_samples=10,
        pooling="global",
        random_state=42,
    )

    # Drop first future row per series to trigger fallback on first fh step.
    instance_levels = list(range(X_test.index.nlevels - 1))
    X_test_missing = X_test.groupby(
        level=instance_levels,
        group_keys=False,
    ).apply(lambda x: x.iloc[1:])

    forecaster.fit(y_train, X=X_train)
    y_pred = forecaster.predict(fh, X=X_test_missing)

    # Should still produce predictions for all hierarchical levels
    assert isinstance(y_pred, pd.DataFrame)
    assert len(y_pred) == len(y_test)
    assert y_pred.index.nlevels == 3  # h0, h1, time
    assert not y_pred.isna().any().any()


@pytest.mark.skipif(
    not SKPRO_INSTALLED or not run_test_for_class(MCRecursiveProbaReductionForecaster),
    reason="skpro required, and run only if forecaster changed",
)
def test_reproducibility_with_random_state():
    """Test that same random_state produces identical results."""
    y = load_airline()
    y_train, y_test = temporal_train_test_split(y, test_size=6)
    fh = ForecastingHorizon(y_test.index, is_relative=False)

    params = dict(
        estimator=_make_probabilistic_regressor(),
        window_length=6,
        n_samples=20,
        random_state=42,
    )

    f1 = MCRecursiveProbaReductionForecaster(**params)
    f1.fit(y_train)
    pred1 = f1.predict(fh)

    f2 = MCRecursiveProbaReductionForecaster(**params)
    f2.fit(y_train)
    pred2 = f2.predict(fh)

    pd.testing.assert_series_equal(pred1, pred2)


@pytest.mark.skipif(
    not SKPRO_INSTALLED or not run_test_for_class(MCRecursiveProbaReductionForecaster),
    reason="skpro required, and run only if forecaster changed",
)
def test_different_random_state_produces_different_results():
    """Test that different random_state produces different results."""
    y = load_airline()
    y_train, y_test = temporal_train_test_split(y, test_size=6)
    fh = ForecastingHorizon(y_test.index, is_relative=False)

    f1 = MCRecursiveProbaReductionForecaster(
        estimator=_make_probabilistic_regressor(),
        window_length=6,
        n_samples=20,
        random_state=42,
    )
    f1.fit(y_train)
    pred1 = f1.predict(fh)

    f2 = MCRecursiveProbaReductionForecaster(
        estimator=_make_probabilistic_regressor(),
        window_length=6,
        n_samples=20,
        random_state=43,
    )
    f2.fit(y_train)
    pred2 = f2.predict(fh)

    assert not pred1.equals(pred2)


@pytest.mark.skipif(
    not SKPRO_INSTALLED or not run_test_for_class(MCRecursiveProbaReductionForecaster),
    reason="skpro required, and run only if forecaster changed",
)
def test_hierarchical_global_pooling():
    """Test with hierarchical data and global pooling."""
    y = _make_hierarchical(
        hierarchy_levels=(2, 2),
        max_timepoints=30,
        min_timepoints=30,
        n_columns=1,
        random_state=42,
    )

    y_train, y_test = temporal_train_test_split(y, test_size=5)
    fh = ForecastingHorizon(np.arange(1, 6), is_relative=True)

    forecaster = MCRecursiveProbaReductionForecaster(
        estimator=_make_probabilistic_regressor(),
        window_length=5,
        n_samples=10,
        pooling="global",
        random_state=42,
    )

    forecaster.fit(y_train)
    y_pred = forecaster.predict(fh)

    assert isinstance(y_pred, pd.DataFrame)
    assert len(y_pred) == len(y_test)
    assert y_pred.index.nlevels == 3  # h0, h1, time

    # Check predict_proba works
    pred_dist = forecaster.predict_proba(fh)
    assert hasattr(pred_dist, "sample")
    assert hasattr(pred_dist, "mean")

    # Check distribution samples have correct shape
    samples = pred_dist.sample(n_samples=3)
    assert len(samples) == 3 * len(y_test)


@pytest.mark.skipif(
    not SKPRO_INSTALLED or not run_test_for_class(MCRecursiveProbaReductionForecaster),
    reason="skpro required, and run only if forecaster changed",
)
def test_hierarchical_global_pooling_with_unequal_lengths():
    """Test global pooling when hierarchical series have unequal cutoffs."""
    y = _make_hierarchical(
        hierarchy_levels=(2, 3),
        min_timepoints=15,
        max_timepoints=36,
        n_columns=1,
        index_type="range",
        random_state=42,
        same_cutoff=False,
    )
    fh = ForecastingHorizon([1, 2], is_relative=True)

    forecaster = MCRecursiveProbaReductionForecaster(
        estimator=_make_probabilistic_regressor(),
        window_length=3,
        n_samples=5,
        pooling="global",
        random_state=42,
    )

    y_pred = forecaster.fit(y, fh=fh).predict()

    assert isinstance(y_pred, pd.DataFrame)
    assert len(y_pred) == 2 * 6
    assert y_pred.index.nlevels == 3
    assert not y_pred.isna().any().any()


@pytest.mark.skipif(
    not SKPRO_INSTALLED or not run_test_for_class(MCRecursiveProbaReductionForecaster),
    reason="skpro required, and run only if forecaster changed",
)
def test_non_contiguous_horizon():
    """Test with non-contiguous forecasting horizon (e.g., fh=[1, 3, 5])."""
    y = load_airline()[:50]
    y_train, _ = temporal_train_test_split(y, test_size=10)
    fh = ForecastingHorizon([1, 3, 5], is_relative=True)

    forecaster = MCRecursiveProbaReductionForecaster(
        estimator=_make_probabilistic_regressor(),
        window_length=3,
        n_samples=10,
        random_state=42,
    )

    forecaster.fit(y_train)
    y_pred = forecaster.predict(fh)

    # Should only return predictions for requested horizons
    assert len(y_pred) == 3
    assert not y_pred.isna().any()


@pytest.mark.skipif(
    not SKPRO_INSTALLED or not run_test_for_class(MCRecursiveProbaReductionForecaster),
    reason="skpro required, and run only if forecaster changed",
)
def test_window_length_1():
    """Test with window_length=1 (single lag)."""
    y = load_airline()[:50]
    y_train, y_test = temporal_train_test_split(y, test_size=5)
    fh = ForecastingHorizon(y_test.index, is_relative=False)

    forecaster = MCRecursiveProbaReductionForecaster(
        estimator=_make_probabilistic_regressor(),
        window_length=1,
        n_samples=10,
        random_state=42,
    )

    forecaster.fit(y_train)
    y_pred = forecaster.predict(fh)

    assert len(y_pred) == len(y_test)
    assert not y_pred.isna().any()


@pytest.mark.skipif(
    not SKPRO_INSTALLED or not run_test_for_class(MCRecursiveProbaReductionForecaster),
    reason="skpro required, and run only if forecaster changed",
)
def test_rejects_non_probabilistic_regressor():
    """Test that ValueError is raised for non-probabilistic regressors."""
    from sklearn.linear_model import LinearRegression

    with pytest.raises(ValueError, match="requires an skpro probabilistic regressor"):
        MCRecursiveProbaReductionForecaster(
            estimator=LinearRegression(),
            window_length=3,
        )


@pytest.mark.skipif(
    not SKPRO_INSTALLED or not run_test_for_class(MCRecursiveProbaReductionForecaster),
    reason="skpro required, and run only if forecaster changed",
)
def test_invalid_pooling_raises():
    """Test that invalid pooling value raises ValueError."""
    with pytest.raises(ValueError, match="pooling"):
        MCRecursiveProbaReductionForecaster(
            estimator=_make_probabilistic_regressor(),
            window_length=3,
            pooling="invalid",
        )


@pytest.mark.skipif(
    not SKPRO_INSTALLED or not run_test_for_class(MCRecursiveProbaReductionForecaster),
    reason="skpro required, and run only if forecaster changed",
)
def test_in_sample_horizon_rejected():
    """In-sample horizons should be rejected for point and probabilistic prediction."""
    y = load_airline()[:60]
    fh_in_sample = ForecastingHorizon([-1, 1], is_relative=True)

    forecaster = MCRecursiveProbaReductionForecaster(
        estimator=_make_probabilistic_regressor(),
        window_length=6,
        n_samples=10,
        random_state=42,
    )

    forecaster.fit(y)

    with pytest.raises(NotImplementedError, match="in-sample"):
        forecaster.predict(fh_in_sample)

    with pytest.raises(NotImplementedError, match="in-sample"):
        forecaster.predict_proba(fh_in_sample)


@pytest.mark.skipif(
    not SKPRO_INSTALLED or not run_test_for_class(MCRecursiveProbaReductionForecaster),
    reason="skpro required, and run only if forecaster changed",
)
def test_multivariate_y_smoke():
    """Multivariate y should produce multivariate point and probabilistic forecasts."""
    y = load_airline()[:80]
    y = pd.concat([y.rename("y1"), (y * 1.1).rename("y2")], axis=1)
    y_train, y_test = temporal_train_test_split(y, test_size=6)
    fh = ForecastingHorizon(y_test.index, is_relative=False)

    forecaster = MCRecursiveProbaReductionForecaster(
        estimator=_make_probabilistic_regressor(),
        window_length=6,
        n_samples=20,
        random_state=42,
    )

    forecaster.fit(y_train)
    y_pred = forecaster.predict(fh)
    pred_dist = forecaster.predict_proba(fh)

    assert isinstance(y_pred, pd.DataFrame)
    assert y_pred.shape == (len(fh), 2)
    assert list(y_pred.columns) == ["y1", "y2"]

    dist_mean = pred_dist.mean()
    assert isinstance(dist_mean, pd.DataFrame)
    assert dist_mean.shape == (len(fh), 2)
    pd.testing.assert_index_equal(dist_mean.index, y_test.index)
    assert list(dist_mean.columns) == ["y1", "y2"]


@pytest.mark.skipif(
    not SKPRO_INSTALLED or not run_test_for_class(MCRecursiveProbaReductionForecaster),
    reason="skpro required, and run only if forecaster changed",
)
def test_predict_interval_and_quantiles_smoke():
    """Smoke test for predict_interval and predict_quantiles."""
    y = load_airline()[:80]
    y_train, _ = temporal_train_test_split(y, test_size=10)
    fh = ForecastingHorizon([1, 2, 3], is_relative=True)

    forecaster = MCRecursiveProbaReductionForecaster(
        estimator=_make_probabilistic_regressor(),
        window_length=6,
        n_samples=20,
        random_state=42,
    )

    forecaster.fit(y_train)

    pred_int = forecaster.predict_interval(fh, coverage=[0.8])
    pred_q = forecaster.predict_quantiles(fh, alpha=[0.1, 0.9])

    assert isinstance(pred_int, pd.DataFrame)
    assert len(pred_int) == len(fh)
    assert isinstance(pred_q, pd.DataFrame)
    assert len(pred_q) == len(fh)


@pytest.mark.skipif(
    not SKPRO_INSTALLED or not run_test_for_class(MCRecursiveProbaReductionForecaster),
    reason="skpro required, and run only if forecaster changed",
)
def test_short_series_warns_and_falls_back_to_mean():
    """Fit should warn and fallback to constant mean for too-short series."""
    y = load_airline()[:3]
    fh = ForecastingHorizon([1, 2], is_relative=True)

    forecaster = MCRecursiveProbaReductionForecaster(
        estimator=_make_probabilistic_regressor(),
        window_length=10,
        impute_method=None,
        n_samples=10,
        random_state=42,
    )

    with pytest.warns(UserWarning, match="Falling back to constant mean forecasts"):
        forecaster.fit(y)

    y_pred = forecaster.predict(fh)

    assert len(y_pred) == len(fh)
    assert not y_pred.isna().any()


@pytest.mark.skipif(
    not SKPRO_INSTALLED or not run_test_for_class(MCRecursiveProbaReductionForecaster),
    reason="skpro required, and run only if forecaster changed",
)
def test_vectorized_predict_proba_concat_path_smoke():
    """Exercise vectorized predict_proba concatenation path for local pooling."""
    y = _make_hierarchical(
        hierarchy_levels=(2, 2),
        max_timepoints=30,
        min_timepoints=30,
        n_columns=1,
        random_state=42,
    )
    y_train, y_test = temporal_train_test_split(y, test_size=3)
    fh = ForecastingHorizon([1, 2, 3], is_relative=True)

    forecaster = MCRecursiveProbaReductionForecaster(
        estimator=_make_probabilistic_regressor(),
        window_length=5,
        n_samples=5,
        pooling="local",
        random_state=42,
    )

    forecaster.fit(y_train)
    pred_dist = forecaster.predict_proba(fh)
    dist_mean = pred_dist.mean()

    assert isinstance(dist_mean, pd.DataFrame)
    assert dist_mean.index.nlevels == 3
    assert len(dist_mean) == len(y_test)


@pytest.mark.skipif(
    not SKPRO_INSTALLED or not run_test_for_class(MCRecursiveProbaReductionForecaster),
    reason="skpro required, and run only if forecaster changed",
)
@pytest.mark.parametrize("pooling", ["local", "global"])
def test_update_without_refit_forecasts_from_new_data(pooling):
    """Forecasts after ``update`` start from the new values, parameters are kept."""
    # without noise, the fitted model is y[t] = -y[t-1]
    y = pd.DataFrame({"y": [1.0, -1.0] * 10 + [5.0]})
    sign = pd.Series([1.0])
    if pooling == "global":
        y = pd.concat({"a": y, "b": -y}, names=["instance", "time"])
        sign = pd.Series([1.0, -1.0])
    is_new = y.index.get_level_values(-1) == 20

    forecaster = MCRecursiveProbaReductionForecaster(
        estimator=_make_probabilistic_regressor(),
        window_length=1,
        n_samples=5,
        pooling=pooling,
        random_state=42,
    )
    forecaster.fit(y[~is_new])
    forecaster.update(y[is_new], update_params=False)
    y_pred = forecaster.predict(fh=[1, 2])

    expected = np.outer(sign, [-5.0, 5.0]).flatten()
    np.testing.assert_allclose(y_pred["y"], expected, atol=1e-6)
    assert list(y_pred.index.get_level_values(-1)) == [21, 22] * len(sign)


@pytest.mark.skipif(
    not SKPRO_INSTALLED or not run_test_for_class(MCRecursiveProbaReductionForecaster),
    reason="skpro required, and run only if forecaster changed",
)
def test_update_with_exogenous_uses_new_data():
    """Forecasts after ``update`` continue the series if ``X`` is used."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.normal(size=26)})
    y = pd.DataFrame({"y": np.zeros(26)})
    for t in range(1, 26):
        y.iloc[t, 0] = 0.5 * y.iloc[t - 1, 0] + X.iloc[t, 0]

    forecaster = MCRecursiveProbaReductionForecaster(
        estimator=_make_probabilistic_regressor(),
        window_length=1,
        n_samples=5,
        random_state=42,
    )
    forecaster.fit(y[:20], X=X[:20])
    forecaster.update(y[20:23], X=X[20:23], update_params=False)
    y_pred = forecaster.predict(fh=[1, 2, 3], X=X[23:])

    np.testing.assert_allclose(y_pred, y[23:], atol=1e-6)


@pytest.mark.skipif(
    not SKPRO_INSTALLED or not run_test_for_class(MCRecursiveProbaReductionForecaster),
    reason="skpro required, and run only if forecaster changed",
)
def test_update_with_reordered_columns():
    """The order of the columns in ``update`` does not matter."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(25, 2)), columns=["a", "b"])
    y = pd.DataFrame({"u": X["a"] + 2 * X["b"], "v": X["a"] - X["b"]})

    forecaster = MCRecursiveProbaReductionForecaster(
        estimator=_make_probabilistic_regressor(),
        window_length=1,
        n_samples=5,
        random_state=42,
    )
    forecaster.fit(y[:20], X=X[:20])
    forecaster.update(y[20:23][["v", "u"]], X=X[20:23][["b", "a"]], update_params=False)
    y_pred = forecaster.predict(fh=[1, 2], X=X[23:])

    np.testing.assert_allclose(y_pred[["u", "v"]], y[23:], atol=1e-6)
