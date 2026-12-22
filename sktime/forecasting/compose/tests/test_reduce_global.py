"""Test extraction of features across (shifted) windows."""

__author__ = ["danbartl"]

import random

import numpy as np
import pandas as pd
import pytest
from skbase.utils.dependencies import _check_soft_dependencies
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

from sktime.datasets import load_airline, load_solar
from sktime.datatypes import get_examples
from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.compose import (
    DirectTabularRegressionForecaster,
    DirectTimeSeriesRegressionForecaster,
    DirRecTabularRegressionForecaster,
    RecursiveTabularRegressionForecaster,
    RecursiveTimeSeriesRegressionForecaster,
    make_reduction,
)
from sktime.forecasting.compose._reduce import (
    _DirectReducer,
    _RecursiveReducer,
    _slice_global_direct_horizon,
)
from sktime.performance_metrics.forecasting import mean_absolute_percentage_error
from sktime.pipeline import make_pipeline as make_sktime_pipeline
from sktime.split import temporal_train_test_split
from sktime.tests.test_switch import run_test_for_class
from sktime.utils._testing.hierarchical import _make_hierarchical

# HistGradientBoostingRegressor requires experimental flag in old sklearn versions
sklearn_zero_x = _check_soft_dependencies("scikit-learn<1.4", severity="none")

if _check_soft_dependencies("scikit-learn<1.0", severity="none"):
    from sklearn.experimental import enable_hist_gradient_boosting  # noqa: F401


@pytest.fixture
def y_dict():
    """Dictionary of dataframes for tests."""
    y_dict = {}

    # Load data that will be the basis of tests
    y = load_airline()
    y_multi = get_examples(mtype="pd-multiindex", as_scitype="Panel")[0]
    y_dict["y_multi"] = y_multi

    # y train will be univariate data set
    y_train, y_test = temporal_train_test_split(y)
    y_dict["y_train"] = y_train

    # Create train and test panel sample data
    mi = pd.MultiIndex.from_product(
        [[0], y_train.index], names=["instances", "timepoints"]
    )
    y_group1 = pd.DataFrame(y_train.values, index=mi, columns=["y"])

    mi = pd.MultiIndex.from_product(
        [[1], y_train.index], names=["instances", "timepoints"]
    )
    y_group2 = pd.DataFrame(y_train.values, index=mi, columns=["y"])

    y_train_grp = pd.concat([y_group1, y_group2])
    y_dict["y_train_grp"] = y_train_grp

    mi = pd.MultiIndex.from_product(
        [[0], y_test.index], names=["instances", "timepoints"]
    )
    y_group1 = pd.DataFrame(y_test.values, index=mi, columns=["y"])

    mi = pd.MultiIndex.from_product(
        [[1], y_test.index], names=["instances", "timepoints"]
    )
    y_group2 = pd.DataFrame(y_test.values, index=mi, columns=["y"])

    y_test_grp = pd.concat([y_group1, y_group2])
    y_dict["y_test_grp"] = y_test_grp

    # Get hierarchical data
    y_train_hier = get_examples(mtype="pd_multiindex_hier")[0]

    # Create unbalanced hierarchical data, i.e. not a full tree with all branches.
    X = y_train_hier.reset_index().copy()
    X = X[~((X["bar"] == 2) & (X["foo"] == "b"))]
    X = X[["foo", "bar"]].drop_duplicates()

    time_names = y_train.index.names[-1]
    timeframe = y_train.index.to_frame()

    X2 = X.merge(timeframe, how="cross")

    freq_inferred = y_train.index.freq

    x_names = X.columns
    if not isinstance(x_names, list):
        x_names = x_names.to_list()

    y_train_reset = y_train.reset_index()

    X3 = X2.merge(y_train_reset, on="Period")

    freq_inferred = y_train.index.freq

    if _check_soft_dependencies("pandas>=3.0", severity="none"):
        y_train_hier_unequal = X3.groupby(
            x_names,
            as_index=True,
        ).apply(lambda df: df.set_index(time_names).asfreq(freq_inferred))
    else:
        y_train_hier_unequal = X3.groupby(x_names, as_index=True).apply(
            lambda df: df.drop(x_names, axis=1)
            .set_index(time_names)
            .asfreq(freq_inferred),
        )
    y_dict["y_train_hier_unequal"] = y_train_hier_unequal

    # Create integer index data
    y_numeric = y_train.copy()
    y_numeric.index = pd.to_numeric(y_numeric.index)
    y_numeric.index.names = [None]  # setting None to cover "no index name" case
    y_dict["y_numeric"] = y_numeric

    return y_dict


def check_eval(test_input, expected):
    """Test which columns are returned for different arguments."""
    if test_input is not None:
        assert len(test_input) == len(expected)
        assert all([a == b for a, b in zip(test_input, expected)])
    else:
        assert expected is None


@pytest.mark.skipif(
    not run_test_for_class(_RecursiveReducer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "y, index_names",
    [
        (
            "y_train_grp",
            ["instances", "timepoints"],
        ),
        (
            "y_train",
            ["Period"],
        ),
        (
            "y_numeric",
            [None],
        ),
        (
            "y_train_hier_unequal",
            ["foo", "bar", "Period"],
        ),
    ],
)
def test_recursive_reduction(y, index_names, y_dict):
    """Test index column names match input names for recursive reduction."""
    from sktime.transformations.summarize import WindowSummarizer

    y = y_dict[y]

    regressor = make_pipeline(
        RandomForestRegressor(random_state=1),
    )

    # Get different WindowSummarizer functions
    kwargs = WindowSummarizer.get_test_params()[0]

    forecaster2 = make_reduction(
        regressor,
        scitype="tabular-regressor",
        transformers=[WindowSummarizer(**kwargs, n_jobs=1)],
        window_length=None,
        strategy="recursive",
        pooling="global",
    )

    forecaster2.fit(y, fh=2)
    y_pred = forecaster2.predict(fh=[1, 2, 12])
    check_eval(y_pred.index.names, index_names)


@pytest.mark.skipif(
    not run_test_for_class(_DirectReducer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "y, index_names",
    [
        (
            "y_train_grp",
            ["instances", "timepoints"],
        ),
        (
            "y_train",
            ["Period"],
        ),
        (
            "y_numeric",
            [None],
        ),
        (
            "y_train_hier_unequal",
            ["foo", "bar", "Period"],
        ),
    ],
)
def test_direct_reduction(y, index_names, y_dict):
    """Test index column names match input names for direct reduction."""
    from sktime.transformations.summarize import WindowSummarizer

    y = y_dict[y]

    regressor = make_pipeline(
        RandomForestRegressor(random_state=1),
    )

    # Get different WindowSummarizer functions
    kwargs = WindowSummarizer.get_test_params()[0]

    forecaster2 = make_reduction(
        regressor,
        transformers=[WindowSummarizer(**kwargs, n_jobs=1)],
        window_length=None,
        strategy="recursive",
        pooling="global",
    )

    forecaster2.fit(y, fh=2)
    y_pred = forecaster2.predict(fh=[1, 2, 12])
    check_eval(y_pred.index.names, index_names)


@pytest.mark.skipif(
    not run_test_for_class(_RecursiveReducer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "y, index_names",
    [
        (
            "y_train_grp",
            ["instances", "timepoints"],
        ),
        (
            "y_train",
            ["Period"],
        ),
        (
            "y_numeric",
            [None],
        ),
        (
            "y_train_hier_unequal",
            ["foo", "bar", "Period"],
        ),
    ],
)
def test_list_reduction(y, index_names, y_dict):
    """Test index column names match input names for recursive reduction."""
    from sktime.transformations.summarize import WindowSummarizer

    y = y_dict[y]

    regressor = make_pipeline(
        RandomForestRegressor(random_state=1),
    )

    # Get different WindowSummarizer functions
    kwargs = WindowSummarizer.get_test_params()[0]
    kwargs_variant = WindowSummarizer.get_test_params()[2]

    forecaster2 = make_reduction(
        regressor,
        transformers=[WindowSummarizer(**kwargs), WindowSummarizer(**kwargs_variant)],
        window_length=None,
        strategy="recursive",
        pooling="global",
    )

    forecaster2.fit(y, fh=[1, 2, 12])
    y_pred = forecaster2.predict(fh=[1, 2, 12])
    check_eval(y_pred.index.names, index_names)


@pytest.mark.skipif(
    not run_test_for_class(_RecursiveReducer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "regressor",
    [
        RandomForestRegressor(),
        GradientBoostingRegressor(),
        HistGradientBoostingRegressor(),
    ],
)
def test_equality_transfo_nontranso(regressor):
    """Test that recursive reducers return same results for global / local forecasts."""
    from sktime.transformations.summarize import WindowSummarizer

    y = load_airline()[:36]
    y_train, y_test = temporal_train_test_split(y, test_size=12)
    fh = ForecastingHorizon(y_test.index, is_relative=False)

    lag_vec = [*range(6, 0, -1)]
    kwargs = {
        "lag_feature": {
            "lag": lag_vec,
        }
    }

    random_int = random.randint(1, 1000)  # noqa: S311
    regressor.random_state = random_int
    forecaster = make_reduction(regressor, window_length=6, strategy="recursive")
    forecaster.fit(y_train)
    y_pred = forecaster.predict(fh)
    recursive_without = mean_absolute_percentage_error(y_test, y_pred, symmetric=False)
    forecaster = make_reduction(
        regressor,
        window_length=None,
        strategy="recursive",
        transformers=[WindowSummarizer(**kwargs, n_jobs=1)],
        pooling="global",
    )

    forecaster.fit(y_train)
    y_pred = forecaster.predict(fh)
    recursive_global = mean_absolute_percentage_error(y_test, y_pred, symmetric=False)
    np.testing.assert_almost_equal(recursive_without, recursive_global)


@pytest.mark.skipif(
    not run_test_for_class(_RecursiveReducer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_nofreq_pass():
    """Test that recursive reducers return same results with / without freq given."""
    from sktime.transformations.summarize import WindowSummarizer

    regressor = make_pipeline(
        LinearRegression(),
    )

    kwargs = {
        "lag_feature": {
            "lag": [1],
        }
    }

    forecaster_global = make_reduction(
        regressor,
        scitype="tabular-regressor",
        transformers=[WindowSummarizer(**kwargs, n_jobs=1, truncate="bfill")],
        window_length=None,
        strategy="recursive",
        pooling="global",
    )

    forecaster_global_freq = make_reduction(
        regressor,
        scitype="tabular-regressor",
        transformers=[WindowSummarizer(**kwargs, n_jobs=1, truncate="bfill")],
        window_length=None,
        strategy="recursive",
        pooling="global",
    )

    y = _make_hierarchical(
        hierarchy_levels=(100,), min_timepoints=1000, max_timepoints=1000
    )

    y_no_freq = y.reset_index().set_index(["h0", "time"])

    forecaster_global.fit(y)
    forecaster_global_freq.fit(y_no_freq)

    y_pred_global = forecaster_global.predict(fh=2)
    y_pred_nofreq = forecaster_global_freq.predict(fh=2)
    np.testing.assert_almost_equal(
        y_pred_global["c0"].values, y_pred_nofreq["c0"].values
    )


@pytest.mark.skipif(
    not run_test_for_class(_RecursiveReducer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_timezoneaware_index():
    """Test that recursive reducers handle timezone-aware indices correctly."""
    from sktime.transformations.summarize import WindowSummarizer

    y = load_solar(api_version=None)
    y_notz = y.copy().tz_localize(None)

    assert y.index.tz is not None
    assert y_notz.index.tz is None

    window_trafo = WindowSummarizer(n_jobs=1, **{"lag_feature": {"lag": [1, 2, 48]}})
    regressor = LinearRegression()
    forecaster = make_reduction(
        estimator=regressor,
        strategy="recursive",
        transformers=[window_trafo],
        window_length=None,
        pooling="global",
    )

    # check coefficients
    tzaware = forecaster.clone().fit(y)
    tznaive = forecaster.clone().fit(y_notz)
    tzaware_coef = tzaware.get_fitted_params()["estimator__coef"]
    tznaive_coef = tznaive.get_fitted_params()["estimator__coef"]

    np.testing.assert_almost_equal(tzaware_coef, tznaive_coef)

    fh = np.arange(1, 97)
    pred_tzaware = tzaware.predict(fh=fh)
    pred_tznaive = tznaive.predict(fh=fh)

    msg = "Time-zone of predictions not consistent with training data."
    assert pred_tzaware.index.tz == y.index.tz, msg
    assert pred_tznaive.index.tz == y_notz.index.tz, msg

    # These should give us identical predictions
    np.testing.assert_almost_equal(pred_tzaware.values, pred_tznaive.values)


@pytest.mark.parametrize("invalid_val", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize(
    "forecaster_cls",
    [
        DirectTabularRegressionForecaster,
        RecursiveTabularRegressionForecaster,
    ],
)
def test_global_reduction_nan_inf_returns_nan(invalid_val, forecaster_cls):
    """Test that global pooling reducer returns NaN when window contains NaN or Inf.

    Fixes #11521.
    """
    y = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]})
    fh = [1, 2, 3]

    reducer = forecaster_cls(
        estimator=LinearRegression(),
        window_length=3,
        pooling="global",
    )
    reducer.fit(y, fh=fh)

    # Clean data returns valid forecasts
    res_clean = reducer.predict(fh=fh)
    assert not res_clean.isna().any().any()

    # Invalid value in last window triggers NaN predictions
    reducer._cur_y.iloc[-1, 0] = invalid_val
    res_invalid = reducer.predict(fh=fh)
    assert res_invalid.isna().all().all()


@pytest.mark.skipif(
    not run_test_for_class(
        [
            DirectTimeSeriesRegressionForecaster,
            RecursiveTimeSeriesRegressionForecaster,
        ]
    ),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("strategy", ["recursive", "direct"])
@pytest.mark.parametrize("y_key", ["y_train_grp", "y_train_hier_unequal"])
def test_time_series_regressor_global_pooling(strategy, y_key, y_dict):
    """Test global pooling with time series regressors (issues #7552, #7669)."""
    from sktime.regression.distance_based import KNeighborsTimeSeriesRegressor

    y = y_dict[y_key]
    fh = [1, 2, 3]
    forecaster = make_reduction(
        KNeighborsTimeSeriesRegressor(n_neighbors=1),
        window_length=5,
        strategy=strategy,
        pooling="global",
    )

    expected_mtypes = ["pd.DataFrame", "pd-multiindex", "pd_multiindex_hier"]
    assert forecaster.get_tag("y_inner_mtype") == expected_mtypes
    assert forecaster.get_tag("X_inner_mtype") == expected_mtypes

    forecaster.fit(y, fh=fh)
    # Global pooling must fit a single pooled reducer rather than per-series clones.
    assert not hasattr(forecaster, "forecasters_")
    if strategy == "recursive":
        assert hasattr(forecaster, "estimator_")
    else:
        assert len(forecaster.estimators_) == len(fh)

    y_pred = forecaster.predict()
    assert y_pred.index.names == y.index.names
    assert not y_pred.isna().any().any()


@pytest.mark.skipif(
    not run_test_for_class(
        [DirectTimeSeriesRegressionForecaster, RecursiveTimeSeriesRegressionForecaster]
    ),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("strategy", ["recursive", "direct"])
def test_time_series_regressor_global_matches_local_univariate(strategy):
    """Verify global time-series reduction matches local on univariate data."""
    from sktime.transformations.panel.reduce import Tabularizer

    y = load_airline().iloc[:-12]
    fh = list(range(1, 13))
    reg = make_sktime_pipeline(Tabularizer(), LinearRegression())

    f_local = make_reduction(
        reg.clone(), window_length=12, strategy=strategy, pooling="local"
    ).fit(y, fh=fh)
    f_global = make_reduction(
        reg.clone(), window_length=12, strategy=strategy, pooling="global"
    ).fit(y, fh=fh)

    np.testing.assert_allclose(
        f_global.predict(fh=fh).to_numpy().ravel(),
        f_local.predict(fh=fh).to_numpy().ravel(),
        atol=1e-10,
    )


@pytest.mark.skipif(
    not run_test_for_class(
        [
            DirectTimeSeriesRegressionForecaster,
            RecursiveTimeSeriesRegressionForecaster,
        ]
    ),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("strategy", ["recursive", "direct"])
def test_time_series_regressor_global_exog_and_transformers(strategy, y_dict):
    """Test global time-series reduction with X, custom transformers, and w=1."""
    from sktime.regression.distance_based import KNeighborsTimeSeriesRegressor
    from sktime.transformations.summarize import WindowSummarizer

    y = y_dict["y_train_grp"]
    n_instances = y.index.droplevel(-1).nunique()
    X = pd.DataFrame(
        {"exog": np.arange(len(y), dtype=float)},
        index=y.index,
    )

    forecaster_exog = make_reduction(
        KNeighborsTimeSeriesRegressor(n_neighbors=1),
        window_length=1,
        strategy=strategy,
        pooling="global",
    ).fit(y, X=X, fh=[1, 2])

    if strategy == "recursive":
        future_idx = ForecastingHorizon([1, 2]).get_expected_pred_idx(
            y, cutoff=forecaster_exog.cutoff
        )
        X_pred = pd.DataFrame(
            {"exog": np.arange(len(future_idx), dtype=float)},
            index=future_idx,
        )
        X_pred_alt = X_pred + 1e6
        y_pred_exog = forecaster_exog.predict(fh=[1, 2], X=X_pred)
        y_pred_exog_alt = forecaster_exog.predict(fh=[1, 2], X=X_pred_alt)
        assert not np.allclose(y_pred_exog.to_numpy(), y_pred_exog_alt.to_numpy())
    else:
        y_pred_exog = forecaster_exog.predict(fh=[1, 2], X=X.groupby(level=0).tail(2))

    assert y_pred_exog.shape == (n_instances * 2, 1)
    assert y_pred_exog.index.names == y.index.names
    assert not y_pred_exog.isna().any().any()

    ws = WindowSummarizer(lag_feature={"lag": [1, 2], "mean": [[1, 3]]}, n_jobs=1)
    forecaster_ws = make_reduction(
        KNeighborsTimeSeriesRegressor(n_neighbors=1),
        transformers=[ws],
        window_length=None,
        strategy=strategy,
        pooling="global",
    ).fit(y, fh=[1, 2])
    y_pred_ws = forecaster_ws.predict(fh=[1, 2])
    assert y_pred_ws.shape == (n_instances * 2, 1)
    assert y_pred_ws.index.names == y.index.names
    assert not y_pred_ws.isna().any().any()


@pytest.mark.skipif(
    not run_test_for_class(
        [DirectTabularRegressionForecaster, DirectTimeSeriesRegressionForecaster]
    ),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "windows_identical,expected_counts", [(True, [3, 3]), (False, [7, 3])]
)
def test_direct_global_horizon_alignment_and_windows_identical(
    windows_identical, expected_counts
):
    """Test horizon target alignment and windows_identical for global direct."""
    from sktime.transformations.panel.reduce import Tabularizer

    y = pd.DataFrame({"y": np.arange(10, dtype=float)})
    forecaster = make_reduction(
        make_sktime_pipeline(Tabularizer(), LinearRegression()),
        window_length=3,
        strategy="direct",
        pooling="global",
        windows_identical=windows_identical,
    ).fit(y, fh=[1, 5])

    yt, Xt = forecaster._transform(y)
    max_horizon = 5 if windows_identical else None
    for horizon, expected in zip([1, 5], expected_counts):
        Xt_cut, yt_cut = _slice_global_direct_horizon(
            Xt, yt, horizon=horizon, max_horizon=max_horizon
        )
        assert len(Xt_cut) == expected
        assert len(yt_cut) == expected

    np.testing.assert_allclose(
        forecaster.predict().to_numpy().ravel(), [10.0, 14.0], atol=1e-10
    )


@pytest.mark.skipif(
    not run_test_for_class(RecursiveTimeSeriesRegressionForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_reducer_update_with_X_after_target_only_fit_raises(y_dict):
    """Verify rejecting exogenous X in update leaves cutoff and history intact."""
    from sktime.transformations.panel.reduce import Tabularizer

    y_train = pd.DataFrame({"y": np.arange(10, dtype=float)})
    y_new = pd.DataFrame({"y": [10.0, 11.0]}, index=range(10, 12))
    X_new = pd.DataFrame({"exog": [1.0, 2.0]}, index=range(10, 12))

    forecaster = make_reduction(
        make_sktime_pipeline(Tabularizer(), LinearRegression()),
        window_length=3,
        strategy="recursive",
        pooling="global",
    ).fit(y_train)

    cutoff_before = forecaster.cutoff.copy()
    cur_y_before = forecaster._cur_y.copy()
    pred_before = forecaster.predict(fh=[1, 2])

    with pytest.raises(ValueError, match="cannot be passed in `update`"):
        forecaster.update(y_new, X=X_new)

    pd.testing.assert_index_equal(forecaster.cutoff, cutoff_before)
    pd.testing.assert_frame_equal(forecaster._cur_y, cur_y_before)
    assert forecaster._cur_X is None
    pd.testing.assert_frame_equal(forecaster.predict(fh=[1, 2]), pred_before)

    with pytest.raises(ValueError, match="cannot be passed in `update`"):
        forecaster.update_predict_single(y_new, fh=1, X=X_new)

    pd.testing.assert_index_equal(forecaster.cutoff, cutoff_before)
    pd.testing.assert_frame_equal(forecaster._cur_y, cur_y_before)
    assert forecaster._cur_X is None
    pd.testing.assert_frame_equal(forecaster.predict(fh=[1, 2]), pred_before)

    # Predict-only calls (y=None or empty y) must bypass the update-X guard.
    pd.testing.assert_frame_equal(
        forecaster.update_predict_single(fh=[1, 2]), pred_before
    )
    pd.testing.assert_frame_equal(
        forecaster.update_predict_single(y=None, fh=[1, 2], X=X_new), pred_before
    )
    pd.testing.assert_frame_equal(
        forecaster.update_predict_single(
            y=y_train.iloc[:0], fh=[1, 2], X=X_new.iloc[:0]
        ),
        pred_before,
    )

    # update_predict must also reject post-fit X before playback shifts cutoff.
    from sktime.split import ExpandingWindowSplitter

    y_pb = pd.DataFrame({"y": [12.0, 13.0]}, index=range(12, 14))
    X_pb = pd.DataFrame({"exog": [3.0, 4.0]}, index=range(12, 14))
    cv = ExpandingWindowSplitter(initial_window=1, step_length=1, fh=1)
    with pytest.raises(ValueError, match="cannot be passed in `update`"):
        forecaster.update_predict(y_pb, cv=cv, X=X_pb, reset_forecaster=False)

    pd.testing.assert_index_equal(forecaster.cutoff, cutoff_before)
    pd.testing.assert_frame_equal(forecaster._cur_y, cur_y_before)
    assert forecaster._cur_X is None
    pd.testing.assert_frame_equal(forecaster.predict(fh=[1, 2]), pred_before)

    # Zero-column exogenous input carries no features and is normalized to None.
    forecaster.update(y_new, X=pd.DataFrame(index=y_new.index))
    assert forecaster._cur_X is None
    assert not forecaster.predict(fh=[1, 2]).isna().any().any()
    forecaster.update(
        pd.DataFrame({"y": [12.0]}, index=[12]),
        X=np.empty((1, 0)),
    )
    assert forecaster._cur_X is None
    assert not forecaster.predict(fh=[1, 2]).isna().any().any()

    # Fit with zero-column X stays consistent across update_predict_single.
    for strategy in ["recursive", "direct"]:
        f_empty_x = make_reduction(
            LinearRegression(),
            window_length=3,
            strategy=strategy,
            pooling="global",
        ).fit(y_train, X=pd.DataFrame(index=y_train.index), fh=[1, 2])
        assert f_empty_x._cur_X is None
        pred_empty_x = f_empty_x.update_predict_single(
            y=None, fh=[1, 2], X=pd.DataFrame(index=y_new.index)
        )
        assert not pred_empty_x.isna().any().any()

    # Local recursive prediction also normalizes zero-column X for both scitypes.
    for est in [
        LinearRegression(),
        make_sktime_pipeline(Tabularizer(), LinearRegression()),
    ]:
        f_local_empty = make_reduction(
            est,
            window_length=3,
            strategy="recursive",
            pooling="local",
        ).fit(y_train, X=pd.DataFrame(index=y_train.index))
        assert f_local_empty._cur_X is None
        pred_local_empty = f_local_empty.predict(
            fh=[1, 2], X=pd.DataFrame(index=y_new.index)
        )
        assert pred_local_empty.shape == (2, 1)
        assert not pred_local_empty.isna().any().any()

    # Reducers with capability:exogenous=False keep ignoring X on update.
    dirrec = DirRecTabularRegressionForecaster(
        estimator=LinearRegression(), window_length=3
    ).fit(y_train, fh=[1, 2])
    dirrec.update(y_new, X=X_new)
    pd.testing.assert_index_equal(dirrec.cutoff, pd.Index([11]))

    # Vectorized local reducer should also reject X without changing cutoff/history.
    y_panel = y_dict["y_train_grp"]
    y_panel_fit = y_panel.groupby(level=0).head(10)
    y_panel_new = y_panel.groupby(level=0).tail(2)
    X_panel_new = pd.DataFrame(
        {"exog": np.arange(len(y_panel_new), dtype=float)},
        index=y_panel_new.index,
    )
    local_forecaster = make_reduction(
        make_sktime_pipeline(Tabularizer(), LinearRegression()),
        window_length=3,
        strategy="recursive",
        pooling="local",
    ).fit(y_panel_fit)
    local_cutoff_before = local_forecaster.cutoff.copy()
    with pytest.raises(ValueError, match="cannot be passed in `update`"):
        local_forecaster.update(y_panel_new, X=X_panel_new)
    pd.testing.assert_index_equal(local_forecaster.cutoff, local_cutoff_before)


@pytest.mark.parametrize("max_horizon", [None, 2])
def test_slice_global_direct_horizon_interleaved_panel(max_horizon):
    """Ensure interleaved panel rows pair features and targets within each series."""
    idx = pd.MultiIndex.from_tuples(
        [
            ("A", 0),
            ("B", 0),
            ("A", 1),
            ("B", 1),
            ("A", 2),
            ("A", 3),
            ("B", 2),
            ("B", 3),
        ],
        names=["series", "time"],
    )
    Xt = pd.DataFrame({"x": np.arange(len(idx), dtype=float)}, index=idx)
    yt = pd.DataFrame({"y": np.arange(len(idx), dtype=float)}, index=idx)

    Xt_cut, yt_cut = _slice_global_direct_horizon(
        Xt, yt, horizon=2, max_horizon=max_horizon
    )
    assert len(Xt_cut) == len(yt_cut) == 6
    assert list(Xt_cut.index.get_level_values("series")) == list(
        yt_cut.index.get_level_values("series")
    )
    assert list(Xt_cut.index.get_level_values("time") + 1) == list(
        yt_cut.index.get_level_values("time")
    )


@pytest.mark.skipif(
    not run_test_for_class(
        [DirectTimeSeriesRegressionForecaster, RecursiveTimeSeriesRegressionForecaster]
    ),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("strategy", ["recursive", "direct"])
@pytest.mark.parametrize("windows_identical", [True, False])
def test_global_fit_with_extra_X_timestamps(strategy, windows_identical):
    """Ensure extra exogenous timestamps outside y do not misalign or break fit."""
    from sktime.transformations.panel.reduce import Tabularizer

    idx_y = pd.MultiIndex.from_product([["A", "B"], range(10)], names=["series", "t"])
    idx_X = pd.MultiIndex.from_product(
        [["A", "B"], range(-1, 13)], names=["series", "t"]
    )
    y = pd.DataFrame({"y": np.arange(len(idx_y), dtype=float)}, index=idx_y)
    X = pd.DataFrame({"exog": np.arange(len(idx_X), dtype=float)}, index=idx_X)
    X_pred_idx = pd.MultiIndex.from_product(
        [["A", "B"], [10, 11]], names=["series", "t"]
    )
    X_pred = pd.DataFrame({"exog": [1.0, 2.0, 3.0, 4.0]}, index=X_pred_idx)

    kwargs = {"windows_identical": windows_identical} if strategy == "direct" else {}
    forecaster = make_reduction(
        make_sktime_pipeline(Tabularizer(), LinearRegression()),
        window_length=3,
        strategy=strategy,
        pooling="global",
        **kwargs,
    ).fit(y, X=X, fh=[1, 2])
    y_pred = forecaster.predict(fh=[1, 2], X=X_pred)

    ref = make_reduction(
        make_sktime_pipeline(Tabularizer(), LinearRegression()),
        window_length=3,
        strategy=strategy,
        pooling="global",
        **kwargs,
    ).fit(y, X=X.reindex(idx_y), fh=[1, 2])
    y_pred_ref = ref.predict(fh=[1, 2], X=X_pred)

    assert y_pred.shape == (4, 1)
    assert not y_pred.isna().any().any()
    pd.testing.assert_frame_equal(y_pred, y_pred_ref)


@pytest.mark.parametrize(
    "forecaster_cls",
    [
        DirectTabularRegressionForecaster,
        RecursiveTabularRegressionForecaster,
        DirectTimeSeriesRegressionForecaster,
        RecursiveTimeSeriesRegressionForecaster,
    ],
)
def test_reducer_invalid_pooling_raises(forecaster_cls):
    """Test that an unknown pooling mode raises ValueError at construction."""
    from sktime.transformations.panel.reduce import Tabularizer

    est = (
        LinearRegression()
        if forecaster_cls._estimator_scitype == "tabular-regressor"
        else make_sktime_pipeline(Tabularizer(), LinearRegression())
    )
    with pytest.raises(ValueError, match="pooling in"):
        forecaster_cls(estimator=est, window_length=2, pooling="invalid")
