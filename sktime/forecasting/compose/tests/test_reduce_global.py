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
    RecursiveTabularRegressionForecaster,
    make_reduction,
)
from sktime.forecasting.compose._reduce import _DirectReducer, _RecursiveReducer
from sktime.performance_metrics.forecasting import mean_absolute_percentage_error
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
            lambda df: (
                df.drop(x_names, axis=1).set_index(time_names).asfreq(freq_inferred)
            ),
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


class _RecordingRegressor(LinearRegression):
    """Linear regression that records the features seen in fit and predict."""

    def fit(self, X, y):
        self.X_fit_ = np.asarray(X)
        self.X_pred_ = []
        return super().fit(X, y)

    def predict(self, X):
        self.X_pred_.append(np.asarray(X))
        return super().predict(X)


def _make_y_X(n_timepoints=20, n_future=3, n_instances=None):
    """Make y and X where values of X encode variable, instance, and time stamp.

    The value of the j-th variable of X, for instance i, at time stamp t,
    is 10000 * (j + 1) + 1000 * i + t, so features can be traced back to X.
    """
    rng = np.random.RandomState(42)
    n_total = n_timepoints + n_future

    def _make_X(i):
        base = 1000 * i + np.arange(n_total)
        return pd.DataFrame({"a": 10000.0 + base, "b": 20000.0 + base})

    if n_instances is None:
        X = _make_X(0)
        y = pd.DataFrame({"y": rng.rand(n_timepoints)})
        return y, X.iloc[:n_timepoints], X.iloc[n_timepoints:]

    names = ["instances", "timepoints"]
    X = pd.concat({i: _make_X(i) for i in range(n_instances)}, names=names)
    is_past = X.index.get_level_values(-1) < n_timepoints
    y = pd.DataFrame({"y": rng.rand(is_past.sum())}, index=X.index[is_past])
    return y, X[is_past], X[~is_past]


def _expected_X_features(X_treatment, target, window_length, instance=0):
    """Get values of X expected as features for forecasting time stamp target."""
    if X_treatment == "windowed":
        times = np.arange(target - window_length, target)
    else:
        times = np.array([target])
    times = times + 1000 * instance
    return np.sort(np.concatenate([10000 + times, 20000 + times]))


@pytest.mark.skipif(
    not run_test_for_class(RecursiveTabularRegressionForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("X_treatment", ["auto", "windowed", "concurrent"])
@pytest.mark.parametrize("pooling", ["local", "global"])
def test_recursive_X_treatment_features(pooling, X_treatment):
    """Test that X_treatment selects the same values of X in both pooling modes.

    Tests the failure case in #4847, and that the default "auto" retains the
    behaviour from before the introduction of X_treatment.
    """
    window_length = 4
    y, X, X_future = _make_y_X()

    f = make_reduction(
        _RecordingRegressor(),
        window_length=window_length,
        strategy="recursive",
        pooling=pooling,
        X_treatment=X_treatment,
    )
    f.fit(y, X=X)
    f.predict(fh=[1, 2, 3], X=X_future)

    if X_treatment == "auto":
        X_treatment = {"local": "windowed", "global": "concurrent"}[pooling]

    X_fit = f.estimator_.X_fit_
    assert len(X_fit) == len(y) - window_length
    for i, row in enumerate(X_fit):
        expected = _expected_X_features(X_treatment, window_length + i, window_length)
        np.testing.assert_array_equal(np.sort(row[window_length:]), expected)

    X_pred = f.estimator_.X_pred_
    assert len(X_pred) == 3
    for i, row in enumerate(X_pred):
        expected = _expected_X_features(X_treatment, len(y) + i, window_length)
        np.testing.assert_array_equal(np.sort(row[0, window_length:]), expected)


@pytest.mark.skipif(
    not run_test_for_class(RecursiveTabularRegressionForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("index_type", ["range", "period", "datetime", "datetime_tz"])
@pytest.mark.parametrize("X_treatment", ["windowed", "concurrent"])
def test_recursive_X_treatment_local_global_equal(X_treatment, index_type):
    """Test that local and global pooling agree on a single series, see #4847."""
    n, n_future = 40, 3
    index = {
        "range": pd.RangeIndex(n + n_future),
        "period": pd.period_range("2020-01", periods=n + n_future, freq="M"),
        "datetime": pd.date_range("2020-01-01", periods=n + n_future, freq="D"),
        "datetime_tz": pd.date_range(
            "2020-01-01", periods=n + n_future, freq="D", tz="Europe/Berlin"
        ),
    }[index_type]
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.rand(n + n_future, 2), index=index, columns=["a", "b"])
    y = pd.DataFrame({"y": rng.rand(n)}, index=index[:n])

    y_preds = [
        make_reduction(
            LinearRegression(),
            window_length=3,
            pooling=pooling,
            X_treatment=X_treatment,
        )
        .fit(y, X=X.iloc[:n])
        .predict(fh=[1, 3], X=X.iloc[n:])
        for pooling in ["local", "global"]
    ]
    pd.testing.assert_frame_equal(*y_preds)


@pytest.mark.skipif(
    not run_test_for_class(RecursiveTabularRegressionForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("X_treatment", ["windowed", "concurrent"])
def test_recursive_X_treatment_global_panel(X_treatment):
    """Test that values of X are not mixed up between instances of a panel."""
    window_length = 4
    n_timepoints, n_instances = 20, 3
    y, X, X_future = _make_y_X(n_timepoints=n_timepoints, n_instances=n_instances)

    f = make_reduction(
        _RecordingRegressor(),
        window_length=window_length,
        pooling="global",
        X_treatment=X_treatment,
    )
    f.fit(y, X=X)
    y_pred = f.predict(fh=[1, 2, 3], X=X_future)
    assert y_pred.index.equals(X_future.index)

    n_windows = n_timepoints - window_length
    X_fit = f.estimator_.X_fit_
    assert len(X_fit) == n_instances * n_windows
    for i, row in enumerate(X_fit):
        instance, target = i // n_windows, window_length + i % n_windows
        expected = _expected_X_features(X_treatment, target, window_length, instance)
        np.testing.assert_array_equal(np.sort(row[window_length:]), expected)

    for i, rows in enumerate(f.estimator_.X_pred_):
        for instance, row in enumerate(rows):
            expected = _expected_X_features(
                X_treatment, n_timepoints + i, window_length, instance
            )
            np.testing.assert_array_equal(np.sort(row[window_length:]), expected)


@pytest.mark.skipif(
    not run_test_for_class(RecursiveTabularRegressionForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("X_treatment", ["windowed", "concurrent"])
@pytest.mark.parametrize("pooling", ["local", "global"])
def test_recursive_X_treatment_aligns_X_by_index(pooling, X_treatment):
    """Test that X in predict is matched by index, if longer or shorter than fh."""
    y, X, X_future = _make_y_X(n_future=8)
    f = make_reduction(
        LinearRegression(), window_length=4, pooling=pooling, X_treatment=X_treatment
    )
    f.fit(y, X=X)

    # X that extends beyond the forecasting horizon
    y_pred = f.predict(fh=[1, 2, 3], X=X_future)
    y_pred_exact = f.predict(fh=[1, 2, 3], X=X_future.iloc[:3])
    pd.testing.assert_frame_equal(y_pred, y_pred_exact)

    # X that is too short is filled with the last available value
    X_filled = X_future.iloc[[0, 0, 0]].set_index(X_future.index[:3])
    y_pred = f.predict(fh=[1, 2, 3], X=X_future.iloc[:1])
    y_pred_filled = f.predict(fh=[1, 2, 3], X=X_filled)
    pd.testing.assert_frame_equal(y_pred, y_pred_filled)


@pytest.mark.skipif(
    not run_test_for_class(RecursiveTabularRegressionForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_X_treatment_with_transformers():
    """Test that X_treatment="windowed" can be combined with transformers for y."""
    from sktime.transformations.summarize import WindowSummarizer

    y, X, X_future = _make_y_X(n_instances=2)
    f = make_reduction(
        _RecordingRegressor(),
        window_length=None,
        transformers=[WindowSummarizer(lag_feature={"mean": [[1, 3]]}, n_jobs=1)],
        pooling="global",
        X_treatment="windowed",
    )
    f.fit(y, X=X)
    f.predict(fh=[1, 2], X=X_future)

    # one feature from y, and one lag per time stamp in the window for each column of X
    w = f.window_length_
    assert f.estimator_.X_fit_.shape[1] == 1 + 2 * w
    row = f.estimator_.X_pred_[1][1]
    expected = _expected_X_features("windowed", 21, w, instance=1)
    np.testing.assert_array_equal(np.sort(row[1:]), expected)


@pytest.mark.skipif(
    not run_test_for_class(RecursiveTabularRegressionForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_X_treatment_invalid():
    """Test that unsupported values and combinations of X_treatment raise."""
    with pytest.raises(ValueError, match="X_treatment"):
        make_reduction(LinearRegression(), X_treatment="foo")
    for strategy in ["direct", "multioutput", "dirrec"]:
        with pytest.raises(ValueError, match="X_treatment"):
            make_reduction(
                LinearRegression(), strategy=strategy, X_treatment="concurrent"
            )
