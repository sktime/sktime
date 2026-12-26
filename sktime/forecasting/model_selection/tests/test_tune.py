#!/usr/bin/env python3 -u
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Test forecasting tuners."""

__author__ = ["mloning", "fkiraly"]


from functools import reduce

import numpy as np
import pandas as pd
import pytest
from skbase.utils.dependencies import _check_soft_dependencies
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import ParameterGrid, ParameterSampler

from sktime.datasets import load_airline, load_longley
from sktime.datatypes import convert_to
from sktime.forecasting.arima import ARIMA
from sktime.forecasting.base import BaseForecaster
from sktime.forecasting.compose import (
    MultiplexForecaster,
    TransformedTargetForecaster,
    make_reduction,
)
from sktime.forecasting.exp_smoothing import ExponentialSmoothing
from sktime.forecasting.model_evaluation import evaluate
from sktime.forecasting.model_selection import (
    ForecastingGridSearchCV,
    ForecastingOptunaSearchCV,
    ForecastingRandomizedSearchCV,
    ForecastingSkoptSearchCV,
)
from sktime.forecasting.model_selection._base import BaseGridSearch
from sktime.forecasting.naive import NaiveForecaster
from sktime.forecasting.stream import UpdateRefitsEvery
from sktime.forecasting.tests._config import (
    TEST_N_ITERS,
    TEST_OOS_FHS,
    TEST_RANDOM_SEEDS,
    TEST_WINDOW_LENGTHS_INT,
)
from sktime.forecasting.trend import PolynomialTrendForecaster
from sktime.performance_metrics.forecasting import (
    MeanAbsolutePercentageError,
    MeanSquaredError,
)
from sktime.performance_metrics.forecasting.probabilistic import CRPS, PinballLoss
from sktime.split import (
    ExpandingWindowSplitter,
    SingleWindowSplitter,
    SlidingWindowSplitter,
)
from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.detrend import Detrender
from sktime.transformations.impute import Imputer
from sktime.utils._testing.hierarchical import _make_hierarchical
from sktime.utils.deep_equals import deep_equals
from sktime.utils.parallel import _get_parallel_test_fixtures

TEST_METRICS = [MeanAbsolutePercentageError(symmetric=True), MeanSquaredError()]
TEST_METRICS_PROBA = [CRPS(), PinballLoss()]

TUNER_CLASSES = [
    BaseGridSearch,
    ForecastingGridSearchCV,
    ForecastingRandomizedSearchCV,
    ForecastingSkoptSearchCV,
    ForecastingOptunaSearchCV,
]


def _get_expected_scores(forecaster, cv, param_grid, y, X, scoring):
    scores = np.zeros(len(param_grid))
    for i, params in enumerate(param_grid):
        f = forecaster.clone()
        f.set_params(**params)
        out = evaluate(f, cv, y, X=X, scoring=scoring)
        scores[i] = out.loc[:, f"test_{scoring.name}"].mean()
    return scores


def _check_fitted_params_keys(fitted_params):
    # ensure that the best_forecaster and best_score are in fitted_params
    assert "best_forecaster" in fitted_params.keys()
    assert "best_score" in fitted_params.keys()


def _check_cv(forecaster, tuner, cv, param_grid, y, X, scoring):
    actual = tuner.cv_results_[f"mean_test_{scoring.name}"]

    expected = _get_expected_scores(forecaster, cv, param_grid, y, X, scoring)
    np.testing.assert_array_equal(actual, expected)

    # Check if best parameters are selected.
    best_idx = tuner.best_index_
    assert best_idx == actual.argmin()

    fitted_params = tuner.get_fitted_params()
    assert param_grid[best_idx].items() <= fitted_params.items()


def _create_hierarchical_data(n_columns=1):
    y = _make_hierarchical(
        random_state=TEST_RANDOM_SEEDS[0],
        hierarchy_levels=(2, 2),
        min_timepoints=15,
        max_timepoints=15,
        n_columns=n_columns,
    )
    X = _make_hierarchical(
        random_state=TEST_RANDOM_SEEDS[1],
        hierarchy_levels=(2, 2),
        min_timepoints=15,
        max_timepoints=15,
    )
    return y, X


# estimator fixtures used for tuning
# set_tags in NaiveForecaster ensures that it is univariate and broadcasts
# this is currently the case, but a future improved NaiveForecaster may reduce coverage
capability_multivariate_tag = {"capability:multivariate": False}
NAIVE = NaiveForecaster(strategy="mean").set_tags(**capability_multivariate_tag)
NAIVE_GRID = {"window_length": TEST_WINDOW_LENGTHS_INT}
PIPE = TransformedTargetForecaster(
    [
        ("transformer", Detrender(PolynomialTrendForecaster())),
        ("forecaster", NaiveForecaster()),
    ]
)
PIPE_GRID = {
    "transformer__forecaster__degree": [1, 2],
    "forecaster__strategy": ["last", "mean"],
}
CVs = [
    *[SingleWindowSplitter(fh=fh) for fh in TEST_OOS_FHS],
    SlidingWindowSplitter(fh=1, initial_window=12, step_length=3),
]
ERROR_SCORES = [np.nan, "raise", 1000]


@pytest.mark.skipif(
    not run_test_for_class(ForecastingGridSearchCV),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "forecaster, param_grid", [(NAIVE, NAIVE_GRID), (PIPE, PIPE_GRID)]
)
@pytest.mark.parametrize("scoring", TEST_METRICS)
@pytest.mark.parametrize("cv", CVs)
@pytest.mark.parametrize("error_score", ERROR_SCORES)
@pytest.mark.parametrize("multivariate", [True, False])
def test_gscv(forecaster, param_grid, cv, scoring, error_score, multivariate):
    """Test ForecastingGridSearchCV."""
    if multivariate:
        X, y = load_longley()
    else:
        y, X = load_longley()

    gscv = ForecastingGridSearchCV(
        forecaster,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        error_score=error_score,
    )
    gscv.fit(y, X)

    param_grid = ParameterGrid(param_grid)
    _check_cv(forecaster, gscv, cv, param_grid, y, X, scoring)
    _check_fitted_params_keys(gscv.get_fitted_params())


@pytest.mark.skipif(
    not run_test_for_class(ForecastingRandomizedSearchCV),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "forecaster, param_grid", [(NAIVE, NAIVE_GRID), (PIPE, PIPE_GRID)]
)
@pytest.mark.parametrize("scoring", TEST_METRICS)
@pytest.mark.parametrize("error_score", ERROR_SCORES)
@pytest.mark.parametrize("cv", CVs)
@pytest.mark.parametrize("n_iter", TEST_N_ITERS)
@pytest.mark.parametrize("random_state", TEST_RANDOM_SEEDS)
def test_rscv(forecaster, param_grid, cv, scoring, error_score, n_iter, random_state):
    """Test ForecastingRandomizedSearchCV.

    Tests that ForecastingRandomizedSearchCV successfully searches the parameter
    distributions to identify the best parameter set
    """
    y, X = load_longley()
    rscv = ForecastingRandomizedSearchCV(
        forecaster,
        param_distributions=param_grid,
        cv=cv,
        scoring=scoring,
        error_score=error_score,
        n_iter=n_iter,
        random_state=random_state,
    )
    rscv.fit(y, X)

    param_distributions = list(
        ParameterSampler(param_grid, n_iter, random_state=random_state)
    )
    _check_cv(forecaster, rscv, cv, param_distributions, y, X, scoring)
    _check_fitted_params_keys(rscv.get_fitted_params())


@pytest.mark.skipif(
    not run_test_for_class(ForecastingGridSearchCV),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "forecaster, param_grid", [(NAIVE, NAIVE_GRID), (PIPE, PIPE_GRID)]
)
@pytest.mark.parametrize("scoring", TEST_METRICS)
@pytest.mark.parametrize("cv", CVs)
@pytest.mark.parametrize("error_score", ERROR_SCORES)
@pytest.mark.parametrize("n_cols", [1, 2])
def test_gscv_hierarchical(forecaster, param_grid, cv, scoring, error_score, n_cols):
    """Test ForecastingGridSearchCV."""
    y, X = _create_hierarchical_data(n_columns=n_cols)
    gscv = ForecastingGridSearchCV(
        forecaster,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        error_score=error_score,
    )
    gscv.fit(y, X)

    param_grid = ParameterGrid(param_grid)
    _check_cv(forecaster, gscv, cv, param_grid, y, X, scoring)
    _check_fitted_params_keys(gscv.get_fitted_params())


@pytest.mark.skipif(
    not run_test_for_class([ForecastingGridSearchCV, ARIMA, CRPS, PinballLoss]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("scoring", TEST_METRICS_PROBA)
@pytest.mark.parametrize("cv", CVs)
@pytest.mark.parametrize("error_score", ERROR_SCORES)
def test_gscv_proba(cv, scoring, error_score):
    """Test ForecastingGridSearchCV with probabilistic metrics."""
    y = load_airline()[:36]

    forecaster = ARIMA()
    param_grid = {"order": [(1, 0, 0), (1, 1, 0)]}

    gscv = ForecastingGridSearchCV(
        forecaster,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        error_score=error_score,
    )
    gscv.fit(y)

    param_grid = ParameterGrid(param_grid)
    _check_cv(forecaster, gscv, cv, param_grid, y, None, scoring)
    _check_fitted_params_keys(gscv.get_fitted_params())


@pytest.mark.skipif(
    not run_test_for_class(ForecastingSkoptSearchCV),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "forecaster, param_grid", [(NAIVE, NAIVE_GRID), (PIPE, PIPE_GRID)]
)
@pytest.mark.parametrize("scoring", TEST_METRICS)
@pytest.mark.parametrize("error_score", ERROR_SCORES)
@pytest.mark.parametrize("cv", CVs)
@pytest.mark.parametrize("n_iter", TEST_N_ITERS)
def test_skoptcv(forecaster, param_grid, cv, scoring, error_score, n_iter):
    """Test ForecastingSkoptSearchCV.

    Tests that ForecastingSkoptSearchCV successfully searches the
    parameter distributions to identify the best parameter set
    """
    # test for forecasting dataset
    y_forecasting, X_forecasting = load_longley()
    # test for hierarchical dataset
    y_hierarchical, X_hierarchical = _create_hierarchical_data()

    datasets = [(y_hierarchical, X_hierarchical), (y_forecasting, X_forecasting)]
    sscv = ForecastingSkoptSearchCV(
        forecaster,
        param_distributions=param_grid,
        cv=cv,
        scoring=scoring,
        error_score=error_score,
        n_iter=n_iter,
        random_state=42,
    )
    for y, X in datasets:
        sscv.fit(y, X)
        param_distributions = list(sscv.cv_results_["params"])
        _check_cv(forecaster, sscv, cv, param_distributions, y, X, scoring)
        _check_fitted_params_keys(sscv.get_fitted_params())


@pytest.mark.skipif(
    not run_test_for_class(ForecastingSkoptSearchCV),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_skoptcv_multiple_forecaster():
    """Test ForecastingSkoptSearchCV with multiple forecasters and custom n_iter.

    Other behaviours are tested in test_skoptcv.
    """
    params_distributions = [
        {
            "forecaster": [NaiveForecaster(sp=12)],
            "forecaster__strategy": ["drift", "last", "mean"],
        },  # iterate twice
        (
            {
                "imputer__method": ["mean", "median"],
                "forecaster": [ExponentialSmoothing(sp=12)],
                "forecaster__trend": ["add", "mul"],
            },
            3,
        ),  # iterate thrice custom iteration
    ]
    cv = CVs[-1]
    y, X = load_longley()
    pipe = TransformedTargetForecaster(
        steps=[("imputer", Imputer()), ("forecaster", NaiveForecaster())]
    )
    sscv = ForecastingSkoptSearchCV(
        forecaster=pipe,
        param_distributions=params_distributions,
        cv=cv,
        random_state=123,
        n_points=2,
        n_iter=2,
    )
    sscv.fit(y[:-1], X[:-1])
    assert len(sscv.cv_results_) == 5

    # update searches the same candidates again
    sscv.update(y[-1:], X=X[-1:])
    assert len(sscv.cv_results_) == 5
    assert sscv.best_forecaster_.cutoff == y.index[-1:]


@pytest.fixture(scope="module")
def optuna_param_grids():
    if _check_soft_dependencies("optuna"):
        import optuna

        PIPE_GRID_OPTUNA = {
            "transformer__forecaster__degree": optuna.distributions.IntDistribution(
                1, 2
            ),
            "forecaster__strategy": optuna.distributions.CategoricalDistribution(
                ["last", "mean"]
            ),
        }
        NAIVE_GRID_OPTUNA = {
            "window_length": optuna.distributions.IntDistribution(
                *TEST_WINDOW_LENGTHS_INT
            )
        }

        return {"NAIVE": NAIVE_GRID_OPTUNA, "PIPE": PIPE_GRID_OPTUNA}


def optuna_samplers():
    if not _check_soft_dependencies("optuna", severity="none"):
        return [None]
    else:
        import optuna

        samplers = [
            None,
            optuna.samplers.NSGAIISampler(seed=42),
            optuna.samplers.QMCSampler(seed=42),
            # optuna.samplers.CmaEsSampler(seed=42),
        ]
        return samplers


forecasters_optuna_test = {
    "NAIVE": NAIVE,
    "PIPE": PIPE,
}


@pytest.mark.skipif(
    not run_test_for_class(ForecastingOptunaSearchCV),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("scoring", TEST_METRICS)
@pytest.mark.parametrize("error_score", ERROR_SCORES)
@pytest.mark.parametrize("cv", CVs)
@pytest.mark.parametrize(
    "forecaster_key, grid_key", [("NAIVE", "NAIVE"), ("PIPE", "PIPE")]
)
@pytest.mark.parametrize("n_iter", TEST_N_ITERS)
@pytest.mark.parametrize("sampler", optuna_samplers())
def test_optuna(
    forecaster_key,
    grid_key,  # This will be either "NAIVE" or "PIPE"
    cv,
    scoring,
    error_score,
    n_iter,
    sampler,
    optuna_param_grids,  # Fixture providing parameter grids
):
    """Test ForecastingOptunaSearchCV.

    Tests that ForecastingOptunaSearchCV successfully searches the parameter
    distributions to identify the best parameter set
    """
    y, X = load_longley()
    param_grid = optuna_param_grids[grid_key]
    forecaster = forecasters_optuna_test[forecaster_key]

    rscv = ForecastingOptunaSearchCV(
        forecaster,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        error_score=error_score,
        sampler=sampler,
        n_evals=n_iter,
    )
    rscv.fit(y, X)

    param_distributions = rscv.cv_results_.params.to_list()
    _check_cv(
        forecaster,
        rscv,
        cv,
        param_distributions,
        y,
        X,
        scoring,
    )
    _check_fitted_params_keys(rscv.get_fitted_params())


BACKEND_TEST = _get_parallel_test_fixtures("estimator")


@pytest.mark.skipif(
    not run_test_for_class(ForecastingGridSearchCV),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("backend_set", BACKEND_TEST)
def test_gscv_backends(backend_set):
    """Test ForecastingGridSearchCV."""
    backend = backend_set["backend"]
    backend_params = backend_set["backend_params"]

    y, X = load_longley()

    gscv = ForecastingGridSearchCV(
        PIPE,
        param_grid=PIPE_GRID,
        cv=CVs[0],
        scoring=TEST_METRICS[0],
        error_score=ERROR_SCORES[0],
        backend=backend,
        backend_params=backend_params,
    )
    gscv.fit(y, X)


TEST_PARAMS_DICT = PIPE_GRID

TEST_PARAMS_LIST = [
    {
        "window_length": [1, 2, 3],
        "strategy": ["last", "mean"],
        "transformer__degree": [1, 2, 3],
        "forecaster__strategy": ["last", "mean", "seasonal_last"],
    },
    {
        "window_length": [4, 5, 6],
        "forecaster__strategy": ["last", "mean"],
    },
]


@pytest.mark.skipif(
    not run_test_for_class([ForecastingGridSearchCV, ForecastingRandomizedSearchCV]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("return_n_best_forecasters", [-1, 0, 3])
@pytest.mark.parametrize(
    "Forecaster, kwargs",
    [
        (ForecastingGridSearchCV, {"param_grid": TEST_PARAMS_DICT}),
        (ForecastingGridSearchCV, {"param_grid": TEST_PARAMS_LIST}),
        (ForecastingRandomizedSearchCV, {"param_distributions": TEST_PARAMS_LIST}),
        (
            ForecastingRandomizedSearchCV,
            {"param_distributions": TEST_PARAMS_LIST, "n_iter": 100},
        ),
    ],
)
def test_return_n_best_forecasters(Forecaster, return_n_best_forecasters, kwargs):
    y, X = load_longley()
    searchCV = Forecaster(
        forecaster=PIPE,
        cv=CVs[0],
        **kwargs,
        return_n_best_forecasters=return_n_best_forecasters,
    )
    searchCV.fit(y, X)
    if return_n_best_forecasters == -1:

        def calculate_total_combinations(param_grid: list[dict] | dict):
            if isinstance(param_grid, dict):
                return reduce(lambda x, y: x * y, [len(x) for x in param_grid.values()])
            elif isinstance(param_grid, list):
                return sum(calculate_total_combinations(i) for i in param_grid)
            else:
                error_message = "`param_grid` must be a dict or a list[dict]"
                raise ValueError(error_message)

        if "param_grid" in kwargs:
            total_combinations = calculate_total_combinations(kwargs["param_grid"])
            assert len(searchCV.n_best_forecasters_) == total_combinations
        else:
            try:
                assert len(searchCV.n_best_forecasters_) == searchCV.n_iter
            except AssertionError:
                total_combinations = calculate_total_combinations(
                    kwargs["param_distributions"]
                )
                assert len(searchCV.n_best_forecasters_) == total_combinations
    else:
        try:
            assert len(searchCV.n_best_forecasters_) == return_n_best_forecasters
        except AssertionError:
            key = (
                "param_distributions"
                if "param_distributions" in kwargs
                else "param_grid"
            )
            total_combinations = calculate_total_combinations(kwargs[key])
            assert len(searchCV.n_best_forecasters_) == total_combinations


@pytest.mark.skipif(
    not run_test_for_class(ForecastingGridSearchCV),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("update_params", [True, False])
def test_update_full_refit(update_params):
    """Test that update with "full_refit" tunes again, on all data seen."""
    gscv, y_first, y_second = _tuner_and_changing_series("full_refit")
    gscv.fit(y_first, fh=1)
    assert gscv.best_params_ == {"forecaster__degree": 1}

    gscv.update(y_second, update_params=update_params)

    if update_params:
        y = pd.concat([y_first, y_second])
        expected = gscv.clone().fit(y, fh=1)
        assert gscv.best_params_ == expected.best_params_ == {"forecaster__degree": 0}
        assert gscv.best_score_ == expected.best_score_
        assert gscv.predict().equals(expected.predict())
    else:
        assert gscv.best_params_ == {"forecaster__degree": 1}
    assert gscv.predict().index[0] == y_second.index[-1] + 1


@pytest.mark.skipif(
    not run_test_for_class(ForecastingGridSearchCV),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("behaviour", ["full_refit", "inner_only", "no_update"])
def test_update_predict_single_uses_update_behaviour(behaviour):
    """Test that update_predict_single is the same as update and then predict."""
    gscv, y_first, y_second = _tuner_and_changing_series(behaviour)
    expected = gscv.clone().fit(y_first, fh=1).update(y_second)

    gscv.fit(y_first, fh=1)
    y_pred = gscv.update_predict_single(y_second)

    best_degree = 0 if behaviour == "full_refit" else 1
    assert gscv.best_params_ == {"forecaster__degree": best_degree}
    assert y_pred.equals(expected.predict())


@pytest.mark.skipif(
    not run_test_for_class(ForecastingGridSearchCV),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("remember_data", [True, False])
def test_update_full_refit_with_incomplete_X(remember_data):
    """Test that update warns and does not fail if X is passed only sometimes."""
    y, X = load_longley()
    gscv = _exogenous_tuner().set_config(remember_data=remember_data)

    # X is passed to update, but not to fit
    gscv.fit(y[:12], fh=1)
    with pytest.warns(UserWarning, match="did not tune again"):
        gscv.update(y[12:13], X=X[12:13])

    # X is passed to fit, but not to every update
    gscv.fit(y[:12], X=X[:12], fh=1)
    score = gscv.best_score_

    for X_new in [None, X[13:14]]:
        y_new = y[12:13] if X_new is None else y[13:14]
        with pytest.warns(UserWarning, match="did not tune again"):
            gscv.update(y_new, X=X_new)

    assert gscv.best_score_ == score
    assert gscv.predict(X=X[14:15]).index[0] == y.index[14]


@pytest.mark.skipif(
    not run_test_for_class(ForecastingGridSearchCV),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("remember_data", [True, False])
def test_update_full_refit_with_X_of_horizon(remember_data):
    """Test that update tunes again if X also has the rows of the horizon."""
    y, X = load_longley()
    gscv = _exogenous_tuner().set_config(remember_data=remember_data)
    expected = gscv.clone().fit(y[:13], X=X[:13], fh=1)

    gscv.fit(y[:12], X=X[:12], fh=1)
    y_pred = gscv.update_predict_single(y[12:13], X=X[12:14])

    assert gscv.best_score_ == expected.best_score_
    pd.testing.assert_series_equal(y_pred, expected.predict(X=X[13:14]))


@pytest.mark.skipif(
    not run_test_for_class(ForecastingGridSearchCV),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("has_old_gap", [True, False])
def test_update_full_refit_with_gap_and_X(has_old_gap):
    """Test that update does not tune again if X lacks a time point to forecast."""
    y, X = load_longley()
    if has_old_gap:
        y, X = y.drop(y.index[1]), X.drop(X.index[1])
    gscv = _exogenous_tuner().set_params(cv=SingleWindowSplitter(fh=1, window_length=8))
    gscv.fit(y[:12], X=X[:12], fh=1)
    expected = gscv.best_forecaster_.clone().fit(y[:12], X=X[:12], fh=1)
    expected.update(y[13:14], X=X[13:14])

    with pytest.warns(UserWarning, match="did not tune again"):
        gscv.update(y[13:14], X=X[13:14])

    X_pred = X[14:15]
    pd.testing.assert_series_equal(gscv.predict(X=X_pred), expected.predict(X=X_pred))


@pytest.mark.skipif(
    not run_test_for_class(ForecastingGridSearchCV),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("start", [20, 10])
@pytest.mark.parametrize("remember_data", [True, False])
def test_update_full_refit_if_forecaster_uses_numpy(remember_data, start):
    """Test that update only updates the best forecaster if y is converted to numpy."""

    class NumpyMean(BaseForecaster):
        _tags = {"y_inner_mtype": "np.ndarray", "requires-fh-in-fit": False}

        def __init__(self, shift=0):
            self.shift = shift
            super().__init__()

        def _fit(self, y, X, fh):
            self.mean_ = y.mean()
            return self

        def _update(self, y, X=None, update_params=True):
            self.mean_ = (self.mean_ + y.mean()) / 2
            return self

        def _predict(self, fh, X):
            return np.full((len(fh), 1), self.mean_ + self.shift)

    y = pd.Series(np.arange(30.0) ** 2)
    y_first, y_second = y[:20], y[start:]
    gscv = ForecastingGridSearchCV(
        NumpyMean(),
        cv=SlidingWindowSplitter(fh=1, window_length=8),
        param_grid={"shift": [0, 1]},
        update_behaviour="full_refit",
    ).set_config(remember_data=remember_data)
    gscv.fit(y_first, fh=1)

    with pytest.warns(UserWarning, match="did not tune again"):
        gscv.update(y_second)

    assert gscv.best_forecaster_.mean_ == (y_first.mean() + y_second.mean()) / 2


@pytest.mark.skipif(
    not run_test_for_class(ForecastingGridSearchCV),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "case",
    [
        "to_frame",
        "to_series",
        "rename",
        "numpy",
        "past",
        "gap_in_dates",
        "month_end",
        "timezone",
        "level_names",
        "one_series_past",
        "only_update_numpy",
        "gap_after_two_dates",
        "new_gap_in_one_series",
        "new_gap_and_old_gap_filled",
    ],
)
def test_update_full_refit_if_y_does_not_continue_data(case):
    """Test that update only updates the best forecaster if data cannot be pooled."""
    forecaster, window_length = NaiveForecaster(), 10
    y = load_airline()
    y_first, y_second = y[:30], y[30:40]
    if case == "to_frame":
        y_second = y_second.to_frame()
    elif case == "to_series":
        y_first = y_first.to_frame()
    elif case == "rename":
        y_first, y_second = y_first.to_frame("a"), y_second.to_frame("b")
    elif case == "numpy":
        y_first, y_second = y_first.to_numpy(), y_second.to_numpy()
    elif case == "past":
        y_second = y[10:20]
    elif case == "gap_in_dates":
        y_first, y_second = y_first.to_timestamp(), y[31:40].to_timestamp()
    elif case == "month_end":
        y_first, y_second = y_first.to_timestamp(), y[30:31].to_timestamp()
        y_second.index = y_second.index + pd.offsets.MonthEnd()
    elif case == "timezone":
        forecaster = PolynomialTrendForecaster()
        y_first, y_second = y_first.to_timestamp(), y_second.to_timestamp()
        y_second = y_second.tz_localize("UTC")
    elif case == "level_names":
        y_first = pd.concat({"a": y_first.to_frame()}, names=["series", "time"])
        y_second = pd.concat({"a": y_second.to_frame()}, names=["id", "time"])
    elif case == "one_series_past":
        y_first = pd.concat({"a": y_first.to_frame(), "b": y_first.to_frame()})
        y_second = pd.concat({"a": y[10:20].to_frame(), "b": y_second.to_frame()})
    elif case == "only_update_numpy":
        forecaster = MultiplexForecaster([("naive", forecaster)])  # does not convert y
        y_first, y_second = y_first.reset_index(drop=True), y_second.to_numpy()
    elif case == "gap_after_two_dates":
        forecaster, window_length = PolynomialTrendForecaster(), 1
        y = y.to_timestamp()
        y_first, y_second = y[:2], y[3:6]
    elif case == "new_gap_in_one_series":
        window_length = 4
        y = y.to_timestamp().to_frame()
        y_first = pd.concat({"a": y[:14].drop(y.index[6]), "b": y[:14]})
        y_second = pd.concat({"a": y[14:16], "b": y[15:17]})
    elif case == "new_gap_and_old_gap_filled":
        window_length = 4
        y = y.reset_index(drop=True).to_frame()
        y_first = pd.concat({"a": y[:14].drop(6), "b": y[:14]})
        y_second = pd.concat({"a": y.loc[[6, 15, 16]], "b": y[14:17]})
    gscv = _tuner_of_one_candidate(forecaster, window_length).fit(y_first, fh=1)
    expected = forecaster.clone().fit(y_first, fh=1).update(y_second).predict()

    with pytest.warns(UserWarning, match="did not tune again"):
        gscv.update(y_second)

    assert deep_equals(gscv.predict(), expected)


@pytest.mark.skipif(
    not run_test_for_class(ForecastingGridSearchCV),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("remember_data", [True, False])
@pytest.mark.parametrize("n_first, window_length", [(2, 1), (5, 2), (5, 4)])
@pytest.mark.parametrize("is_panel", [True, False])
def test_update_full_refit_on_few_dates(
    is_panel, n_first, window_length, remember_data
):
    """Test that update tunes again if few dates are not enough to infer their freq."""
    # the first five dates, from Monday to Friday, also look like daily data
    dates = pd.bdate_range("2024-01-01", periods=9)
    y = pd.DataFrame({"y": np.arange(9.0) ** 2}, index=dates)
    batches = [y, y[:n_first]]
    # data for update has no frequency
    for start, end in [(n_first, n_first + 2), (n_first + 2, 9)]:
        batches += [y[start:end].set_axis(pd.DatetimeIndex(list(dates[start:end])))]
    if is_panel:
        batches = [pd.concat({"a": batch, "b": batch + 1}) for batch in batches]
    y, y_first, y_second, y_third = batches
    gscv = _tuner_of_one_candidate(NaiveForecaster(), window_length)
    gscv.set_config(remember_data=remember_data)
    expected = gscv.clone().fit(y, fh=1)

    gscv.fit(y_first, fh=1).update(y_second).update(y_third)

    assert gscv.best_score_ == expected.best_score_
    pd.testing.assert_frame_equal(gscv.predict(), expected.predict())


@pytest.mark.skipif(
    not run_test_for_class(ForecastingGridSearchCV),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("is_panel", [True, False])
def test_update_full_refit_with_gap_in_dates_of_fit(is_panel):
    """Test that update works as for the best forecaster if data of fit has a gap."""
    y = load_airline()[:30].to_timestamp().to_frame()
    if is_panel:
        y = pd.concat({"a": y, "b": y + 1})
    times = y.index.get_level_values(-1)
    dates = times.unique()
    y_first = y[(times < dates[20]) & (times != dates[5])]
    y_second = y[times >= dates[20]]
    forecaster = NaiveForecaster()
    gscv = _tuner_of_one_candidate(forecaster)
    gscv.set_params(cv=SingleWindowSplitter(fh=1, window_length=8))
    gscv.fit(y_first, fh=1)
    expected = forecaster.clone().fit(y_first, fh=1).update(y_second).predict()

    with pytest.warns(UserWarning, match="did not tune again"):
        gscv.update(y_second)

    pd.testing.assert_frame_equal(gscv.predict(), expected)


@pytest.mark.skipif(
    not run_test_for_class(ForecastingGridSearchCV),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("is_panel", [True, False])
def test_update_full_refit_if_y_fills_gap(is_panel):
    """Test that update tunes again if new data fill the only gap in data of fit."""
    y = load_airline()[:30].to_timestamp().to_frame()
    is_new = (y.index == y.index[5]) | (y.index >= y.index[20])
    batches = [y, y[~is_new], y[is_new]]
    if is_panel:
        batches = [pd.concat({"a": batch, "b": batch + 1}) for batch in batches]
    y, y_first, y_second = batches
    gscv = _tuner_of_one_candidate(NaiveForecaster())
    gscv.set_params(cv=SingleWindowSplitter(fh=1, window_length=8))
    expected = gscv.clone().fit(y, fh=1)

    gscv.fit(y_first, fh=1).update(y_second)

    assert gscv.best_score_ == expected.best_score_
    pd.testing.assert_frame_equal(gscv.predict(), expected.predict())


@pytest.mark.skipif(
    not run_test_for_class(ForecastingGridSearchCV),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("mtype", ["pd-multiindex", "nested_univ", "df-list"])
def test_update_full_refit_twice_on_panel(mtype):
    """Test that every update of a panel tunes on all data seen."""
    y = _make_hierarchical((2,), min_timepoints=30, max_timepoints=30, random_state=0)
    time = y.index.get_level_values(-1)
    times = time.unique().sort_values()
    gscv = ForecastingGridSearchCV(
        MultiplexForecaster(
            [("last", NaiveForecaster()), ("trend", PolynomialTrendForecaster())]
        ),
        cv=SlidingWindowSplitter(fh=1, window_length=10),
        param_grid={"selected_forecaster": ["last", "trend"]},
        update_behaviour="full_refit",
    )
    expected = gscv.clone().fit(convert_to(y, mtype), fh=1)

    gscv.fit(convert_to(y[time < times[20]], mtype), fh=1)
    for start, end in [(20, 25), (25, 30)]:
        batch = y[(time >= times[start]) & (time <= times[end - 1])]
        gscv.update(convert_to(batch, mtype))

    assert gscv.best_score_ == expected.best_score_
    assert deep_equals(gscv.predict(), expected.predict())


@pytest.mark.skipif(
    not run_test_for_class(ForecastingGridSearchCV),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("remember_data", [True, False])
def test_update_predict_full_refit_on_data_of_fit(remember_data):
    """Test that update_predict does not use data after the cutoff of each window."""
    y = load_airline()[:40]
    cv = ExpandingWindowSplitter(fh=1, initial_window=20, step_length=6)
    gscv = _tuner_of_one_candidate(NaiveForecaster())
    gscv.set_config(remember_data=remember_data)

    y_pred = gscv.fit(y, fh=1).update_predict(y, cv=cv)

    expected = NaiveForecaster().fit(y, fh=1).update_predict(y, cv=cv)
    pd.testing.assert_series_equal(y_pred, expected)


def _tuner_of_one_candidate(forecaster, window_length=10):
    """Return a tuner that always selects forecaster as it is."""
    return ForecastingGridSearchCV(
        forecaster,
        cv=SlidingWindowSplitter(fh=1, window_length=window_length),
        param_grid={},
        update_behaviour="full_refit",
    )


def _exogenous_tuner():
    """Return a tuner of a forecaster that needs as many rows of X as of y."""
    return ForecastingGridSearchCV(
        make_reduction(LinearRegression(), window_length=3),
        cv=SlidingWindowSplitter(fh=1, window_length=8),
        param_grid={"window_length": [2, 3]},
        update_behaviour="full_refit",
    )


def _tuner_and_changing_series(update_behaviour):
    """Return a tuner, and a series in two parts that differ in the best degree.

    The first part is a linear trend, so degree 1 is best. The second part alternates
    between two values, and degree 0, the mean, is best for both parts together.
    """
    y = load_airline()[:60]
    y[:] = np.append(np.arange(20.0), np.resize([50.0, 150.0], 40))
    gscv = ForecastingGridSearchCV(
        UpdateRefitsEvery(PolynomialTrendForecaster()),
        cv=SlidingWindowSplitter(fh=1, window_length=10),
        param_grid={"forecaster__degree": [0, 1]},
        update_behaviour=update_behaviour,
    )
    return gscv, y[:20], y[20:]
