"""Tests for integer settings of stream wrappers on dated and panel data."""
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

__author__ = ["shankywho"]

import numpy as np
import pandas as pd
import pytest

from sktime.forecasting.compose import YfromX
from sktime.forecasting.croston import Croston
from sktime.forecasting.model_evaluation import evaluate
from sktime.forecasting.stream import UpdateEvery, UpdateRefitsEvery
from sktime.performance_metrics.forecasting import MeanAbsoluteError
from sktime.split import ExpandingWindowSplitter
from sktime.tests.test_switch import run_test_for_class

pytestmark = pytest.mark.skipif(
    not run_test_for_class([UpdateEvery, UpdateRefitsEvery]),
    reason="run only if stream wrappers have changed",
)

N_TIMES, N_FIT = 16, 10

DATED_INDEXES = {
    "daily": pd.date_range("2020-01-01", periods=N_TIMES),
    "period": pd.period_range("2020-01", periods=N_TIMES, freq="M"),
    "month-end": pd.date_range(
        "2020-01-31", periods=N_TIMES, freq=pd.offsets.MonthEnd()
    ),
}
INDEXES = {"int": pd.RangeIndex(N_TIMES), **DATED_INDEXES}

# series key -> first time point of the series, all series end at the same time
LAYOUTS = {
    "single": {(): 0},
    "panel": {("a",): 0, ("b",): 2},
    "hierarchical": {("x", "a"): 0, ("x", "b"): 2, ("y", "a"): 1, ("y", "b"): 3},
}

SETTINGS = [
    *[(UpdateEvery, {"update_interval": n}) for n in [None, 0, 1, 2, 3]],
    *[(UpdateRefitsEvery, {"refit_interval": n}) for n in [0, 1, 2, 3]],
    *[(UpdateRefitsEvery, {"refit_window_lag": n}) for n in [0, 1, 2, 3]],
    *[(UpdateRefitsEvery, {"refit_window_size": n}) for n in [1, 3, 30]],
    (UpdateRefitsEvery, {"refit_window_size": 3, "refit_window_lag": 2}),
]


def _series(start, scale, index):
    """Make one series on ``index``, beginning at position ``start``."""
    t = np.arange(start, N_TIMES)
    values = scale * ((t + 1) ** 1.5 + 3 * (t % 3))
    return pd.DataFrame({"y": values}, index=index[start:])


def _data(layout, index):
    """Make a single series, panel or hierarchical series on ``index``."""
    series = {
        key: _series(start, i + 1, index)
        for i, (key, start) in enumerate(LAYOUTS[layout].items())
    }
    if layout == "single":
        return series[()]
    return pd.concat(series)


def _run(cls, params, y, index):
    """Fit, then update one time point at a time.

    Returns forecasts and, per update, whether a true update or refit happened.
    """
    times = y.index.get_level_values(-1)
    f = cls(Croston(smoothing=0.5), **params)
    f.fit(y[times < index[N_FIT]], fh=1)
    last = "last_update_cutoff_" if cls is UpdateEvery else "last_fit_cutoff_"

    forecasts, happened = [], []
    for t in index[N_FIT:]:
        f.update(y[times == t])
        forecasts.append(f.predict()["y"].to_numpy())
        happened.append(getattr(f, last) == f.cutoff[0])
    return np.array(forecasts), happened


@pytest.mark.parametrize("cls,params", SETTINGS)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("index_kind", DATED_INDEXES)
def test_dated_data_matches_integer_index(cls, params, layout, index_kind):
    """Dated data matches each series run alone on an integer index."""
    index = DATED_INDEXES[index_kind]
    int_index = INDEXES["int"]
    forecasts, happened = _run(cls, params, _data(layout, index), index)

    for i, (key, start) in enumerate(LAYOUTS[layout].items()):
        alone = _series(start, i + 1, int_index)
        expected, expected_happened = _run(cls, params, alone, int_index)
        np.testing.assert_allclose(forecasts[:, i], expected[:, 0], err_msg=str(key))
        assert happened == expected_happened


@pytest.mark.parametrize(
    "size,lag", [(1, None), (3, None), (30, None), (None, 1), (None, 3), (3, 2)]
)
@pytest.mark.parametrize("index_kind", INDEXES)
def test_refit_window_time_points_with_exogenous(index_kind, size, lag):
    """y and X are refit on the same, documented number of time points."""
    index = INDEXES[index_kind]
    y = _series(0, 1, index)
    X = pd.DataFrame({"x": np.arange(N_TIMES, dtype=float) ** 2}, index=index)
    lag_points = 0 if lag is None else lag
    f = UpdateRefitsEvery(
        YfromX.create_test_instance().set_config(remember_data=True),
        refit_window_size=size,
        refit_window_lag=lag_points,
    )
    f.fit(y[:N_FIT], X=X[:N_FIT], fh=1)
    for i in range(N_FIT, N_TIMES):
        f.update(y[i : i + 1], X=X[i : i + 1])

    stop = N_TIMES - lag_points
    start = 0 if size is None else max(stop - size, 0)
    pd.testing.assert_index_equal(f.forecaster_._y.index, f.forecaster_._X.index)
    assert f.forecaster_._y.index.tolist() == index[start:stop].tolist()


@pytest.mark.parametrize("size", [1, 3])
@pytest.mark.parametrize(
    "index_kind,lag,stop", [("daily", "36h", 14), ("month-end", "1D", 15)]
)
def test_refit_window_size_with_timedelta_lag(index_kind, lag, stop, size):
    """A timedelta lag between time points does not shorten the refit window."""
    index = INDEXES[index_kind]
    y = _series(0, 1, index)
    f = UpdateRefitsEvery(
        Croston(smoothing=0.5).set_config(remember_data=True),
        refit_window_size=size,
        refit_window_lag=pd.Timedelta(lag),
    )
    f.fit(y[:N_FIT], fh=1)
    for i in range(N_FIT, N_TIMES):
        f.update(y[i : i + 1])

    assert f.forecaster_._y.index.tolist() == index[stop - size : stop].tolist()


@pytest.mark.parametrize("index_kind", INDEXES)
def test_refit_window_size_with_none_lag(index_kind):
    """A lag of None means no lag."""
    index = INDEXES[index_kind]
    y = _series(0, 1, index)
    f = UpdateRefitsEvery(
        Croston(smoothing=0.5).set_config(remember_data=True),
        refit_window_size=3,
        refit_window_lag=None,
    )
    f.fit(y[:N_FIT], fh=1)
    for i in range(N_FIT, N_TIMES):
        f.update(y[i : i + 1])

    assert f.forecaster_._y.index.tolist() == index[-3:].tolist()


@pytest.mark.parametrize(
    "cls,params",
    [
        (UpdateEvery, {"update_interval": 2}),
        (UpdateRefitsEvery, {}),
        (UpdateRefitsEvery, {"refit_interval": 2, "refit_window_size": 3}),
    ],
)
def test_evaluate_update_strategy_on_dated_panel(cls, params):
    """evaluate with strategy="update" scores dated and integer panels the same."""
    cv = ExpandingWindowSplitter(initial_window=N_FIT, step_length=1, fh=[1])
    scores = []
    for index in [INDEXES["daily"], INDEXES["int"]]:
        y = pd.concat({key: _series(0, i + 1, index) for i, key in enumerate("ab")})
        results = evaluate(
            cls(Croston(smoothing=0.5), **params),
            cv,
            y,
            strategy="update",
            scoring=MeanAbsoluteError(),
            error_score="raise",
        )
        scores.append(results["test_MeanAbsoluteError"].to_numpy(dtype=float))
    np.testing.assert_allclose(scores[0], scores[1])
