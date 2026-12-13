"""Test NumPy inputs in forecaster updates."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from sktime.forecasting.base import BaseForecaster
from sktime.forecasting.compose import YfromX
from sktime.forecasting.naive import NaiveForecaster
from sktime.forecasting.stream import UpdateRefitsEvery
from sktime.tests.test_switch import run_test_module_changed

pytestmark = pytest.mark.skipif(
    not run_test_module_changed("sktime.forecasting.base"),
    reason="run only if base module has changed",
)


@pytest.mark.parametrize("n_columns", [0, 1, 2])
@pytest.mark.parametrize("remember_data", [True, False])
@pytest.mark.parametrize("update_params", [True, False])
def test_numpy_update_batches(n_columns, remember_data, update_params):
    """Indexless updates append rows, including when columns are vectorized."""
    y = np.arange(10.0)
    if n_columns:
        y = np.column_stack([y + j for j in range(n_columns)])
    f = NaiveForecaster(strategy="mean", window_length=6)
    f.set_config(remember_data=remember_data)
    f.fit(y[:6], fh=[1, 3])
    for start, stop in [(6, 8), (8, 9), (9, 10)]:
        f.update(y[start:stop], update_params=update_params)
        assert f.cutoff[0] == stop - 1
        actual = f.predict()
        assert isinstance(actual, np.ndarray)
        expected = np.atleast_1d(y[stop - 6 : stop].mean(axis=0))
        np.testing.assert_array_equal(actual, np.tile(expected, (2, 1)))
        if remember_data:
            np.testing.assert_array_equal(f._y.index, np.arange(stop))


@pytest.mark.parametrize("kind", ["integer", "period", "datetime"])
def test_numpy_update_after_indexed_fit(kind):
    """Array rows follow the time axis and feature order of an indexed fit."""
    index = {
        "integer": pd.RangeIndex(20, 30),
        "period": pd.period_range("2024-01", periods=10, freq="M"),
        "datetime": pd.date_range("2024-01-01", periods=10, freq="D"),
    }[kind]
    y = pd.DataFrame({"a": np.arange(10.0), "b": np.arange(10.0) ** 2}, index=index)
    f = NaiveForecaster(strategy="mean", window_length=6).set_config(remember_data=True)
    f.fit(y.iloc[:6])
    f.update(y.iloc[6:].to_numpy())
    assert f.cutoff[0] == index[-1]
    pd.testing.assert_frame_equal(f._y, y)
    np.testing.assert_allclose(f.predict([1]), y.iloc[-6:].mean().to_numpy()[None, :])


@pytest.mark.parametrize(
    "numpy_y, numpy_X", [(True, True), (True, False), (False, True)]
)
def test_numpy_update_exogenous(numpy_y, numpy_X):
    """Exogenous updates share the target timeline, including future rows."""
    index = pd.period_range("2023-01", periods=12, freq="M")
    X = pd.DataFrame({"driver": np.arange(12.0)}, index=index)
    y = 3 * X["driver"] + 1
    y.name = "target"
    f = YfromX(LinearRegression()).set_config(remember_data=True)
    f.fit(y.iloc[:6], X=X.iloc[:6])
    batch_y, batch_X = y.iloc[6:9], X.iloc[6:]
    result = f.update_predict_single(
        batch_y.to_numpy() if numpy_y else batch_y,
        X=batch_X.to_numpy() if numpy_X else batch_X,
        fh=[1, 3],
    )
    assert f.cutoff[0] == index[8]
    pd.testing.assert_frame_equal(f._X, X)
    pd.testing.assert_frame_equal(f._y, y.iloc[:9].to_frame())
    np.testing.assert_allclose(np.asarray(result).ravel(), y.iloc[[9, 11]])


def test_pandas_update_preserves_explicit_labels():
    """An indexed update can still correct an earlier observation."""
    y = pd.Series([1.0, 2.0, 3.0, 4.0])
    f = NaiveForecaster(strategy="mean").set_config(remember_data=True).fit(y)
    f.update(pd.Series([8.0, 9.0], index=[2, 4]))
    pd.testing.assert_series_equal(f._y, pd.Series([1.0, 2.0, 8.0, 4.0, 9.0]))
    assert f.cutoff[0] == 4


def test_numpy_update_unknown_frequency():
    """An irregular datetime index needs explicit update dates."""
    index = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-06"])
    f = NaiveForecaster().fit(pd.Series([1.0, 2.0, 3.0], index=index))
    with pytest.raises(ValueError, match="explicit pandas index"):
        f.update(np.array([4.0]))
    assert f.cutoff[0] == index[-1]


def test_numpy_update_native_arrays():
    """Native array hooks keep the supplied dimension and dtype."""

    class _ArrayForecaster(BaseForecaster):
        _tags = {"y_inner_mtype": "np.ndarray", "X_inner_mtype": "np.ndarray"}

        def _fit(self, y, X, fh):
            return self

        def _update(self, y, X=None, update_params=True):
            self.batch_ = y, X
            return self

    y = np.arange(10, dtype=np.int32)
    X = y.astype(np.float32).reshape(-1, 1)
    f = _ArrayForecaster().fit(y[:6], X=X[:6], fh=1)
    f.update(y[6:], X=X[6:])
    for actual, expected in zip(f.batch_, [y[6:], X[6:]]):
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)


def test_numpy_update_checks_X_before_changing_history():
    """An incomplete predictor batch must leave fitted dates and types intact."""
    X = pd.DataFrame({"x": np.arange(10.0)})
    y = 2 * X["x"]
    f = YfromX(LinearRegression()).fit(y.iloc[:6], X=X.iloc[:6])
    expected = f.predict([1, 2], X=X.iloc[6:8])
    with pytest.raises(ValueError, match="indices"):
        f.update(y.iloc[6:9].to_numpy(), X=X.iloc[6:8].to_numpy())
    assert f.cutoff[0] == 5
    pd.testing.assert_series_equal(f.predict([1, 2], X=X.iloc[6:8]), expected)


def test_numpy_update_after_reordered_frame():
    """Unlabelled targets keep fit order after a labelled column permutation."""
    y = pd.DataFrame({"a": np.arange(6.0), "b": 10 * np.arange(6.0)})
    f = NaiveForecaster().set_config(remember_data=True).fit(y.iloc[:4])
    f.update(y.iloc[[4], ::-1])
    f.update(y.iloc[[5]].to_numpy())
    pd.testing.assert_frame_equal(f._y, y)
    np.testing.assert_array_equal(f.predict([1]), y.iloc[[5]].to_numpy())


@pytest.mark.parametrize("fit_format", ["array", "matrix", "series", "frame"])
def test_numpy_update_in_stream_wrapper(fit_format):
    """The wrapper and its delegate advance together for mixed input types."""
    X = pd.DataFrame({"driver": np.arange(10.0)})
    y = 3 * X["driver"] + 1
    train = {
        "array": y.to_numpy(),
        "matrix": y.to_frame().to_numpy(),
        "series": y,
        "frame": y.to_frame(),
    }[fit_format]
    f = UpdateRefitsEvery(YfromX(LinearRegression()), refit_interval=100)
    f.fit(train[:6], X=X.iloc[:6])
    for start in [6, 8]:
        stop = start + 2
        f.update(y.iloc[start:stop].to_numpy(), X=X.iloc[start:stop])
        assert f.cutoff[0] == f.forecaster_.cutoff[0] == stop - 1
        np.testing.assert_array_equal(np.asarray(f._y).ravel(), y.iloc[:stop])


def test_numpy_update_after_default_refit():
    """The default refit keeps the caller's column order for both y and X."""

    class _RefitForecaster(BaseForecaster):
        _tags = {"y_inner_mtype": "pd.DataFrame", "capability:multivariate": True}

        def _fit(self, y, X, fh):
            return self

    y = pd.DataFrame({"a": np.arange(6.0), "b": 10 * np.arange(6.0)})
    X = y.add_prefix("driver_")
    f = _RefitForecaster().set_config(remember_data=True, warnings="off")
    f.fit(y.iloc[:4], X=X.iloc[:4], fh=[1])
    f.update(y.iloc[[4], ::-1], X=X.iloc[[4], ::-1])
    f.update(y.iloc[[5]].to_numpy(), X=X.iloc[[5]].to_numpy())
    pd.testing.assert_frame_equal(f._y, y)
    pd.testing.assert_frame_equal(f._X, X)


@pytest.mark.parametrize("steps", [[3], [3, 4], [4], [3, 5]])
@pytest.mark.parametrize("remember_data", [False, True])
def test_numpy_update_after_unlabelled_frequency(steps, remember_data):
    """A short dated batch can continue the calendar or introduce a gap."""
    index = pd.date_range("2024-01-01", periods=8, freq="D", name="date")
    y = pd.Series(np.arange(8.0), index=index)
    f = NaiveForecaster().set_config(remember_data=remember_data).fit(y.iloc[:3])
    batch = y.iloc[steps].set_axis(pd.DatetimeIndex(index[steps], freq=None))
    f.update(batch)
    assert batch.index.freq is None
    assert f.cutoff[0] == batch.index[-1]
    if steps == list(range(3, 3 + len(steps))):
        f.update(np.array([8.0]))
        assert f.cutoff[0] == index[steps[-1] + 1]
        assert f.cutoff.freq == index.freq
    else:
        with pytest.raises(ValueError, match="explicit pandas index"):
            f.update(np.array([8.0]))
