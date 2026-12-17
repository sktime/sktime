"""Tests for exponential smoothing with linear decay."""

import numpy as np
import pandas as pd
import pytest

from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.esld import ESLD
from sktime.tests.test_switch import run_test_for_class

pytestmark = pytest.mark.skipif(
    not run_test_for_class(ESLD), reason="Run tests for ESLD when enabled."
)


def test_decay_and_recovery():
    """Decay to zero, stay there and recover using the full interval."""
    y = pd.Series([8, 0, 0, 0, 0, 0, 12, 0], name="orders")
    model = ESLD(alpha=0.25, beta=0.5).fit(y)
    # The second order follows five zeros. Q = 9 and A = (1 + 6) / 2.
    assert model.demand_ == 9
    assert model.interval_ == 3.5
    assert model.elapsed_ == 1
    rate = 9 / 3.5
    current = rate * (1 - 0.5 / 7)
    expected = pd.Series(
        [0, 8, 6, 4, 2, 0, 0, rate, current, current],
        index=[*range(9), 14],
        name=y.name,
    )
    fh = [*range(-7, 2), 7]
    pd.testing.assert_series_equal(model.predict(fh), expected)


@pytest.mark.parametrize("zeros", [0, 1, 5])
def test_first_order(zeros):
    """The first order initializes the interval and leaves earlier forecasts at zero."""
    y = pd.Series([0] * zeros + [6], dtype="Int64")
    model = ESLD().fit(y)
    np.testing.assert_array_equal(model.predict(fh=list(range(-zeros, 1))), 0)
    np.testing.assert_allclose(model.predict(fh=[1, 5]), 6 / (zeros + 1))


def test_dense_demand():
    """With demand every period the forecast is simple exponential smoothing."""
    y = pd.Series([0.5, 3, 2, 0.25, 8, 1.5])
    model = ESLD(alpha=0.35, beta=1).fit(y)
    expected = y.ewm(alpha=0.35, adjust=False).mean()
    np.testing.assert_allclose(model.predict(fh=list(range(-4, 2))), expected)


def test_missing_time_labels():
    """Use absolute timestamps to select the pre-observation forecasts."""
    y = pd.Series([2, 0, 8], index=[4, 6, 7])
    model = ESLD(alpha=1, beta=1).fit(y)
    fh = ForecastingHorizon([3, 4, 5, 6, 7, 10], is_relative=False)
    expected = pd.Series([np.nan, 0, np.nan, 2, 1, 4], index=fh.to_pandas())
    pd.testing.assert_series_equal(model.predict(fh), expected)


@pytest.mark.parametrize("split", [1, 3, 5, 7])
def test_update(split):
    """Splitting at any point, including before the first order, preserves forecasts."""
    dates = pd.period_range("2020-01", periods=10, freq="M")
    y = pd.Series([0, 0, 0, 12, 0, 0, 0, 0, 4, 0], index=dates, name="orders")
    model = ESLD(alpha=0.5, beta=0.75).fit(y.iloc[:split])
    if split <= 3:
        np.testing.assert_array_equal(model.predict(fh=[0, 1, 4]), 0)
    model.update(y.iloc[split:-1]).update(y.iloc[-1:])
    refit = model.clone().fit(y)
    fh = ForecastingHorizon(dates[[0, 3, 4, 7, 9]].append(dates[-2:] + 3))
    pd.testing.assert_series_equal(model.predict(fh), refit.predict(fh))
    assert model.get_fitted_params() == refit.get_fitted_params()


def test_frozen_update():
    """An update with frozen parameters moves the cutoff and keeps the level."""
    y = pd.Series([8, 0, 0, 20])
    model = ESLD(beta=0.5).fit(y.iloc[:2])
    params = model.get_fitted_params()
    model.update(y.iloc[2:], update_params=False)
    assert model.get_fitted_params() == params
    pd.testing.assert_series_equal(
        model.predict(fh=[-2, 0, 1, 3]),
        pd.Series([8.0, np.nan, 6.0, 6.0], index=[1, 3, 4, 6]),
    )


def test_overlapping_updates():
    """Expanding and sliding training windows count each observation once."""
    y = pd.Series([0, 4, 0, 0, 10, 0, 0, 2, 0])
    model = ESLD().fit(y.iloc[:4])
    model.update(y.iloc[:6]).update(y.iloc[4:]).update(y)
    refit = ESLD().fit(y)
    fh = [-7, -4, -2, 0, 1]
    pd.testing.assert_series_equal(model.predict(fh), refit.predict(fh))
    assert model.get_fitted_params() == refit.get_fitted_params()


@pytest.mark.parametrize("multivariate", [False, True])
@pytest.mark.parametrize("combined", [False, True])
def test_array_update(multivariate, combined):
    """The entire unlabelled batch contributes to the new forecast."""
    y = np.array([0, 4, 0, 0, 10, 0, 0, 2, 0])
    if multivariate:
        y = np.column_stack([y, y[::-1]])
    model = ESLD().fit(y[:4]).update(y[4:7])
    fh = [-8, -4, -1, 0, 1, 3]
    if combined:
        actual = model.update_predict_single(y[7:], fh=fh)
    else:
        actual = model.update(y[7:]).predict(fh)
    np.testing.assert_allclose(actual, ESLD().fit(y).predict(fh))


@pytest.mark.parametrize("combined", [False, True])
def test_array_cutoff(combined):
    """Relative and absolute horizons share one origin across array batches."""
    model = ESLD(beta=0.5).fit(np.array([8, 0, 0, 0]))
    if combined:
        actual = model.update_predict_single(np.array([0]), fh=[1])
    else:
        actual = model.update(np.array([0])).predict([1])
    assert model.cutoff[0] == 4
    absolute = ForecastingHorizon(model.cutoff + 1, is_relative=False)
    np.testing.assert_array_equal(actual, 0)
    np.testing.assert_array_equal(actual, model.predict(absolute))


def test_frozen_array_update():
    """Frozen rows advance the origin and keep their positions in history."""
    model = ESLD(beta=0.5).fit(np.array([8, 0]))
    model.update(np.zeros(4), update_params=False)
    assert model.cutoff[0] == 5
    np.testing.assert_allclose(model.predict([0, 1]).ravel(), [np.nan, 6])
    model.update(np.array([0]))
    assert model.cutoff[0] == 6
    expected = [8, np.nan, np.nan, 6, 4]
    np.testing.assert_allclose(model.predict([-5, -4, -1, 0, 1]).ravel(), expected)


@pytest.mark.parametrize("combined", [False, True])
def test_array_panel_update(combined):
    """Each instance in a NumPy panel receives the new periods."""
    y = np.array(
        [[[8, 0, 0, 0, 0], [0, 0, 0, 0, 5]], [[2, 0, 4, 0, 6], [5, 1, 0, 0, 0]]]
    )
    model = ESLD(beta=0.5).fit(y[:, :, :-1])
    fh = [-2, 0, 1, 4]
    if combined:
        actual = model.update_predict_single(y[:, :, -1:], fh=fh)
    else:
        actual = model.update(y[:, :, -1:]).predict(fh)
    assert model.cutoff[0] == 4
    np.testing.assert_allclose(actual, model.clone().fit(y).predict(fh))
    np.testing.assert_array_equal(actual[0, 0], [6, 2, 0, 0])


def test_panel_replay_then_array():
    """Replaying labelled rows preserves the origin for the next array."""
    dates = pd.period_range("2022-05", periods=4, freq="M")
    index = pd.MultiIndex.from_product([["south", "north"], dates])
    y = pd.DataFrame({"sales": [8, 0, 0, 0, 4, 0, 0, 0]}, index=index)
    model = ESLD(beta=0.5).fit(y).update(y.iloc[[0, 1, 4, 5]])
    assert model.cutoff[0] == dates[-1]
    model.update(np.zeros((2, 1, 1)))
    assert model.cutoff[0] == dates[-1] + 1
    np.testing.assert_array_equal(model.predict([1]), 0)


def test_panel_order_after_replay():
    """A replay cannot redefine the instance or item order of later arrays."""
    index = pd.MultiIndex.from_product([["south", "north"], range(3)])
    y = pd.DataFrame({"x": [1] * 6, "y": [2] * 6}, index=index)
    model = ESLD(alpha=1, beta=1).fit(y)
    model.update(y.iloc[[3, 4, 5, 0, 1, 2], ::-1])
    batch = np.array([[[10], [20]], [[30], [40]]])
    model.update(batch)
    np.testing.assert_array_equal(model.predict([1]), batch)
    assert list(model.forecasters_.index) == ["south", "north"]


@pytest.mark.parametrize("replay", [1, 4])
def test_unequal_panel_history(replay):
    """The shorter series can advance while the panel endpoint stays fixed."""
    index = pd.MultiIndex.from_tuples(
        [("a", i) for i in range(5)] + [("b", i) for i in range(3)]
    )
    y = pd.DataFrame({"demand": np.ones(8)}, index=index)
    model = ESLD(alpha=1, beta=1).set_config(remember_data=True).fit(y)
    new_index = pd.MultiIndex.from_tuples([("a", replay), ("b", 3)])
    model.update(pd.DataFrame({"demand": [99.0, 3.0]}, index=new_index))
    assert model.cutoff[0] == 4
    assert model._y.loc[("a", replay), "demand"] == 1
    assert model._y.loc[("b", 3), "demand"] == 3
    np.testing.assert_array_equal(model.predict([1])["demand"], [1, 3])
    # A positional panel shares a single time axis after the latest cutoff.
    batch = np.array([[[5]], [[6]]])
    model.update(batch)
    assert model._y.loc[("a", 5), "demand"] == 5
    assert model._y.loc[("b", 5), "demand"] == 6
    np.testing.assert_array_equal(model.predict([1]), batch)


@pytest.mark.parametrize("shape", [(2, 1), (1, 1, 2), (2, 3, 2)])
def test_incompatible_panel_batch(shape):
    """A mismatched panel must leave the fitted model usable."""
    model = ESLD().fit(np.ones((2, 1, 4)))
    expected = model.predict([1])
    with pytest.raises(ValueError, match="same"):
        model.update(np.zeros(shape))
    np.testing.assert_array_equal(model.predict([1]), expected)


def test_unequal_panel_calendar():
    """Short positional batches retain the common datetime frequency."""
    dates = pd.date_range("2022-01-01", periods=8, freq="D")
    index = pd.MultiIndex.from_product([["a", "b"], dates[:6]])[:-2]
    model = ESLD().fit(pd.DataFrame({"orders": 1}, index=index))
    for _ in range(2):
        model.update(np.ones((2, 1, 1)))
    assert model.forecasters_.loc["a"].iloc[0].cutoff[0] == dates[7]
    assert model.forecasters_.loc["b"].iloc[0].cutoff[0] == dates[7]


def test_replay():
    """An entirely old labelled batch preserves the forecast origin."""
    y = pd.Series([8, 0, 0, 0, 0])
    model = ESLD(beta=0.5).set_config(remember_data=True).fit(y)
    model.update(y.iloc[:2])
    assert model.cutoff[0] == 4
    pd.testing.assert_frame_equal(model._y, y.to_frame())
    fh = ForecastingHorizon([2, 5], is_relative=False)
    np.testing.assert_array_equal(model.predict(fh), [6, 0])


@pytest.mark.parametrize(
    "index",
    [
        pd.period_range("2021-01", periods=5, freq="M"),
        pd.date_range("2021-01", periods=5, freq="D"),
        pd.RangeIndex(31, 36),
    ],
)
def test_mixed_updates(index):
    """NumPy batches continue the fitted calendar before labelled updates resume."""
    y = pd.Series([8, 0, 0, 0, 4], index=index, name="demand")
    model = ESLD(beta=0.5).fit(y.iloc[:2])
    model.update(y.iloc[2:3].to_numpy())
    fh = ForecastingHorizon(index, is_relative=False)
    np.testing.assert_array_equal(model.predict(fh).ravel(), [0, 8, 6, 4, 4])
    model.update(y.iloc[3:])
    pd.testing.assert_series_equal(model.predict(fh), model.clone().fit(y).predict(fh))


def test_irregular_dates_require_labels():
    """Reject positional updates when the next date is ambiguous."""
    index = pd.to_datetime(["2021-01-01", "2021-01-04", "2021-02-12"])
    y = pd.Series([8, 0, 0], index=index)
    model = ESLD().fit(y)
    fh = ForecastingHorizon(index)
    expected = model.predict(fh)
    with pytest.raises(ValueError, match="dated updates"):
        model.update(np.array([1]))
    assert model.cutoff[0] == index[-1]
    pd.testing.assert_series_equal(model.predict(fh), expected)


def test_multiple_items():
    """Order intervals and sizes are specific to each item."""
    y = pd.DataFrame({"spare": [0, 0, 9], "kit": [8, 0, 0], "other": [0, 0, 0]})
    model = ESLD(beta=0.5).fit(y)
    expected = pd.DataFrame(
        {"spare": [0.0, 3.0], "kit": [6.0, 4.0], "other": [0.0, 0.0]}, index=[2, 6]
    )
    pd.testing.assert_frame_equal(model.predict(fh=[0, 4]), expected)
    batch = pd.DataFrame({"other": [2], "kit": [0], "spare": [4]}, index=[3])
    model.update(batch)
    refit = model.clone().fit(pd.concat([y, batch]))
    pd.testing.assert_frame_equal(model.predict([0, 1]), refit.predict([0, 1]))


@pytest.mark.parametrize("columns", [["kit"], ["kit", "other"]])
def test_changed_items(columns):
    """Changing the set of items requires a new fit."""
    model = ESLD().fit(pd.DataFrame({"spare": [4, 0], "kit": [0, 3]}))
    with pytest.raises(ValueError, match="item"):
        model.update(pd.DataFrame(0, index=[2], columns=columns))


@pytest.mark.parametrize("name", ["alpha", "beta"])
@pytest.mark.parametrize("value", [0, -0.1, 1.1, np.nan, True, "0.1"])
def test_invalid_weight(name, value):
    """Check both smoothing weights at construction."""
    with pytest.raises(ValueError, match=name):
        ESLD(**{name: value})


@pytest.mark.parametrize("value", [-1, np.inf, -np.inf])
def test_invalid_demand(value):
    """Demand must be finite, real and non-negative."""
    with pytest.raises(ValueError, match="demand"):
        ESLD().fit(pd.Series([2, 0, value]))
