# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for DoubleMLForecaster."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from sktime.forecasting.causal import DoubleMLForecaster
from sktime.forecasting.compose import YfromX
from sktime.forecasting.naive import NaiveForecaster
from sktime.split import ExpandingWindowSplitter
from sktime.tests.test_switch import run_test_for_class

pytestmark = pytest.mark.skipif(
    not run_test_for_class(DoubleMLForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)


def _make_data(n=40, hierarchical=False):
    """Make sales data where the effect of price changes after 20 days."""
    index = pd.date_range("2020-01-01", periods=n, freq="D")
    rng = np.random.default_rng(0)
    demand = rng.normal(size=n)
    price = 0.5 * demand + rng.normal(size=n)
    effect = np.where(np.arange(n) < 20, 2.0, 5.0)
    y = pd.DataFrame({"sales": 3 * demand + effect * price}, index=index)
    X = pd.DataFrame({"price": price, "demand": demand}, index=index)
    if hierarchical:
        y = pd.concat({"a": y, "b": 2 * y}, names=["store", "date"])
        X = pd.concat({"a": X, "b": X}, names=["store", "date"])
    return y, X


def _split(data, start, stop):
    """Select rows by position in time."""
    dates = data.index.get_level_values(-1)
    return data[dates.isin(dates.unique()[start:stop])]


def _regression():
    return DoubleMLForecaster(
        outcome_fcst=YfromX(LinearRegression()),
        treatment_fcst=YfromX(LinearRegression()),
        residual_fcst=YfromX(LinearRegression()),
        exposure_vars=["price"],
    )


def _default_residual():
    return DoubleMLForecaster(
        outcome_fcst=NaiveForecaster(),
        treatment_fcst=NaiveForecaster(),
        exposure_vars=["price"],
    )


@pytest.mark.parametrize("hierarchical", [False, True])
@pytest.mark.parametrize("make_forecaster", [_regression, _default_residual])
def test_update_matches_fit_on_all_data(make_forecaster, hierarchical):
    """Updating with new data gives the same forecast as fitting on all of it."""
    y, X = _make_data(hierarchical=hierarchical)
    X_future = _split(X, 35, 37)

    updated = make_forecaster().fit(_split(y, 0, 30), X=_split(X, 0, 30), fh=[1, 2])
    updated.update(_split(y, 30, 33), X=_split(X, 30, 33))
    updated.update(_split(y, 33, 35), X=_split(X, 33, 35))

    fitted = make_forecaster().fit(_split(y, 0, 35), X=_split(X, 0, 35), fh=[1, 2])

    pd.testing.assert_frame_equal(
        updated.predict(X=X_future), fitted.predict(X=X_future)
    )


@pytest.mark.parametrize("update_params", [True, False])
def test_update_predict_with_exogenous(update_params):
    """In update_predict, X has more rows than the y passed to each update."""
    y, X = _make_data()
    cv = ExpandingWindowSplitter(fh=[1], initial_window=5, step_length=5)
    forecaster = _regression().fit(y[:20], X=X[:20], fh=[1])
    y_pred = forecaster.update_predict(
        y[20:], cv=cv, X=X[20:], update_params=update_params
    )
    assert list(y_pred.index) == list(y.index[[25, 30, 35]])

    if update_params:
        fitted = _regression().fit(y[:35], X=X[:35], fh=[1])
        expected = fitted.predict(X=X[35:36])
        np.testing.assert_allclose(y_pred.iloc[-1], expected.iloc[0])


def test_update_without_refit():
    """With update_params=False, only the data seen by the components changes."""
    y, X = _make_data()
    forecaster = _regression().fit(y[:20], X=X[:20], fh=[1])
    coefs = forecaster.residual_fcst_.estimator_.coef_.copy()

    forecaster.update(y[20:35], X=X[20:35], update_params=False)

    assert (forecaster.residual_fcst_.estimator_.coef_ == coefs).all()
    assert forecaster.predict(X=X[35:36]).index[0] == y.index[35]


def test_update_without_refit_passes_residuals():
    """The residual forecaster is updated with residuals, not with y."""
    y, X = _make_data()
    y["sales"] = np.arange(40.0)
    forecaster = DoubleMLForecaster(
        NaiveForecaster(), NaiveForecaster(), NaiveForecaster(), exposure_vars=["price"]
    )
    forecaster.fit(y[:30], X=X[:30], fh=[1])
    forecaster.update(y[30:35], X=X[30:35], update_params=False)

    # last value is 34, and the last one-step error of the naive forecast is 1
    assert forecaster.predict(X=X[35:36]).iloc[0, 0] == 35


@pytest.mark.parametrize("update_params", [True, False])
@pytest.mark.parametrize("X_in_fit", [True, False])
def test_update_raises_if_X_presence_differs_from_fit(X_in_fit, update_params):
    """A rejected update leaves the forecaster usable for a correct update."""
    y, X = _make_data()

    def _X(start, stop, passed=X_in_fit):
        return X[start:stop] if passed else None

    forecaster = _default_residual().fit(y[:30], X=_X(0, 30), fh=[1])
    with pytest.raises(ValueError, match="both fit and update"):
        forecaster.update(
            y[30:35], X=_X(30, 35, passed=not X_in_fit), update_params=update_params
        )

    forecaster.update(y[30:35], X=_X(30, 35))
    fitted = _default_residual().fit(y[:35], X=_X(0, 35), fh=[1])
    pd.testing.assert_frame_equal(
        forecaster.predict(X=_X(35, 36)), fitted.predict(X=_X(35, 36))
    )
