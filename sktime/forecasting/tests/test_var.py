"""Tests the VAR model."""

__author__ = ["thayeylolu"]
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.forecasting.base import ForecastingHorizon

#
from sktime.forecasting.var import VAR
from sktime.split import temporal_train_test_split
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(VAR),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_VAR_against_statsmodels():
    """Compares Sktime's and Statsmodel's VAR."""
    from statsmodels.tsa.api import VAR as _VAR

    pandas2 = _check_soft_dependencies("pandas>=2.0.0", severity="none")
    if pandas2:
        freq = "ME"
    else:
        freq = "M"

    index = pd.date_range(start="2005", end="2006-12", freq=freq)
    df = pd.DataFrame(
        np.random.randint(0, 100, size=(23, 2)),
        columns=list("AB"),
        index=pd.PeriodIndex(index),
    )
    train, test = temporal_train_test_split(df)
    sktime_model = VAR()
    fh = ForecastingHorizon([1, 3, 4, 5, 7, 9])
    sktime_model.fit(train)
    y_pred = sktime_model.predict(fh=fh)

    stats = _VAR(train)
    stats_fit = stats.fit()
    fh_int = fh.to_relative(train.index[-1])
    lagged = stats_fit.k_ar
    y_pred_stats = stats_fit.forecast(train.values[-lagged:], steps=fh_int[-1])
    new_arr = []
    for i in fh_int:
        new_arr.append(y_pred_stats[i - 1])
    assert_allclose(y_pred, new_arr)


def _make_var_data():
    """Return two correlated targets with two known future predictors."""
    rng = np.random.RandomState(42)
    index = pd.period_range("2015-01", periods=67, freq="M", name="month")
    X = pd.DataFrame(rng.normal(size=(67, 2)), index=index, columns=["temp", "wind"])
    y = pd.DataFrame(
        X.iloc[:60].to_numpy() @ [[3, -2], [1, 0.5]] + 0.05 * rng.normal(size=(60, 2)),
        index=index[:60],
        columns=["demand", "supply"],
    )
    return y, X


@pytest.mark.skipif(not run_test_for_class(VAR), reason="run if changed")
@pytest.mark.parametrize("absolute", [True, False])
@pytest.mark.parametrize("integer_index", [True, False])
def test_var_exogenous_forecasts(absolute, integer_index):
    """Compare point and interval forecasts with a direct statsmodels fit."""
    from statsmodels.tsa.api import VAR as StatsmodelsVAR

    y, X = _make_var_data()
    if integer_index:
        X.index = pd.RangeIndex(100, 100 + len(X))
        y.index = X.index[: len(y)]
    future = X.iloc[60:65]
    rows = [0, 2, 4]
    index = future.index[rows]
    fh = ForecastingHorizon(index, is_relative=False) if absolute else [1, 3, 5]
    model = StatsmodelsVAR(y.to_numpy(), exog=X.iloc[:60].to_numpy()).fit(maxlags=2)
    forecaster = VAR(maxlags=2).fit(y, X=X)

    # The prediction frame includes history, later dates and reordered columns.
    X_pred = X[["wind", "temp"]]
    pred = forecaster.predict(fh, X=X_pred)
    coverages = [0.9, 0.5]
    intervals = forecaster.predict_interval(fh, X=X_pred, coverage=coverages)
    pd.testing.assert_index_equal(pred.index, index, exact="equiv")
    pd.testing.assert_index_equal(intervals.index, index, exact="equiv")
    for coverage in coverages:
        point, lower, upper = model.forecast_interval(
            y.to_numpy()[-2:],
            steps=5,
            alpha=1 - coverage,
            exog_future=future.to_numpy(),
        )
        assert_allclose(pred, point[rows])
        for i, col in enumerate(y.columns):
            assert_allclose(intervals[col, coverage, "lower"], lower[rows, i])
            assert_allclose(intervals[col, coverage, "upper"], upper[rows, i])

    # In-sample steps use fitted values and need no historical X at prediction.
    mixed = forecaster.predict([-1, 0, 3], X=future)
    assert_allclose(mixed.iloc[:2], model.fittedvalues[-2:])
    assert_allclose(mixed.iloc[2], pred.iloc[1])


@pytest.mark.skipif(not run_test_for_class(VAR), reason="run if changed")
@pytest.mark.parametrize("method", ["predict", "predict_interval"])
def test_var_missing_future_predictors(method):
    """Recursive forecasts require the intervening predictors even for sparse fh."""
    y, X = _make_var_data()
    forecaster = VAR(maxlags=2).fit(y, X=X.loc[y.index])
    predict = getattr(forecaster, method)
    with pytest.raises(ValueError, match="X"):
        predict([1, 3])
    with pytest.raises(ValueError, match="2020-02"):
        predict([1, 3], X=X.iloc[[60, 62]])
    with pytest.raises(ValueError, match="wind"):
        predict([1, 3], X=X.iloc[60:63][["temp"]])


@pytest.mark.skipif(not run_test_for_class(VAR), reason="run if changed")
@pytest.mark.parametrize("univariate", [True, False])
def test_var_exogenous_arrays(univariate):
    """Unlabelled future predictors start at step one and may extend beyond fh."""
    y, X = _make_var_data()
    if univariate:
        X = X["temp"]
    expected = VAR(maxlags=2).fit(y, X=X.loc[y.index]).predict([2, 4], X=X.iloc[60:])
    forecaster = VAR(maxlags=2).fit(y.to_numpy(), X=X.iloc[:60].to_numpy())
    pred = forecaster.predict([2, 4], X=X.iloc[60:].to_numpy())
    assert_allclose(pred, expected)
    with pytest.raises(ValueError, match="4 rows"):
        forecaster.predict([2, 4], X=X.iloc[60:62].to_numpy())
    with pytest.raises(ValueError, match="columns"):
        forecaster.predict([2, 4], X=np.ones((4, 3)))


@pytest.mark.skipif(not run_test_for_class(VAR), reason="run if changed")
def test_var_exogenous_horizon_frequency():
    """Use an explicit forecast frequency when the training index has a gap."""
    from statsmodels.tools.sm_exceptions import ValueWarning

    y, X = _make_var_data()
    X.index = pd.date_range("2020-01-01", periods=len(X) + 1, freq="D").delete(16)
    y.index = X.index[: len(y)]
    with pytest.warns(ValueWarning, match="A date index has been provided"):
        forecaster = VAR(maxlags=2).fit(y, X=X.loc[y.index])
    fh = ForecastingHorizon([1, 3], freq="D")
    future = X.iloc[60:63]
    expected = future.index[[0, 2]]
    assert forecaster.predict(fh, X=future).index.equals(expected)
    assert forecaster.predict_interval(fh, X=future).index.equals(expected)
