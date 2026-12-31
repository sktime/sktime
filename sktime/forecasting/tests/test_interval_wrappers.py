# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests the conformal interval wrapper."""

__author__ = ["fkiraly", "bethrice44"]

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from sktime.datasets import load_airline
from sktime.datatypes import convert_to, scitype_to_mtype
from sktime.forecasting.compose import DirectReductionForecaster, YfromX
from sktime.forecasting.conformal import ConformalIntervals
from sktime.forecasting.exp_smoothing import ExponentialSmoothing
from sktime.forecasting.model_evaluation import evaluate
from sktime.forecasting.naive import NaiveForecaster, NaiveVariance
from sktime.performance_metrics.forecasting.probabilistic import PinballLoss
from sktime.split import ExpandingWindowSplitter, SlidingWindowSplitter
from sktime.tests.test_switch import run_test_for_class, run_test_module_changed

INTERVAL_WRAPPERS = [ConformalIntervals, NaiveVariance]
CV_SPLITTERS = [SlidingWindowSplitter, ExpandingWindowSplitter]
EVALUATE_STRATEGY = ["update", "refit"]
SAMPLE_FRACS = [None, 0.5]
MTYPES_SERIES = scitype_to_mtype("Series", softdeps="present")


@pytest.mark.skipif(
    not run_test_for_class(INTERVAL_WRAPPERS)
    and not run_test_module_changed("sktime.datatypes"),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("mtype", MTYPES_SERIES)
@pytest.mark.parametrize("override_y_mtype", [True, False])
@pytest.mark.parametrize("wrapper", INTERVAL_WRAPPERS)
def test_wrapper_series_mtype(wrapper, override_y_mtype, mtype):
    """Test that interval wrappers behave nicely with different internal y_mtypes.

    The wrappers require y to be pd.Series, and the internal estimator can have
    a different internal mtype.

    We test all interval wrappers in sktime (wrapper).

    We test once with an internal forecaster that needs pd.DataFrame conversion,
    and one that accepts pd.Series.
    We do this with a trick: the vanilla NaiveForecaster can accept both; we mimic a
    "pd.DataFrame only" forecaster by restricting its y_inner_mtype tag to pd.Series.
    """
    y = load_airline()
    y = convert_to(y, to_type=mtype)

    f = NaiveForecaster()

    if override_y_mtype:
        f.set_tags(**{"y_inner_mtype": "pd.DataFrame"})

    interval_forecaster = wrapper(f)
    interval_forecaster.fit(y, fh=3)
    pred_int = interval_forecaster.predict_interval()

    assert isinstance(pred_int, pd.DataFrame)
    assert len(pred_int) == 3

    pred_var = interval_forecaster.predict_var()

    assert isinstance(pred_var, pd.DataFrame)
    assert len(pred_var) == 3


@pytest.mark.skipif(
    not run_test_for_class(INTERVAL_WRAPPERS + [evaluate]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("wrapper", INTERVAL_WRAPPERS)
@pytest.mark.parametrize("splitter", CV_SPLITTERS)
@pytest.mark.parametrize("strategy", EVALUATE_STRATEGY)
@pytest.mark.parametrize("sample_frac", SAMPLE_FRACS)
def test_evaluate_with_window_splitters(wrapper, splitter, strategy, sample_frac):
    """Test interval wrappers with different strategies and cross validators.

    The wrapper does some internal sliding window cross-validation to calculate the
    `residuals_matrix`, which means the initial cross-validation can cause issues.

    This checks refit and update strategies as well as expanding and sliding window
    splitters.
    """
    y = load_airline()[:60]

    if splitter == SlidingWindowSplitter:
        cv = splitter(
            fh=np.arange(1, 7),
            window_length=24,
            step_length=6,
        )
    elif splitter == ExpandingWindowSplitter:
        cv = splitter(
            fh=np.arange(1, 7),
            initial_window=24,
            step_length=6,
        )

    f = NaiveForecaster()

    if wrapper == ConformalIntervals:
        interval_forecaster = wrapper(f, initial_window=12, sample_frac=sample_frac)
    else:
        interval_forecaster = wrapper(f, initial_window=12)

    results = evaluate(
        forecaster=interval_forecaster,
        cv=cv,
        y=y,
        X=None,
        strategy=strategy,
        scoring=PinballLoss(alpha=[0.1, 0.5, 0.9]),
        return_data=True,
        error_score="raise",
        backend=None,
    )

    assert len(results) == 6
    assert not results.test_PinballLoss.isna().any()


@pytest.mark.skipif(not run_test_for_class(NaiveVariance), reason="run if changed")
@pytest.mark.parametrize("fh_in_fit", [True, False])
def test_naive_variance_duplicate_timestamps(fh_in_fit):
    """Skip windows with duplicate target dates and keep later valid residuals."""
    y = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], index=[1, 2, 3, 3, 4, 5])
    model = NaiveVariance(NaiveForecaster(strategy="mean"))
    model.fit(y, fh=[1] if fh_in_fit else None)

    np.testing.assert_allclose(model.predict(fh=[1]), [y.mean()])
    # Only the window starting at 4 contributes to the first upper diagonal.
    expected = (6.0 - y.iloc[:4].mean()) ** 2
    np.testing.assert_allclose(model.predict_var(fh=[1]), [[expected]])


@pytest.mark.skipif(not run_test_for_class(NaiveVariance), reason="run if changed")
@pytest.mark.parametrize("fh_in_fit", [True, False])
def test_naive_variance_exogenous(fh_in_fit):
    """An exact linear relation with X gives zero variance in every window."""
    index = pd.period_range("2021-01", periods=13, freq="M")
    X = pd.DataFrame({"temperature": np.arange(13.0)}, index=index)
    y = (2 * X["temperature"] + 1).rename("load")
    fh = [1, 3]
    model = NaiveVariance(YfromX(LinearRegression()), initial_window=3)
    model.fit(y.iloc[:10], X=X.iloc[:10], fh=fh if fh_in_fit else None)

    var = model.predict_var(fh=fh, X=X.iloc[10:])
    pd.testing.assert_index_equal(var.index, index[[10, 12]])
    np.testing.assert_allclose(var, 0, atol=1e-12)


@pytest.mark.skipif(not run_test_for_class(NaiveVariance), reason="run if changed")
def test_naive_variance_exogenous_integer_index():
    """Calibration uses the same absolute target dates in fit and predict."""
    X = pd.DataFrame(
        {"x": np.random.default_rng(42).normal(size=12)}, index=pd.RangeIndex(10, 22)
    )
    y = (2 * X["x"] + 1).rename("y")
    y.iloc[-1] += 5  # This error is held out in every calibration window.
    forecaster = DirectReductionForecaster(LinearRegression(), window_length=1)
    model = NaiveVariance(forecaster, initial_window=9).fit(y, X=X, fh=[1, 2])

    expected = [[0, 0, 5], [np.nan, 0, 5], [np.nan, np.nan, 5]]
    np.testing.assert_allclose(model.residuals_matrix_, expected, atol=1e-12)


@pytest.mark.skipif(
    not run_test_for_class([NaiveVariance, ExponentialSmoothing]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_naive_variance_exponential_smoothing_short_series():
    """Test NaiveVariance with ExponentialSmoothing on short time series.

    This test addresses issue #10943 where statsmodels 0.15.0+ raises
    NotImplementedError instead of ValueError for insufficient data,
    which was not caught by NaiveVariance's exception handling.

    The fix in NaiveVariance._compute_sliding_residuals now catches both
    ValueError and NotImplementedError when fitting on sliding windows,
    treating them as equivalent skippable failures.

    The test uses a 3-element series with a 2-step forecast horizon, which
    causes NaiveVariance to attempt fitting on windows as small as 1 element,
    triggering the error path.
    """
    index = pd.date_range("2020-01-01", periods=3, freq=pd.offsets.MonthEnd())
    y = pd.Series([100, 110, 105], index=index)

    forecaster = ExponentialSmoothing()
    my_forecaster_with_proba = NaiveVariance(forecaster)

    my_forecaster_with_proba.fit(y, fh=2)
    pred_var = my_forecaster_with_proba.predict_var()

    assert isinstance(pred_var, pd.DataFrame)
    assert len(pred_var) == 2
