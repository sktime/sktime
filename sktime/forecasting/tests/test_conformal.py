"""Tests for the ConformalIntervals probability wrapper."""

import pytest

from sktime.datasets import load_airline
from sktime.datatypes import check_is_mtype
from sktime.forecasting.conformal import ConformalIntervals
from sktime.forecasting.naive import NaiveForecaster
from sktime.tests.test_switch import run_test_for_class

__author__ = ["fkiraly"]


@pytest.mark.skipif(
    not run_test_for_class(ConformalIntervals),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_conformal_standard():
    """Tests standard use of the conformal intervals adapter."""
    y = load_airline()
    forecaster = NaiveForecaster(strategy="drift")

    conformal_forecaster = ConformalIntervals(forecaster)
    conformal_forecaster.fit(y, fh=3)
    pred_int = conformal_forecaster.predict_interval()

    assert check_is_mtype(pred_int, "pred_interval", "Proba", msg_return_dict="list")


@pytest.mark.skipif(
    not run_test_for_class(ConformalIntervals),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_conformal_with_gscv():
    """With ForecastingGridSearchCV and parameter plugin."""
    from sktime.forecasting.model_selection import ForecastingGridSearchCV
    from sktime.param_est.plugin import PluginParamsForecaster
    from sktime.split import ExpandingWindowSplitter

    y = load_airline()

    # part 1 = grid search
    cv = ExpandingWindowSplitter(fh=3)
    forecaster = NaiveForecaster()
    param_grid = {"strategy": ["last", "mean", "drift"]}
    gscv = ForecastingGridSearchCV(
        forecaster=forecaster,
        param_grid=param_grid,
        cv=cv,
    )

    # part 2 = plug in results of grid search into conformal intervals estimator
    conformal_with_fallback = ConformalIntervals(NaiveForecaster())
    gscv_with_conformal = PluginParamsForecaster(
        gscv,
        conformal_with_fallback,
        params={"forecaster": "best_forecaster"},
    )

    gscv_with_conformal.fit(y, fh=3)

    y_pred_quantiles = gscv_with_conformal.predict_quantiles()

    assert check_is_mtype(
        y_pred_quantiles, "pred_quantiles", "Proba", msg_return_dict="list"
    )


@pytest.mark.skipif(
    not run_test_for_class(ConformalIntervals),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_conformal_with_hierarchical():
    """Test ConformalIntervals with a wrapped estimator of hierarchical mtype.

    Failure case of bug #5092.
    """
    from sklearn.linear_model import LinearRegression

    from sktime.forecasting.compose import ForecastX, make_reduction
    from sktime.split import temporal_train_test_split
    from sktime.utils._testing.hierarchical import _make_hierarchical

    df = _make_hierarchical(
        hierarchy_levels=(2, 3),
        max_timepoints=25,
        min_timepoints=25,
        n_columns=4,
        all_positive=True,
        random_state=0,
    )

    y = df[["c0", "c1"]]
    X = df[["c2", "c3"]]

    y_train, y_test, X_train, X_test = temporal_train_test_split(y, X=X, test_size=5)

    regressor = LinearRegression()
    endogenous_model = make_reduction(regressor, pooling="global")

    exogenous_model = NaiveForecaster()

    forecaster = ConformalIntervals(
        ForecastX(endogenous_model.clone(), exogenous_model.clone()), initial_window=15
    )

    forecaster.fit(y_train, X=X_train, fh=range(1, 3))

    forecaster.predict(X=X_test)
    forecaster.predict_interval(X=X_test)


@pytest.mark.skipif(
    not run_test_for_class(ConformalIntervals),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_conformal_threshold_is_finite_sample_order_statistic():
    """Threshold is the ceil((m+1)(1-alpha))-th smallest residual. See #10758."""
    import numpy as np

    f = ConformalIntervals(NaiveForecaster(), method="conformal")
    abs_resids = np.array([9.0, 1.0, 8.0, 2.0, 7.0, 3.0, 6.0, 4.0, 5.0])  # m = 9

    # (9 + 1) * 0.9 = 9 -> 9th smallest; (9 + 1) * 0.5 = 5 -> 5th smallest;
    # (9 + 1) * 0.7 = 7 exactly, which float error must not push to rank 8
    out = f._conformal_threshold(abs_resids, [0.9, 0.5, 0.7])
    np.testing.assert_array_equal(out, [9.0, 5.0, 7.0])

    # a level just above 0.7 is a genuine rank increment, so rank 8, not 7
    out = f._conformal_threshold(abs_resids, [0.700000000001])
    np.testing.assert_array_equal(out, [8.0])

    # (9 + 1) * 0.95 = 9.5 and (9 + 1) * 0.900000000001 > 9 -> rank 10 > m
    with pytest.warns(UserWarning, match="too few"):
        out = f._conformal_threshold(abs_resids, [0.95, 0.900000000001])
    assert np.isinf(out).all()


@pytest.mark.skipif(
    not run_test_for_class(ConformalIntervals),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("method", ["conformal", "conformal_bonferroni"])
def test_conformal_halfwidth_is_a_calibration_residual(method):
    """Half-width is an observed residual, not an interpolated value. See #10758."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    y = pd.Series(rng.standard_normal(60))
    f = ConformalIntervals(
        NaiveForecaster(strategy="mean"), method=method, initial_window=10
    )
    f.fit(y, fh=[1, 2])
    y_pred = f.predict()
    pred_int = f.predict_interval(coverage=0.8)

    abs_resids = np.abs(f.residuals_matrix_.to_numpy(dtype=float))
    abs_resids = abs_resids[~np.isnan(abs_resids)]
    for i in range(len(y_pred)):
        upper = pred_int.iloc[i].xs("upper", level=-1).iloc[0]
        halfwidth = upper - y_pred.iloc[i]
        assert np.isclose(abs_resids, halfwidth).any()


@pytest.mark.skipif(
    not run_test_for_class(ConformalIntervals),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "method", ["conformal", "conformal_bonferroni", "empirical_residual"]
)
def test_abs_residual_median_is_point_prediction(method):
    """Median of a symmetric abs-residual interval is the point prediction."""
    import warnings

    import numpy as np
    import pandas as pd

    # one calibration residual at horizon 3, where the Bonferroni level at
    # coverage 0 has no finite conformal threshold
    y = pd.Series([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    f = ConformalIntervals(
        NaiveForecaster(strategy="last"), method=method, initial_window=2
    )
    f.fit(y, fh=[1, 2, 3])
    with warnings.catch_warnings():
        # the median needs no threshold, so it must not warn about one
        warnings.filterwarnings("error", message=".*too few.*")
        median = f.predict_quantiles(alpha=[0.5]).to_numpy(dtype=float).ravel()
    np.testing.assert_allclose(median, f.predict().to_numpy(dtype=float))

    # a request mixing the median with a nonzero coverage still warns
    if method != "empirical_residual":
        with pytest.warns(UserWarning, match="too few"):
            f.predict_quantiles(alpha=[0.05, 0.5])
