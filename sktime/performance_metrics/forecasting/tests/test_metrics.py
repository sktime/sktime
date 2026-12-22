# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for some metrics."""
# currently this consists entirely of doctests from _classes and _functions
# since the numpy output print changes between versions

import numpy as np
import pandas as pd
import pytest
from skbase.utils.dependencies import _check_estimator_deps

from sktime.tests.test_switch import run_test_module_changed


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_gmse_class():
    """Doctest from GeometricMeanSquaredError."""
    from sktime.performance_metrics.forecasting import GeometricMeanSquaredError

    y_true = np.array([3, -0.5, 2, 7, 2])
    y_pred = np.array([2.5, 0.0, 2, 8, 1.25])
    gmse = GeometricMeanSquaredError()

    assert np.allclose(gmse(y_true, y_pred), 2.80399089461488e-07)
    rgmse = GeometricMeanSquaredError(square_root=True)
    assert np.allclose(rgmse(y_true, y_pred), 0.000529527232030127)

    y_true = np.array([[0.5, 1], [-1, 1], [7, -6]])
    y_pred = np.array([[0, 2], [-1, 2], [8, -5]])
    gmse = GeometricMeanSquaredError()
    assert np.allclose(gmse(y_true, y_pred), 0.5000000000115499)
    rgmse = GeometricMeanSquaredError(square_root=True)
    assert np.allclose(rgmse(y_true, y_pred), 0.5000024031086919)
    gmse = GeometricMeanSquaredError(multioutput="raw_values")
    assert np.allclose(gmse(y_true, y_pred), np.array([2.30997255e-11, 1.00000000e00]))
    rgmse = GeometricMeanSquaredError(multioutput="raw_values", square_root=True)
    assert np.allclose(rgmse(y_true, y_pred), np.array([4.80621738e-06, 1.00000000e00]))
    gmse = GeometricMeanSquaredError(multioutput=[0.3, 0.7])
    assert np.allclose(gmse(y_true, y_pred), 0.7000000000069299)
    rgmse = GeometricMeanSquaredError(multioutput=[0.3, 0.7], square_root=True)
    assert np.allclose(rgmse(y_true, y_pred), 0.7000014418652152)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_gmse_function():
    """Doctest from geometric_mean_squared_error."""
    from sktime.performance_metrics.forecasting import geometric_mean_squared_error

    gmse = geometric_mean_squared_error
    y_true = np.array([3, -0.5, 2, 7, 2])
    y_pred = np.array([2.5, 0.0, 2, 8, 1.25])
    assert np.allclose(gmse(y_true, y_pred), 2.80399089461488e-07)
    assert np.allclose(gmse(y_true, y_pred, square_root=True), 0.000529527232030127)
    y_true = np.array([[0.5, 1], [-1, 1], [7, -6]])
    y_pred = np.array([[0, 2], [-1, 2], [8, -5]])
    assert np.allclose(gmse(y_true, y_pred), 0.5000000000115499)
    assert np.allclose(gmse(y_true, y_pred, square_root=True), 0.5000024031086919)
    assert np.allclose(
        gmse(y_true, y_pred, multioutput="raw_values"),
        np.array([2.30997255e-11, 1.00000000e00]),
    )
    assert np.allclose(
        gmse(y_true, y_pred, multioutput="raw_values", square_root=True),
        np.array([4.80621738e-06, 1.00000000e00]),
    )
    assert np.allclose(gmse(y_true, y_pred, multioutput=[0.3, 0.7]), 0.7000000000069299)
    assert np.allclose(
        gmse(y_true, y_pred, multioutput=[0.3, 0.7], square_root=True),
        0.7000014418652152,
    )

    assert np.allclose(
        gmse(
            np.array([1, 2, 3]), np.array([6, 5, 4]), horizon_weight=np.array([7, 8, 9])
        ),
        6.185891035775025,
    )


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_linex_class():
    """Doctest from MeanLinexError."""
    from sktime.performance_metrics.forecasting import MeanLinexError

    linex_error = MeanLinexError()
    y_true = np.array([3, -0.5, 2, 7, 2])
    y_pred = np.array([2.5, 0.0, 2, 8, 1.25])
    assert np.allclose(linex_error(y_true, y_pred), 0.19802627763937575)
    linex_error = MeanLinexError(b=2)
    assert np.allclose(linex_error(y_true, y_pred), 0.3960525552787515)
    linex_error = MeanLinexError(a=-1)
    assert np.allclose(linex_error(y_true, y_pred), 0.2391800623225643)
    y_true = np.array([[0.5, 1], [-1, 1], [7, -6]])
    y_pred = np.array([[0, 2], [-1, 2], [8, -5]])
    linex_error = MeanLinexError()
    assert np.allclose(linex_error(y_true, y_pred), 0.2700398392309829)
    linex_error = MeanLinexError(a=-1)
    assert np.allclose(linex_error(y_true, y_pred), 0.49660966225813563)
    linex_error = MeanLinexError(multioutput="raw_values")
    assert np.allclose(linex_error(y_true, y_pred), np.array([0.17220024, 0.36787944]))
    linex_error = MeanLinexError(multioutput=[0.3, 0.7])
    assert np.allclose(linex_error(y_true, y_pred), 0.30917568000716666)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_linex_function():
    """Doctest from mean_linex_error."""
    from sktime.performance_metrics.forecasting import mean_linex_error

    y_true = np.array([3, -0.5, 2, 7, 2])
    y_pred = np.array([2.5, 0.0, 2, 8, 1.25])
    assert np.allclose(mean_linex_error(y_true, y_pred), 0.19802627763937575)
    assert np.allclose(mean_linex_error(y_true, y_pred, b=2), 0.3960525552787515)
    assert np.allclose(mean_linex_error(y_true, y_pred, a=-1), 0.2391800623225643)
    y_true = np.array([[0.5, 1], [-1, 1], [7, -6]])
    y_pred = np.array([[0, 2], [-1, 2], [8, -5]])
    assert np.allclose(mean_linex_error(y_true, y_pred), 0.2700398392309829)
    assert np.allclose(mean_linex_error(y_true, y_pred, a=-1), 0.49660966225813563)
    assert np.allclose(
        mean_linex_error(y_true, y_pred, multioutput="raw_values"),
        np.array([0.17220024, 0.36787944]),
    )
    assert np.allclose(
        mean_linex_error(y_true, y_pred, multioutput=[0.3, 0.7]), 0.30917568000716666
    )


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_make_scorer():
    """Test make_forecasting_scorer and the failure case in #4827."""
    import functools

    from sklearn.metrics import mean_tweedie_deviance

    from sktime.performance_metrics.forecasting import make_forecasting_scorer

    rmsle = functools.partial(mean_tweedie_deviance, power=1.5)

    scorer = make_forecasting_scorer(rmsle, name="MTD")

    scorer.evaluate(pd.Series([1, 2, 3]), pd.Series([1, 2, 4]))


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_make_scorer_sklearn():
    """Test make_forecasting_scorer and the failure case in #5715.

    Naive adaptation fails on newer sklearn versions due to
    decoration with sklearn's custom input constraint wrapper.
    """
    from sklearn.metrics import mean_absolute_error

    from sktime.performance_metrics.forecasting import make_forecasting_scorer

    scorer = make_forecasting_scorer(mean_absolute_error, name="MAE")

    scorer.evaluate(pd.Series([1, 2, 3]), pd.Series([1, 2, 4]))


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_metric_coercion_bug():
    """Tests for sensible output when using hierarchical arg with non-hierarchical data.

    Failure case in bug #6413.
    """
    from sktime.performance_metrics.forecasting import MeanAbsoluteError

    y_true = np.array([[0.5, 1], [-1, 1], [7, -6]])
    y_pred = np.array([[0, 2], [-1, 2], [8, -5]])
    mae = MeanAbsoluteError(multilevel="raw_values", multioutput=[0.4, 0.6])
    metric = mae(y_true, y_pred)

    assert isinstance(metric, pd.DataFrame)
    assert metric.shape == (1, 1)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_mse_evaluate_by_index_rmse_pseudo_values():
    """Regression: RMSE evaluate_by_index returns jackknife pseudo-values.

    Tests that RMSE evaluate_by_index returns jackknife pseudo-values,
    not raw squared errors.

    This test defines the intended behaviour after the refactor of
    MeanSquaredError(square_root=True)._evaluate_by_index, to guard against
    future regressions.
    """
    from sktime.performance_metrics.forecasting import MeanSquaredError

    # simple 1D example
    y_true = pd.Series([3.0, -0.5, 2.0, 7.0], name="y")
    y_pred = pd.Series([2.5, 0.0, 2.0, 8.0], name="yhat")

    mse = MeanSquaredError(square_root=True)

    # value under test
    by_index = mse.evaluate_by_index(y_true, y_pred)
    # cast to numpy 1D
    by_index = np.asarray(by_index)

    # independently compute expected jackknife pseudo-values for RMSE
    # this mirrors the logic in _mse.py
    raw_values = (y_true - y_pred) ** 2
    raw_values = raw_values.to_numpy()
    n = raw_values.shape[0]

    mse_all = raw_values.mean()
    rmse_all = np.sqrt(mse_all)
    sqe_sum = raw_values.sum()
    mse_jackknife = (sqe_sum - raw_values) / (n - 1)
    rmse_jackknife = np.sqrt(mse_jackknife)
    expected = n * rmse_all - (n - 1) * rmse_jackknife

    np.testing.assert_allclose(by_index, expected)


@pytest.mark.parametrize(
    "metric_name",
    [
        "median_squared_error",
        "median_absolute_percentage_error",
        "median_squared_percentage_error",
        "median_squared_scaled_error",
    ],
)
@pytest.mark.parametrize("multioutput", [False, True])
def test_median_metrics_horizon_weight_array_like(metric_name, multioutput):
    """Check median metrics accept non-numpy array-like horizon_weight."""
    from sktime.performance_metrics import forecasting

    metric = getattr(forecasting, metric_name)

    y_true = pd.DataFrame({"a": [3.0, -0.5, 2.0, 7.0, 2.0], "b": [1.0, 2, 3, 4, 5]})
    y_pred = pd.DataFrame({"a": [2.5, 0.0, 2.0, 8.0, 1.25], "b": [1.5, 2, 2, 4.5, 5.5]})
    y_train = pd.DataFrame(
        {"a": [5.0, 0.5, 4, 6, 3, 5, 2], "b": [1.0, 2, 3, 4, 5, 6, 7]}
    )
    if not multioutput:
        y_true, y_pred, y_train = y_true["a"], y_pred["a"], y_train["a"]
    weights = [1.0, 2.0, 1.0, 2.0, 1.0]

    kwargs = {"y_train": y_train, "multioutput": "raw_values"}
    expected = metric(y_true, y_pred, horizon_weight=np.array(weights), **kwargs)
    for weights_array_like in (weights, tuple(weights), pd.Series(weights)):
        result = metric(y_true, y_pred, horizon_weight=weights_array_like, **kwargs)
        assert np.allclose(result, expected)

    # horizon_weight of wrong length must still raise
    with pytest.raises(ValueError):
        metric(y_true, y_pred, horizon_weight=[1.0, 2.0], **kwargs)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_msmape_class():
    """Test MeanAbsolutePercentageErrorStabilized (msMAPE).

    Hand-computed expected values for basic, single-observation,
    all-zeros, and multivariate cases.
    """
    from sktime.performance_metrics.forecasting import (
        MeanAbsolutePercentageErrorStabilized,
    )

    # --- basic case ---
    y_true = np.array([3, 5, 2, 7])
    y_pred = np.array([2.5, 4, 2, 8])
    metric = MeanAbsolutePercentageErrorStabilized()
    assert np.allclose(metric(y_true, y_pred), 0.13004235907461714)

    # --- single observation (S_1 = 0, reduces to sMAPE-like term) ---
    y_true_single = np.array([5.0])
    y_pred_single = np.array([3.0])
    assert np.allclose(metric(y_true_single, y_pred_single), 0.5)

    # --- all zeros: numerator is zero so result is zero ---
    y_true_zeros = np.array([0.0, 0.0, 0.0])
    y_pred_zeros = np.array([0.0, 0.0, 0.0])
    assert np.allclose(metric(y_true_zeros, y_pred_zeros), 0.0)

    # --- multivariate with raw_values ---
    y_true_mv = pd.DataFrame({"A": [3, 5, 2], "B": [10, 20, 30]})
    y_pred_mv = pd.DataFrame({"A": [2.5, 4, 2], "B": [11, 19, 31]})
    metric_raw = MeanAbsolutePercentageErrorStabilized(multioutput="raw_values")
    result = metric_raw(y_true_mv, y_pred_mv)
    expected = np.array([0.13468013468013468, 0.058229720201551184])
    assert np.allclose(result, expected)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_nmse_class():
    """Test MSEnormalizedBySD (NMSE).

    Hand-computed expected values for basic, constant-series, and multivariate cases.
    """
    from sktime.performance_metrics.forecasting import MSEnormalizedBySD

    # --- basic case ---
    y_true = np.array([3, -0.5, 2, 7, 2])
    y_pred = np.array([2.5, 0.0, 2, 8, 1.25])
    metric = MSEnormalizedBySD()
    assert np.allclose(metric(y_true, y_pred), 0.2630806138733395)

    # --- perfect forecast ---
    y_pred_perfect = y_true.copy()
    assert np.allclose(metric(y_true, y_pred_perfect), 0.0)

    # --- constant series: var=0 -> result is large but finite ---
    y_const = np.array([5.0, 5.0, 5.0])
    y_pred_const = np.array([4.0, 6.0, 5.5])
    result = metric(y_const, y_pred_const)
    assert np.isfinite(result)
    assert result > 0

    # --- multivariate with raw_values ---
    y_true_mv = pd.DataFrame({"A": [3, -0.5, 2, 7, 2], "B": [1, 2, 3, 4, 5]})
    y_pred_mv = pd.DataFrame(
        {"A": [2.5, 0.0, 2, 8, 1.25], "B": [1.5, 2.5, 2.5, 3.5, 5.5]}
    )
    metric_raw = MSEnormalizedBySD(multioutput="raw_values")
    result = metric_raw(y_true_mv, y_pred_mv)
    expected = np.array([0.2630806138733395, 0.3535533905932738])
    assert np.allclose(result, expected)

    # --- uniform_average multivariate ---
    metric_avg = MSEnormalizedBySD()
    result = metric_avg(y_true_mv, y_pred_mv)
    assert np.allclose(result, 0.3083170022333066)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_iqre_class():
    """Test RMSEnormalizedByIQR (IQR).

    Hand-computed expected values for basic, constant-series, and multivariate cases.
    """
    from sktime.performance_metrics.forecasting import RMSEnormalizedByIQR

    # --- basic case ---
    y_true = np.array([3, -0.5, 2, 7, 2])
    y_pred = np.array([2.5, 0.0, 2, 8, 1.25])
    metric = RMSEnormalizedByIQR()
    assert np.allclose(metric(y_true, y_pred), 0.6422616289332564)

    # --- perfect forecast ---
    y_pred_perfect = y_true.copy()
    assert np.allclose(metric(y_true, y_pred_perfect), 0.0)

    # --- constant series: IQR=0 -> result is large but finite ---
    y_const = np.array([5.0, 5.0, 5.0])
    y_pred_const = np.array([4.0, 6.0, 5.5])
    result = metric(y_const, y_pred_const)
    assert np.isfinite(result)
    assert result > 0

    # --- multivariate with raw_values ---
    y_true_mv = pd.DataFrame({"A": [3, -0.5, 2, 7, 2], "B": [1, 2, 3, 4, 5]})
    y_pred_mv = pd.DataFrame(
        {"A": [2.5, 0.0, 2, 8, 1.25], "B": [1.5, 2.5, 2.5, 3.5, 5.5]}
    )
    metric_raw = RMSEnormalizedByIQR(multioutput="raw_values")
    result = metric_raw(y_true_mv, y_pred_mv)
    expected = np.array([0.6422616289332564, 0.25])
    assert np.allclose(result, expected)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_kln_class():
    """Test KLDivergenceNormal (KL-N).

    Hand-computed expected values for basic and perfect-forecast cases.
    Uses test data where first two predictions exactly match to avoid
    numerical blow-up from eps-clamped rolling variance at early indices.
    """
    from sktime.performance_metrics.forecasting import KLDivergenceNormal

    # --- basic case ---
    y_true = np.array([3.0, 5.0, 2.0, 7.0, 4.0, 6.0])
    y_pred = np.array([3.0, 5.0, 3.0, 6.0, 5.0, 5.5])
    metric = KLDivergenceNormal()
    assert np.allclose(metric(y_true, y_pred), 0.5771341616115743)

    # --- perfect forecast ---
    y_pred_perfect = y_true.copy()
    assert np.allclose(metric(y_true, y_pred_perfect), 0.0)

    # --- with custom eps ---
    metric_eps = KLDivergenceNormal(eps=1e-6)
    result = metric_eps(y_true, y_pred)
    assert np.isfinite(result)
    assert result > 0

    # --- with rolling window (window=3) ---
    metric_w3 = KLDivergenceNormal(window=3)
    result_w3 = metric_w3(y_true, y_pred)
    assert np.isfinite(result_w3)
    assert result_w3 > 0
    # rolling window should differ from expanding window on this data
    assert not np.allclose(result_w3, metric(y_true, y_pred))


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_klde2_class():
    """Test KLDivergenceDoubleExponential (KL-DE2).

    Hand-computed expected values for basic and perfect-forecast cases.
    Uses test data where first two predictions exactly match to avoid
    numerical blow-up from eps-clamped rolling MAD at early indices.
    """
    from sktime.performance_metrics.forecasting import KLDivergenceDoubleExponential

    # --- basic case ---
    y_true = np.array([3.0, 5.0, 2.0, 7.0, 4.0, 6.0])
    y_pred = np.array([3.0, 5.0, 3.0, 6.0, 5.0, 5.5])
    metric = KLDivergenceDoubleExponential()
    assert np.allclose(metric(y_true, y_pred), 0.14407771573805175)

    # --- perfect forecast ---
    y_pred_perfect = y_true.copy()
    assert np.allclose(metric(y_true, y_pred_perfect), 0.0)

    # --- with custom eps ---
    metric_eps = KLDivergenceDoubleExponential(eps=1e-6)
    result = metric_eps(y_true, y_pred)
    assert np.isfinite(result)
    assert result > 0

    # --- with rolling window (window=3) ---
    metric_w3 = KLDivergenceDoubleExponential(window=3)
    result_w3 = metric_w3(y_true, y_pred)
    assert np.isfinite(result_w3)
    assert result_w3 > 0
    # rolling window should differ from expanding window on this data
    assert not np.allclose(result_w3, metric(y_true, y_pred))


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_klde1_class():
    """Test KLDivergenceSingleExponential (KL-DE1).

    Hand-computed expected values for basic and perfect-forecast cases.
    Uses test data where first two predictions exactly match to avoid
    numerical blow-up from eps-clamped rolling std at early indices.
    """
    from sktime.performance_metrics.forecasting import (
        KLDivergenceDoubleExponential,
        KLDivergenceSingleExponential,
    )

    # --- basic case ---
    y_true = np.array([3.0, 5.0, 2.0, 7.0, 4.0, 6.0])
    y_pred = np.array([3.0, 5.0, 3.0, 6.0, 5.0, 5.5])
    metric = KLDivergenceSingleExponential()
    assert np.allclose(metric(y_true, y_pred), 0.1285730069501481)

    # --- perfect forecast ---
    y_pred_perfect = y_true.copy()
    assert np.allclose(metric(y_true, y_pred_perfect), 0.0)

    # --- with custom eps ---
    metric_eps = KLDivergenceSingleExponential(eps=1e-6)
    result = metric_eps(y_true, y_pred)
    assert np.isfinite(result)
    assert result > 0

    # --- differs from KL-DE2 (different scale estimator) ---
    klde2 = KLDivergenceDoubleExponential()
    assert not np.allclose(metric(y_true, y_pred), klde2(y_true, y_pred))

    # --- with rolling window (window=3) ---
    metric_w3 = KLDivergenceSingleExponential(window=3)
    result_w3 = metric_w3(y_true, y_pred)
    assert np.isfinite(result_w3)
    assert result_w3 > 0
    # rolling window should differ from expanding window on this data
    assert not np.allclose(result_w3, metric(y_true, y_pred))


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_theilu2_class():
    """Test TheilU2 (Theil's U2 statistic).

    Hand-computed expected values for basic, perfect-forecast, and
    naive-equivalent cases.
    """
    from sktime.performance_metrics.forecasting import TheilU2

    # --- basic case ---
    y_train = np.array([5.0, 0.5, 4.0, 6.0, 3.0, 5.0, 2.0])
    y_true = np.array([3.0, -0.5, 2.0, 7.0, 2.0])
    y_pred = np.array([2.5, 0.0, 2.0, 8.0, 1.25])
    metric = TheilU2()
    result = metric(y_true, y_pred, y_train=y_train)
    assert np.isfinite(result)
    assert result > 0
    assert np.allclose(result, 0.17226798597767884)

    # --- perfect forecast -> 0.0 ---
    y_pred_perfect = y_true.copy()
    assert np.allclose(metric(y_true, y_pred_perfect, y_train=y_train), 0.0)

    # --- forecast equal to naive -> 1.0 ---
    # naive forecast with sp=1: previous actual value
    y_naive_pred = np.concatenate([y_train[-1:], y_true[:-1]])
    result_naive = metric(y_true, y_naive_pred, y_train=y_train)
    assert np.allclose(result_naive, 1.0)

    # --- sp=2 variant ---
    metric_sp2 = TheilU2(sp=2)
    result_sp2 = metric_sp2(y_true, y_pred, y_train=y_train)
    assert np.isfinite(result_sp2)
    assert result_sp2 > 0

    # --- sp exceeds y_train -> ValueError ---
    y_train_short = np.array([5.0, 0.5, 4.0])
    metric_sp4 = TheilU2(sp=4)
    with pytest.raises(
        ValueError, match="Seasonal periodicity sp=4 exceeds the number of training"
    ):
        metric_sp4(y_true, y_pred, y_train=y_train_short)
    with pytest.raises(
        ValueError, match="Seasonal periodicity sp=4 exceeds the number of training"
    ):
        metric_sp4.evaluate_by_index(y_true, y_pred, y_train=y_train_short)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_evaluate_by_index_returns_correct_index():
    """Test that evaluate_by_index returns results with the correct index.

    Metrics that use jackknife pseudo-values (NMSE, IQRE, KL-N, TheilU2) must
    return a pd.Series/DataFrame whose index matches y_true's index.
    """
    from sktime.performance_metrics.forecasting import (
        KLDivergenceNormal,
        MSEnormalizedBySD,
        RMSEnormalizedByIQR,
        TheilU2,
    )

    idx = pd.date_range("2020-01-01", periods=6, freq="D")
    y_true = pd.DataFrame({"a": [3.0, 5.0, 2.0, 7.0, 4.0, 6.0]}, index=idx)
    y_pred = pd.DataFrame({"a": [3.0, 5.0, 3.0, 6.0, 5.0, 5.5]}, index=idx)

    for MetricCls in [
        MSEnormalizedBySD,
        RMSEnormalizedByIQR,
        KLDivergenceNormal,
    ]:
        metric = MetricCls()
        result = metric.evaluate_by_index(y_true, y_pred)
        assert result.index.equals(idx), (
            f"{MetricCls.__name__}.evaluate_by_index returned wrong index"
        )
        assert len(result) == len(y_true)

    # TheilU2 requires y_train
    y_train = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=range(5))
    metric_u2 = TheilU2()
    result_u2 = metric_u2.evaluate_by_index(y_true, y_pred, y_train=y_train)
    assert result_u2.index.equals(idx), "TheilU2.evaluate_by_index returned wrong index"
    assert len(result_u2) == len(y_true)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_owa_aggregate_then_ratio():
    """Regression test for OWA using aggregate-then-ratio (M4 definition).

    Naive2 has zero error at one horizon step but non-zero error over the full
    horizon in this test. Averaging per-step metric ratios can produce
    astronomically large values.
    OWA must aggregate MASE and sMAPE over the horizon before dividing as
    per the definition in the M4 competition paper.
    """
    from sktime.performance_metrics.forecasting import OverallWeightedAverage

    if not _check_estimator_deps(OverallWeightedAverage, severity="none"):
        pytest.skip("OverallWeightedAverage dependencies not available.")

    y_train = np.array([100.0, 100.1, 100.0, 100.2, 100.1, 100.0])
    y_true = np.array([100.05, 100.0, 100.15])
    y_pred = np.array([100.0, 100.05, 100.0])

    # Naive2 forecasts for this y_train (SeasonalityACF sp=1, NaiveForecaster last).
    # To check the definition of Naive2, check class OverallWeightedAverage.
    y_pred_naive2 = np.array([100.0, 100.0, 100.1])

    # MASE denominator: mean absolute lag-1 difference in training (sp=1).
    mase_scale = np.abs(np.diff(y_train)).mean()

    model_abs_errors = np.abs(y_true - y_pred)
    naive2_abs_errors = np.abs(y_true - y_pred_naive2)

    mase_model = model_abs_errors.mean() / mase_scale
    mase_naive2 = naive2_abs_errors.mean() / mase_scale
    mase_ratio = mase_model / mase_naive2

    smape_model = np.mean(2 * model_abs_errors / (np.abs(y_true) + np.abs(y_pred)))
    smape_naive2 = np.mean(
        2 * naive2_abs_errors / (np.abs(y_true) + np.abs(y_pred_naive2))
    )
    smape_ratio = smape_model / smape_naive2

    expected_owa = 0.5 * (mase_ratio + smape_ratio)

    owa = OverallWeightedAverage(sp=1)(y_true, y_pred, y_train=y_train)

    assert np.isfinite(owa)
    assert owa < 100
    assert np.allclose(owa, expected_owa)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_msle_no_stdout_on_index_mismatch():
    """mean_squared_log_error must not print debug output.

    A leftover debug block printed an index-mismatch banner and a stack trace to
    stdout whenever y_true and y_pred were pandas objects with different indices.
    A metric must be silent.
    """
    import contextlib
    import io

    from sktime.performance_metrics.forecasting._functions import (
        mean_squared_log_error,
    )

    y_true = pd.Series([1.0, 2.0, 3.0], index=[0, 1, 2])
    y_pred = pd.Series([1.1, 2.1, 2.9], index=[10, 11, 12])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mean_squared_log_error(y_true, y_pred)
    assert buf.getvalue() == ""


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
@pytest.mark.parametrize("multioutput", ["raw_values", "uniform_average"])
def test_msle_square_root(multioutput):
    """MeanSquaredLogError(square_root=True) must return RMSLE, not MSLE.

    The class stored ``square_root`` but never used it, so it returned MSLE.
    ``evaluate_by_index`` must return the jackknife pseudo-values of RMSLE.
    """
    from sktime.performance_metrics.forecasting import MeanSquaredLogError
    from sktime.performance_metrics.forecasting._base import (
        BaseForecastingErrorMetric,
    )

    rng = np.random.default_rng(42)
    y_true = pd.DataFrame(rng.random((10, 2)) * 10, columns=["a", "b"])
    y_pred = y_true * np.exp(rng.normal(0, 0.2, size=(10, 2)))

    log_diff = np.log1p(y_true.values) - np.log1p(y_pred.values)
    expected = np.sqrt(np.mean(log_diff**2, axis=0))
    if multioutput == "uniform_average":
        expected = expected.mean()

    rmsle = MeanSquaredLogError(square_root=True, multioutput=multioutput)
    assert np.allclose(rmsle(y_true, y_pred), expected)

    # closed-form pseudo-values agree with the generic leave-one-out jackknife
    by_index = rmsle.evaluate_by_index(y_true, y_pred)
    jackknife = BaseForecastingErrorMetric._evaluate_by_index(rmsle, y_true, y_pred)
    assert np.allclose(by_index, jackknife)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_msle_univariate_series_vs_single_column_frame():
    """mean_squared_log_error must not broadcast a 1D y_true against (fh, 1) y_pred.

    Without input coercion, a pd.Series y_true and a single-column pd.DataFrame
    y_pred broadcast to an (fh, fh) array and return a wrong value without error.
    """
    from sktime.performance_metrics.forecasting import (
        MeanSquaredLogError,
        mean_squared_log_error,
    )

    rng = np.random.default_rng(42)
    y_true = pd.Series(rng.random(10) * 5 + 1)
    y_pred = y_true * 1.1
    expected = mean_squared_log_error(y_true, y_pred)

    y_pred_frame = y_pred.to_frame()
    assert np.isclose(mean_squared_log_error(y_true, y_pred_frame), expected)
    assert np.isclose(MeanSquaredLogError()(y_true, y_pred_frame), expected)
    raw = mean_squared_log_error(y_true, y_pred_frame, multioutput="raw_values")
    assert raw.shape == (1,)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_maep_class():
    """Test MeanAbsoluteErrorPercentage (MAE%).

    Hand-computed expected values; MAE% is mean absolute error divided by the
    absolute mean of the true values, a fraction of averages, unlike MAPE.
    """
    from sktime.performance_metrics.forecasting import (
        MeanAbsoluteErrorPercentage,
        MeanAbsolutePercentageError,
    )

    metric = MeanAbsoluteErrorPercentage()

    # --- basic case: MAE = 0.55, mean(y_true) = 2.7 ---
    y_true = np.array([3, -0.5, 2, 7, 2])
    y_pred = np.array([2.5, 0.0, 2, 8, 1.25])
    assert np.allclose(metric(y_true, y_pred), 0.55 / 2.7)

    # --- fraction of averages, not the average of fractions (MAPE) ---
    mape = MeanAbsolutePercentageError()
    assert not np.allclose(metric(y_true, y_pred), mape(y_true, y_pred))

    # --- perfect forecast ---
    assert np.allclose(metric(y_true, y_true), 0.0)

    # --- negative mean: denominator is the absolute mean, so result is positive ---
    y_true_neg = np.array([-2.0, -4.0, -6.0])
    y_pred_neg = np.array([-3.0, -4.0, -5.0])
    assert np.allclose(metric(y_true_neg, y_pred_neg), (2 / 3) / 4)

    # --- a zero true value is fine, only a zero mean is not ---
    y_true_zero = np.array([0.0, 2.0, 4.0])
    y_pred_zero = np.array([1.0, 2.0, 4.0])
    assert np.allclose(metric(y_true_zero, y_pred_zero), (1 / 3) / 2)

    # --- multivariate with raw_values and uniform_average ---
    y_true_mv = pd.DataFrame({"A": [3, -0.5, 2, 7, 2], "B": [1, 2, 3, 4, 5]})
    y_pred_mv = pd.DataFrame(
        {"A": [2.5, 0.0, 2, 8, 1.25], "B": [1.5, 2.5, 2.5, 3.5, 5.5]}
    )
    expected_mv = np.array([0.55 / 2.7, 0.5 / 3])
    metric_raw = MeanAbsoluteErrorPercentage(multioutput="raw_values")
    assert np.allclose(metric_raw(y_true_mv, y_pred_mv), expected_mv)
    assert np.allclose(metric(y_true_mv, y_pred_mv), expected_mv.mean())


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
@pytest.mark.parametrize(
    "y_true, y_pred",
    [
        ([3, -0.5, 2, 7, 2], [2.5, 0.0, 2, 8, 1.25]),
        ([-2.0, -4.0, -6.0, -1.0], [-3.0, -4.0, -5.0, -1.5]),
    ],
)
def test_maep_evaluate_by_index_is_jackknife(y_true, y_pred):
    """MAE% evaluate_by_index returns jackknife pseudo-values.

    Each pseudo-value is n * MAE% - (n - 1) * MAE%_{-i}, where MAE%_{-i} is
    computed independently, by evaluating the metric with the i-th point removed.
    """
    from sktime.performance_metrics.forecasting import MeanAbsoluteErrorPercentage

    metric = MeanAbsoluteErrorPercentage()
    y_true = pd.Series(y_true, dtype=float)
    y_pred = pd.Series(y_pred, dtype=float)
    n = len(y_true)

    full = metric(y_true, y_pred)
    expected = [
        n * full - (n - 1) * metric(y_true.drop(i), y_pred.drop(i)) for i in range(n)
    ]

    by_index = metric.evaluate_by_index(y_true, y_pred)
    assert np.allclose(by_index.to_numpy(), expected)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if tested module has changed.",
)
def test_default_evaluate_by_index_with_sample_weight():
    """Default jackknife evaluate_by_index must drop the i-th sample weight."""
    from sktime.performance_metrics.forecasting import MeanSquaredPercentageError

    y_true = pd.Series([3.0, 1.5, 2.0, 7.0, 2.0])
    y_pred = pd.Series([2.5, 1.0, 2.0, 8.0, 1.25])
    w = np.array([1.0, 2.0, 0.5, 3.0, 1.0])
    metric = MeanSquaredPercentageError(square_root=True)

    n = len(y_true)
    full = metric(y_true, y_pred, sample_weight=w)
    expected = [
        n * full
        - (n - 1)
        * metric(y_true.drop(i), y_pred.drop(i), sample_weight=np.delete(w, i))
        for i in range(n)
    ]

    by_index = metric.evaluate_by_index(y_true, y_pred, sample_weight=w)
    assert np.allclose(by_index.to_numpy(), expected)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
@pytest.mark.parametrize("square_root", [False, True])
@pytest.mark.parametrize("multioutput", ["uniform_average", "raw_values", [0.3, 0.7]])
def test_gmrelse_evaluate_by_index_jackknife(square_root, multioutput):
    """Check GMRSE evaluate_by_index against explicit jackknife pseudo-values."""
    from sktime.performance_metrics.forecasting import (
        GeometricMeanRelativeSquaredError,
        geometric_mean_relative_squared_error,
    )

    rng = np.random.RandomState(42)
    n = 6
    y_true = pd.DataFrame(rng.rand(n, 2) + 1.0, columns=["a", "b"])
    y_pred = pd.DataFrame(rng.rand(n, 2) + 1.0, columns=["a", "b"])
    y_bench = pd.DataFrame(rng.rand(n, 2) + 1.0, columns=["a", "b"])

    metric = GeometricMeanRelativeSquaredError(
        square_root=square_root, multioutput=multioutput
    )
    by_index = metric.evaluate_by_index(y_true, y_pred, y_pred_benchmark=y_bench)

    metric_kwargs = {"multioutput": multioutput, "square_root": square_root}
    full = geometric_mean_relative_squared_error(
        y_true, y_pred, y_pred_benchmark=y_bench, **metric_kwargs
    )
    expected = [
        n * full
        - (n - 1)
        * geometric_mean_relative_squared_error(
            y_true.drop(i),
            y_pred.drop(i),
            y_pred_benchmark=y_bench.drop(i),
            **metric_kwargs,
        )
        for i in y_true.index
    ]

    np.testing.assert_allclose(np.asarray(by_index), np.asarray(expected))


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
@pytest.mark.parametrize("square_root", [False, True])
def test_gmrelse_evaluate_by_index_with_sample_weight(square_root):
    """GMRSE evaluate_by_index weights pseudo-values by sample_weight."""
    from sktime.performance_metrics.forecasting import GeometricMeanRelativeSquaredError

    rng = np.random.RandomState(1)
    n = 5
    y_true = pd.DataFrame({"a": rng.rand(n) + 1.0})
    y_pred = pd.DataFrame({"a": rng.rand(n) + 1.0})
    y_bench = pd.DataFrame({"a": rng.rand(n) + 1.0})
    w = np.array([1.0, 2.0, 0.5, 3.0, 1.0])

    metric = GeometricMeanRelativeSquaredError(square_root=square_root)
    unweighted = metric.evaluate_by_index(y_true, y_pred, y_pred_benchmark=y_bench)
    weighted = metric.evaluate_by_index(
        y_true, y_pred, y_pred_benchmark=y_bench, sample_weight=w
    )

    np.testing.assert_allclose(np.asarray(weighted), w * np.asarray(unweighted))


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
@pytest.mark.parametrize("square_root", [False, True])
def test_gmrelse_evaluate_by_index_single_time_point(square_root):
    """GMRSE evaluate_by_index returns the metric value for a single point."""
    from sktime.performance_metrics.forecasting import GeometricMeanRelativeSquaredError

    y_true = pd.DataFrame({"a": [3.0]})
    y_pred = pd.DataFrame({"a": [2.5]})
    y_bench = pd.DataFrame({"a": [2.6]})

    metric = GeometricMeanRelativeSquaredError(square_root=square_root)
    by_index = metric.evaluate_by_index(y_true, y_pred, y_pred_benchmark=y_bench)
    expected = metric.evaluate(y_true, y_pred, y_pred_benchmark=y_bench)

    np.testing.assert_allclose(np.asarray(by_index), np.array([expected]))


def _gmrse_reference(y_true, y_pred, y_bench, weights=None, square_root=False):
    """Reference GMRSE on numpy arrays, with optional weights per time point."""
    eps = np.finfo(np.float64).eps
    denominator = y_true - y_bench
    denominator = np.where(
        denominator >= 0,
        np.maximum(denominator, eps),
        np.minimum(denominator, -eps),
    )
    squared = np.square((y_true - y_pred) / denominator)
    squared = np.where(squared == 0.0, eps, squared)
    log_squared = np.log(squared)
    if weights is None:
        value = np.exp(log_squared.mean(axis=0))
    else:
        weighted_log = weights.reshape(-1, 1) * log_squared
        value = np.exp(weighted_log.sum(axis=0) / weights.sum())
    return np.sqrt(value) if square_root else value


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
@pytest.mark.parametrize("square_root", [False, True])
def test_gmrelse_evaluate_by_index_with_horizon_weight(square_root):
    """GMRSE evaluate_by_index drops the omitted horizon_weight, as before."""
    from sktime.performance_metrics.forecasting import GeometricMeanRelativeSquaredError

    rng = np.random.RandomState(7)
    n = 6
    y_true = rng.rand(n, 2) + 1.0
    y_pred = rng.rand(n, 2) + 1.0
    y_bench = rng.rand(n, 2) + 1.0
    w = np.array([1.0, 3.0, 0.5, 2.0, 1.5, 2.5])

    index = pd.RangeIndex(n)
    metric = GeometricMeanRelativeSquaredError(
        square_root=square_root, multioutput="raw_values"
    )
    by_index = metric.evaluate_by_index(
        pd.DataFrame(y_true, index=index),
        pd.DataFrame(y_pred, index=index),
        y_pred_benchmark=pd.DataFrame(y_bench, index=index),
        horizon_weight=w,
    )

    full = _gmrse_reference(y_true, y_pred, y_bench, w, square_root)
    expected = [
        n * full
        - (n - 1)
        * _gmrse_reference(
            np.delete(y_true, i, axis=0),
            np.delete(y_pred, i, axis=0),
            np.delete(y_bench, i, axis=0),
            np.delete(w, i),
            square_root,
        )
        for i in range(n)
    ]

    np.testing.assert_allclose(np.asarray(by_index), np.asarray(expected))


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_gmrelse_evaluate_by_index_rejects_non_finite_input():
    """GMRSE evaluate_by_index rejects non-finite values, as evaluate does."""
    from sktime.performance_metrics.forecasting import GeometricMeanRelativeSquaredError

    y_true = pd.DataFrame({"a": [0.0, 0.0], "b": [np.nan, 0.0]})
    y_pred = pd.DataFrame({"a": [1.0, 1.0], "b": [1.0, 1.0]})
    y_bench = pd.DataFrame({"a": [1.0, 1.0], "b": [1.0, 1.0]})

    metric = GeometricMeanRelativeSquaredError()
    with pytest.raises(ValueError):
        metric.evaluate_by_index(y_true, y_pred, y_pred_benchmark=y_bench)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_gmrelse_evaluate_by_index_normalizes_output_weights():
    """GMRSE evaluate_by_index normalizes custom multioutput weights."""
    from sktime.performance_metrics.forecasting import GeometricMeanRelativeSquaredError

    y_true = pd.DataFrame({"a": [0.0, 0.0], "b": [0.0, 0.0]})
    y_pred = pd.DataFrame({"a": [2.0, 1.0], "b": [1.0, 2.0]})
    y_bench = pd.DataFrame({"a": [1.0, 1.0], "b": [1.0, 1.0]})
    weights = [1.0, 3.0]

    raw = GeometricMeanRelativeSquaredError(multioutput="raw_values")
    raw_values = raw.evaluate_by_index(y_true, y_pred, y_pred_benchmark=y_bench)
    weighted = GeometricMeanRelativeSquaredError(multioutput=weights)
    by_index = weighted.evaluate_by_index(y_true, y_pred, y_pred_benchmark=y_bench)

    expected = np.average(np.asarray(raw_values), axis=1, weights=weights)
    np.testing.assert_allclose(np.asarray(by_index), expected)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
@pytest.mark.parametrize("square_root", [False, True])
def test_gmrelse_evaluate_by_index_single_time_point_raw_values(square_root):
    """GMRSE single time point keeps the row dimension for raw_values."""
    from sktime.performance_metrics.forecasting import GeometricMeanRelativeSquaredError

    y_true = pd.DataFrame({"a": [0.0], "b": [0.0]})
    y_pred = pd.DataFrame({"a": [2.0], "b": [1.0]})
    y_bench = pd.DataFrame({"a": [1.0], "b": [1.0]})

    metric = GeometricMeanRelativeSquaredError(
        multioutput="raw_values", square_root=square_root
    )
    by_index = metric.evaluate_by_index(y_true, y_pred, y_pred_benchmark=y_bench)

    assert isinstance(by_index, pd.DataFrame)
    assert by_index.shape == (1, 2)
    assert list(by_index.columns) == ["a", "b"]

    full = metric.evaluate(y_true, y_pred, y_pred_benchmark=y_bench)
    np.testing.assert_allclose(np.asarray(by_index).ravel(), full)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_gmrelse_evaluate_by_index_small_remaining_horizon_weight():
    """GMRSE keeps tiny remaining weights instead of dividing by zero."""
    from sktime.performance_metrics.forecasting import GeometricMeanRelativeSquaredError

    y_true = pd.DataFrame({"a": [0.0, 1.0]})
    y_pred = pd.DataFrame({"a": [2.0, 1.0]})
    y_bench = pd.DataFrame({"a": [1.0, 1.0]})
    horizon_weight = np.array([1.0, 1e-20])

    metric = GeometricMeanRelativeSquaredError()
    by_index = metric.evaluate_by_index(
        y_true, y_pred, y_pred_benchmark=y_bench, horizon_weight=horizon_weight
    )

    assert not np.isnan(np.asarray(by_index, dtype="float64")).any()
    np.testing.assert_allclose(np.asarray(by_index, dtype="float64"), [8.0, 4.0])


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
@pytest.mark.parametrize("weights", [[0, 0], [-1.0, 1.0]])
def test_gmrelse_zero_output_weight_total(weights):
    """GMRSE rejects multioutput weights that sum to exactly zero."""
    from sktime.performance_metrics.forecasting import GeometricMeanRelativeSquaredError

    y_true = pd.DataFrame({"a": [0.5, -1.0, 7.0], "b": [1.0, 1.0, -6.0]})
    y_pred = pd.DataFrame({"a": [0.0, -1.0, 8.0], "b": [2.0, 2.0, -5.0]})
    y_bench = y_pred * 1.1

    metric = GeometricMeanRelativeSquaredError(multioutput=weights)
    # np.average rejects weights summing to zero, the object interface must
    # raise the same ZeroDivisionError instead of returning NaN
    for call in (metric.evaluate, metric.evaluate_by_index):
        with pytest.raises(ZeroDivisionError, match="Weights sum to zero"):
            call(y_true, y_pred, y_pred_benchmark=y_bench)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_gmrelse_negative_output_weight_total():
    """GMRSE normalizes negative output-weight totals, as np.average does."""
    from sktime.performance_metrics.forecasting import GeometricMeanRelativeSquaredError

    y_true = pd.DataFrame({"a": [0.5, -1.0, 7.0], "b": [1.0, 1.0, -6.0]})
    y_pred = pd.DataFrame({"a": [0.0, -1.0, 8.0], "b": [2.0, 2.0, -5.0]})
    y_bench = y_pred * 1.1
    weights = [-1.0, -1.0]

    raw = GeometricMeanRelativeSquaredError(multioutput="raw_values")
    raw_values = raw.evaluate(y_true, y_pred, y_pred_benchmark=y_bench)

    metric = GeometricMeanRelativeSquaredError(multioutput=weights)
    expected = np.dot(raw_values, weights) / np.sum(weights)
    np.testing.assert_allclose(
        metric.evaluate(y_true, y_pred, y_pred_benchmark=y_bench), expected
    )
    # the by-index path multiplies the averaging in, so it stays NaN-free too
    by_index = metric.evaluate_by_index(y_true, y_pred, y_pred_benchmark=y_bench)
    assert not np.isnan(np.asarray(by_index, dtype="float64")).any()


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_gmrelse_small_positive_output_weight():
    """GMRSE keeps subnormal multioutput weights, as np.average does."""
    from sktime.performance_metrics.forecasting import GeometricMeanRelativeSquaredError

    y_true = pd.DataFrame({"a": [0.5, -1.0, 7.0], "b": [1.0, 1.0, -6.0]})
    y_pred = pd.DataFrame({"a": [0.0, -1.0, 8.0], "b": [2.0, 2.0, -5.0]})
    y_bench = y_pred * 1.1
    weights = [1e-300, 0.0]

    metric = GeometricMeanRelativeSquaredError(multioutput=weights)
    result = metric.evaluate(y_true, y_pred, y_pred_benchmark=y_bench)
    raw = GeometricMeanRelativeSquaredError(multioutput="raw_values").evaluate(
        y_true, y_pred, y_pred_benchmark=y_bench
    )
    np.testing.assert_allclose(result, raw[0])


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_gmrelse_evaluate_by_index_per_call_square_root():
    """GMRSE evaluate_by_index honors a per-call square_root keyword."""
    from sktime.performance_metrics.forecasting import GeometricMeanRelativeSquaredError

    y_true = pd.DataFrame({"a": [0.0, 0.0], "b": [0.0, 0.0]})
    y_pred = pd.DataFrame({"a": [2.0, 1.0], "b": [1.0, 1.0]})
    y_bench = pd.DataFrame({"a": [1.0, 1.0], "b": [1.0, 1.0]})

    default = GeometricMeanRelativeSquaredError()
    by_index = default.evaluate_by_index(
        y_true, y_pred, y_pred_benchmark=y_bench, square_root=True
    )
    expected = GeometricMeanRelativeSquaredError(
        square_root=True
    ).evaluate_by_index(y_true, y_pred, y_pred_benchmark=y_bench)

    np.testing.assert_allclose(np.asarray(by_index), np.asarray(expected))
    assert not np.isclose(np.asarray(by_index)[0], np.asarray(default.evaluate_by_index(
        y_true, y_pred, y_pred_benchmark=y_bench
    ))[0])


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_gmrelse_evaluate_by_index_large_score_stays_finite():
    """GMRSE pseudo-values stay finite for a large, unchanged score."""
    from sktime.performance_metrics.forecasting import GeometricMeanRelativeSquaredError

    y_true = pd.DataFrame({"a": [0.0, 0.0], "b": [0.0, 0.0]})
    y_pred = pd.DataFrame({"a": [1e154, 1e154], "b": [1.0, 1.0]})
    y_bench = pd.DataFrame({"a": [1.0, 1.0], "b": [1.0, 1.0]})

    by_index = GeometricMeanRelativeSquaredError().evaluate_by_index(
        y_true, y_pred, y_pred_benchmark=y_bench
    )
    values = np.asarray(by_index, dtype="float64")
    assert np.all(np.isfinite(values))


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_gmrelse_evaluate_by_index_signed_weight_sum_does_not_overflow():
    """GMRSE leave-one-out sums do not overflow for signed horizon_weight."""
    from sktime.performance_metrics.forecasting import GeometricMeanRelativeSquaredError

    y_true = pd.DataFrame({"a": [0.0, 0.0, 0.0, 0.0], "b": [0.0, 0.0, 0.0, 0.0]})
    y_pred = pd.DataFrame({"a": [-1.5] * 4, "b": [-1.5] * 4})
    y_bench = pd.DataFrame({"a": [1.0] * 4, "b": [1.0] * 4})
    horizon_weight = np.array([-8.0, -8.0, 9.0, 9.0]) * 1e307

    by_index = GeometricMeanRelativeSquaredError().evaluate_by_index(
        y_true, y_pred, y_pred_benchmark=y_bench, horizon_weight=horizon_weight
    )
    values = np.asarray(by_index, dtype="float64")
    # constant relative errors give constant pseudo-values, which are 2.25
    assert np.all(np.isfinite(values))
    np.testing.assert_allclose(values, 2.25, rtol=1e-12)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_gmrelse_evaluate_by_index_large_output_weights():
    """GMRSE normalizes large output weights before the dot product."""
    from sktime.performance_metrics.forecasting import GeometricMeanRelativeSquaredError

    y_true = pd.DataFrame({"a": [0.0, 0.0, 0.0], "b": [0.0, 0.0, 0.0]})
    y_pred = pd.DataFrame({"a": [-4.0, -2.0, -2.0], "b": [-1.0, -1.0, -1.0]})
    y_bench = pd.DataFrame({"a": [1.0, 1.0, 1.0], "b": [1.0, 1.0, 1.0]})

    raw = GeometricMeanRelativeSquaredError(multioutput="raw_values")
    raw_values = raw.evaluate_by_index(y_true, y_pred, y_pred_benchmark=y_bench)
    weighted = GeometricMeanRelativeSquaredError(multioutput=[2e307, 0.0])
    by_index = weighted.evaluate_by_index(y_true, y_pred, y_pred_benchmark=y_bench)

    np.testing.assert_allclose(
        np.asarray(by_index), np.asarray(raw_values)[:, 0], rtol=1e-12
    )
