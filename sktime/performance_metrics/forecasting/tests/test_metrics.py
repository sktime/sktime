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


def _linex_reference(z):
    """High precision value of exp(z) - z - 1 for a float z, as a float."""
    from decimal import Decimal, localcontext

    with localcontext() as ctx:
        ctx.prec = 80
        d = Decimal(float(z))
        return float(d.exp() - d - 1)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_linex_small_residuals_are_accurate_and_non_negative(dtype):
    """Linex loss exp(z) - z - 1 must stay non-negative and accurate near zero.

    Failure case: the direct formula cancels all digits for small ``z``, so a
    float32 residual of 3e-8 gave a negative loss while a perfect forecast gave 0.
    """
    from sktime.performance_metrics.forecasting import (
        MeanLinexError,
        mean_linex_error,
    )
    from sktime.performance_metrics.forecasting._functions import _linex_error

    # both signs and zero, ordinary and small residuals
    errors = np.array([3e-8, -3e-8, 1e-4, -1e-4, 0.1, -0.1, 0.3, -0.3, 2.0, -2.0, 0.0])
    errors = errors.astype(dtype)
    zeros = np.zeros_like(errors)
    for a in [1.0, -1.0]:
        loss = _linex_error(errors, zeros, a=a)
        assert loss.dtype == dtype
        assert np.all(loss >= 0)
        expected = [_linex_reference(a * float(e)) for e in errors]
        rtol = 1e-5 if dtype == np.float32 else 1e-12
        assert np.allclose(loss, expected, rtol=rtol, atol=0)
        assert loss[-1] == 0

    # aggregate metric and class, the case reported for float32
    y = np.full(3, 3e-8, dtype=dtype)
    for metric in [MeanLinexError(), MeanLinexError(a=-1)]:
        assert metric(y, y) == 0
        for sign in [1, -1]:
            loss = metric(sign * y, np.zeros_like(y))
            assert loss > 0
            a = metric.get_params()["a"]
            expected = _linex_reference(a * sign * float(y[0]))
            assert np.isclose(loss, expected, rtol=rtol, atol=0)
    assert mean_linex_error(y, np.zeros_like(y), b=2) > 0


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
@pytest.mark.parametrize("b", [1, 2, 10.0])
def test_linex_float16_scales_before_rounding(b):
    """Small representable losses must survive intermediate rounding."""
    from sktime.performance_metrics.forecasting._functions import _linex_error

    errors = np.array([-0.00025, 0, 0.00025, 1], dtype=np.float16)
    loss = _linex_error(errors, np.zeros_like(errors), b=b)
    expected = np.array(
        [b * _linex_reference(float(e)) for e in errors], dtype=np.float16
    )
    assert loss.dtype == errors.dtype
    np.testing.assert_array_equal(loss, expected)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
@pytest.mark.parametrize(
    "dtype, kwargs, out_dtype",
    [
        (np.float16, {"a": np.float64(1e-4)}, np.float64),
        (np.float16, {"b": np.float64(1e6)}, np.float64),
        (np.float32, {"b": 1e10}, np.float32),
    ],
)
def test_linex_low_precision_scales_before_rounding(dtype, kwargs, out_dtype):
    """Scaled losses must not underflow or overflow in the input dtype.

    float16: 1 vs 0 with a=1e-4 has loss ~5e-9, below the float16 range, and
    with b=1e6 the loss ~7.2e5 exceeds the float16 maximum. float32: a residual
    of 1e-23 squares to 1e-46, below float32 range, but b=1e10 scales it back
    to a representable 5e-37. Plain numpy scalars a, b promote to float64.
    """
    from sktime.performance_metrics.forecasting import mean_linex_error
    from sktime.performance_metrics.forecasting._functions import _linex_error

    if dtype == np.float16:
        y_true, residual = np.array([1], dtype=dtype), 1.0
    else:
        y_true, residual = np.array([1e-23], dtype=dtype), float(dtype(1e-23))
    loss = mean_linex_error(y_true, np.zeros_like(y_true), **kwargs)
    a, b = kwargs.get("a", 1.0), kwargs.get("b", 1.0)
    expected = b * _linex_reference(a * residual)
    # the element-wise loss has the dtype numpy gives b * (a * error)
    raw = _linex_error(y_true, np.zeros_like(y_true), **kwargs)
    assert raw.dtype == out_dtype
    assert 0 < expected < np.inf
    assert loss > 0
    np.testing.assert_allclose(loss, expected, rtol=1e-6, atol=0)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_linex_scale_applied_before_squaring_tiny_residual(dtype, sign):
    """A tiny scaled residual must not underflow before b is applied.

    z = 1e-170 squares to 1e-340, below the float64 range, but b = 1e100 scales
    the true loss b * z**2 / 2 back to a representable 5e-241. float32 uses
    y=1 and a=1e-170 (a numpy float64 scalar promotes the result to float64),
    float64 uses the residual 1e-170 directly. Both signs of z must agree.
    """
    from decimal import Decimal

    from sktime.performance_metrics.forecasting import mean_linex_error
    from sktime.performance_metrics.forecasting._functions import _linex_error

    b = np.float64(1e100)
    if dtype == np.float32:
        y_true, residual, a = np.array([1], dtype=dtype), 1, np.float64(sign * 1e-170)
        kwargs = {"a": a}
    else:
        y_true, residual, a = np.array([sign * 1e-170], dtype=dtype), sign * 1e-170, 1.0
        kwargs = {}
    z = Decimal(float(a)) * Decimal(float(residual))
    expected = float(Decimal(float(b)) * z * z / 2)
    assert 4.9e-241 < expected < 5.1e-241

    kwargs["b"] = b
    zeros = np.zeros_like(y_true)
    raw = _linex_error(y_true, zeros, **kwargs)
    assert raw.dtype == np.float64
    assert raw[0] > 0
    np.testing.assert_allclose(raw, [expected], rtol=1e-12, atol=0)
    loss = mean_linex_error(y_true, zeros, **kwargs)
    assert loss > 0
    np.testing.assert_allclose(loss, expected, rtol=1e-12, atol=0)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
@pytest.mark.parametrize("residual", [-0.25, 0.25])
def test_linex_small_scale(residual):
    """Scaling before the series can round a representable loss to zero."""
    from sktime.performance_metrics.forecasting import mean_linex_error
    from sktime.performance_metrics.forecasting._functions import _linex_error

    y_true, y_pred = np.array([residual]), np.zeros(1)
    expected = np.nextafter(0.0, 1.0)
    assert _linex_error(y_true, y_pred, b=1e-322)[0] == expected
    assert mean_linex_error(y_true, y_pred, b=1e-322) == expected


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.performance_metrics"]),
    reason="Run if performance_metrics module has changed.",
)
def test_linex_extreme_residuals_unchanged():
    """Large residuals keep the behaviour of the direct formula."""
    from sktime.performance_metrics.forecasting._functions import _linex_error

    zeros = np.zeros(3)
    with np.errstate(over="ignore"):
        loss = _linex_error(np.array([800.0, -800.0, np.nan]), zeros)
    assert np.isinf(loss[0])
    assert np.isclose(loss[1], 799.0)
    assert np.isnan(loss[2])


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
    reason="Run if tested module has changed.",
)
def test_mase_sample_weight():
    """Test that MeanAbsoluteScaledError applies sample_weight linearly, not squared."""
    from sktime.performance_metrics.forecasting import MeanAbsoluteScaledError

    # Values chosen so naive training error = mean(|3-1|, |5-3|, |7-5|) = 2.0.
    # Absolute errors: |5-5| = 0.0, |6-7| = 1.0.
    # Non-uniform weights [1.0, 3.0] verify per-index mapping.
    # Correct weighted values: [0.0 * 1.0 / 2.0, 1.0 * 3.0 / 2.0] = [0.0, 1.5].
    y_train = pd.DataFrame({"y": [1.0, 3.0, 5.0, 7.0]})
    y_true = pd.DataFrame({"y": [5.0, 6.0]})
    y_pred = pd.DataFrame({"y": [5.0, 7.0]})
    sample_weight = np.array([1.0, 3.0])

    mase = MeanAbsoluteScaledError()
    by_index = mase.evaluate_by_index(
        y_true, y_pred, y_train=y_train, sample_weight=sample_weight
    )
    assert np.allclose(by_index.to_numpy().ravel(), [0.0, 1.5])

    # Aggregate check: evaluate averages by_index over time points:
    # (0.0 + 1.5) / 2 = 0.75
    loss = mase.evaluate(y_true, y_pred, y_train=y_train, sample_weight=sample_weight)
    assert np.isclose(loss, 0.75)
