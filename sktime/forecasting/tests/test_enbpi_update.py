"""Regression tests for frozen updates and deferred refitting in EnbPI."""

import numpy as np
import pandas as pd
import pytest
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.compose import YfromX
from sktime.forecasting.enbpi import EnbPIForecaster
from sktime.forecasting.trend import TrendForecaster
from sktime.tests.test_switch import run_test_module_changed
from sktime.transformations.bootstrap import MovingBlockBootstrapTransformer

pytestmark = pytest.mark.skipif(
    not _check_soft_dependencies("tsbootstrap", severity="none")
    or not run_test_module_changed("sktime.forecasting.enbpi"),
    reason="run with tsbootstrap and relevant module changes (if requested)",
)


def _make_data(index_kind):
    index = {
        "range": pd.RangeIndex(17),
        "period": pd.period_range("2020-01", periods=17, freq="M"),
        "datetime": pd.date_range("2020-01-01", periods=17, freq="D"),
    }[index_kind]
    y = pd.Series(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 100.0, 101.0, 200.0, 201.0],
        index=index[:14],
        name="y",
    )
    X = pd.DataFrame({"x": np.arange(17, dtype=float)}, index=index)
    fh = ForecastingHorizon(index[[14, 16]], is_relative=False)
    return y, X, fh


def _make_enbpi(seed=42, aggregation="mean", forecaster=None):
    return EnbPIForecaster(
        forecaster=TrendForecaster() if forecaster is None else forecaster,
        random_state=seed,
        aggregation_function=aggregation,
        bootstrap_transformer=MovingBlockBootstrapTransformer(
            n_series=4,
            block_length=1,
            sampling_replacement=True,
            return_actual=False,
            return_indices=True,
            random_state=seed,
        ),
    )


@pytest.mark.parametrize("index_kind", ["range", "period", "datetime"])
@pytest.mark.parametrize("seed", [0, 42])
@pytest.mark.parametrize("aggregation", ["mean", "median"])
@pytest.mark.parametrize("combined", [False, True])
def test_frozen_update_preserves_models_and_intervals(
    index_kind, seed, aggregation, combined
):
    """Frozen updates preserve coefficients and the fitted calibration snapshot."""
    y, _, fh = _make_data(index_kind)
    model = _make_enbpi(seed, aggregation).fit(y.iloc[:10], fh=fh)
    before_pred = np.asarray(model.predict())
    before_interval = model.predict_interval(coverage=[0.5, 0.9])
    assert np.isfinite(before_interval.to_numpy()).all()
    forecasters = list(model.forecasters)
    coefficients = [f.regressor_.coef_.copy() for f in forecasters]
    intercepts = [f.regressor_.intercept_.copy() for f in forecasters]
    indices = model.indexes.copy()
    calibration_predictions = np.stack(model._preds).copy()

    for batch in [y.iloc[10:12], y.iloc[12:14]]:
        if combined:
            actual = model.update_predict_single(batch, update_params=False)
        else:
            model.update(batch, update_params=False)
            actual = model.predict()
        np.testing.assert_allclose(
            np.asarray(actual).reshape(-1), before_pred.reshape(-1)
        )
        for current, original, coef, intercept in zip(
            model.forecasters, forecasters, coefficients, intercepts
        ):
            assert current is original
            np.testing.assert_array_equal(current.regressor_.coef_, coef)
            np.testing.assert_array_equal(current.regressor_.intercept_, intercept)
            pd.testing.assert_index_equal(current.cutoff, model.cutoff)
        np.testing.assert_array_equal(model.indexes, indices)
        np.testing.assert_array_equal(np.stack(model._preds), calibration_predictions)
        pd.testing.assert_frame_equal(
            model.predict_interval(coverage=[0.5, 0.9]), before_interval
        )
    pd.testing.assert_frame_equal(model._cur_y, y.to_frame())


@pytest.mark.parametrize(
    "index_kind, exogenous",
    [
        ("range", False),
        ("period", False),
        ("datetime", False),
        ("period", True),
        ("datetime", True),
    ],
)
def test_frozen_history_is_used_by_later_refit(index_kind, exogenous):
    """A later parameter update includes observations from prior frozen updates."""
    from sklearn.linear_model import LinearRegression

    y, X, fh = _make_data(index_kind)
    forecaster = YfromX(LinearRegression()) if exogenous else TrendForecaster()
    X_train = X.iloc[:10] if exogenous else None
    model = _make_enbpi(forecaster=forecaster).fit(y.iloc[:10], X=X_train, fh=fh)
    model.update(
        y.iloc[10:12], X=X.iloc[10:12] if exogenous else None, update_params=False
    )
    model.update(y.iloc[12:], X=X.iloc[12:14] if exogenous else None)
    fresh = _make_enbpi(forecaster=forecaster).fit(
        y, X=X.iloc[:14] if exogenous else None, fh=fh
    )
    X_predict = X.iloc[14:] if exogenous else None
    np.testing.assert_allclose(
        np.asarray(model.predict(X=X_predict)).reshape(-1),
        np.asarray(fresh.predict(X=X_predict)).reshape(-1),
    )
    pd.testing.assert_frame_equal(
        model.predict_interval(X=X_predict), fresh.predict_interval(X=X_predict)
    )
    pd.testing.assert_frame_equal(model._cur_y, y.to_frame())
    if exogenous:
        pd.testing.assert_frame_equal(model._cur_X, X.iloc[:14])


def test_frozen_update_does_not_replace_calibration_targets():
    """Revised observations are retained without changing fitted calibration."""
    y, _, fh = _make_data("range")
    train = y.iloc[:10]
    model = _make_enbpi().fit(train, fh=fh)
    before = model.predict_interval()
    revised = train.copy()
    revised.iloc[0] = 1000.0
    model.update(revised, update_params=False)
    pd.testing.assert_frame_equal(model.predict_interval(), before)
    assert model._cur_y.iloc[0, 0] == 1000.0
