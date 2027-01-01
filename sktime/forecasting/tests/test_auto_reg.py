"""Tests the AutoReg model."""

__author__ = ["CTFallon", "mgazian000", "jonathanbechtel"]

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from sktime.datasets import load_airline
from sktime.forecasting.auto_reg import AutoREG
from sktime.forecasting.base import ForecastingHorizon
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(AutoREG),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_against_statsmodels():
    """Compare sktime's AutoREG interface with statsmodels AutoREG,
    without exog data.
    """
    from statsmodels.tsa.ar_model import AutoReg as _AutoReg

    # data
    data = load_airline()
    # fit
    sm_autoreg = _AutoReg(data, 2, trend="c")
    res = sm_autoreg.fit()
    autoreg_sktime = AutoREG(lags=2, trend="c")
    autoreg_sktime.fit(y=data, fh=None)
    # predict
    fh = ForecastingHorizon([*range(1, 13)])
    start, end = data.shape[0] + fh[0] - 1, data.shape[0] + fh[-1] - 1
    y_pred_stats = sm_autoreg.predict(res.params, start=start, end=end)
    y_pred = autoreg_sktime.predict(fh=fh)
    return assert_allclose(y_pred, y_pred_stats)


@pytest.mark.skipif(
    not run_test_for_class(AutoREG),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_against_statsmodels_fit_results():
    """Compare fit stats of sktime's AutoREG interface with statsmodels AutoREG,
    without exog data
    """
    from statsmodels.tsa.ar_model import AutoReg as _AutoReg

    # data
    data = load_airline()
    # fit
    sm_autoreg = _AutoReg(data, 2, trend="c")
    res = sm_autoreg.fit()
    autoreg_sktime = AutoREG(lags=2, trend="c")
    autoreg_sktime.fit(y=data, fh=None)
    temp_stats_dict = autoreg_sktime.get_fitted_params()
    stats_dict = {key: temp_stats_dict[key] for key in ["aic", "aicc", "bic", "hqic"]}
    sm_stats_dict = {
        "aic": res.aic,
        "aicc": res.aicc,
        "bic": res.bic,
        "hqic": res.hqic,
    }
    return assert_allclose(list(stats_dict.values()), list(sm_stats_dict.values()))


@pytest.mark.skipif(
    not run_test_for_class(AutoREG),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_against_statsmodels_exog():
    """Compare sktime's autoReg interface with statsmodels autoReg, with exog data."""
    from statsmodels.tsa.ar_model import AutoReg as _AutoReg

    from sktime.datasets import load_longley

    # data
    y, X_og = load_longley()
    X_oos = X_og.iloc[-5:, :]
    y = y.iloc[:-5]
    X = X_og.iloc[:-5, :]
    X = X[["GNPDEFL", "GNP"]]
    X_oos = X_oos[["GNPDEFL", "GNP"]]
    # fit
    sm_autoreg = _AutoReg(endog=y, lags=2, exog=X, trend="c")
    res = sm_autoreg.fit()
    autoreg_sktime = AutoREG(lags=2, trend="c")
    autoreg_sktime.fit(y=y, X=X, fh=None)
    # predict
    fh = ForecastingHorizon([1, 2, 3])
    start, end = X.shape[0] + fh[0] - 1, X.shape[0] + fh[-1] - 1
    y_pred_stats = sm_autoreg.predict(
        res.params, start=start, end=end, exog=X, exog_oos=X_oos
    )
    y_pred = autoreg_sktime.predict(fh=fh, X=X_oos)
    return assert_allclose(y_pred, y_pred_stats)


@pytest.mark.skipif(
    not run_test_for_class(AutoREG),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("fh", [[1, 2, 3, 4, 5, 6], [2, 5], [-2, 0, 1, 3], [-3, -1]])
@pytest.mark.parametrize("start", [-10, 3, 100])
def test_integer_index_not_starting_at_zero(start, fh):
    """Predictions must not depend on where an integer index starts."""
    values = load_airline().to_numpy(dtype="float64")[:60]
    y = pd.Series(values)
    y_shifted = pd.Series(values, index=pd.RangeIndex(start, start + 60))

    forecaster = AutoREG(lags=2, trend="ct")
    y_pred = forecaster.clone().fit(y).predict(fh=fh)
    y_pred_shifted = forecaster.clone().fit(y_shifted).predict(fh=fh)

    assert y_pred.notna().all()
    assert_allclose(y_pred_shifted, y_pred)
    np.testing.assert_array_equal(y_pred_shifted.index, start + 59 + np.array(fh))


@pytest.mark.skipif(
    not run_test_for_class(AutoREG),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("fh", [[-25, -24], [-25, 1]])
def test_fh_before_training_data_raises(fh):
    """Horizons before the first training point must raise, not wrap around."""
    y = pd.Series(load_airline().to_numpy(dtype="float64")[:20])
    forecaster = AutoREG(lags=2).fit(y)
    with pytest.raises(ValueError, match="before the training data"):
        forecaster.predict(fh=fh)
