"""Tests for FalconXForecaster probabilistic predictions."""

import numpy as np
import pandas as pd
import pytest

from sktime.datasets import load_airline
from sktime.forecasting.falcon_x import FalconXForecaster
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(FalconXForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("multivariate", [False, True])
def test_falcon_x_predict_proba_consistent_with_predict_quantiles(multivariate):
    """predict_proba HistogramQPD quantiles match predict_quantiles and predict."""
    pytest.importorskip("skpro")
    from skpro.distributions import HistogramQPD

    if multivariate:
        rng = np.random.default_rng(42)
        idx = pd.date_range("2020-01-01", periods=48, freq="MS")
        y = pd.DataFrame(rng.normal(size=(48, 2)), index=idx, columns=["a", "b"])
    else:
        y = load_airline().iloc[:-12]

    forecaster = FalconXForecaster(endpoint="mock", license_accepted=True).fit(y)
    fh = [1, 3, 5]
    alpha = [0.005, 0.025, 0.1, 0.5, 0.9, 0.975, 0.995]

    y_pred = forecaster.predict(fh=fh)
    q_direct = forecaster.predict_quantiles(fh=fh, alpha=alpha)
    dist = forecaster.predict_proba(fh=fh)
    q_from_proba = dist.quantile(alpha=alpha)
    intervals = forecaster.predict_interval(fh=fh, coverage=0.95)

    assert isinstance(dist, HistogramQPD)
    assert dist.tails == "mass"
    assert list(q_direct.index) == list(q_from_proba.index)
    assert list(q_direct.columns) == list(q_from_proba.columns)

    np.testing.assert_allclose(
        q_direct.to_numpy(), q_from_proba.to_numpy(), rtol=1e-6, atol=1e-6
    )

    median_vals = q_direct.xs(0.5, axis=1, level=1).to_numpy()
    point_vals = y_pred.to_numpy().reshape(len(fh), -1)
    np.testing.assert_allclose(point_vals, median_vals, rtol=1e-12, atol=1e-12)

    np.testing.assert_allclose(
        intervals.xs(0.95, axis=1, level=1).to_numpy(),
        q_direct.loc[:, pd.IndexSlice[:, [0.025, 0.975]]].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.skipif(
    not run_test_for_class(FalconXForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_falcon_x_quantiles_monotone_and_match_quantile_level():
    """Mock quantiles are non-decreasing in alpha and predict honors quantile_level."""
    y = load_airline().iloc[:-12]
    forecaster = FalconXForecaster(
        quantile_level=0.9, endpoint="mock", license_accepted=True
    ).fit(y)
    fh = [1, 2, 4]
    alpha = [0.01, 0.1, 0.5, 0.9, 0.99]

    y_pred = forecaster.predict(fh=fh)
    quantiles = forecaster.predict_quantiles(fh=fh, alpha=alpha)

    assert np.all(np.diff(quantiles.to_numpy(), axis=1) >= 0)
    np.testing.assert_allclose(
        y_pred.to_numpy().ravel(),
        quantiles.xs(0.9, axis=1, level=1).to_numpy().ravel(),
        rtol=1e-12,
        atol=1e-12,
    )
