# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

"""Tests for TempoPFNForecaster."""

import numpy as np
import pandas as pd
import pytest

from sktime.datasets import load_airline
from sktime.forecasting.tempopfn import TempoPFNForecaster
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(TempoPFNForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_tempopfn_non_contiguous_fh():
    """Non-contiguous fh selects the same steps as the contiguous forecast."""
    forecaster = TempoPFNForecaster(model_path=None).fit(load_airline())
    full = forecaster.predict(fh=[1, 2, 3, 4, 5])
    sliced = forecaster.predict(fh=[2, 5])
    np.testing.assert_array_equal(sliced.to_numpy(), full.iloc[[1, 4]].to_numpy())
    assert sliced.index.equals(full.index[[1, 4]])


@pytest.mark.skipif(
    not run_test_for_class(TempoPFNForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "index",
    [
        pd.period_range("2000-01", periods=40, freq="M"),
        pd.date_range("2000-01-01", periods=40, freq="MS"),
        pd.date_range("2000-01-03", periods=40, freq="B"),
        pd.date_range("2000-01-01", periods=40, freq="2h"),
        pd.date_range("2000-01-01", periods=40, freq="15min"),
        pd.RangeIndex(40),
    ],
)
def test_tempopfn_index_types(index):
    """Common sktime index types give finite forecasts on the right index."""
    y = pd.Series(np.sin(np.arange(40.0)), index=index)
    forecaster = TempoPFNForecaster(model_path=None).fit(y, fh=[1, 2, 3])
    y_pred = forecaster.predict()
    assert np.isfinite(y_pred.to_numpy()).all()
    assert y_pred.index.equals(forecaster.fh.to_absolute_index(forecaster.cutoff))


@pytest.mark.skipif(
    not run_test_for_class(TempoPFNForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_tempopfn_probabilistic_consistency():
    """Median, quantiles, clamped intervals and distribution agree."""
    from skpro.distributions import HistogramQPD

    forecaster = TempoPFNForecaster(model_path=None).fit(load_airline(), fh=[1, 2, 3])
    y_pred = forecaster.predict().to_numpy()
    quantiles = forecaster.predict_quantiles(alpha=[0.05, 0.1, 0.5, 0.9, 0.95])
    q = quantiles.to_numpy()

    np.testing.assert_allclose(q[:, 2], y_pred)
    assert (np.diff(q, axis=1) >= 0).all()
    # levels outside the native 0.1..0.9 grid clamp to its edges
    np.testing.assert_array_equal(q[:, 0], q[:, 1])
    np.testing.assert_array_equal(q[:, 4], q[:, 3])
    interval = forecaster.predict_interval(coverage=0.99).to_numpy()
    np.testing.assert_allclose(interval, q[:, [1, 3]])

    dist = forecaster.predict_proba()
    assert isinstance(dist, HistogramQPD)
    np.testing.assert_allclose(dist.ppf(0.5).to_numpy().ravel(), y_pred, rtol=1e-6)


# Golden output tests against upstream TempoPFN (see #10672) will be added
# here once the implementation is in. Generic checks run through check_estimator.
@pytest.mark.skipif(
    not run_test_for_class(TempoPFNForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.skip(reason="golden output tests are added with the implementation")
def test_tempopfn_golden_output_placeholder():
    """Placeholder for golden output tests against upstream."""
