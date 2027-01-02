# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Regression tests for fitted impulse-response model preservation."""

import numpy as np
import pandas as pd
import pytest
from joblib import hash as joblib_hash

from sktime.forecasting.dynamic_factor import DynamicFactor
from sktime.forecasting.varmax import VARMAX
from sktime.param_est.impulse import ImpulseResponseFunction
from sktime.tests.test_switch import run_test_for_class

pytestmark = pytest.mark.skipif(
    not run_test_for_class(ImpulseResponseFunction),
    reason="statsmodels dependency required",
)


@pytest.fixture(scope="module")
def factor_data():
    """Return a deterministic three-variable latent-factor sample."""
    rng = np.random.default_rng(42)
    factor = rng.normal(size=150)
    return pd.DataFrame(
        factor[:, None] * np.array([1.0, 2.0, 3.0]) + rng.normal(size=(150, 3))
    )


@pytest.fixture(scope="module", params=["diagonal", "scalar", "unstructured"])
def fitted_factor(request, factor_data):
    """Fit and verify optimizer convergence for each covariance specification."""
    fitted = DynamicFactor(
        error_cov_type=request.param, maxiter=500, full_output=True, disp=False
    ).fit(factor_data)
    assert fitted._fitted_forecaster.mle_retvals["converged"]
    return fitted


@pytest.mark.parametrize("cumulative", [False, True])
@pytest.mark.parametrize("orthogonalized", [False, True])
def test_impulse_response_preserves_fitted_model_specification(
    fitted_factor, factor_data, orthogonalized, cumulative
):
    """The wrapper must match the already-fitted statsmodels impulse response."""
    expected = fitted_factor._fitted_forecaster.impulse_responses(
        steps=3, orthogonalized=orthogonalized, cumulative=cumulative
    )
    actual = (
        ImpulseResponseFunction(
            fitted_factor, steps=3, orthogonalized=orthogonalized, cumulative=cumulative
        )
        .fit(factor_data)
        .irf_
    )
    assert isinstance(actual, np.ndarray)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def test_impulse_response_does_not_change_fitted_forecasts(fitted_factor, factor_data):
    """Using the fitted state-space representation preserves its forecast state."""
    before = fitted_factor.predict([1, 2])
    parameters = fitted_factor._fitted_forecaster.params.copy()
    ImpulseResponseFunction(fitted_factor, steps=3).fit(factor_data)
    pd.testing.assert_frame_equal(fitted_factor.predict([1, 2]), before)
    np.testing.assert_array_equal(fitted_factor._fitted_forecaster.params, parameters)


def test_impulse_response_does_not_mutate_model_parameter(fitted_factor, factor_data):
    """The supplied fitted forecaster retains its complete serialized state."""
    before = joblib_hash(fitted_factor)
    ImpulseResponseFunction(fitted_factor, steps=3).fit(factor_data)
    assert joblib_hash(fitted_factor) == before


@pytest.fixture(scope="module")
def fitted_varmax(factor_data):
    """Fit a VARMAX specification that differs from statsmodels defaults."""
    fitted = VARMAX(
        order=(1, 0), error_cov_type="diagonal", maxiter=500, disp=False
    ).fit(factor_data)
    assert fitted._fitted_forecaster.mle_retvals["converged"]
    return fitted


@pytest.mark.parametrize("orthogonalized", [False, True])
@pytest.mark.parametrize("cumulative", [False, True])
def test_varmax_impulse_response_uses_fitted_specification(
    fitted_varmax, factor_data, orthogonalized, cumulative
):
    """The other supported state-space model also retains covariance settings."""
    expected = fitted_varmax._fitted_forecaster.impulse_responses(
        steps=3, orthogonalized=orthogonalized, cumulative=cumulative
    )
    actual = (
        ImpulseResponseFunction(
            fitted_varmax, steps=3, orthogonalized=orthogonalized, cumulative=cumulative
        )
        .fit(factor_data)
        .irf_
    )
    assert isinstance(actual, np.ndarray)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
