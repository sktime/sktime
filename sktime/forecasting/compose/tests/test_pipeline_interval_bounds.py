"""Regression tests for target transforms that reverse interval endpoints."""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from sktime.forecasting.compose import TransformedTargetForecaster
from sktime.forecasting.naive import NaiveForecaster
from sktime.transformations.exponent import ExponentTransformer


@pytest.mark.parametrize("powers", [(-1,), (2,), (-1, -1)])
@pytest.mark.parametrize("n_variables", [1, 2])
def test_interval_bounds_after_inverse_transforms(powers, n_variables):
    """Interval endpoints stay ordered under either monotonic direction."""
    y = pd.DataFrame(
        {f"var_{i}": np.linspace(1.0 + i, 2.0 + i, 12) for i in range(n_variables)}
    )
    steps = [ExponentTransformer(power=p, offset=0) for p in powers]
    forecaster = TransformedTargetForecaster([*steps, NaiveForecaster()])
    forecaster.fit(y, fh=[1, 2])

    actual = forecaster.predict_interval(coverage=[0.1, 0.2])
    inner = forecaster.forecaster_.predict_interval(coverage=[0.1, 0.2])
    expected = inner.copy()
    for power in reversed(powers):
        expected = expected ** (1 / power)

    for variable in y.columns:
        for coverage in [0.1, 0.2]:
            lower = (variable, coverage, "lower")
            upper = (variable, coverage, "upper")
            lo = np.minimum(expected[lower], expected[upper])
            hi = np.maximum(expected[lower], expected[upper])
            assert_allclose(actual[lower], lo)
            assert_allclose(actual[upper], hi)
            assert (actual[lower] <= actual[upper]).all()
    pd.testing.assert_index_equal(actual.index, inner.index)
    pd.testing.assert_index_equal(actual.columns, inner.columns)
