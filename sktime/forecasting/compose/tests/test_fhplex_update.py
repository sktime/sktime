# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Update tests for horizon-specific forecasters."""

import numpy as np
import pandas as pd
import pytest

from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.compose import FhPlexForecaster
from sktime.forecasting.naive import NaiveForecaster
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(FhPlexForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "index",
    [
        pd.RangeIndex(10, 19),
        pd.period_range("2020-01", periods=9, freq="M"),
        pd.date_range("2020-01-01", periods=9, freq="D"),
    ],
)
@pytest.mark.parametrize("contiguous", [False, True])
@pytest.mark.parametrize("single", [False, True])
def test_absolute_targets_after_update(index, contiguous, single):
    """Moving the cutoff preserves the fitted lookup keys and absolute dates."""
    y = pd.DataFrame({"sales": np.arange(1.0, 10.0)}, index=index)
    fh = ForecastingHorizon(index[[6, 8]], is_relative=False)
    model = FhPlexForecaster(
        NaiveForecaster(),
        fh_params={3: {"strategy": "last"}, 5: {"strategy": "drift"}},
        fh_contiguous=contiguous,
    ).fit(y.iloc[:4], fh=fh)
    if single:
        actual = model.update_predict_single(y.iloc[4:6], update_params=False)
    else:
        model.update(y.iloc[4:6], update_params=False)
        actual = model.predict()

    # The steps changed from [3, 5] to [1, 3]. Keep each target's model.
    expected = pd.DataFrame({"sales": [6.0, 9.0]}, index=index[[6, 8]])
    pd.testing.assert_frame_equal(actual, expected)
    assert list(model.forecasters_) == [3, 5]
