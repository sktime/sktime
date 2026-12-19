# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Update tests for horizon-specific forecasters."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.compose import FhPlexForecaster, make_reduction
from sktime.forecasting.naive import NaiveForecaster
from sktime.tests.test_switch import run_test_for_class

pytestmark = pytest.mark.skipif(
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


@pytest.mark.parametrize("contiguous", [False, True])
def test_relative_targets_with_absolute_lookup(contiguous):
    """Absolute parameter keys identify models, while relative dates advance."""
    dates = pd.period_range("2020-01", periods=11, freq="M")
    y = pd.Series(np.arange(1.0, 12.0), index=dates, name="sales")
    model = FhPlexForecaster(
        NaiveForecaster(),
        fh_lookup="absolute",
        fh_params={dates[6]: {"strategy": "last"}, dates[8]: {"strategy": "drift"}},
        fh_contiguous=contiguous,
    ).fit(y.iloc[:4], fh=[3, 5])
    model.update(y.iloc[4:6], update_params=False)
    expected = pd.Series([6.0, 11.0], index=dates[[8, 10]], name="sales")
    pd.testing.assert_series_equal(model.predict(), expected)
    assert list(model.forecasters_) == list(dates[[6, 8]])


def test_contiguous_absolute_out_of_sample():
    """Intermediate dates can enter the training data before the target dates."""
    y = pd.Series(np.arange(15.0), name="sales")
    fh = ForecastingHorizon([12, 14], is_relative=False)
    base = make_reduction(Ridge(), strategy="direct", window_length=3)
    model = FhPlexForecaster(base, fh_contiguous=True).fit(y.iloc[:10], fh=fh)
    model.update(y.iloc[10:12], update_params=False)

    expected = []
    for step, target in [(3, 12), (5, 14)]:
        single = base.clone().fit(y.iloc[:10], fh=range(1, step + 1))
        single.update(y.iloc[10:12], update_params=False)
        expected.append(single.predict().loc[[target]])
    pd.testing.assert_series_equal(model.predict(), pd.concat(expected))


def test_contiguous_relative_panel_cutoffs():
    """Each panel series has its own last step, including after a frozen update."""
    sales = pd.Series(np.arange(9.0), name="sales")
    y = pd.concat({"a": sales.iloc[:6], "b": sales}, names=["store", "t"]).to_frame()
    train = y.index.get_level_values("t") < 4
    model = FhPlexForecaster(NaiveForecaster(), fh_contiguous=True)
    model.fit(y.loc[train], fh=[1, 3])
    model.update(y.loc[~train], update_params=False)
    expected = pd.DataFrame(
        {"sales": [5.0, 5.0, 8.0, 8.0]},
        index=pd.MultiIndex.from_arrays(
            [["a", "a", "b", "b"], [6, 8, 9, 11]], names=["store", "t"]
        ),
    )
    pd.testing.assert_frame_equal(model.predict(), expected)
