"""Tests for preserving horizon semantics during per-horizon parameter lookup."""

import numpy as np
import pandas as pd
import pytest

from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.compose import FhPlexForecaster
from sktime.forecasting.naive import NaiveForecaster
from sktime.tests.test_switch import run_test_for_class

pytestmark = pytest.mark.skipif(
    not run_test_for_class(FhPlexForecaster),
    reason="run only if softdeps are present and incrementally (if requested)",
)


def _make_y(index_kind):
    index = {
        "range": pd.RangeIndex(10, 22),
        "period": pd.period_range("2020-01", periods=12, freq="M"),
        "datetime": pd.date_range("2020-01-01", periods=12, freq="2D"),
    }[index_kind]
    return pd.Series(np.arange(1, 13, dtype=float), index=index, name="y")


@pytest.mark.parametrize("index_kind", ["range", "period", "datetime"])
@pytest.mark.parametrize("lookup", ["relative", "absolute", "as-is"])
@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize("contiguous", [False, True])
def test_lookup_preserves_prediction_horizons(index_kind, lookup, absolute, contiguous):
    """Lookup representation does not change predictions or their time labels."""
    y = _make_y(index_kind)
    fh = ForecastingHorizon(y.index[[8, 10]], is_relative=False) if absolute else [1, 3]
    direct = NaiveForecaster(strategy="drift").fit(y.iloc[:8], fh=fh)
    model = FhPlexForecaster(
        NaiveForecaster(strategy="drift"),
        fh_lookup=lookup,
        fh_contiguous=contiguous,
    ).fit(y.iloc[:8], fh=fh)
    pd.testing.assert_series_equal(model.predict(), direct.predict())
    pd.testing.assert_frame_equal(model.predict_var(), direct.predict_var())
    pd.testing.assert_frame_equal(
        model.predict_quantiles(alpha=[0.1, 0.5, 0.9]),
        direct.predict_quantiles(alpha=[0.1, 0.5, 0.9]),
    )
    pd.testing.assert_frame_equal(
        model.predict_interval(coverage=[0.8]), direct.predict_interval(coverage=[0.8])
    )


@pytest.mark.parametrize("index_kind", ["range", "period", "datetime"])
@pytest.mark.parametrize("lookup", ["relative", "absolute", "as-is"])
@pytest.mark.parametrize("param_form", ["dict", "callable", "list"])
def test_lookup_preserves_parameter_keys(index_kind, lookup, param_form):
    """Typed component horizons keep dictionary, callable and positional lookup."""
    y = _make_y(index_kind)
    fh = ForecastingHorizon(y.index[[8, 10]], is_relative=False)
    keys = fh.to_relative(y.index[7:8]) if lookup == "relative" else fh
    param_list = [{"strategy": "mean"}, {"strategy": "drift"}]
    mapping = dict(zip(keys, param_list))
    params = {
        "dict": mapping,
        "callable": lambda key: mapping[key],
        "list": param_list,
    }[param_form]
    model = FhPlexForecaster(NaiveForecaster(), fh_lookup=lookup, fh_params=params).fit(
        y.iloc[:8], fh=fh
    )
    expected = pd.Series([4.5, 11.0], index=y.index[[8, 10]], name="y")
    pd.testing.assert_series_equal(model.predict(), expected)
    assert list(model.forecasters_) == list(keys)


@pytest.mark.parametrize("index_kind", ["range", "period", "datetime"])
@pytest.mark.parametrize("lookup", ["relative", "absolute", "as-is"])
@pytest.mark.parametrize("contiguous", [False, True])
def test_lookup_with_in_sample_horizon(index_kind, lookup, contiguous):
    """The in-sample branch retains negative and absolute horizon semantics."""
    y = _make_y(index_kind)
    fh = ForecastingHorizon(y.index[[6, 8, 10]], is_relative=False)
    expected = NaiveForecaster(strategy="drift").fit(y.iloc[:8], fh=fh).predict()
    actual = (
        FhPlexForecaster(
            NaiveForecaster(strategy="drift"),
            fh_lookup=lookup,
            fh_contiguous=contiguous,
        )
        .fit(y.iloc[:8], fh=fh)
        .predict()
    )
    pd.testing.assert_series_equal(actual, expected)
