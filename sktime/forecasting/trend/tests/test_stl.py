"""Test STLForecaster."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

__author__ = ["ericjb"]

import pandas as pd
import pytest
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.datasets import load_airline
from sktime.forecasting.trend import STLForecaster
from sktime.tests.test_switch import run_test_for_class
from sktime.utils.estimators import MockUnivariateForecasterLogger


@pytest.mark.skipif(
    not run_test_for_class(STLForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("remember_data", [False, True])
@pytest.mark.parametrize("endpoints", [[123], [121, 122, 123]])
def test_stl_update_matches_refit(remember_data, endpoints):
    """Both single-month and batched updates agree with a full refit."""
    y = load_airline().iloc[:123]
    fh = [1, 3, 12]
    expected = STLForecaster(sp=12).fit(y, fh=fh)
    model = STLForecaster(sp=12).set_config(remember_data=remember_data)
    start = 120
    model.fit(y.iloc[:start], fh=fh)
    for end in endpoints:
        model.update(y.iloc[start:end])
        start = end

    pd.testing.assert_series_equal(model.predict(), expected.predict())
    pd.testing.assert_series_equal(model.trend_, expected.trend_)
    pd.testing.assert_series_equal(model.seasonal_, expected.seasonal_)
    pd.testing.assert_series_equal(model.resid_, expected.resid_)


@pytest.mark.skipif(
    not run_test_for_class(STLForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_stl_update_without_refitting_components():
    """Update component cutoffs and retain the observations for subsequent refits."""
    y = load_airline().iloc[:125]
    X = pd.DataFrame({"time": range(len(y)), "month": y.index.month}, index=y.index)
    model = STLForecaster(
        sp=12,
        robust=True,
        forecaster_trend=MockUnivariateForecasterLogger(),
        forecaster_seasonal=MockUnivariateForecasterLogger(),
        forecaster_resid=MockUnivariateForecasterLogger(),
    )
    model.fit(y.iloc[:120], X=X.iloc[:120])
    batch = slice(120, 123)
    model.update(y.iloc[batch], X=X.iloc[batch, ::-1], update_params=False)

    reference = STLForecaster(sp=12, robust=True).fit(y.iloc[:123])
    for name in ["seasonal", "trend", "resid"]:
        component = getattr(model, f"forecaster_{name}_")
        method, args = component.log[-1]
        assert method == "_update"
        assert args["update_params"] is False
        pd.testing.assert_frame_equal(args["X"], X.iloc[batch])
        expected = getattr(reference, f"{name}_").iloc[batch]
        pd.testing.assert_series_equal(args["y"], expected)

    model.update(y.iloc[123:], X=X.iloc[123:, ::-1])
    method, args = model.forecaster_trend_.log[-1]
    assert method == "_fit"
    pd.testing.assert_frame_equal(args["X"], X)
    pd.testing.assert_series_equal(
        args["y"], STLForecaster(sp=12, robust=True).fit(y).trend_
    )


# zero trend does not work without intercept
@pytest.mark.skipif(
    not run_test_for_class([STLForecaster])
    or not _check_soft_dependencies("matplotlib", severity="none")
    or not _check_soft_dependencies("seaborn", severity="none"),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_plot_components():
    """Test plot_components method"""
    y = load_airline()
    fc = STLForecaster(sp=12)
    fc.fit(y)
    _, _ = fc.plot_components(title="My Decomposition Plot")
