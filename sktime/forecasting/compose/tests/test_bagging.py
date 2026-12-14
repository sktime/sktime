#!/usr/bin/env python3 -u
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for Bagging Forecasters."""

import pandas as pd
import pytest

from sktime.datasets import load_airline
from sktime.forecasting.compose import BaggingForecaster
from sktime.tests.test_switch import run_test_for_class, run_test_module_changed


@pytest.mark.skipif(
    not run_test_for_class(BaggingForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("transformer", ["LogTransformer", "NaiveForecaster"])
def test_bagging_forecaster_transformer_type_error(transformer):
    """Test that the right exception is raised for invalid transformer."""
    if transformer == "LogTransformer":
        from sktime.transformations.boxcox import LogTransformer

        transformer = LogTransformer()
    if transformer == "NaiveForecaster":
        from sktime.forecasting.naive import NaiveForecaster

        transformer = NaiveForecaster()

    y = load_airline()

    with pytest.raises(TypeError) as ex:
        from sktime.forecasting.naive import NaiveForecaster

        f = BaggingForecaster(
            bootstrap_transformer=transformer, forecaster=NaiveForecaster(sp=12)
        )
        f.fit(y)
        msg = (
            "bootstrap_transformer in BaggingForecaster should be a Transformer "
            "that take as input a Series and output a Panel."
        )
        assert msg == ex.value


@pytest.mark.skipif(
    not run_test_for_class([BaggingForecaster])
    and not run_test_module_changed("sktime.transformations.bootstrap"),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("forecaster", ["LogTransformer"])
def test_bagging_forecaster_forecaster_type_error(forecaster):
    """Test that the right exception is raised for invalid forecaster."""
    from sktime.transformations.bootstrap import STLBootstrapTransformer
    from sktime.transformations.boxcox import LogTransformer

    if forecaster == "LogTransformer":
        forecaster = LogTransformer()

    y = load_airline()

    with pytest.raises(TypeError) as ex:
        f = BaggingForecaster(
            bootstrap_transformer=STLBootstrapTransformer(sp=12),
            forecaster=forecaster,
        )
        f.fit(y)
        msg = "forecaster in BaggingForecaster should be an sktime Forecaster"
        assert msg == ex.value


@pytest.mark.skipif(
    not run_test_for_class(BaggingForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_calculate_data_quantiles():
    """Test that we calculate quantiles correctly."""
    y = load_airline()

    series_names = ["s1", "s2", "s3"]
    fh = [1, 2]
    alpha = [0, 0.5, 1]

    index = pd.MultiIndex.from_product(
        [series_names, fh], names=["time_series", "time"]
    )
    df = pd.DataFrame(data=[1, 10, 2, 11, 3, 12], index=index)

    quantiles_column_index = pd.MultiIndex.from_product([[y.name], alpha])

    output_df = pd.DataFrame(
        data=[[1.0, 2.0, 3.0], [10.0, 11.0, 12.0]],
        columns=quantiles_column_index,
        index=pd.Index(data=fh, name="time"),
    )

    f = BaggingForecaster.create_test_instance()
    f.fit(y)

    calc_output = f._calculate_data_quantiles(df, alpha)
    pd.testing.assert_frame_equal(calc_output, output_df)


@pytest.mark.skipif(
    not run_test_for_class(BaggingForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_bagging_forecaster_missing_values_tag():
    """Test capability:missing_values tag reflects forecaster and transformer."""
    from sktime.forecasting.compose import MultiplexForecaster
    from sktime.forecasting.naive import NaiveForecaster
    from sktime.forecasting.trend import PolynomialTrendForecaster
    from sktime.transformations.base import BaseTransformer
    from sktime.transformations.bootstrap import MovingBlockBootstrapTransformer

    class _PanelMissingOkTransformer(BaseTransformer):
        _tags = {
            "scitype:transform-input": "Series",
            "scitype:transform-output": "Panel",
            "capability:missing_values": True,
        }

        def _transform(self, X, y=None):
            return pd.concat({"s0": X, "s1": X}, names=["instances", "time"])

    # Default bootstrap_transformer is STLBootstrapTransformer (missing_values=False)
    assert not BaggingForecaster().get_tag("capability:missing_values")

    # MovingBlockBootstrapTransformer has capability:missing_values=False
    est_boot_false = BaggingForecaster(
        bootstrap_transformer=MovingBlockBootstrapTransformer(),
        forecaster=NaiveForecaster(),
    )
    assert not est_boot_false.get_tag("capability:missing_values")

    # PolynomialTrendForecaster has capability:missing_values=False
    est_fcst_false = BaggingForecaster(
        bootstrap_transformer=_PanelMissingOkTransformer(),
        forecaster=PolynomialTrendForecaster(),
    )
    assert not est_fcst_false.get_tag("capability:missing_values")

    # Both transformer and NaiveForecaster support missing values
    est_both_true = BaggingForecaster(
        bootstrap_transformer=_PanelMissingOkTransformer(),
        forecaster=NaiveForecaster(),
    )
    assert est_both_true.get_tag("capability:missing_values")

    # Nested parameter updates via set_params must refresh dynamic tags
    est_nested = BaggingForecaster(
        bootstrap_transformer=_PanelMissingOkTransformer(),
        forecaster=MultiplexForecaster(
            [
                ("poly", PolynomialTrendForecaster()),
                ("naive", NaiveForecaster()),
            ],
            selected_forecaster="poly",
        ),
    )
    assert not est_nested.get_tag("capability:missing_values")
    est_nested.set_params(forecaster__selected_forecaster="naive")
    assert est_nested.get_tag("capability:missing_values")
    est_nested.set_params(forecaster__selected_forecaster="poly")
    assert not est_nested.get_tag("capability:missing_values")
