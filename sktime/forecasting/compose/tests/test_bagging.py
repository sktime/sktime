#!/usr/bin/env python3 -u
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for Bagging Forecasters."""

import numpy as np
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
@pytest.mark.parametrize("stores", [["store_A", "store_B"], ["store_B", "store_A"]])
def test_bagging_forecaster_gen_x_bootstraps_panel_index_alignment(stores):
    """Test that _gen_X_bootstraps aligns Panel index levels and order with y."""
    from sklearn.linear_model import LinearRegression

    from sktime.forecasting.compose import YfromX
    from sktime.transformations.bootstrap import MovingBlockBootstrapTransformer

    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    idx = pd.MultiIndex.from_product([stores, dates], names=["store", "time"])
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"promo": rng.normal(size=len(idx))}, index=idx)
    y = pd.DataFrame(
        {"sales": 10.0 + 2.0 * X["promo"] + rng.normal(scale=0.1, size=len(idx))},
        index=idx,
    )

    f = BaggingForecaster(
        bootstrap_transformer=MovingBlockBootstrapTransformer(
            block_length=4, n_series=2, random_state=42
        ),
        forecaster=YfromX(LinearRegression()),
        random_state=42,
    )

    y_bootstraps = f.bootstrap_transformer_.fit_transform(X=y)
    f._y_bs_ix = y_bootstraps.index
    X_bootstraps = f._gen_X_bootstraps(X)

    assert X_bootstraps.index.names[:-1] == y_bootstraps.index.names[:-1]

    y_keys = [key for key, _ in y_bootstraps.groupby(level=[0, 1], sort=False)]
    X_keys = [key for key, _ in X_bootstraps.groupby(level=[0, 1], sort=False)]
    assert X_keys == y_keys


@pytest.mark.skipif(
    not run_test_for_class(BaggingForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_bagging_forecaster_panel_exogenous_no_cross_wiring():
    """Test Panel fit/predict with exogenous X does not cross-wire instances."""
    from sklearn.linear_model import LinearRegression

    from sktime.forecasting.compose import YfromX
    from sktime.transformations.bootstrap import RepeatBootstrapTransformer

    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    t = np.arange(20, dtype=float)
    x_a = np.sin(t)
    x_b = np.cos(t) + 100.0
    y_a = 10.0 * x_a
    y_b = -10.0 * x_b

    idx = pd.MultiIndex.from_product(
        [["store_A", "store_B"], dates], names=["store", "time"]
    )
    X = pd.DataFrame({"x": np.concatenate([x_a, x_b])}, index=idx)
    y = pd.DataFrame({"y": np.concatenate([y_a, y_b])}, index=idx)

    y_train = y.loc[(slice(None), slice(None, "2024-01-17")), :]
    X_train = X.loc[(slice(None), slice(None, "2024-01-17")), :]
    y_test = y.loc[(slice(None), slice("2024-01-18", None)), :]
    X_test = X.loc[(slice(None), slice("2024-01-18", None)), :]

    # RepeatBootstrapTransformer keeps each replicate identical to y so every
    # inner regression recovers the exact true slope (+/-10.0);
    # MovingBlockBootstrapTransformer requires block_length < len(y_train) and
    # shifts y relative to unshifted X.
    f = BaggingForecaster(
        bootstrap_transformer=RepeatBootstrapTransformer(n_series=3),
        forecaster=YfromX(LinearRegression()),
        random_state=42,
    )
    f.fit(y_train, X=X_train, fh=[1, 2, 3])
    y_pred = f.predict(fh=[1, 2, 3], X=X_test)

    for (store, _), est in f.forecaster_.forecasters_["forecasters"].items():
        expected_slope = 10.0 if store == "store_A" else -10.0
        assert np.isclose(est.estimator_.coef_[0], expected_slope)

    assert np.allclose(y_pred["y"].to_numpy(), y_test["y"].to_numpy(), atol=1e-6)


@pytest.mark.skipif(
    not run_test_for_class(BaggingForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("bootstrap", ["repeat", "mbb"])
def test_bagging_forecaster_panel_empty_exogenous_predict(bootstrap):
    """Test empty Panel X keeps the bootstrap MultiIndex structure."""
    from sktime.forecasting.naive import NaiveForecaster
    from sktime.transformations.bootstrap import (
        MovingBlockBootstrapTransformer,
        RepeatBootstrapTransformer,
    )

    if bootstrap == "repeat":
        bootstrap_transformer = RepeatBootstrapTransformer(n_series=2)
    else:
        bootstrap_transformer = MovingBlockBootstrapTransformer(
            block_length=4, n_series=2, random_state=42
        )

    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    idx = pd.MultiIndex.from_product(
        [["store_A", "store_B"], dates], names=["store", "time"]
    )
    y = pd.DataFrame({"y": np.arange(len(idx), dtype=float)}, index=idx)
    X = pd.DataFrame(
        {
            "x_float": np.arange(len(idx), dtype=float),
            "x_int": np.arange(len(idx), dtype="int64"),
        },
        index=idx,
    )
    X_empty = X.iloc[:0]

    f = BaggingForecaster(
        bootstrap_transformer=bootstrap_transformer,
        forecaster=NaiveForecaster(),
    )
    f.fit(y, X=X, fh=[1, 2])

    X_bootstraps = f._gen_X_bootstraps(X_empty)
    assert X_bootstraps.empty
    assert isinstance(X_bootstraps.index, pd.MultiIndex)
    assert X_bootstraps.index.names == [
        *X.index.names[:-1],
        f._y_bs_ix.names[-2],
        X.index.names[-1],
    ]
    assert list(X_bootstraps.columns) == list(X.columns)
    assert X_bootstraps.dtypes.equals(X.dtypes)

    y_pred = f.predict(fh=[1, 2], X=X_empty)
    assert y_pred.shape == (4, 1)
    assert y_pred.index.names == ["store", "time"]


@pytest.mark.skipif(
    not run_test_for_class(BaggingForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("scitype", ["series", "panel"])
def test_bagging_forecaster_zero_column_exogenous_preserves_rows(scitype):
    """Test zero-column X with rows still replicates rows across bootstraps."""
    from sklearn.dummy import DummyRegressor

    from sktime.forecasting.compose import YfromX
    from sktime.transformations.bootstrap import RepeatBootstrapTransformer

    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    if scitype == "series":
        idx = dates
        expected_bs_rows = 8
        expected_pred_shape = (2, 1)
        fh_dates = pd.date_range("2024-01-05", periods=2, freq="D")
        X_pred = pd.DataFrame(index=fh_dates)
    else:
        idx = pd.MultiIndex.from_product(
            [["store_A", "store_B"], dates], names=["store", "time"]
        )
        expected_bs_rows = 16
        expected_pred_shape = (4, 1)
        fh_dates = pd.date_range("2024-01-05", periods=2, freq="D")
        pred_idx = pd.MultiIndex.from_product(
            [["store_A", "store_B"], fh_dates], names=["store", "time"]
        )
        X_pred = pd.DataFrame(index=pred_idx)

    y = pd.DataFrame({"y": np.arange(1, len(idx) + 1, dtype=float)}, index=idx)
    X = pd.DataFrame(index=y.index)

    f = BaggingForecaster(
        bootstrap_transformer=RepeatBootstrapTransformer(n_series=2),
        forecaster=YfromX(DummyRegressor()),
    )
    f.fit(y, X=X, fh=[1, 2])

    X_bootstraps = f._gen_X_bootstraps(X)
    assert X_bootstraps.shape == (expected_bs_rows, 0)
    assert X_bootstraps.index.names[:-1] == f._y_bs_ix.names[:-1]

    y_pred = f.predict(fh=[1, 2], X=X_pred)
    assert y_pred.shape == expected_pred_shape
