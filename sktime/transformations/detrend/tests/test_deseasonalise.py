"""Tests for Deseasonalizer."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

__author__ = ["mloning"]
__all__ = []

import numpy as np
import pandas as pd
import pytest

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.detrend import Deseasonalizer, STLTransformer
from sktime.utils._testing.forecasting import make_forecasting_problem

MODELS = ["additive", "multiplicative"]
TEST_SPS = [3, 12]


@pytest.mark.skipif(
    not run_test_for_class(Deseasonalizer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("sp", TEST_SPS)
def test_deseasonalised_values(sp):
    from statsmodels.tsa.seasonal import seasonal_decompose

    from sktime.split import temporal_train_test_split

    y = make_forecasting_problem()
    y_train, _ = temporal_train_test_split(y, train_size=0.75)

    transformer = Deseasonalizer(sp=sp)
    transformer.fit(y_train)
    actual = transformer.transform(y_train)

    r = seasonal_decompose(y_train, period=sp)
    expected = y_train - r.seasonal
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.skipif(
    not run_test_for_class(Deseasonalizer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("sp", TEST_SPS)
@pytest.mark.parametrize("model", MODELS)
def test_transform_time_index(sp, model):
    from sktime.split import temporal_train_test_split

    y = make_forecasting_problem()
    y_train, y_test = temporal_train_test_split(y, train_size=0.75)

    transformer = Deseasonalizer(sp=sp, model=model)
    transformer.fit(y_train)
    yt = transformer.transform(y_test)
    np.testing.assert_array_equal(yt.index, y_test.index)


@pytest.mark.skipif(
    not run_test_for_class(Deseasonalizer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("sp", TEST_SPS)
@pytest.mark.parametrize("model", MODELS)
def test_inverse_transform_time_index(sp, model):
    from sktime.split import temporal_train_test_split

    y = make_forecasting_problem()
    y_train, y_test = temporal_train_test_split(y, train_size=0.75)

    transformer = Deseasonalizer(sp=sp, model=model)
    transformer.fit(y_train)
    yit = transformer.inverse_transform(y_test)
    np.testing.assert_array_equal(yit.index, y_test.index)


@pytest.mark.skipif(
    not run_test_for_class(Deseasonalizer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("sp", TEST_SPS)
@pytest.mark.parametrize("model", MODELS)
def test_transform_inverse_transform_equivalence(sp, model):
    from sktime.split import temporal_train_test_split

    y = make_forecasting_problem()
    y_train, _ = temporal_train_test_split(y, train_size=0.75)

    transformer = Deseasonalizer(sp=sp, model=model)
    transformer.fit(y_train)
    yit = transformer.inverse_transform(transformer.transform(y_train))
    np.testing.assert_array_equal(y_train.index, yit.index)
    np.testing.assert_array_almost_equal(y_train, yit)


@pytest.mark.skipif(
    not run_test_for_class(Deseasonalizer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_deseasonalizer_in_pipeline():
    """Test deseasonalizer in pipeline, see issue #3267."""
    from sktime.datasets import load_airline
    from sktime.forecasting.compose import TransformedTargetForecaster
    from sktime.forecasting.theta import ThetaForecaster
    from sktime.transformations.detrend import Deseasonalizer

    all_df = load_airline().to_frame()

    model = TransformedTargetForecaster(
        [
            ("deseasonalize", Deseasonalizer(model="additive", sp=12)),
            ("forecast", ThetaForecaster()),
        ]
    )
    train_df = all_df["1949":"1950"]
    model.fit(train_df)
    model.update(y=all_df["1951":"1951"])


@pytest.mark.skipif(
    not run_test_for_class(STLTransformer),
    reason="run only if STLTransformer and its dependencies are available",
)
@pytest.mark.parametrize("return_components", [True, False])
def test_stl_inverse(return_components):
    """Recompose the actual STL output on the airline series (issue #6337)."""
    from sktime.datasets import load_airline

    X = load_airline()
    transformer = STLTransformer(sp=12, return_components=return_components)
    components = transformer.fit_transform(X)
    actual = transformer.inverse_transform(components)
    if return_components:
        pd.testing.assert_frame_equal(actual, X.to_frame())
    else:
        pd.testing.assert_series_equal(actual, components)


@pytest.mark.skipif(
    not run_test_for_class(STLTransformer),
    reason="run only if STLTransformer and its dependencies are available",
)
@pytest.mark.parametrize("n_columns", [1, 2])
@pytest.mark.parametrize("depth", [0, 1, 2])
def test_stl_recompose_by_variable(n_columns, depth):
    """Each variable has independent components, also in panels and hierarchies."""
    time = pd.period_range("2001-01", periods=24, freq="M", name="month")
    X = pd.DataFrame(
        {"z__units": np.arange(24.0), "a": np.arange(24.0) ** 2}, index=time
    )
    X.columns.name = "target"
    X = X.iloc[:, :n_columns]
    if depth == 1:
        X = pd.concat([X, X + 100], keys=["west", "east"], names=["site", "month"])
    elif depth == 2:
        X = pd.concat(
            [X, X + 100], keys=[("a", 2), ("b", 1)], names=["area", "site", "month"]
        )

    transformer = STLTransformer(sp=4, return_components=True)
    components = transformer.fit_transform(X)
    assert components.shape == (len(X), 4 * n_columns)
    actual = transformer.inverse_transform(components.iloc[:, ::-1])
    pd.testing.assert_frame_equal(actual, X)
    pd.testing.assert_frame_equal(transformer.inverse_transform(X), X)


@pytest.mark.skipif(
    not run_test_for_class(STLTransformer),
    reason="run only if STLTransformer and its dependencies are available",
)
@pytest.mark.parametrize("panel", [False, True])
@pytest.mark.parametrize("n_columns", [1, 2])
def test_stl_inverse_array(panel, n_columns):
    """Unlabeled inputs use the component order in transform."""
    X = np.arange(24.0 * n_columns).reshape((24, n_columns))
    if panel:
        X = np.stack([X.T, 2 * X.T])
    transformer = STLTransformer(sp=4, return_components=True)
    actual = transformer.inverse_transform(transformer.fit_transform(X))
    np.testing.assert_allclose(actual, X, atol=1e-10)
    np.testing.assert_array_equal(transformer.inverse_transform(X), X)


@pytest.mark.skipif(
    not run_test_for_class(STLTransformer),
    reason="run only if STLTransformer and its dependencies are available",
)
def test_stl_inverse_forecast_components():
    """Prefer the separate trend and residual forecasts over their aggregate."""
    X = pd.DataFrame({"sales": np.arange(24.0)})
    transformer = STLTransformer(sp=4, return_components=True).fit(X)
    components = pd.DataFrame(
        {"trend": [10.0, 12], "resid": [2.0, -1], "seasonal": [1.0, -3]},
        index=[24, 26],
    )
    expected = pd.DataFrame({"sales": [13.0, 8]}, index=components.index)
    pd.testing.assert_frame_equal(transformer.inverse_transform(components), expected)
    components["transformed"] = [50.0, 25]
    pd.testing.assert_frame_equal(transformer.inverse_transform(components), expected)
    for omit in [["trend", "resid"], ["resid"], ["trend"]]:
        partial = components.drop(columns=omit)
        pd.testing.assert_frame_equal(
            transformer.inverse_transform(partial),
            pd.DataFrame({"sales": [51.0, 22]}, index=components.index),
        )


@pytest.mark.skipif(
    not run_test_for_class(STLTransformer),
    reason="run only if STLTransformer and its dependencies are available",
)
def test_stl_missing_variable():
    """Identify a variable with no component forecasts."""
    X = pd.DataFrame({7: np.arange(24.0), 5: np.arange(24.0) ** 2})
    transformer = STLTransformer(sp=4, return_components=True)
    components = transformer.fit_transform(X)
    with pytest.raises(ValueError, match="Missing STL components for variable 5"):
        transformer.inverse_transform(components.iloc[:, :4])


@pytest.mark.skipif(
    not run_test_for_class(STLTransformer),
    reason="run only if STLTransformer and its dependencies are available",
)
@pytest.mark.parametrize("n_columns", [1, 2])
def test_stl_component_forecast(n_columns):
    """Last-value forecasts of all components recompose to the last observation."""
    from sktime.forecasting.naive import NaiveForecaster

    X = pd.DataFrame({"b": np.arange(24.0), "a": np.arange(24.0) ** 2})
    X = X.iloc[:, :n_columns]
    model = STLTransformer(sp=4, return_components=True) * NaiveForecaster()
    actual = model.fit(X).predict(fh=[1, 3])
    expected = X.iloc[[-1, -1]].set_axis([24, 26])
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.skipif(
    not run_test_for_class(STLTransformer),
    reason="run only if STLTransformer and its dependencies are available",
)
def test_stl_multiindex_columns():
    """Use the forward flattening convention and restore named column levels."""
    columns = pd.MultiIndex.from_tuples(
        [("west__hub", 7), ("east", 4)], names=["site", "product"]
    )
    X = pd.DataFrame(np.arange(48.0).reshape(24, 2), columns=columns)
    transformer = STLTransformer(sp=4, return_components=True)
    components = transformer.fit_transform(X)
    actual = transformer.inverse_transform(components.iloc[:, ::-1])
    pd.testing.assert_frame_equal(actual, X)
