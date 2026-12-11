"""Tests for Deseasonalizer."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

__author__ = ["mloning"]
__all__ = []

import numpy as np
import pytest

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.detrend import Deseasonalizer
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
@pytest.mark.parametrize("model", MODELS)
def test_inverse_transform_non_contiguous_index(model):
    """Seasonal components must follow the time index when it has gaps."""
    from sktime.split import temporal_train_test_split

    y = make_forecasting_problem()
    y_train, y_test = temporal_train_test_split(y, train_size=0.75)

    transformer = Deseasonalizer(sp=12, model=model)
    transformer.fit(y_train)
    y_test = y_test.iloc[:12]
    subset = y_test.iloc[[0, 3, 5, 11]]

    expected = transformer.inverse_transform(y_test).iloc[[0, 3, 5, 11]]
    actual = transformer.inverse_transform(subset)
    np.testing.assert_array_almost_equal(actual, expected)

    expected = transformer.transform(y_test).iloc[[0, 3, 5, 11]]
    actual = transformer.transform(subset)
    np.testing.assert_array_almost_equal(actual, expected)


@pytest.mark.skipif(
    not run_test_for_class(Deseasonalizer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_seasonal_alignment_counts_steps_of_fitted_index():
    """Seasonal positions count steps of the fitted index, not raw differences."""
    import pandas as pd

    # integer index with stride 2
    pattern = np.array([1.0, 5.0, 3.0, 9.0])
    y = pd.Series(100 + np.tile(pattern, 10), index=pd.RangeIndex(0, 80, 2))
    transformer = Deseasonalizer(sp=4).fit(y)
    np.testing.assert_array_almost_equal(transformer.transform(y), np.full(40, 104.5))
    future = pd.Series(np.zeros(3), index=pd.Index([82, 88, 92]))
    np.testing.assert_array_almost_equal(
        transformer.inverse_transform(future), [0.5, -3.5, -1.5]
    )

    # daily index across a daylight saving time change
    index = pd.date_range("2026-03-01", periods=42, freq="D", tz="Europe/Berlin")
    y = pd.Series(100 + np.tile(np.arange(7.0), 6), index=index)
    transformer = Deseasonalizer(sp=7).fit(y)
    np.testing.assert_array_almost_equal(transformer.transform(y), np.full(42, 103.0))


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
    not run_test_for_class(Deseasonalizer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("return_components", [True, False])
def test_stl_inverse(return_components):
    """Test STLtransformer inverse_transform."""
    from sktime.datasets import load_airline
    from sktime.transformations.detrend import STLTransformer

    X = load_airline()
    transformer = STLTransformer(sp=12, return_components=return_components)
    transformer.fit_transform(X)
    Xit = transformer.inverse_transform(X)
    # this currently fails, bug #6337
    # Xit = transformer.inverse_transform(Xt)

    # check that the index is preserved
    assert X.index.equals(Xit.index)
