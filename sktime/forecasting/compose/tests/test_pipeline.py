#!/usr/bin/env python3 -u
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for forecasting pipelines."""

__author__ = ["mloning", "fkiraly"]
__all__ = []

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVR

from sktime.datasets import load_airline, load_longley
from sktime.datatypes import get_examples
from sktime.datatypes._utilities import get_window
from sktime.forecasting.compose import (
    ForecastingPipeline,
    TransformedTargetForecaster,
    YfromX,
    make_reduction,
)
from sktime.forecasting.ets import AutoETS
from sktime.forecasting.model_selection import ForecastingGridSearchCV
from sktime.forecasting.naive import NaiveForecaster
from sktime.forecasting.pytorchforecasting import PytorchForecastingNBeats
from sktime.forecasting.trend import PolynomialTrendForecaster
from sktime.split import ExpandingWindowSplitter, temporal_train_test_split
from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.adapt import TabularToSeriesAdaptor
from sktime.transformations.boxcox import LogTransformer
from sktime.transformations.compose import OptionalPassthrough, YtoX
from sktime.transformations.detrend import Detrender
from sktime.transformations.difference import Differencer
from sktime.transformations.exponent import ExponentTransformer
from sktime.transformations.feature_selection import FeatureSelection
from sktime.transformations.fourier import FourierFeatures
from sktime.transformations.hierarchical.aggregate import Aggregator
from sktime.transformations.impute import Imputer
from sktime.transformations.lag import Lag
from sktime.transformations.outlier_detection import HampelFilter
from sktime.utils._testing.estimator_checks import _assert_array_almost_equal
from sktime.utils._testing.series import _make_series
from sktime.utils.estimators import MockForecaster


@pytest.mark.skipif(
    not run_test_for_class([TransformedTargetForecaster, TabularToSeriesAdaptor]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_pipeline():
    """Test results of TransformedTargetForecaster."""
    y = load_airline()
    y_train, y_test = temporal_train_test_split(y)

    forecaster = TransformedTargetForecaster(
        [
            ("t1", ExponentTransformer()),
            ("t2", TabularToSeriesAdaptor(MinMaxScaler())),
            ("forecaster", NaiveForecaster()),
        ]
    )
    fh = np.arange(len(y_test)) + 1
    forecaster.fit(y_train, fh=fh)
    actual = forecaster.predict()

    def compute_expected_y_pred(y_train, fh):
        # fitting
        yt = y_train.copy()
        t1 = ExponentTransformer()
        yt = t1.fit_transform(yt)
        t2 = TabularToSeriesAdaptor(MinMaxScaler())
        yt = t2.fit_transform(yt)
        forecaster = NaiveForecaster()
        forecaster.fit(yt, fh=fh)

        # predicting
        y_pred = forecaster.predict()
        y_pred = t2.inverse_transform(y_pred)
        y_pred = t1.inverse_transform(y_pred)
        return y_pred

    expected = compute_expected_y_pred(y_train, fh)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.skipif(
    not run_test_for_class(TransformedTargetForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_skip_inverse_transform():
    """Test transformers with skip-inverse-transform tag in pipeline."""
    y = load_airline()
    # add nan and outlier
    y.iloc[3] = np.nan
    y.iloc[4] = y.iloc[4] * 20

    y_train, y_test = temporal_train_test_split(y)
    forecaster = TransformedTargetForecaster(
        [
            ("t1", HampelFilter(window_length=12)),
            ("t2", Imputer(method="mean")),
            ("forecaster", NaiveForecaster()),
        ]
    )
    fh = np.arange(len(y_test)) + 1
    forecaster.fit(y_train, fh=fh)
    y_pred = forecaster.predict()
    assert isinstance(y_pred, pd.Series)


@pytest.mark.skipif(
    not run_test_for_class(
        [
            AutoETS,
            TransformedTargetForecaster,
            OptionalPassthrough,
            ForecastingPipeline,
        ]
    ),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_nesting_pipelines():
    """Test that nesting of pipelines works."""
    from sktime.transformations.boxcox import LogTransformer
    from sktime.transformations.detrend import Detrender
    from sktime.utils._testing.scenarios_forecasting import (
        ForecasterFitPredictUnivariateWithX,
    )

    pipe = ForecastingPipeline(
        steps=[
            ("logX", OptionalPassthrough(LogTransformer())),
            ("detrenderX", OptionalPassthrough(Detrender(forecaster=AutoETS()))),
            (
                "etsforecaster",
                TransformedTargetForecaster(
                    steps=[
                        ("log", OptionalPassthrough(LogTransformer())),
                        ("autoETS", AutoETS()),
                    ]
                ),
            ),
        ]
    )

    scenario = ForecasterFitPredictUnivariateWithX()

    scenario.run(pipe, method_sequence=["fit", "predict"])


@pytest.mark.skipif(
    not run_test_for_class(TransformedTargetForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_pipeline_with_detrender():
    """Tests a specific pipeline that triggers multiple back/forth conversions."""
    y = load_airline()

    trans_fc = TransformedTargetForecaster(
        [
            ("detrender", Detrender(forecaster=PolynomialTrendForecaster(degree=1))),
            ("forecaster", NaiveForecaster(strategy="last")),
        ]
    )
    trans_fc.fit(y)
    trans_fc.predict(1)


@pytest.mark.skipif(
    not run_test_for_class(
        [
            TransformedTargetForecaster,
            OptionalPassthrough,
            ForecastingPipeline,
            TabularToSeriesAdaptor,
            make_reduction,
        ]
    ),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_pipeline_with_dimension_changing_transformer():
    """Example of pipeline with dimension changing transformer.

    The code below should run without generating any errors.  Issues can arise from
    using Differencer in the pipeline.
    """
    y, X = load_longley()

    # split train/test both y and X
    fh = 3
    train_model, test_model = temporal_train_test_split(y, fh=fh)
    X_train = X[X.index.isin(train_model.index)]

    # pipeline
    pipe = TransformedTargetForecaster(
        steps=[
            ("log", OptionalPassthrough(LogTransformer())),
            ("differencer", Differencer(na_handling="drop_na")),
            ("scaler", TabularToSeriesAdaptor(StandardScaler())),
            (
                "myforecasterpipe",
                ForecastingPipeline(
                    steps=[
                        ("logX", OptionalPassthrough(LogTransformer())),
                        ("differencerX", Differencer(na_handling="drop_na")),
                        ("scalerX", TabularToSeriesAdaptor(StandardScaler())),
                        ("myforecaster", make_reduction(SVR())),
                    ]
                ),
            ),
        ]
    )

    # cv setup
    N_cv_fold = 1
    step_cv = 1
    cv = ExpandingWindowSplitter(
        initial_window=len(train_model) - (N_cv_fold - 1) * step_cv - fh,
        step_length=step_cv,
        fh=fh,
    )

    param_grid = [
        {
            "log__passthrough": [False],
            "myforecasterpipe__logX__passthrough": [False],
            "myforecasterpipe__myforecaster__window_length": [2, 3],
            "myforecasterpipe__myforecaster__estimator__C": [10, 100],
        },
        {
            "log__passthrough": [True],
            "myforecasterpipe__logX__passthrough": [True],
            "myforecasterpipe__myforecaster__window_length": [2, 3],
            "myforecasterpipe__myforecaster__estimator__C": [10, 100],
        },
    ]

    # grid search
    gscv = ForecastingGridSearchCV(
        forecaster=pipe, cv=cv, param_grid=param_grid, verbose=1
    )

    # fit
    gscv.fit(train_model, X=X_train)


@pytest.mark.skipif(
    not run_test_for_class([Aggregator, ForecastingPipeline]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_nested_pipeline_with_index_creation_y_before_X():
    """Tests a nested pipeline where y indices are created before X indices.

    The potential failure mode is the pipeline failing as y has more indices than X, in
    an intermediate stage and erroneous checks from the pipeline raise an error.
    """
    X = get_examples("pd_multiindex_hier")[0]
    y = get_examples("pd_multiindex_hier")[1]

    X_train = get_window(X, lag=1)
    y_train = get_window(y, lag=1)
    X_test = get_window(X, window_length=1)

    # simple forecaster that can deal with exogenous data
    yfromx = YfromX.create_test_instance()

    # Aggregator creates indices for y (via *), then for X (via ForecastingPipeline)
    f = Aggregator() * ForecastingPipeline([Aggregator(), yfromx])

    f.fit(y=y_train, X=X_train, fh=1)
    y_pred = f.predict(X=X_test)

    # some basic expected output format checks
    assert isinstance(y_pred, pd.DataFrame)
    assert isinstance(y_pred.index, pd.MultiIndex)
    assert len(y_pred) == 9


@pytest.mark.skipif(
    not run_test_for_class([Aggregator, ForecastingPipeline]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_nested_pipeline_with_index_creation_X_before_y():
    """Tests a nested pipeline where X indices are created before y indices.

    The potential failure mode is the pipeline failing as X has more indices than y, in
    an intermediate stage and erroneous checks from the pipeline raise an error.
    """
    X = get_examples("pd_multiindex_hier")[0]
    y = get_examples("pd_multiindex_hier")[1]

    X_train = get_window(X, lag=1)
    y_train = get_window(y, lag=1)
    X_test = get_window(X, window_length=1)

    # simple forecaster that can deal with exogenous data
    yfromx = YfromX.create_test_instance()

    # Aggregator creates indices for X (via ForecastingPipeline), then for y (via *)
    f = ForecastingPipeline([Aggregator(), Aggregator() * yfromx])

    f.fit(y=y_train, X=X_train, fh=1)
    y_pred = f.predict(X=X_test)

    # some basic expected output format checks
    assert isinstance(y_pred, pd.DataFrame)
    assert isinstance(y_pred.index, pd.MultiIndex)
    assert len(y_pred) == 9


@pytest.mark.skipif(
    not run_test_for_class([TabularToSeriesAdaptor, TransformedTargetForecaster]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_forecasting_pipeline_dunder_endog():
    """Test forecasting pipeline dunder for endogeneous transformation."""
    y = load_airline()
    y_train, y_test = temporal_train_test_split(y)

    forecaster = ExponentTransformer() * MinMaxScaler() * NaiveForecaster()

    assert isinstance(forecaster, TransformedTargetForecaster)
    assert isinstance(forecaster.steps[0], ExponentTransformer)
    assert isinstance(forecaster.steps[1], TabularToSeriesAdaptor)
    assert isinstance(forecaster.steps[2], NaiveForecaster)

    fh = np.arange(len(y_test)) + 1
    forecaster.fit(y_train, fh=fh)
    actual = forecaster.predict()

    def compute_expected_y_pred(y_train, fh):
        # fitting
        yt = y_train.copy()
        t1 = ExponentTransformer()
        yt = t1.fit_transform(yt)
        t2 = TabularToSeriesAdaptor(MinMaxScaler())
        yt = t2.fit_transform(yt)
        forecaster = NaiveForecaster()
        forecaster.fit(yt, fh=fh)

        # predicting
        y_pred = forecaster.predict()
        y_pred = t2.inverse_transform(y_pred)
        y_pred = t1.inverse_transform(y_pred)
        return y_pred

    expected = compute_expected_y_pred(y_train, fh)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.skipif(
    not run_test_for_class([TabularToSeriesAdaptor, ForecastingPipeline]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_forecasting_pipeline_dunder_exog():
    """Test forecasting pipeline dunder for exogenous transformation."""
    y = _make_series()
    y_train, y_test = temporal_train_test_split(y)
    X = _make_series(n_columns=2)
    X_train, X_test = temporal_train_test_split(X)

    # simple forecaster that can deal with exogenous data
    yfromx = YfromX.create_test_instance()

    forecaster = ExponentTransformer() ** MinMaxScaler() ** yfromx
    forecaster_alt = (ExponentTransformer() * MinMaxScaler()) ** yfromx

    assert isinstance(forecaster, ForecastingPipeline)
    assert isinstance(forecaster.steps[0], ExponentTransformer)
    assert isinstance(forecaster.steps[1], TabularToSeriesAdaptor)
    assert isinstance(forecaster.steps[2], YfromX)
    assert isinstance(forecaster_alt, ForecastingPipeline)
    assert isinstance(forecaster_alt.steps[0], ExponentTransformer)
    assert isinstance(forecaster_alt.steps[1], TabularToSeriesAdaptor)
    assert isinstance(forecaster_alt.steps[2], YfromX)

    fh = np.arange(len(y_test)) + 1
    forecaster.fit(y_train, fh=fh, X=X_train)
    actual = forecaster.predict(X=X_test)

    forecaster_alt.fit(y_train, fh=fh, X=X_train)
    actual_alt = forecaster_alt.predict(X=X_test)

    def compute_expected_y_pred(y_train, X_train, X_test, fh):
        # fitting
        yt = y_train.copy()
        Xt = X_train.copy()
        t1 = ExponentTransformer()
        Xt = t1.fit_transform(Xt)
        t2 = TabularToSeriesAdaptor(MinMaxScaler())
        Xt = t2.fit_transform(Xt)
        forecaster = YfromX.create_test_instance()
        forecaster.fit(yt, fh=fh, X=Xt)

        # predicting
        Xtt = X_test.copy()
        Xtt = t1.transform(Xtt)
        Xtt = t2.transform(Xtt)
        y_pred = forecaster.predict(X=Xtt)
        return y_pred

    expected = compute_expected_y_pred(y_train, X_train, X_test, fh)
    _assert_array_almost_equal(actual, expected, decimal=2)
    _assert_array_almost_equal(actual_alt, expected, decimal=2)


@pytest.mark.skipif(
    not run_test_for_class([TransformedTargetForecaster, ForecastingPipeline, Imputer]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_tag_handles_missing_data():
    """Test missing data with Imputer in pipelines.

    Make sure that no exception is raised when NaN and Imputer is given. This test is
    based on bug issue #3547.
    """
    forecaster = MockForecaster()
    # make sure that test forecaster can't handle missing data
    forecaster.set_tags(**{"capability:missing_values": False})

    y = _make_series()
    y.iloc[10] = np.nan

    # test only TransformedTargetForecaster
    y_pipe = TransformedTargetForecaster(
        steps=[("transformer_y", Imputer()), ("model", forecaster)]
    )
    y_pipe.fit(y)

    # test TransformedTargetForecaster and ForecastingPipeline nested
    y_pipe = TransformedTargetForecaster(
        steps=[("transformer_y", Imputer()), ("model", forecaster)]
    )
    X_pipe = ForecastingPipeline(steps=[("forecaster", y_pipe)])
    X_pipe.fit(y)


@pytest.mark.skipif(
    not run_test_for_class([TransformedTargetForecaster, ForecastingPipeline]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_subset_getitem():
    """Test subsetting using the [ ] dunder, __getitem__."""
    y = _make_series(n_columns=3)
    y.columns = ["x", "y", "z"]
    y_train, _ = temporal_train_test_split(y)
    X = _make_series(n_columns=3)
    X.columns = ["a", "b", "c"]
    X_train, X_test = temporal_train_test_split(X)

    # simple forecaster that can deal with exogenous data
    f = YfromX.create_test_instance()

    f_before = f[["a", "b"]]
    f_before_with_colon = f[["a", "b"], :]
    f_after_with_colon = f[:, ["x", "y"]]
    f_both = f[["a", "b"], ["y", "z"]]
    f_none = f[:, :]

    assert isinstance(f_before, ForecastingPipeline)
    assert isinstance(f_after_with_colon, TransformedTargetForecaster)
    assert isinstance(f_before_with_colon, ForecastingPipeline)
    assert isinstance(f_both, TransformedTargetForecaster)
    assert isinstance(f_none, YfromX)

    y_pred = f.fit(y_train, X_train, fh=X_test.index).predict(X=X_test)

    y_pred_f_before = f_before.fit(y_train, X_train, fh=X_test.index).predict(X=X_test)
    y_pred_f_before_with_colon = f_before_with_colon.fit(
        y_train, X_train, fh=X_test.index
    ).predict(X=X_test)
    y_pred_f_after_with_colon = f_after_with_colon.fit(
        y_train, X_train, fh=X_test.index
    ).predict(X=X_test)
    y_pred_f_both = f_both.fit(y_train, X_train, fh=X_test.index).predict(X=X_test)
    y_pred_f_none = f_none.fit(y_train, X_train, fh=X_test.index).predict(X=X_test)

    _assert_array_almost_equal(y_pred, y_pred_f_none)
    _assert_array_almost_equal(y_pred_f_before, y_pred_f_before_with_colon)
    _assert_array_almost_equal(y_pred_f_before, y_pred_f_both[["y", "z"]])
    _assert_array_almost_equal(y_pred_f_after_with_colon, y_pred_f_none[["x", "y"]])
    _assert_array_almost_equal(y_pred_f_before_with_colon, y_pred_f_both[["y", "z"]])


@pytest.mark.skipif(
    not run_test_for_class([YfromX, YtoX, Lag, Imputer]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_featurizer_forecastingpipeline_logic():
    """Test that ForecastingPipeline works with featurizer transformers without exog."""
    y, X = load_longley()
    y_train, y_test, X_train, X_test = temporal_train_test_split(y, X)

    # simple forecaster that can deal with exogenous data
    f = YfromX.create_test_instance()

    lagged_y_trafo = YtoX() * Lag(1, index_out="original") * Imputer()
    # we need to specify index_out="original" as otherwise ARIMA gets 1 and 2 ahead
    forecaster = lagged_y_trafo**f  # this uses lagged_y_trafo to generate X

    forecaster.fit(y_train, X=X_train, fh=1)  # try to forecast next year
    forecaster.predict(X=X_test)  # dummy X to predict next year


@pytest.mark.skipif(
    not run_test_for_class([YfromX, FeatureSelection, TransformedTargetForecaster]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_exogenousx_ignore_tag_set():
    """Tests that TransformedTargetForecaster sets X tag for feature selection.

    If the forecaster does not use X, but the feature selector does, then the
    capability:exogenous tag should be correctly set to True.

    This is the failure case in bug report #5518.

    More generally, the tag should be set to True iff at least one step in the
    pipeline uses X.
    """
    fcst_does_not_ignore_x = YfromX.create_test_instance()
    fcst_ignores_x = NaiveForecaster()

    trafo_ignores_x = ExponentTransformer()
    trafo_does_not_ignore_x = FeatureSelection()

    # check that capability:exogenous tag is set correctly
    pipe1 = trafo_ignores_x * fcst_does_not_ignore_x
    pipe2 = trafo_ignores_x * fcst_ignores_x
    pipe3 = trafo_does_not_ignore_x * fcst_does_not_ignore_x
    pipe4 = trafo_does_not_ignore_x * fcst_ignores_x
    pipe5 = trafo_ignores_x * trafo_does_not_ignore_x * fcst_does_not_ignore_x
    pipe6 = trafo_ignores_x * trafo_does_not_ignore_x * fcst_ignores_x
    pipe7 = trafo_ignores_x * trafo_ignores_x * fcst_does_not_ignore_x
    pipe8 = trafo_ignores_x * fcst_ignores_x * trafo_does_not_ignore_x
    pipe9 = trafo_does_not_ignore_x * fcst_ignores_x * trafo_ignores_x
    pipe10 = trafo_ignores_x * fcst_ignores_x * trafo_ignores_x

    assert pipe1.get_tag("capability:exogenous")
    assert not pipe2.get_tag("capability:exogenous")
    assert pipe3.get_tag("capability:exogenous")
    assert pipe4.get_tag("capability:exogenous")
    assert pipe5.get_tag("capability:exogenous")
    assert pipe6.get_tag("capability:exogenous")
    assert pipe7.get_tag("capability:exogenous")
    assert pipe8.get_tag("capability:exogenous")
    assert pipe9.get_tag("capability:exogenous")
    assert not pipe10.get_tag("capability:exogenous")


@pytest.mark.skipif(
    not run_test_for_class([YfromX, ForecastingPipeline, FeatureSelection]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_pipeline_exogenous_none():
    """Test ForecastingPipeline works with a transformer returning None."""
    y, X = load_longley()
    y_train, y_test, X_train, X_test = temporal_train_test_split(y, X, test_size=3)

    # simple forecaster that can deal with exogenous data
    yfromx = YfromX.create_test_instance()

    pipe = ForecastingPipeline(
        [
            ("select_X", FeatureSelection(method="none")),
            ("yfromx", yfromx),
        ]
    )

    pipe.fit(y_train, X_train, fh=3)
    y_pred = pipe.predict(X=X_test)
    assert np.all(y_pred.index == y_test.index)


@pytest.mark.skipif(
    not run_test_for_class([ForecastingPipeline, YfromX, FourierFeatures]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_pipeline_featurizer_noexog():
    """Test that ForecastingPipeline works with featurizer transformers without exog

    Tests for failure case in #5975.
    Compared to test_pipeline_exogenous_none,
    this tests that transformers are executed properly even if X=None.
    """
    calls_per_min_low = 100 * 60
    calls_per_min_high = 500 * 60
    data = np.random.randint(low=calls_per_min_low, high=calls_per_min_high, size=100)
    calls = pd.Series(data)

    fh = range(1, 10)

    fcst = YfromX.create_test_instance()

    pipe = ForecastingPipeline(
        [
            YtoX(),
            FourierFeatures(sp_list=[24, 24 * 7], fourier_terms_list=[10, 5]),
            fcst,
        ]
    )

    y_pred = pipe.fit_predict(y=calls, fh=fh)

    # if the pipeline skips the FourierFeatures step,
    # then the predictions would be all constant, we test that this is not the case
    assert not np.allclose(y_pred.diff()[1:], np.zeros_like(y_pred[1:]))


@pytest.mark.skipif(
    not run_test_for_class(
        [ForecastingPipeline, TransformedTargetForecaster, YfromX, Detrender],
    ),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_pipeline_display():
    """Test that pipeline displays correctly."""
    from sktime.forecasting.compose import TransformedTargetForecaster, YfromX
    from sktime.transformations.detrend import Detrender

    f = TransformedTargetForecaster([Detrender(), YfromX.create_test_instance()])
    f._sk_visual_block_()

    f = ForecastingPipeline([Detrender(), YfromX.create_test_instance()])
    f._sk_visual_block_()


@pytest.mark.skipif(
    not run_test_for_class([TransformedTargetForecaster, PytorchForecastingNBeats]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_pipeline_with_gf_tag():
    """Test that pipeline with gf tag works."""

    from sklearn.preprocessing import MinMaxScaler

    model = PytorchForecastingNBeats()

    pipe = MinMaxScaler() * model
    assert isinstance(pipe, TransformedTargetForecaster)


@pytest.mark.skipif(
    not run_test_for_class([ForecastingPipeline, YtoX]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_forecasting_pipeline_with_hierarchical_data():
    """Test ForecastingPipeline with hierarchical MultiIndex data.

    This test addresses issue #8455, where ForecastingPipeline's _transform method
    failed when combining transformers that require y (like YtoX and WindowSummarizer)
    with hierarchical/panel data having MultiIndex.

    The bug was that _transform created a simple index for the dummy y DataFrame
    instead of respecting the MultiIndex structure, causing a
    "ValueError: cannot join with no overlapping index names" error.
    """
    from sktime.forecasting.naive import NaiveForecaster
    from sktime.transformations.summarize import WindowSummarizer
    from sktime.utils._testing.hierarchical import _make_hierarchical

    y = _make_hierarchical(
        hierarchy_levels=(2, 2), max_timepoints=20, min_timepoints=20
    )
    fh = list(range(1, 4))

    # Create a pipeline with YtoX() and WindowSummarizer
    # Both require y and WindowSummarizer specifically needs correct index structure
    window_features = WindowSummarizer(
        lag_feature={"lag": fh},
        truncate=None,
        n_jobs=1,
    )

    forecaster = NaiveForecaster(strategy="last")

    pipe = ForecastingPipeline(
        steps=[
            ("ytox", YtoX()),
            ("window_features", window_features),
            ("forecaster", forecaster),
        ]
    )

    # this should work without raising ValueError
    y_pred = pipe.fit_predict(y=y, X=None, fh=fh)

    # Checks correct MultiIndex structure for pred
    assert isinstance(y_pred.index, pd.MultiIndex)
    assert y_pred.index.nlevels == y.index.nlevels
    assert y_pred.index.names == y.index.names

    # Checks predictions for all hierarchy levels and all forecast horizons
    expected_rows = len(y.index.droplevel(-1).unique()) * len(fh)
    assert len(y_pred) == expected_rows


@pytest.mark.skipif(
    not run_test_for_class(TransformedTargetForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_transformed_target_forecaster_predict_proba_delegates():
    """Test TransformedTargetForecaster delegates predict_proba to inner forecaster.

    Addresses issue #9287: TransformedTargetForecaster should delegate predict_proba
    to the wrapped forecaster when it natively implements _predict_proba, rather than
    silently falling back to the Normal distribution default from _PredictProbaMixin.

    Two scenarios are tested:
    1. Inner forecaster with native _predict_proba: the pipeline should delegate
       to the inner forecaster and inverse-transform the resulting distribution,
       returning a TransformedDistribution.
    2. Inner forecaster without native _predict_proba (only quantiles/intervals):
       the pipeline should fall back to the default Normal distribution.
    """
    from skbase.utils.dependencies import _check_soft_dependencies

    if not _check_soft_dependencies("skpro", severity="none"):
        pytest.skip("skpro required for this test")

    from skpro.distributions.empirical import Empirical
    from skpro.distributions.trafo import TransformedDistribution

    from sktime.forecasting.base._base import BaseForecaster
    from sktime.transformations.exponent import ExponentTransformer

    y = load_airline()
    y_train, _ = temporal_train_test_split(y)
    fh = 3

    # --- Scenario 1: inner forecaster with native _predict_proba ---
    # Create a forecaster that natively implements _predict_proba
    # returning a non-Normal distribution (Empirical from samples)
    class _MockProbaForecaster(BaseForecaster):
        """Mock forecaster that natively returns Empirical distribution."""

        _tags = {
            "capability:multivariate": False,
            "y_inner_mtype": "pd.DataFrame",
            "requires-fh-in-fit": False,
            "capability:pred_int": True,
        }

        def _fit(self, y, X, fh):
            self._y_mean = y.iloc[:, 0].mean()
            return self

        def _predict(self, fh, X):
            index = fh.to_absolute_index(self.cutoff)
            cols = self._get_varnames()
            return pd.DataFrame(self._y_mean, index=index, columns=cols)

        def _predict_proba(self, fh, X, marginal=True):
            index = fh.to_absolute_index(self.cutoff)
            cols = self._get_varnames()
            n_samples = 50
            # generate synthetic samples
            samples_list = []
            for i in range(n_samples):
                sample = pd.DataFrame(
                    self._y_mean + (i - 25) * 0.1,
                    index=index,
                    columns=cols,
                )
                samples_list.append(sample)
            samples = pd.concat(
                samples_list,
                keys=range(n_samples),
                names=["sample"] + index.names
                if isinstance(index.names, list)
                else ["sample", index.name],
            )
            return Empirical(samples, time_indep=marginal)

    pipe_with_proba = TransformedTargetForecaster(
        [
            ("transformer", ExponentTransformer(power=0.5)),
            ("forecaster", _MockProbaForecaster()),
        ]
    )
    pipe_with_proba.fit(y_train, fh=fh)
    dist_proba = pipe_with_proba.predict_proba(fh=fh)

    # the result should be a TransformedDistribution wrapping the inner
    # forecaster's distribution with the inverse transform applied lazily
    assert isinstance(dist_proba, TransformedDistribution), (
        "TransformedTargetForecaster should delegate to inner forecaster's "
        "predict_proba and return a TransformedDistribution, "
        f"but got {type(dist_proba).__name__}"
    )

    # check that quantiles from the distribution are valid numbers
    quantiles = dist_proba.quantile([0.1, 0.5, 0.9])
    assert not quantiles.isnull().any().any()
    assert quantiles.shape[0] == fh

    # --- Scenario 2: inner forecaster without native _predict_proba ---
    # MockForecaster only implements _predict_quantiles, not _predict_proba
    pipe_without_proba = TransformedTargetForecaster(
        [
            ("transformer", ExponentTransformer(power=0.5)),
            ("forecaster", MockForecaster()),
        ]
    )
    pipe_without_proba.fit(y_train, fh=fh)
    dist_fallback = pipe_without_proba.predict_proba(fh=fh)

    # should fall back to Normal distribution (the mixin default)
    # Normal might come from skpro or sktime, check class name
    assert type(dist_fallback).__name__ == "Normal", (
        "TransformedTargetForecaster without native _predict_proba should "
        "fall back to Normal distribution, "
        f"but got {type(dist_fallback).__name__}"
    )

    # check that quantiles from the fallback distribution are valid numbers
    quantiles_fb = dist_fallback.quantile([0.1, 0.5, 0.9])
    assert not quantiles_fb.isnull().any().any()
    assert quantiles_fb.shape[0] == fh


@pytest.mark.skipif(
    not run_test_for_class(TransformedTargetForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_transformed_target_forecaster_predict_proba_dunder():
    """Test predict_proba works with pipelines created via * operator.

    Addresses issue #9287: pipelines built with transformer * forecaster
    should also correctly delegate predict_proba.
    """
    from skbase.utils.dependencies import _check_soft_dependencies

    if not _check_soft_dependencies("skpro", severity="none"):
        pytest.skip("skpro required for this test")

    y = load_airline()
    y_train, _ = temporal_train_test_split(y)
    fh = 3

    # create pipeline using * operator: transformer * forecaster
    pipe = ExponentTransformer(power=0.5) * NaiveForecaster()
    assert isinstance(pipe, TransformedTargetForecaster)

    pipe.fit(y_train, fh=fh)
    dist = pipe.predict_proba(fh=fh)

    # should return a distribution object
    assert hasattr(dist, "quantile"), "predict_proba should return a distribution"

    # verify quantiles are valid
    quantiles = dist.quantile([0.1, 0.5, 0.9])
    assert not quantiles.isnull().any().any()
    assert quantiles.shape[0] == fh


@pytest.mark.skipif(
    not run_test_for_class(TransformedTargetForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("rename", [True, False])
@pytest.mark.parametrize(
    "method, kwargs",
    [
        ("predict_quantiles", {"alpha": [0.9, 0.2]}),
        ("predict_interval", {"coverage": [0.85, 0.5]}),
    ],
)
def test_ttf_probability_columns(method, kwargs, rename):
    """Undo a change of variable names or order for each requested probability."""
    from sktime.transformations.func_transform import FunctionTransformer

    y = pd.DataFrame({"units": [1.0, 2, 5, 4], "price": [200.0, 180, 190, 210]})
    names = {"units": "scaled_u", "price": "scaled_p"} if rename else {}

    def forward(X):
        return (2 * X.iloc[:, ::-1]).rename(columns=names)

    def inverse(X):
        return (X.iloc[:, ::-1] / 2).rename(columns={v: k for k, v in names.items()})

    pipe = FunctionTransformer(forward, inverse) * NaiveForecaster()
    actual = getattr(pipe.fit(y), method)(fh=[1, 3], **kwargs)
    expected = getattr(NaiveForecaster().fit(y), method)(fh=[1, 3], **kwargs)
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.skipif(
    not run_test_for_class(TransformedTargetForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("method", ["predict_interval", "predict_quantiles"])
def test_ttf_probability_columns_single_target(method):
    """Drop an auxiliary variable and recover the single fitted target name."""
    from sktime.transformations.func_transform import FunctionTransformer

    y = pd.DataFrame({"sales": [1.0, 4, 9, 16]})

    def forward(X):
        return pd.DataFrame({"scaled": 2 * X["sales"], "aux": X["sales"] + 1})

    def inverse(X):
        return (X["scaled"] / 2).rename(None).to_frame()

    pipe = FunctionTransformer(forward, inverse) * NaiveForecaster()
    actual = getattr(pipe.fit(y), method)(fh=[1, 3])
    expected = getattr(NaiveForecaster().fit(y), method)(fh=[1, 3])
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.skipif(
    not run_test_for_class(TransformedTargetForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("label", [True, None])
def test_ttf_probability_columns_special_labels(label):
    """Keep Boolean and missing variable labels when grouping by variable."""
    from sktime.transformations.func_transform import FunctionTransformer

    y = pd.DataFrame([1.0, 4, 9, 16], columns=[label])
    pipe = FunctionTransformer() * NaiveForecaster()
    actual = pipe.fit(y).predict_quantiles(fh=[1, 3])
    expected = NaiveForecaster().fit(y).predict_quantiles(fh=[1, 3])
    pd.testing.assert_index_equal(actual.columns, expected.columns)
    pd.testing.assert_index_equal(actual.index, expected.index)
    np.testing.assert_allclose(actual, expected)


@pytest.mark.skipif(
    not run_test_for_class(TransformedTargetForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("method", ["predict_interval", "predict_quantiles"])
@pytest.mark.parametrize("chained", [False, True])
def test_ttf_probability_columns_multiindex(method, chained):
    """Keep each tuple as one variable, and pass all levels between inverses."""
    from sktime.transformations.func_transform import FunctionTransformer

    flat = pd.DataFrame({"units": [1.0, 2, 5, 4], "price": [200.0, 180, 190, 210]})
    columns = pd.MultiIndex.from_product([["sales"], flat.columns])
    y = flat.set_axis(columns, axis=1)
    steps = []
    if chained:
        steps.append(
            FunctionTransformer(
                lambda x: x.rename(columns={"sales": "raw"}, level=0),
                lambda x: x.rename(columns={"raw": "sales"}, level=0),
            )
        )
        columns = pd.MultiIndex.from_product([["raw"], flat.columns])

    steps.append(
        FunctionTransformer(
            lambda x: x.droplevel(0, axis=1),
            lambda x: x.set_axis(columns, axis=1),
        )
    )
    pipe = TransformedTargetForecaster([*steps, NaiveForecaster()])
    actual = getattr(pipe.fit(y), method)(fh=[1, 3])
    expected = getattr(NaiveForecaster().fit(flat), method)(fh=[1, 3])
    expected.columns = pd.MultiIndex.from_tuples(
        [(("sales", var), *key) for var, *key in expected.columns]
    )
    pd.testing.assert_frame_equal(actual, expected)
