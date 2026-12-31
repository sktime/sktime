# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests the conformal interval wrapper."""

__author__ = ["fkiraly", "bethrice44"]

import numpy as np
import pandas as pd
import pytest
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.datasets import load_airline
from sktime.datatypes import convert_to, scitype_to_mtype
from sktime.forecasting.conformal import ConformalIntervals
from sktime.forecasting.exp_smoothing import ExponentialSmoothing
from sktime.forecasting.model_evaluation import evaluate
from sktime.forecasting.naive import NaiveForecaster, NaiveVariance
from sktime.performance_metrics.forecasting.probabilistic import PinballLoss
from sktime.split import ExpandingWindowSplitter, SlidingWindowSplitter
from sktime.tests.test_switch import run_test_for_class, run_test_module_changed

INTERVAL_WRAPPERS = [ConformalIntervals, NaiveVariance]
CV_SPLITTERS = [SlidingWindowSplitter, ExpandingWindowSplitter]
EVALUATE_STRATEGY = ["update", "refit"]
SAMPLE_FRACS = [None, 0.5]
MTYPES_SERIES = scitype_to_mtype("Series", softdeps="present")


@pytest.mark.skipif(
    not run_test_for_class(INTERVAL_WRAPPERS)
    and not run_test_module_changed("sktime.datatypes"),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("mtype", MTYPES_SERIES)
@pytest.mark.parametrize("override_y_mtype", [True, False])
@pytest.mark.parametrize("wrapper", INTERVAL_WRAPPERS)
def test_wrapper_series_mtype(wrapper, override_y_mtype, mtype):
    """Test that interval wrappers behave nicely with different internal y_mtypes.

    The wrappers require y to be pd.Series, and the internal estimator can have
    a different internal mtype.

    We test all interval wrappers in sktime (wrapper).

    We test once with an internal forecaster that needs pd.DataFrame conversion,
    and one that accepts pd.Series.
    We do this with a trick: the vanilla NaiveForecaster can accept both; we mimic a
    "pd.DataFrame only" forecaster by restricting its y_inner_mtype tag to pd.Series.
    """
    y = load_airline()
    y = convert_to(y, to_type=mtype)

    f = NaiveForecaster()

    if override_y_mtype:
        f.set_tags(**{"y_inner_mtype": "pd.DataFrame"})

    interval_forecaster = wrapper(f)
    interval_forecaster.fit(y, fh=3)
    pred_int = interval_forecaster.predict_interval()

    assert isinstance(pred_int, pd.DataFrame)
    assert len(pred_int) == 3

    pred_var = interval_forecaster.predict_var()

    assert isinstance(pred_var, pd.DataFrame)
    assert len(pred_var) == 3


@pytest.mark.skipif(
    not run_test_for_class(INTERVAL_WRAPPERS + [evaluate]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("wrapper", INTERVAL_WRAPPERS)
@pytest.mark.parametrize("splitter", CV_SPLITTERS)
@pytest.mark.parametrize("strategy", EVALUATE_STRATEGY)
@pytest.mark.parametrize("sample_frac", SAMPLE_FRACS)
def test_evaluate_with_window_splitters(wrapper, splitter, strategy, sample_frac):
    """Test interval wrappers with different strategies and cross validators.

    The wrapper does some internal sliding window cross-validation to calculate the
    `residuals_matrix`, which means the initial cross-validation can cause issues.

    This checks refit and update strategies as well as expanding and sliding window
    splitters.
    """
    y = load_airline()[:60]

    if splitter == SlidingWindowSplitter:
        cv = splitter(
            fh=np.arange(1, 7),
            window_length=24,
            step_length=6,
        )
    elif splitter == ExpandingWindowSplitter:
        cv = splitter(
            fh=np.arange(1, 7),
            initial_window=24,
            step_length=6,
        )

    f = NaiveForecaster()

    if wrapper == ConformalIntervals:
        interval_forecaster = wrapper(f, initial_window=12, sample_frac=sample_frac)
    else:
        interval_forecaster = wrapper(f, initial_window=12)

    results = evaluate(
        forecaster=interval_forecaster,
        cv=cv,
        y=y,
        X=None,
        strategy=strategy,
        scoring=PinballLoss(alpha=[0.1, 0.5, 0.9]),
        return_data=True,
        error_score="raise",
        backend=None,
    )

    assert len(results) == 6
    assert not results.test_PinballLoss.isna().any()


@pytest.mark.skipif(
    not run_test_for_class([NaiveVariance, ExponentialSmoothing]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_naive_variance_exponential_smoothing_short_series():
    """Test NaiveVariance with ExponentialSmoothing on short time series.

    This test addresses issue #10943 where statsmodels 0.15.0+ raises
    NotImplementedError instead of ValueError for insufficient data,
    which was not caught by NaiveVariance's exception handling.

    The fix in NaiveVariance._compute_sliding_residuals now catches both
    ValueError and NotImplementedError when fitting on sliding windows,
    treating them as equivalent skippable failures.

    The test uses a 3-element series with a 2-step forecast horizon, which
    causes NaiveVariance to attempt fitting on windows as small as 1 element,
    triggering the error path.
    """
    y = pd.Series(
        [100, 110, 105], index=pd.date_range("2020-01-01", periods=3, freq="ME")
    )

    forecaster = ExponentialSmoothing()
    my_forecaster_with_proba = NaiveVariance(forecaster)

    my_forecaster_with_proba.fit(y, fh=2)
    pred_var = my_forecaster_with_proba.predict_var()

    assert isinstance(pred_var, pd.DataFrame)
    assert len(pred_var) == 2


@pytest.mark.skipif(
    not _check_soft_dependencies("tsbootstrap>=0.1.0", severity="none"),
    reason="skip test if required soft dependency tsbootstrap is not available",
)
def test_enbpi_update_params_false_preserves_models():
    """Test EnbPIForecaster.update with update_params=False does not refit."""
    from sktime.forecasting.enbpi import EnbPIForecaster
    from sktime.forecasting.trend import TrendForecaster
    from sktime.transformations.bootstrap import MovingBlockBootstrapTransformer

    rng = np.random.default_rng(42)
    y = pd.Series(np.arange(45, dtype=float) + rng.normal(scale=0.5, size=45))
    y_train = y.iloc[:30]
    y_update_1 = y.iloc[30:35]
    y_update_2 = y.iloc[35:40]
    y_update_3 = y.iloc[40:45]

    forecaster = EnbPIForecaster(
        forecaster=TrendForecaster(),
        bootstrap_transformer=MovingBlockBootstrapTransformer(
            block_length=5, n_series=3, return_indices=True, random_state=42
        ),
        random_state=42,
    )
    forecaster.fit(y_train, fh=[1, 2, 3])

    ids_fit = [id(m) for m in forecaster.forecasters]
    coefs_fit = [m.regressor_.coef_.copy() for m in forecaster.forecasters]
    intercepts_fit = [float(m.regressor_.intercept_) for m in forecaster.forecasters]

    # First update with update_params=False
    forecaster.update(y_update_1, update_params=False)

    assert [id(m) for m in forecaster.forecasters] == ids_fit
    for m, coef, intercept in zip(forecaster.forecasters, coefs_fit, intercepts_fit):
        np.testing.assert_allclose(m.regressor_.coef_, coef)
        assert float(m.regressor_.intercept_) == pytest.approx(intercept)
        assert m.cutoff == y_update_1.index[-1]
    assert forecaster.cutoff == y_update_1.index[-1]

    y_pred_1 = forecaster.predict()
    y_int_1 = forecaster.predict_interval()
    assert y_pred_1.index.equals(pd.RangeIndex(35, 38))
    assert not y_pred_1.isna().any()
    assert y_int_1.index.equals(pd.RangeIndex(35, 38))
    assert y_int_1.shape == (3, 2)
    assert not y_int_1.isna().any().any()

    # Second consecutive update with update_params=False
    forecaster.update(y_update_2, update_params=False)

    assert [id(m) for m in forecaster.forecasters] == ids_fit
    for m, coef, intercept in zip(forecaster.forecasters, coefs_fit, intercepts_fit):
        np.testing.assert_allclose(m.regressor_.coef_, coef)
        assert float(m.regressor_.intercept_) == pytest.approx(intercept)
        assert m.cutoff == y_update_2.index[-1]
    assert forecaster.cutoff == y_update_2.index[-1]

    y_pred_2 = forecaster.predict()
    y_int_2 = forecaster.predict_interval()
    assert y_pred_2.index.equals(pd.RangeIndex(40, 43))
    assert not y_pred_2.isna().any()
    assert y_int_2.index.equals(pd.RangeIndex(40, 43))
    assert y_int_2.shape == (3, 2)
    assert not y_int_2.isna().any().any()

    # Update with update_params=True refits component forecasters
    forecaster.update(y_update_3, update_params=True)

    assert [id(m) for m in forecaster.forecasters] != ids_fit
    assert forecaster.cutoff == y_update_3.index[-1]
    assert all(m.cutoff == y_update_3.index[-1] for m in forecaster.forecasters)
    assert any(
        not np.allclose(m.regressor_.coef_, coef)
        for m, coef in zip(forecaster.forecasters, coefs_fit)
    )


@pytest.mark.skipif(
    not _check_soft_dependencies("tsbootstrap>=0.1.0", severity="none"),
    reason="skip test if required soft dependency tsbootstrap is not available",
)
def test_enbpi_update_params_false_backfill_preserves_calibration():
    """Test update_params=False with earlier timestamps keeps calibration aligned."""
    from sktime.forecasting.enbpi import EnbPIForecaster
    from sktime.forecasting.trend import TrendForecaster
    from sktime.transformations.bootstrap import MovingBlockBootstrapTransformer

    rng = np.random.default_rng(7)
    y = pd.Series(np.arange(45, dtype=float) + rng.normal(scale=0.5, size=45))
    y_train = y.iloc[10:40]  # indices 10..39

    def _make_forecaster():
        return EnbPIForecaster(
            forecaster=TrendForecaster(),
            bootstrap_transformer=MovingBlockBootstrapTransformer(
                block_length=5, n_series=3, return_indices=True, random_state=42
            ),
            random_state=42,
        )

    f_backfill = _make_forecaster().fit(y_train, fh=[1, 2, 3])
    f_tail = _make_forecaster().fit(y_train, fh=[1, 2, 3])

    pre_int = f_backfill.predict_interval()
    pre_widths = (pre_int.iloc[:, 1] - pre_int.iloc[:, 0]).to_numpy()

    # Update with an earlier timestamp (9) alongside new cutoff (40)
    f_backfill.update(y.iloc[[9, 40]], update_params=False)
    f_tail.update(y.iloc[[40]], update_params=False)

    post_int_backfill = f_backfill.predict_interval()
    post_int_tail = f_tail.predict_interval()
    post_widths = (
        post_int_backfill.iloc[:, 1] - post_int_backfill.iloc[:, 0]
    ).to_numpy()

    pd.testing.assert_frame_equal(post_int_backfill, post_int_tail)
    np.testing.assert_allclose(post_widths, pre_widths)

    # Refitting with update_params=True rebuilds calibration targets from full history
    f_backfill.update(y.iloc[[41]], update_params=True)
    assert len(f_backfill._calib_y) == len(f_backfill._cur_y)
    assert f_backfill.indexes.shape[1] == len(f_backfill._calib_y)

    # Updating with only an earlier timestamp (9) keeps cutoffs at 39 and fh at 40..42
    f_earlier = _make_forecaster().fit(y_train, fh=[1, 2, 3])
    f_earlier.update(y.iloc[[9]], update_params=False)
    assert f_earlier.cutoff == y_train.index[-1]
    assert all(m.cutoff == y_train.index[-1] for m in f_earlier.forecasters)
    assert f_earlier.predict().index.equals(pd.RangeIndex(40, 43))


@pytest.mark.skipif(
    not _check_soft_dependencies("tsbootstrap>=0.1.0", severity="none"),
    reason="skip test if required soft dependency tsbootstrap is not available",
)
def test_enbpi_update_params_false_indexless_numpy():
    """Test update_params=False with indexless NumPy updates advances cutoffs."""
    from sktime.forecasting.enbpi import EnbPIForecaster
    from sktime.forecasting.trend import TrendForecaster
    from sktime.transformations.bootstrap import MovingBlockBootstrapTransformer

    def _make_forecaster():
        return EnbPIForecaster(
            forecaster=TrendForecaster(),
            bootstrap_transformer=MovingBlockBootstrapTransformer(
                block_length=5, n_series=3, return_indices=True, random_state=42
            ),
            random_state=42,
        )

    # Case A: Fit on NumPy array, update with indexless NumPy array
    f_np = _make_forecaster().fit(np.arange(30, dtype=float), fh=[1, 2, 3])
    f_np.update(np.array([30.0]), update_params=False)

    assert f_np.cutoff.equals(pd.RangeIndex(30, 31))
    assert len(f_np._cur_y) == 31
    assert f_np._cur_y.index.equals(pd.RangeIndex(0, 31))
    assert f_np._cur_y.iloc[0, 0] == 0.0
    assert f_np._cur_y.iloc[-1, 0] == 30.0
    assert all(m.cutoff.equals(pd.RangeIndex(30, 31)) for m in f_np.forecasters)

    # Case B: Fit on DatetimeIndex Series, update with indexless NumPy array
    idx = pd.date_range("2020-01-01", periods=30, freq="D")
    y_dt = pd.Series(np.arange(30, dtype=float), index=idx)
    f_dt = _make_forecaster().fit(y_dt, fh=[1, 2, 3])
    f_dt.update(np.array([30.0]), update_params=False)

    expected_cutoff = pd.Timestamp("2020-01-31")
    assert f_dt.cutoff[0] == expected_cutoff
    assert len(f_dt._cur_y) == 31
    assert f_dt._cur_y.index[-1] == expected_cutoff
    assert all(m.cutoff[0] == expected_cutoff for m in f_dt.forecasters)


@pytest.mark.skipif(
    not _check_soft_dependencies("tsbootstrap>=0.1.0", severity="none"),
    reason="skip test if required soft dependency tsbootstrap is not available",
)
def test_enbpi_update_params_false_indexless_numpy_columns_and_X_index():
    """Test indexless NumPy updates preserve y/X columns and align integer X index."""
    from sklearn.linear_model import LinearRegression

    from sktime.forecasting.compose import YfromX
    from sktime.forecasting.enbpi import EnbPIForecaster
    from sktime.forecasting.trend import TrendForecaster
    from sktime.transformations.bootstrap import MovingBlockBootstrapTransformer

    def _make_forecaster(base_forecaster):
        return EnbPIForecaster(
            forecaster=base_forecaster,
            bootstrap_transformer=MovingBlockBootstrapTransformer(
                block_length=5, n_series=3, return_indices=True, random_state=42
            ),
            random_state=42,
        )

    # 1. Named training y preserves column name on indexless NumPy update (no NaNs)
    y_named = pd.Series(np.arange(30, dtype=float), name="target")
    f_named = _make_forecaster(TrendForecaster()).fit(y_named, fh=[1, 2, 3])
    f_named.update(np.array([30.0]), update_params=False)

    assert list(f_named._cur_y.columns) == ["target"]
    assert len(f_named._cur_y) == 31
    assert not f_named._cur_y.isna().any().any()
    f_named.update(np.array([31.0]), update_params=True)
    assert list(f_named._cur_y.columns) == ["target"]
    assert len(f_named._cur_y) == 32
    assert not f_named._cur_y.isna().any().any()

    # 2. Equivalent non-RangeIndex zero-based integer index for X aligns with y
    X_train_rng = pd.DataFrame(
        {"x1": np.arange(30, dtype=float)}, index=pd.RangeIndex(30)
    )
    f_x_rng = _make_forecaster(TrendForecaster()).fit(y_named, X=X_train_rng, fh=[1])
    X_upd_int = pd.DataFrame({"x1": [30.0, 31.0]}, index=pd.Index([0, 1]))
    f_x_rng.update(np.array([30.0]), X=X_upd_int, update_params=False)

    assert f_x_rng.cutoff.equals(pd.RangeIndex(30, 31))
    assert f_x_rng._cur_X.loc[0, "x1"] == 0.0
    assert f_x_rng._cur_X.loc[30, "x1"] == 30.0
    assert f_x_rng._cur_X.loc[31, "x1"] == 31.0
    assert all(m.cutoff.equals(pd.RangeIndex(30, 31)) for m in f_x_rng.forecasters)

    # Same check end-to-end with an exogenous component forecaster (YfromX)
    idx_dt = pd.date_range("2020-01-01", periods=30, freq="D")
    y_dt = pd.Series(np.arange(30, dtype=float), index=idx_dt, name="target")
    X_dt = pd.DataFrame({"x1": np.arange(30, dtype=float)}, index=idx_dt)
    f_x_idx = _make_forecaster(YfromX(LinearRegression())).fit(y_dt, X=X_dt, fh=[1])
    f_x_idx.update(np.array([30.0]), X=X_upd_int, update_params=False)

    expected_cutoff = pd.Timestamp("2020-01-31")
    expected_next = pd.Timestamp("2020-02-01")
    assert f_x_idx.cutoff[0] == expected_cutoff
    assert f_x_idx._cur_X.loc[expected_cutoff, "x1"] == 30.0
    assert f_x_idx._cur_X.loc[expected_next, "x1"] == 31.0
    assert all(m.cutoff[0] == expected_cutoff for m in f_x_idx.forecasters)

    # 3. NumPy X update preserves fitted X column names (no NaN columns)
    f_x_np = _make_forecaster(YfromX(LinearRegression())).fit(y_dt, X=X_dt, fh=[1])
    f_x_np.update(np.array([30.0]), X=np.array([[30.0]]), update_params=False)

    assert list(f_x_np._cur_X.columns) == ["x1"]
    assert len(f_x_np._cur_X) == 31
    assert not f_x_np._cur_X.isna().any().any()
    assert f_x_np._cur_X.loc[expected_cutoff, "x1"] == 30.0
    f_x_np.update(np.array([31.0]), X=np.array([[31.0]]), update_params=True)
    assert list(f_x_np._cur_X.columns) == ["x1"]
    assert len(f_x_np._cur_X) == 32
    assert not f_x_np._cur_X.isna().any().any()


@pytest.mark.skipif(
    not _check_soft_dependencies("tsbootstrap>=0.1.0", severity="none"),
    reason="skip test if required soft dependency tsbootstrap is not available",
)
def test_enbpi_update_explicit_X_cols_future_X_and_remember_data():
    """Test explicit X column labels, future X in predict, and remember_data _y."""
    from sklearn.linear_model import LinearRegression

    from sktime.forecasting.compose import YfromX
    from sktime.forecasting.enbpi import EnbPIForecaster
    from sktime.forecasting.trend import TrendForecaster
    from sktime.transformations.bootstrap import MovingBlockBootstrapTransformer

    def _make_forecaster(base_forecaster):
        return EnbPIForecaster(
            forecaster=base_forecaster,
            bootstrap_transformer=MovingBlockBootstrapTransformer(
                block_length=5, n_series=3, return_indices=True, random_state=42
            ),
            random_state=42,
        )

    # 1. Explicit DataFrame with reordered integer columns preserves label identity
    y_train = pd.Series(np.arange(30, dtype=float), name="target")
    X_10 = pd.DataFrame(
        {1: np.arange(30, dtype=float), 0: np.arange(100, 130, dtype=float)},
        index=pd.RangeIndex(30),
    )
    f_cols = _make_forecaster(TrendForecaster()).fit(y_train, X=X_10, fh=[1])
    X_01 = pd.DataFrame({0: [130.0], 1: [30.0]}, index=pd.Index([0]))
    f_cols.update(np.array([30.0]), X=X_01, update_params=False)

    assert f_cols._cur_X.loc[30, 0] == 130.0
    assert f_cols._cur_X.loc[30, 1] == 30.0

    # 2. Future covariates supplied on update_params=False remain usable in predict()
    idx_dt = pd.date_range("2020-01-01", periods=32, freq="D")
    y_dt = pd.Series(np.arange(32, dtype=float), index=idx_dt, name="target")
    X_dt = pd.DataFrame({"x1": np.arange(32, dtype=float)}, index=idx_dt)

    f_fut = _make_forecaster(YfromX(LinearRegression())).fit(
        y_dt.iloc[:30], X=X_dt.iloc[:30], fh=[1]
    )
    ids_fit = [id(m) for m in f_fut.forecasters]
    f_fut.update(y_dt.iloc[[30]], X=X_dt.iloc[[30, 31]], update_params=False)

    assert [id(m) for m in f_fut.forecasters] == ids_fit
    y_pred = f_fut.predict()
    y_int = f_fut.predict_interval()
    assert y_pred.index.equals(idx_dt[[31]])
    assert y_int.index.equals(idx_dt[[31]])
    assert not y_pred.isna().any()
    assert not y_int.isna().any().any()

    # Earlier-only y update carrying future X keeps cutoff frozen and predicts at 30
    f_early = _make_forecaster(YfromX(LinearRegression())).fit(
        y_dt.iloc[1:30], X=X_dt.iloc[1:30], fh=[1]
    )
    f_early.update(y_dt.iloc[[0]], X=X_dt.iloc[[0, 30]], update_params=False)
    assert f_early.cutoff[0] == idx_dt[29]
    assert all(m.cutoff[0] == idx_dt[29] for m in f_early.forecasters)
    assert f_early.predict().index.equals(idx_dt[[30]])
    assert f_early.predict_interval().index.equals(idx_dt[[30]])

    # 3. remember_data=True keeps base self._y aligned with remapped indexless update
    f_rem = _make_forecaster(TrendForecaster())
    f_rem.set_config(remember_data=True)
    f_rem.fit(np.arange(30, dtype=float), fh=[1, 2, 3])
    f_rem.update(np.array([30.0]), update_params=False)

    assert len(f_rem._y) == 31
    assert f_rem._y.index.equals(f_rem._cur_y.index)
    assert f_rem._y.iloc[0, 0] == 0.0
    assert f_rem._y.iloc[-1, 0] == 30.0
