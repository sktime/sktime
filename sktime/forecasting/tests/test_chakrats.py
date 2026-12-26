"""Tests for ChakraTSForecaster."""

import numpy as np
import pandas as pd
import pytest

from sktime.datasets import load_airline
from sktime.forecasting.chakrats import ChakraTSForecaster
from sktime.tests.test_switch import run_test_for_class, run_test_module_changed

# Golden values: forecasts of the original ``yhatmodels`` package (not through
# sktime), ChakraTS-OS-10M at a pinned revision, on CPU. Generated in a separate
# venv without sktime (``uv pip install "yhatmodels==0.1.2"``), with:
#
#     import numpy as np
#     from yhatmodels import ChakraTS
#
#     REVISION = "a3e12f05a8fbe937421dcd3979d1a0fc07d198b2"
#     AIRLINE = [...]  # load_airline() values, 144 months
#     model = ChakraTS.from_pretrained(
#         "yhatlabs/ChakraTS-OS-10M", device="cpu", revision=REVISION,
#         accept_license=True,
#     )
#     levels = list(model.quantile_levels)
#     y = np.asarray(AIRLINE[:132], dtype=np.float32)[None]  # (1 target, T)
#     log_y = np.log(np.asarray(AIRLINE[:132])).astype(np.float32)[None]
#     cases = {
#         "default": (y, {}),
#         "fast_short": (y, {"preset": "fast", "max_context": 64}),
#         "log": (log_y, {}),
#     }
#     for name, (series, kwargs) in cases.items():
#         q = np.asarray(
#             model.forecast([series], 12, quantiles="all", **kwargs)[0]
#         ).reshape(12, -1)
#         print(name, {s: q[s - 1, levels.index(0.5)] for s in STEPS})
#     # known-future covariates over history + 12 steps
#     rng = np.random.default_rng(0)
#     num = rng.normal(size=144).astype(np.float32)
#     season = np.where(np.arange(144) % 12 < 6, "first", "second")
#     known = {"num": num, "season": season.astype(object)}
#     q = model.forecast([y], 12, quantiles="all", known=[known])
#
# Integer-valued histories such as the airline counts get integer forecasts (the
# model rounds them), so the "log" case checks unrounded values too.

_REVISION = "a3e12f05a8fbe937421dcd3979d1a0fc07d198b2"
_FH = list(range(1, 13))

_GOLDEN_MEDIANS = [
    pytest.param(
        {},
        False,
        {1: 415.0, 2: 401.0, 3: 465.0, 10: 454.0, 11: 396.0, 12: 446.0},
        id="default",
    ),
    pytest.param(
        {"preset": "fast", "max_context": 64},
        False,
        {1: 398.0, 2: 392.0, 3: 439.0, 10: 435.0, 11: 390.0, 12: 426.0},
        id="fast_short",
    ),
    pytest.param(
        {},
        True,
        {
            1: 6.026960,
            2: 5.996471,
            3: 6.145604,
            10: 6.129638,
            11: 5.995026,
            12: 6.108087,
        },
        id="log",
    ),
]

_GOLDEN_LOG_QUANTILES = {
    0.1: {
        1: 5.984962,
        2: 5.947188,
        3: 6.089238,
        10: 6.047115,
        11: 5.909498,
        12: 6.017155,
    },
    0.9: {
        1: 6.068252,
        2: 6.045722,
        3: 6.202306,
        10: 6.213806,
        11: 6.081742,
        12: 6.199246,
    },
}


def _airline_train(log=False):
    y = load_airline().iloc[:132]
    return np.log(y) if log else y


@pytest.mark.skipif(
    not run_test_for_class(ChakraTSForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("params,log,expected", _GOLDEN_MEDIANS)
def test_chakrats_airline_matches_yhatmodels(params, log, expected):
    """Median forecasts match the original yhatmodels package."""
    forecaster = ChakraTSForecaster(revision=_REVISION, license_accepted=True, **params)
    y_pred = forecaster.fit(_airline_train(log)).predict(fh=_FH)
    np.testing.assert_allclose(
        y_pred.iloc[[s - 1 for s in expected]].to_numpy().ravel(),
        list(expected.values()),
        rtol=1e-5,
        atol=1e-4,
    )


@pytest.mark.skipif(
    not run_test_for_class(ChakraTSForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_chakrats_airline_quantiles_match_yhatmodels():
    """Quantile forecasts match the original yhatmodels package."""
    forecaster = ChakraTSForecaster(revision=_REVISION, license_accepted=True)
    forecaster.fit(_airline_train(log=True))
    pred = forecaster.predict_quantiles(fh=_FH, alpha=[0.1, 0.9])
    for a, expected in _GOLDEN_LOG_QUANTILES.items():
        np.testing.assert_allclose(
            pred.xs(a, axis=1, level=1).iloc[[s - 1 for s in expected], 0],
            list(expected.values()),
            rtol=1e-5,
            atol=1e-4,
            err_msg=f"alpha={a}",
        )


@pytest.mark.skipif(
    not run_test_for_class(ChakraTSForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_chakrats_exogenous_matches_yhatmodels():
    """Forecasts with numeric and text known-future covariates match yhatmodels."""
    y = load_airline()
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "num": rng.normal(size=144).astype(np.float32),
            "season": np.where(np.arange(144) % 12 < 6, "first", "second"),
        },
        index=y.index,
    )
    forecaster = ChakraTSForecaster(revision=_REVISION, license_accepted=True)
    forecaster.fit(y.iloc[:132], X=X.iloc[:132])
    y_pred = forecaster.predict(fh=_FH, X=X.iloc[132:])
    expected = {1: 414.0, 2: 401.0, 3: 460.0, 10: 450.0, 11: 394.0, 12: 442.0}
    np.testing.assert_allclose(
        y_pred.iloc[[s - 1 for s in expected]].to_numpy().ravel(),
        list(expected.values()),
        rtol=1e-5,
        atol=1e-4,
    )


@pytest.mark.skipif(
    not run_test_for_class(ChakraTSForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_chakrats_point_quantiles_and_distribution_agree():
    """predict is the median of predict_quantiles and of predict_proba."""
    y = _airline_train(log=True)
    forecaster = ChakraTSForecaster(model_path=None, license_accepted=True).fit(y)
    fh = [1, 3, 6]  # not contiguous
    y_pred = forecaster.predict(fh=fh)
    quantiles = forecaster.predict_quantiles(fh=fh, alpha=[0.05, 0.5, 0.95])
    dist = forecaster.predict_proba(fh=fh)
    assert list(y_pred.index) == list(quantiles.index)
    np.testing.assert_allclose(
        y_pred.to_numpy().ravel(), quantiles.xs(0.5, axis=1, level=1).to_numpy().ravel()
    )
    np.testing.assert_allclose(
        dist.ppf(0.5).to_numpy().ravel(), y_pred.to_numpy().ravel(), rtol=1e-6
    )
    lo = quantiles.xs(0.05, axis=1, level=1).to_numpy()
    hi = quantiles.xs(0.95, axis=1, level=1).to_numpy()
    assert (lo <= y_pred.to_numpy()).all() and (y_pred.to_numpy() <= hi).all()


@pytest.mark.skipif(
    not run_test_module_changed("sktime.forecasting.chakrats"),
    reason="run test only incrementally (if requested)",
)
@pytest.mark.parametrize("with_X", [False, True])
def test_chakrats_compact_context(with_X):
    """Keep the recent window and per-target information used after inference."""
    from sktime.forecasting.chakrats import _compact_context

    y = pd.DataFrame({"a": np.arange(100.0), "b": np.arange(100.0)})
    y.loc[:3, "a"] = [np.nan, -2, 1.5, 0]
    y.loc[:3, "b"] = [2.5, np.nan, 3, -1]
    X = y.add(10) if with_X else None

    kept, covariates = _compact_context(y, X, 8)
    assert len(kept) <= 8 + 2 * y.shape[1]
    pd.testing.assert_frame_equal(kept.tail(8), y.tail(8))
    pd.testing.assert_series_equal(kept.min(), y.min())
    assert (kept.fillna(0) % 1 != 0).any().all()
    if with_X:
        pd.testing.assert_frame_equal(covariates, X.loc[kept.index])
    else:
        assert covariates is None


@pytest.mark.skipif(
    not run_test_module_changed("sktime.forecasting.chakrats"),
    reason="run test only incrementally (if requested)",
)
def test_chakrats_keep_observed_covariate_before_missing_window():
    """Preserve the distinction between padding and observed history."""
    from sktime.forecasting.chakrats import _compact_context

    y = pd.DataFrame({"y": [np.nan] * 30 + [1.0]})
    X = y.copy()
    X.loc[4, "y"] = 2
    kept, covariates = _compact_context(y, X, 8)
    assert len(kept) <= 10
    assert 4 in kept.index
    pd.testing.assert_frame_equal(covariates, X.loc[kept.index])


@pytest.mark.skipif(
    not run_test_module_changed("sktime.forecasting.chakrats"),
    reason="run test only incrementally (if requested)",
)
def test_chakrats_keep_categorical_and_unaligned_history():
    """Older labels affect target encoding and X can include future rows."""
    from sktime.forecasting.chakrats import _compact_context

    y = pd.DataFrame({"y": np.arange(50.0)})
    categories = pd.DataFrame({"day": ["a", "b"] * 25})
    future = pd.DataFrame({"x": np.arange(55.0)})
    for X in (categories, future):
        kept, covariates = _compact_context(y, X, 8)
        pd.testing.assert_frame_equal(kept, y)
        pd.testing.assert_frame_equal(covariates, X)


@pytest.mark.skipif(
    not run_test_for_class(ChakraTSForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_chakrats_update_extends_the_context_without_reloading():
    """update appends to the context and forecasts as a fit on all the data."""
    y = _airline_train(log=True)
    forecaster = ChakraTSForecaster(model_path=None, license_accepted=True)
    forecaster.fit(y.iloc[:120])
    model = forecaster.model_
    forecaster.update(y.iloc[120:], update_params=False)
    assert forecaster.model_ is model
    refit = ChakraTSForecaster(model_path=None, license_accepted=True).fit(y)
    pd.testing.assert_series_equal(
        forecaster.predict(fh=[1, 2, 3]), refit.predict(fh=[1, 2, 3])
    )


@pytest.mark.skipif(
    not run_test_for_class(ChakraTSForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_chakrats_windowed_updates_match_full_history():
    """Compare repeated updates to the same random model given every observation."""
    y = _airline_train().astype(float)
    y.iloc[0] = -0.5
    X = pd.DataFrame(
        {"x": np.arange(144, dtype=np.float32)}, index=load_airline().index
    )
    forecaster = ChakraTSForecaster(
        model_path=None, max_context=32, license_accepted=True
    )
    forecaster.fit(y.iloc[:60], X=X.iloc[:60])
    assert len(forecaster._cur_y) <= 34
    for start in range(60, 132, 12):
        batch = slice(start, start + 12)
        forecaster.update(y.iloc[batch], X=X.iloc[batch])
        assert len(forecaster._cur_y) <= 34
        pd.testing.assert_frame_equal(forecaster._cur_X, X.loc[forecaster._cur_y.index])

    expected = forecaster.model_.forecast(
        [y.to_numpy(dtype=np.float32)[None, :]],
        len(_FH),
        quantiles=[0.5],
        max_context=32,
        known=[{"x": X["x"].to_numpy()}],
    )[0]
    pred = forecaster.predict(fh=_FH, X=X.iloc[132:])
    np.testing.assert_allclose(pred.to_numpy(), np.asarray(expected).ravel())


@pytest.mark.skipif(
    not run_test_for_class(ChakraTSForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("row", [0, 91])
def test_chakrats_reject_old_correction_before_updating(row):
    """Neither a retained minimum nor a discarded row is in the recent window."""
    y = pd.Series(np.arange(100.0), name="y")
    y.iloc[:2] = [0.5, 1.5]
    X = pd.DataFrame({"x": np.arange(104.0)})
    f = ChakraTSForecaster(model_path=None, max_context=8, license_accepted=True)
    f.fit(y, X=X.iloc[:100])
    before = f.predict(fh=[1, 2, 3], X=X.iloc[100:])
    cutoff, targets, covariates = f.cutoff, f._cur_y.copy(), f._cur_X.copy()

    correction = pd.DataFrame({"y": [2.0, 100.0]}, index=[row, 100])
    with pytest.raises(ValueError, match="remember_data=True"):
        f.update(correction, X=X.loc[correction.index])

    pd.testing.assert_index_equal(f.cutoff, cutoff)
    pd.testing.assert_frame_equal(f._cur_y, targets)
    pd.testing.assert_frame_equal(f._cur_X, covariates)
    pd.testing.assert_series_equal(f.predict(fh=[1, 2, 3], X=X.iloc[100:]), before)


@pytest.mark.skipif(
    not run_test_for_class(ChakraTSForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "remember_data, rows, end", [(False, [92], 100), (True, [0, 100], 101)]
)
@pytest.mark.parametrize("with_X", [False, True])
def test_chakrats_correction_matches_refit(remember_data, rows, end, with_X):
    """Correct the first row of the window or use full history to revise the past."""
    index = pd.date_range("2020-01-01", periods=104, freq="D")
    y = pd.Series(np.arange(101.0), index=index[:101])
    y.iloc[:2] = [0.5, 1.5]
    X = pd.DataFrame({"x": np.arange(104.0)}, index=index)
    f = ChakraTSForecaster(model_path=None, max_context=8, license_accepted=True)
    f.set_config(remember_data=remember_data)
    f.fit(y.iloc[:100].copy(), X=X.iloc[:100].copy() if with_X else None)

    # Replacing 0.5 must not hide 1.5 and turn on integer rounding.
    y.iloc[rows[0]] = 2.0
    X.iloc[rows[0], 0] = -1.0
    f.update(y.iloc[rows], X=X.iloc[rows] if with_X else None)
    refit = f.clone().fit(y.iloc[:end], X=X.iloc[:end] if with_X else None)
    future = X.iloc[end:] if with_X else None
    pd.testing.assert_series_equal(
        f.predict(fh=[1, 2, 3], X=future), refit.predict(fh=[1, 2, 3], X=future)
    )


@pytest.mark.skipif(
    not run_test_for_class(ChakraTSForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("remember_data, rows", [(False, [93, 98]), (True, [0, 100])])
def test_chakrats_update_predict_single_sparse_corrections(remember_data, rows):
    """A sparse batch must not set the forecast frequency or change the output type."""
    index = pd.date_range("2020-01-01", periods=101, freq="D")
    y = pd.Series(np.arange(101.0), index=index, name="y")
    f = ChakraTSForecaster(model_path=None, max_context=8, license_accepted=True)
    f.set_config(remember_data=remember_data).fit(y.iloc[:100].copy())

    y.iloc[rows[0]] = -1.25
    actual = f.update_predict_single(y.iloc[rows], fh=[1, 3])
    end = max(100, rows[-1] + 1)
    expected = f.clone().fit(y.iloc[:end]).predict(fh=[1, 3])
    pd.testing.assert_series_equal(actual, expected)


@pytest.mark.skipif(
    not run_test_for_class(ChakraTSForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("remember_data", [False, True])
@pytest.mark.parametrize("revise", [False, True])
def test_chakrats_update_keeps_custom_calendar(remember_data, revise):
    """Compaction must not turn a holiday into a forecast date."""
    calendar = pd.offsets.CustomBusinessDay(holidays=["2020-05-26"])
    index = pd.date_range("2020-01-01", periods=107, freq=calendar, name="time")
    y = pd.Series(np.arange(len(index), dtype=float), index=index)
    f = ChakraTSForecaster(model_path=None, max_context=8, license_accepted=True)
    f.set_config(remember_data=remember_data).fit(y.iloc[:100])
    assert len(f._cur_y) < 100

    batch = y.iloc[100:104]
    if revise:
        batch = pd.concat([y.iloc[[93]] + 1, batch])
    f.update(batch)

    assert f.cutoff.freq == calendar
    pd.testing.assert_index_equal(f.cutoff, index[103:104])
    pd.testing.assert_index_equal(f.predict(fh=[1, 2, 3]).index, index[104:])
    quantiles = f.predict_quantiles(fh=[1, 3], alpha=[0.1, 0.9])
    pd.testing.assert_index_equal(quantiles.index, index[[104, 106]])


@pytest.mark.skipif(
    not run_test_for_class(ChakraTSForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_chakrats_cannot_recover_discarded_history_by_changing_config():
    """The base forecaster needs to remember the data from the start."""
    y = pd.Series(np.arange(101.0))
    f = ChakraTSForecaster(model_path=None, max_context=8, license_accepted=True)
    f.fit(y.iloc[:100])
    f.set_config(remember_data=True)
    with pytest.raises(ValueError, match="remember_data"):
        f.update(y.iloc[[0, 100]])
    assert f.cutoff[0] == 99


@pytest.mark.skipif(
    not run_test_for_class(ChakraTSForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_chakrats_panel_rejects_entire_update_before_changing_any_series():
    """An unsafe correction in the last series must not update the first series."""

    def panel(a, b):
        index = pd.MultiIndex.from_tuples(
            [("A", t) for t in a] + [("B", t) for t in b], names=["id", "time"]
        )
        return pd.DataFrame({"y": index.get_level_values("time").astype(float)}, index)

    f = ChakraTSForecaster(model_path=None, max_context=8, license_accepted=True)
    f.fit(panel(range(72, 80), range(80)))
    children = f.forecasters_.iloc[:, 0]
    before = [(c.cutoff.copy(), c._cur_y.copy()) for c in children]
    cutoff = f.cutoff.copy()
    with pytest.raises(ValueError, match="remember_data=True"):
        f.update(panel([80], [0, 80]))
    pd.testing.assert_index_equal(f.cutoff, cutoff)
    for child, (previous, data) in zip(children, before):
        pd.testing.assert_index_equal(child.cutoff, previous)
        pd.testing.assert_frame_equal(child._cur_y, data)

    f.update(panel([80], [80]))
    assert f.cutoff[0] == 80
    assert all(c.cutoff[0] == 80 for c in f.forecasters_.iloc[:, 0])
    f.update(panel([78], [76]))
    assert f.cutoff[0] == 80

    f.set_config(remember_data=True)
    with pytest.raises(ValueError, match="remember_data"):
        f.update(panel([81], [81]))
    assert f.cutoff[0] == 80


@pytest.mark.skipif(
    not run_test_for_class(ChakraTSForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("remember_data", [False, True])
@pytest.mark.parametrize("saturday", ["2020-05-16", "2020-05-23"])
def test_chakrats_panel_checks_calendar_before_update(remember_data, saturday):
    """An off-calendar date in the last series must leave the whole panel intact."""
    days = pd.bdate_range(end="2020-05-22", periods=80)
    index = pd.MultiIndex.from_product([["A", "B"], days], names=["id", "time"])
    y = pd.DataFrame({"y": np.arange(len(index), dtype=float)}, index=index)
    f = ChakraTSForecaster(model_path=None, max_context=8, license_accepted=True)
    f.set_config(remember_data=remember_data).fit(y)
    before = [(c.cutoff.copy(), c._cur_y.copy()) for c in f.forecasters_.iloc[:, 0]]
    cutoff = f.cutoff.copy()

    def batch(second_date):
        dates = pd.to_datetime(["2020-05-25", second_date])
        rows = pd.MultiIndex.from_arrays([["A", "B"], dates], names=index.names)
        return pd.DataFrame({"y": [80.0, 160.0]}, index=rows)

    with pytest.raises(ValueError):
        f.update(batch(saturday))
    pd.testing.assert_index_equal(f.cutoff, cutoff)
    if remember_data:
        pd.testing.assert_frame_equal(f._y, y)
    for child, (previous, data) in zip(f.forecasters_.iloc[:, 0], before, strict=True):
        pd.testing.assert_index_equal(child.cutoff, previous)
        pd.testing.assert_frame_equal(child._cur_y, data)

    f.update(batch("2020-05-25"))
    for child in f.forecasters_.iloc[:, 0]:
        assert child.cutoff[0] == pd.Timestamp("2020-05-25")
        assert child.cutoff.freq == days.freq


@pytest.mark.skipif(
    not run_test_for_class(ChakraTSForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_chakrats_rejects_holiday_inside_sparse_batch():
    """An on-calendar final date must not hide an earlier holiday in the batch."""
    calendar = pd.offsets.CustomBusinessDay(holidays=["2020-05-26"])
    index = pd.date_range(end="2020-05-29", periods=80, freq=calendar)
    y = pd.Series(np.arange(len(index), dtype=float), index=index)
    f = ChakraTSForecaster(model_path=None, max_context=8, license_accepted=True)
    f.fit(y)
    before = f._cur_y.copy()
    dates = pd.to_datetime(["2020-05-25", "2020-05-26", "2020-06-01"])
    batch = pd.Series([1.0, 2.0, 3.0], index=dates)
    with pytest.raises(ValueError, match="calendar"):
        f.update(batch)
    pd.testing.assert_frame_equal(f._cur_y, before)
    assert f.cutoff[0] == index[-1]

    f.update(batch.iloc[[0, 2]])
    assert f.cutoff[0] == dates[-1]
    assert f.cutoff.freq == calendar


@pytest.mark.skipif(
    not run_test_for_class(ChakraTSForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("groups", [["B", "A"], ["A"], ["A", "C"]])
@pytest.mark.parametrize("remember_data", [False, True])
def test_chakrats_panel_checks_covariate_groups_before_update(groups, remember_data):
    """Missing or reordered groups must not drop or swap a series' covariates."""
    index = pd.MultiIndex.from_product([["A", "B"], range(80)])
    y = pd.DataFrame({"y": np.arange(len(index), dtype=float)}, index=index)
    X = y.rename(columns={"y": "x"})
    f = ChakraTSForecaster(model_path=None, max_context=8, license_accepted=True)
    f.set_config(remember_data=remember_data).fit(y, X=X)
    new_y = pd.DataFrame(
        {"y": [80.0, 160.0]}, pd.MultiIndex.from_product([["A", "B"], [80]])
    )
    new_X = pd.DataFrame(
        {"x": np.arange(len(groups), dtype=float)},
        pd.MultiIndex.from_product([groups, [80]]),
    )

    with pytest.raises(ValueError, match="fitted series"):
        f.update(new_y, X=new_X)
    assert f.cutoff[0] == 79
    if remember_data:
        pd.testing.assert_frame_equal(f._y, y)
        pd.testing.assert_frame_equal(f._X, X)
    for child in f.forecasters_.iloc[:, 0]:
        assert child.cutoff[0] == 79
        assert child._cur_X.index[-1] == 79

    f.update(new_y, X=new_y.rename(columns={"y": "x"}))
    assert [child._cur_X.iloc[-1, 0] for child in f.forecasters_.iloc[:, 0]] == [
        80.0,
        160.0,
    ]


@pytest.mark.skipif(
    not run_test_for_class(ChakraTSForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_chakrats_array_covariates_follow_interleaved_targets():
    """Pair each array slice with its own series, even for nonconsecutive rows."""
    index = pd.MultiIndex.from_product([["B", "A"], range(80)])
    y = pd.DataFrame({"y": np.arange(len(index), dtype=float)}, index=index)
    f = ChakraTSForecaster(model_path=None, max_context=8, license_accepted=True)
    f.fit(y, X=y.rename(columns={"y": "x"}))
    rows = pd.MultiIndex.from_tuples([("B", 79), ("A", 78), ("B", 80), ("A", 80)])
    batch = pd.DataFrame({"y": [79.0, 158.0, 80.0, 160.0]}, index=rows)
    f.update(batch, X=np.array([[[3.0, 4.0]], [[6.0, 7.0]]]))

    first, second = f.forecasters_.iloc[:, 0]
    assert first._cur_X.loc[[79, 80], "x"].tolist() == [3.0, 4.0]
    assert second._cur_X.loc[[78, 80], "x"].tolist() == [6.0, 7.0]


@pytest.mark.skipif(
    not run_test_for_class(ChakraTSForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("length", [1, 2, 3])
def test_chakrats_array_covariates_cannot_cross_panel_boundaries(length):
    """Equal total lengths do not imply one covariate row per target row."""
    index = pd.MultiIndex.from_product([["A", "B"], range(80)])
    y = pd.DataFrame({"y": np.arange(len(index), dtype=float)}, index=index)
    f = ChakraTSForecaster(model_path=None, max_context=8, license_accepted=True)
    f.fit(y, X=y.rename(columns={"y": "x"}))
    rows = pd.MultiIndex.from_tuples([("A", 80), ("B", 80), ("B", 81), ("B", 82)])
    batch = pd.DataFrame({"y": [80.0, 160.0, 161.0, 162.0]}, index=rows)
    with pytest.raises(ValueError, match="length for each series"):
        f.update(batch, X=np.zeros((2, 1, length)))
    assert f.cutoff[0] == 79
    assert all(child.cutoff[0] == 79 for child in f.forecasters_.iloc[:, 0])


@pytest.mark.skipif(
    not run_test_for_class(ChakraTSForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("length", [1, 3])
def test_chakrats_array_covariates_require_one_row_per_target(length):
    """A positional batch cannot supply dates for missing or extra covariates."""
    index = pd.date_range("2020-01-01", periods=84, freq="D")
    y = pd.Series(np.arange(len(index), dtype=float), index=index)
    X = y.to_frame("x")
    f = ChakraTSForecaster(model_path=None, max_context=8, license_accepted=True)
    f.set_config(remember_data=True).fit(y.iloc[:80], X=X.iloc[:80])
    before_y, before_X = f._cur_y.copy(), f._cur_X.copy()
    with pytest.raises(ValueError, match="length for each series"):
        f.update(y.iloc[[78, 80]], X=np.zeros((length, 1)))
    assert f.cutoff[0] == index[79]
    pd.testing.assert_frame_equal(f._cur_y, before_y)
    pd.testing.assert_frame_equal(f._cur_X, before_X)
    pd.testing.assert_frame_equal(f._X, X.iloc[:80])

    # Explicit dates disambiguate update rows and known future rows.
    result = f.update_predict_single(y.iloc[[80]], fh=[1, 3], X=X.iloc[80:])
    pd.testing.assert_index_equal(result.index, index[[81, 83]])


@pytest.mark.skipif(
    not run_test_for_class(ChakraTSForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("remember_data", [False, True])
def test_chakrats_array_updates_preserve_fitted_columns(remember_data):
    """An unlabelled batch appends positionally to named targets and covariates."""
    index = pd.date_range("2020-01-01", periods=107, freq="D")
    y = pd.Series(np.arange(107.0), index=index, name="sales")
    X = pd.DataFrame({"temp": y / 2, "wind": y / 4}, index=index)
    f = ChakraTSForecaster(model_path=None, max_context=8, license_accepted=True)
    f.set_config(remember_data=remember_data).fit(y.iloc[:100], X=X.iloc[:100])
    f.update(y.iloc[100:104].to_numpy(), X=X.iloc[100:104].to_numpy())

    assert list(f._cur_y.columns) == ["sales"]
    assert list(f._cur_X.columns) == ["temp", "wind"]
    assert list(f._get_varnames()) == ["sales"]
    assert isinstance(f.predict(fh=[1], X=X.iloc[104:]), np.ndarray)

    # An indexed target supplies the dates for a positional covariate correction.
    X.iloc[99, 0] = -1.25
    f.update(y.iloc[[99]], X=X.iloc[[99]].to_numpy())
    pd.testing.assert_index_equal(f._cur_X.index, f._cur_y.index)
    assert f._cur_X.loc[index[99], "temp"] == -1.25
    refit = f.clone().fit(y.iloc[:104], X=X.iloc[:104])
    future = X.iloc[104:]
    actual = f.predict(fh=[1, 2, 3], X=future)
    expected = refit.predict(fh=[1, 2, 3], X=future)
    pd.testing.assert_series_equal(actual, expected)


@pytest.mark.skipif(
    not run_test_for_class(ChakraTSForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_chakrats_array_panel_appends_to_each_series():
    """Each array slice starts after the corresponding forecaster's cutoff."""
    y = np.arange(208.0).reshape(2, 1, 104)
    f = ChakraTSForecaster(model_path=None, max_context=8, license_accepted=True)
    f.fit(y[:, :, :100]).update(y[:, :, 100:])
    for i, child in enumerate(f.forecasters_.iloc[:, 0]):
        assert child.cutoff[0] == 103
        np.testing.assert_array_equal(child._cur_y.iloc[-8:, 0], y[i, 0, -8:])
    np.testing.assert_allclose(
        f.predict(fh=[1, 2]), f.clone().fit(y).predict(fh=[1, 2])
    )


@pytest.mark.skipif(
    not run_test_for_class(ChakraTSForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("dated", [False, True])
def test_chakrats_array_updates_append_after_compaction(dated):
    """Unlabelled batches append even though their converted index starts at zero."""
    y = np.arange(104.0)
    f = ChakraTSForecaster(model_path=None, max_context=8, license_accepted=True)
    if dated:
        idx = pd.date_range("2020-01-01", periods=len(y), freq="D")
        f.fit(
            pd.Series(y[:100], index=idx[:100]),
            X=pd.DataFrame({"x": y[:100]}, index=idx[:100]),
        )
        f.update(y[100:], X=y[100:, None])
        pd.testing.assert_index_equal(f._cur_X.index, f._cur_y.index)
        assert f.cutoff[0] == idx[-1]
    else:
        f.fit(y[:100])
        f.update(y[100:])
        assert f.cutoff[0] == 103
    assert len(f._cur_y) <= 10
    np.testing.assert_array_equal(f._cur_y.iloc[-8:, 0], y[-8:])


@pytest.mark.skipif(
    not run_test_for_class(ChakraTSForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_chakrats_categorical_covariates_with_new_categories():
    """Categorical X keeps its labels when the future has categories fit didn't see."""
    y = _airline_train(log=True)
    index = load_airline().index
    X = pd.DataFrame(
        {"promo": pd.Categorical(["a", "b"] * 66 + ["c"] * 12)}, index=index
    )
    forecaster = ChakraTSForecaster(model_path=None, license_accepted=True)
    forecaster.fit(y, X=X.iloc[:132].astype({"promo": pd.CategoricalDtype(["a", "b"])}))
    y_pred = forecaster.predict(fh=[1, 2, 3], X=X.iloc[132:])
    assert y_pred.notna().all().all()


@pytest.mark.skipif(
    not run_test_for_class(ChakraTSForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_chakrats_all_nan_future_covariates():
    """All-NaN future X rows are accepted when all forecast steps are present."""
    y = _airline_train(log=True)
    index = load_airline().index
    X = pd.DataFrame(
        {
            "a": np.arange(144, dtype=float),
            "b": np.arange(144, 288, dtype=float),
        },
        index=index,
    )
    X.iloc[132] = np.nan  # all-NaN future row at step 1, still covers index
    forecaster = ChakraTSForecaster(model_path=None, license_accepted=True)
    forecaster.fit(y, X=X.iloc[:132])
    y_pred = forecaster.predict(fh=[1, 2, 3], X=X.iloc[132:135])
    assert y_pred.shape == (3,)
    assert y_pred.notna().all()


@pytest.mark.skipif(
    not run_test_for_class(ChakraTSForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_chakrats_missing_future_X_step_raises():
    """Missing timestamp in future X raises ValueError."""
    y = _airline_train(log=True)
    index = load_airline().index
    X = pd.DataFrame({"num": np.arange(144, dtype=float)}, index=index)
    forecaster = ChakraTSForecaster(model_path=None, license_accepted=True)
    forecaster.fit(y, X=X.iloc[:132])
    with pytest.raises(ValueError, match="X must cover every forecast step"):
        forecaster.predict(fh=[1, 2, 3], X=X.iloc[[132, 134]])
