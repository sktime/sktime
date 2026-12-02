"""Tests for ChakraTSForecaster."""

import numpy as np
import pandas as pd
import pytest

from sktime.datasets import load_airline
from sktime.forecasting.chakrats import ChakraTSForecaster
from sktime.tests.test_switch import run_test_for_class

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
def test_chakrats_nullable_numeric_and_all_nan_future_covariates():
    """Nullable numeric pd.NA and all-NaN future X rows are handled as missing."""
    y = _airline_train(log=True)
    index = load_airline().index
    X = pd.DataFrame(
        {
            "count": pd.Series(
                [i if i % 10 != 0 else pd.NA for i in range(144)],
                index=index,
                dtype="Int64",
            ),
            "val": pd.Series(
                [float(i) if i != 132 else pd.NA for i in range(144)],
                index=index,
                dtype="Float64",
            ),
        },
        index=index,
    )
    X.iloc[132] = pd.NA  # all-NaN future row at step 1, still covers index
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

