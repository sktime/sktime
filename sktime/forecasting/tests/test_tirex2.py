# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for TiRex2Forecaster."""

import numpy as np
import pandas as pd
import pytest
from skbase.utils.dependencies import _check_estimator_deps

from sktime.datasets import load_airline
from sktime.forecasting.tirex2 import TiRex2Forecaster
from sktime.tests.test_switch import run_test_for_class

pytestmark = pytest.mark.skipif(
    not _check_estimator_deps(TiRex2Forecaster, severity="none"),
    reason="missing soft dependencies for TiRex-2 tests",
)

# a context long enough to be meaningful, short enough to keep tests quick
_N = 64


def _series(n=_N, columns=("y",), start=0):
    """Return a simple sine-based frame with ``n`` rows and given columns."""
    index = pd.RangeIndex(start, start + n)
    data = {c: np.sin(np.arange(n) / 8.0 + i) for i, c in enumerate(columns)}
    return pd.DataFrame(data, index=index)


class _StubModel:
    """Stand-in for the loaded model, exposing only what ``_fit`` reads.

    Deliberately uses a context limit different from the real checkpoint, so
    that a test can tell whether ``_fit`` reads the limit off the model rather
    than relying on a hard-coded constant.
    """

    context_len = 50


def _fitted_stub(y, X=None):
    """Fit a forecaster against ``_StubModel``, avoiding a checkpoint download."""
    forecaster = TiRex2Forecaster()
    forecaster._load_model = _StubModel
    forecaster.fit(y, X=X, fh=3)
    return forecaster


def test_context_is_truncated_to_model_context_len():
    """Context is truncated to the model's ``context_len``, keeping the tail."""
    y = _series(200)
    forecaster = _fitted_stub(y)

    assert len(forecaster._context) == _StubModel.context_len
    pd.testing.assert_frame_equal(forecaster._context, y.iloc[-50:])


def test_context_is_not_padded_when_shorter_than_limit():
    """A context shorter than ``context_len`` is stored unchanged."""
    y = _series(20)
    forecaster = _fitted_stub(y)

    pd.testing.assert_frame_equal(forecaster._context, y)


def test_split_covariates_known_future_and_past_only():
    """Columns in fit and predict are known-future, fit-only columns are past."""
    forecaster = _fitted_stub(_series(), X=_series(columns=("a", "b")))
    X_future = _series(3, columns=("a",), start=_N)

    past, future = forecaster._split_covariates(X_future, pred_len=3)

    assert list(past.columns) == ["b"]
    assert len(past) == len(forecaster._context)

    assert list(future.columns) == ["a"]
    # known-future covariates carry past values followed by future values
    assert len(future) == len(forecaster._context) + 3


def test_split_covariates_all_known_future():
    """When every fit column is also passed to predict, there are no past-only."""
    forecaster = _fitted_stub(_series(), X=_series(columns=("a",)))

    past, future = forecaster._split_covariates(
        _series(3, columns=("a",), start=_N), pred_len=3
    )

    assert past is None
    assert len(future) == len(forecaster._context) + 3


def test_split_covariates_without_predict_x():
    """Without X in predict, all fit columns are treated as past-only."""
    forecaster = _fitted_stub(_series(), X=_series(columns=("a", "b")))

    past, future = forecaster._split_covariates(None, pred_len=3)

    assert list(past.columns) == ["a", "b"]
    assert future is None


def test_split_covariates_column_order_follows_fit():
    """Covariate column order follows fit, not the order passed to predict."""
    forecaster = _fitted_stub(_series(), X=_series(columns=("a", "b", "c")))
    X_future = _series(3, columns=("c", "a"), start=_N)[["c", "a"]]

    past, future = forecaster._split_covariates(X_future, pred_len=3)

    assert list(future.columns) == ["a", "c"]
    assert list(past.columns) == ["b"]


def test_x_in_predict_but_not_in_fit_raises():
    """Passing X only to predict raises an informative error."""
    forecaster = _fitted_stub(_series())

    with pytest.raises(ValueError, match="X was passed to predict but not to fit"):
        forecaster._split_covariates(_series(3, columns=("a",), start=_N), pred_len=3)


def test_unknown_column_in_predict_x_raises():
    """Columns unseen in fit raise an informative error."""
    forecaster = _fitted_stub(_series(), X=_series(columns=("a",)))

    with pytest.raises(ValueError, match="columns not seen in fit"):
        forecaster._split_covariates(_series(3, columns=("zz",), start=_N), pred_len=3)


def test_short_predict_x_raises():
    """X shorter than the forecasting horizon raises an informative error."""
    forecaster = _fitted_stub(_series(), X=_series(columns=("a",)))

    with pytest.raises(ValueError, match="must cover the full"):
        forecaster._split_covariates(_series(2, columns=("a",), start=_N), pred_len=10)


def test_predict_end_to_end():
    """A plain fit/predict succeeds and returns finite forecasts.

    This is the regression test for the ``torch.compile`` failure: ``tirex-2``
    compiles its forward path unconditionally, which needs a C++ toolchain, so
    the forecaster runs the model under ``set_stance("force_eager")``. Without
    that, this test raises ``InductorError`` on machines without a compiler.
    """
    y = _series(128)
    forecaster = TiRex2Forecaster(**TiRex2Forecaster.get_test_params()[0])
    forecaster.fit(y)

    y_pred = forecaster.predict(fh=3)

    assert isinstance(y_pred, pd.DataFrame)
    assert y_pred.shape == (3, 1)
    assert list(y_pred.index) == [128, 129, 130]
    assert np.isfinite(y_pred.to_numpy()).all()


def test_predict_non_contiguous_fh():
    """A non-contiguous horizon returns exactly the requested steps."""
    forecaster = TiRex2Forecaster(**TiRex2Forecaster.get_test_params()[0])
    forecaster.fit(_series(128))

    y_pred = forecaster.predict(fh=[1, 5, 9])

    assert list(y_pred.index) == [128, 132, 136]


def test_multivariate_shape_and_column_order():
    """Multivariate forecasts keep the column names and order seen in fit."""
    columns = ["z", "a", "m"]
    forecaster = TiRex2Forecaster(**TiRex2Forecaster.get_test_params()[0])
    forecaster.fit(_series(columns=columns))

    y_pred = forecaster.predict(fh=2)

    assert y_pred.shape == (2, 3)
    assert list(y_pred.columns) == columns


def test_horizon_beyond_model_limit_warns_and_pads_with_nan():
    """Beyond the model's maximum horizon, forecasts are nan and a warning is raised."""
    forecaster = TiRex2Forecaster(**TiRex2Forecaster.get_test_params()[0])
    forecaster.fit(_series(128))

    max_horizon = forecaster.model.future_len
    fh = list(range(1, max_horizon + 11))

    with pytest.warns(UserWarning, match="supports at most"):
        y_pred = forecaster.predict(fh=fh)

    assert len(y_pred) == len(fh)
    assert np.isfinite(y_pred.to_numpy()[:max_horizon]).all()
    assert np.isnan(y_pred.to_numpy()[max_horizon:]).all()


@pytest.mark.parametrize("lower,upper", [(0.01, 0.99), (0.05, 0.95)])
def test_quantiles_outside_native_grid_are_clamped(lower, upper):
    """Levels outside the native 0.1 to 0.9 grid clamp to the nearest level."""
    forecaster = TiRex2Forecaster(**TiRex2Forecaster.get_test_params()[0])
    forecaster.fit(_series(128))

    pred_q = forecaster.predict_quantiles(fh=3, alpha=[lower, 0.1, 0.9, upper])

    np.testing.assert_allclose(pred_q[("y", lower)], pred_q[("y", 0.1)])
    np.testing.assert_allclose(pred_q[("y", upper)], pred_q[("y", 0.9)])


def test_predict_quantiles_median_matches_predict():
    """The 0.5 quantile is the point forecast."""
    forecaster = TiRex2Forecaster(**TiRex2Forecaster.get_test_params()[0])
    forecaster.fit(_series(128))

    y_pred = forecaster.predict(fh=3)
    pred_q = forecaster.predict_quantiles(fh=3, alpha=[0.5])

    np.testing.assert_allclose(pred_q[("y", 0.5)], y_pred["y"])


def test_predict_proba_returns_histogram_qpd():
    """predict_proba returns a HistogramQPD consistent with predict_quantiles."""
    from skpro.distributions import HistogramQPD

    alpha = [0.1, 0.5, 0.9]
    forecaster = TiRex2Forecaster(**TiRex2Forecaster.get_test_params()[0])
    forecaster.fit(_series(128))

    pred_dist = forecaster.predict_proba(fh=[1, 3])
    assert isinstance(pred_dist, HistogramQPD)

    from_quantiles = forecaster.predict_quantiles(fh=[1, 3], alpha=alpha)
    from_proba = pred_dist.quantile(alpha=alpha)

    pd.testing.assert_index_equal(from_quantiles.index, from_proba.index)
    np.testing.assert_allclose(from_quantiles, from_proba, atol=1e-6)


def test_predict_with_exogenous_data():
    """Forecasting with past-only and known-future covariates succeeds."""
    forecaster = TiRex2Forecaster(**TiRex2Forecaster.get_test_params()[0])
    forecaster.fit(_series(), X=_series(columns=("a", "b")))

    y_pred = forecaster.predict(fh=3, X=_series(3, columns=("a",), start=_N))

    assert y_pred.shape == (3, 1)
    assert np.isfinite(y_pred.to_numpy()).all()


# --- golden-output tests against the original TiRex-2 implementation ---
#
# Reference forecasts were generated by calling upstream directly, bypassing
# sktime: ``tirex2.load_model(ckpt_path="NX-AI/TiRex-2", device="cpu")`` and
# ``model.forecast([TimeseriesType(...)], prediction_length=12,
# output_type="numpy")`` under ``torch.compiler.set_stance("force_eager")``,
# taking the median quantile (0.5) as the point forecast. The target is a float32
# tensor of shape [variates, time] on CPU, with ``torch.manual_seed(42)`` before
# each call.
# Checkpoint: NX-AI/TiRex-2 at Hugging Face revision
# 352636173653592b6dceb3fbeee9224ca97952a9.
# Environment: python 3.11.0, tirex-2 0.5.0, torch 2.15.0 (CPU), numpy 2.4.6,
# safetensors 0.8.0, huggingface-hub 2.6.0.
# The generator script is in the description of the sktime PR that added these
# tests. Cases store the first three and the last two values of each variate.
# Inputs, all float32 at the model:
#   airline: the first 132 values of ``load_airline``, last 12 held out
#   second variate: ``np.random.default_rng(42).normal(200, 20, 132)``
#   covariates a (known in the future) and b (past only): the next draws of the
#     same generator, ``normal(0, 1, 144)`` each
#   trend: ``50 + 2.5 * t + default_rng(11).normal(0, 1.5, 200)``, a strong linear
#     trend, which switches on TiRex-2's differencing path
#   long: ``100 + 10 * sin(2 pi t / 12) + default_rng(7).normal(0, 1, 2100)``, longer
#     than the model's context of 2048, of which only the last 2048 steps are used
_REVISION = "352636173653592b6dceb3fbeee9224ca97952a9"
_PRED_LEN = 12
_N_TRAIN = 132
# The reference values come from one x86 Windows CPU. With the same package
# versions, CI runners (Linux x86, macOS arm64, Windows Intel and AMD) differ by
# up to 4.1e-5 relative. _RTOL follows the formula in test_mantis.py,
# 6 * sqrt(mean(diffs ** 2)), over all 46 reference values on those runners:
# 8.2e-5 pooled and 1.0e-4 on the worst runner.
_RTOL = 1e-4
_ATOL = 1e-4

Q10_HEAD = [395.39447, 385.98291, 420.048828]
Q90_HEAD = [439.924347, 433.990448, 476.491486]


def _reference_inputs():
    """Return y, second variate, covariates a and b, trend and long series."""
    y = load_airline()
    rng = np.random.default_rng(42)
    second = rng.normal(200, 20, _N_TRAIN)
    cov_a = rng.normal(0, 1, _N_TRAIN + _PRED_LEN)
    cov_b = rng.normal(0, 1, _N_TRAIN + _PRED_LEN)
    t = np.arange(2100)
    long_y = (
        100
        + 10 * np.sin(2 * np.pi * t / 12)
        + np.random.default_rng(7).normal(0, 1, 2100)
    )
    trend = 50 + 2.5 * np.arange(200) + np.random.default_rng(11).normal(0, 1.5, 200)
    return y, second, cov_a, cov_b, trend, long_y


def _reference_case(name):
    """Return y_train, X_train, X_pred and constructor kwargs for a named case."""
    y, second, cov_a, cov_b, trend, long_y = _reference_inputs()
    index = y.index
    y_train = y.iloc[:_N_TRAIN].to_frame("y")
    X_train = X_pred = None
    kwargs = {}
    if name == "multivariate":
        y_train["y2"] = second
    elif name == "future_covariate":
        X = pd.DataFrame({"a": cov_a}, index=index)
        X_train, X_pred = X.iloc[:_N_TRAIN], X.iloc[_N_TRAIN:]
    elif name == "past_and_future_covariate":
        X = pd.DataFrame({"a": cov_a, "b": cov_b}, index=index)
        X_train, X_pred = X.iloc[:_N_TRAIN], X.iloc[_N_TRAIN:][["a"]]
    elif name in ("trend_default", "trend_tta_diff_false"):
        y_train = pd.DataFrame({"y": trend})
        if name == "trend_tta_diff_false":
            kwargs["tta_diff"] = False
    elif name == "context_longer_than_context_len":
        y_train = pd.DataFrame({"y": long_y})
    return y_train, X_train, X_pred, kwargs


_TIREX2_REFERENCE_CASES = [
    pytest.param(
        "default",
        [[416.774902, 408.952942, 447.743286]],
        [[403.907074, 440.479248]],
        id="default",
    ),
    pytest.param(
        "multivariate",
        [[417.625549, 409.025177, 447.492035], [196.973755, 197.871704, 199.386063]],
        [[401.154358, 437.316772], [199.421631, 199.188843]],
        id="multivariate",
    ),
    pytest.param(
        "future_covariate",
        [[420.531433, 410.307648, 448.523682]],
        [[402.372742, 441.728607]],
        id="future-covariate",
    ),
    pytest.param(
        "past_and_future_covariate",
        [[419.816528, 410.706177, 447.454163]],
        [[400.587799, 440.082947]],
        id="past-and-future-covariate",
    ),
    pytest.param(
        "trend_default",
        [[549.45343, 552.321472, 554.679932]],
        [[574.884949, 577.332092]],
        id="trend-tta-diff-default",
    ),
    pytest.param(
        "trend_tta_diff_false",
        [[544.854736, 547.648071, 550.60675]],
        [[570.571167, 572.881653]],
        id="trend-tta-diff-false",
    ),
    pytest.param(
        "context_longer_than_context_len",
        [[99.904907, 105.205559, 108.622063]],
        [[92.010483, 95.656029]],
        id="context-longer-than-context-len",
    ),
]


@pytest.mark.skipif(
    not run_test_for_class(TiRex2Forecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("name,expected_head,expected_tail", _TIREX2_REFERENCE_CASES)
def test_tirex2_predictions_match_upstream(name, expected_head, expected_tail):
    """TiRex2Forecaster point forecasts match the upstream TiRex-2 outputs."""
    y_train, X_train, X_pred, kwargs = _reference_case(name)
    forecaster = TiRex2Forecaster(
        model_path="NX-AI/TiRex-2", device="cpu", revision=_REVISION, **kwargs
    )

    y_pred = forecaster.fit(y_train, X=X_train).predict(
        fh=list(range(1, _PRED_LEN + 1)), X=X_pred
    )

    assert y_pred.shape == (_PRED_LEN, len(expected_head))
    values = y_pred.to_numpy().T  # [variates, horizon]
    np.testing.assert_allclose(
        np.hstack([values[:, :3], values[:, -2:]]),
        np.hstack([expected_head, expected_tail]),
        rtol=_RTOL,
        atol=_ATOL,
    )


@pytest.mark.skipif(
    not run_test_for_class(TiRex2Forecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_tirex2_native_quantiles_match_upstream():
    """Quantiles at the native 0.1 and 0.9 levels match the upstream outputs."""
    y_train, _, _, _ = _reference_case("default")
    forecaster = TiRex2Forecaster(
        model_path="NX-AI/TiRex-2", device="cpu", revision=_REVISION
    )

    quantiles = forecaster.fit(y_train).predict_quantiles(
        fh=list(range(1, _PRED_LEN + 1)), alpha=[0.1, 0.9]
    )

    values = quantiles[[("y", 0.1), ("y", 0.9)]].to_numpy()[:3].T
    np.testing.assert_allclose(values, [Q10_HEAD, Q90_HEAD], rtol=_RTOL, atol=_ATOL)
