# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

"""Tests and golden-output regression checks for TempoPFNForecaster.

Golden reference values below were generated directly from upstream
``automl/TempoPFN`` (commit ``5969ec6ddbded5a8d2976d42504c1ae436a2f1b3``) with
``flash-linear-attention`` (commit ``feb153a3d18d0c79f63b8cbdfe257a7f2fde814b``)
and ``AutoML-org/TempoPFN`` weights (HF revision
``f88ff0ab3231415e48e55c9dc9d4f636e7200ea5``) on an NVIDIA L4 GPU in
``bfloat16`` (upstream Triton kernels require CUDA and forbid ``float32``),
with zero dependency on ``sktime``::

    # Isolated venv (no sktime): torch==2.6.0+cu124, triton==3.2.0,
    # flash-linear-attention@feb153a, gluonts==0.16.2, transformers<5,
    # einops==0.8.2, pandas==2.3.3, numpy==2.1.3, huggingface_hub==0.36.2
    import json, sys
    import numpy as np, pandas as pd, torch
    from huggingface_hub import hf_hub_download

    sys.path.insert(0, "/content/TempoPFN")  # automl/TempoPFN @ 5969ec6
    from src.data.containers import BatchTimeSeriesContainer
    from src.data.frequency import parse_frequency
    from src.models.model import TimeSeriesModel
    from src.utils.utils import device

    REPO = "AutoML-org/TempoPFN"
    REV = "f88ff0ab3231415e48e55c9dc9d4f636e7200ea5"
    cfg = json.load(open(hf_hub_download(REPO, "config.json", revision=REV)))
    ckpt = torch.load(
        hf_hub_download(REPO, "models/checkpoint_38M.pth", revision=REV),
        map_location=device,
        weights_only=True,
    )
    model = TimeSeriesModel(**cfg["TimeSeriesModel"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    def run_case(values, start, freq, horizon):
        c = BatchTimeSeriesContainer(
            history_values=torch.tensor(values, dtype=torch.float32, device=device)
            .reshape(1, -1, 1),
            future_values=torch.zeros(
                1, horizon, 1, dtype=torch.float32, device=device
            ),
            start=[pd.Timestamp(start).to_datetime64()],
            frequency=[parse_frequency(freq)],
        )
        with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
            out = model(c, drop_enc_allow=False)
            pred = model.scaler.inverse_scale(out["result"], out["scale_statistics"])
        return pred[0, :, 0, :].float().cpu().numpy()  # shape (horizon, 9)
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from sktime.datasets import load_airline
from sktime.forecasting.tempopfn import TempoPFNForecaster, _to_tempopfn_freq
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(TempoPFNForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_tempopfn_non_contiguous_fh():
    """Non-contiguous fh selects the same steps as the contiguous forecast."""
    forecaster = TempoPFNForecaster(model_path=None).fit(load_airline())
    full = forecaster.predict(fh=[1, 2, 3, 4, 5])
    sliced = forecaster.predict(fh=[2, 5])
    np.testing.assert_array_equal(sliced.to_numpy(), full.iloc[[1, 4]].to_numpy())
    assert sliced.index.equals(full.index[[1, 4]])


@pytest.mark.skipif(
    not run_test_for_class(TempoPFNForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "index",
    [
        pd.period_range("2000-01", periods=40, freq="M"),
        pd.date_range("2000-01-01", periods=40, freq="MS"),
        pd.date_range("2000-01-03", periods=40, freq="B"),
        pd.date_range("2000-01-01", periods=40, freq="2h"),
        pd.date_range("2000-01-01", periods=40, freq="15min"),
        pd.RangeIndex(40),
    ],
)
def test_tempopfn_index_types(index):
    """Common sktime index types give finite forecasts on the right index."""
    y = pd.Series(np.sin(np.arange(40.0)), index=index)
    forecaster = TempoPFNForecaster(model_path=None).fit(y, fh=[1, 2, 3])
    y_pred = forecaster.predict()
    assert np.isfinite(y_pred.to_numpy()).all()
    assert y_pred.index.equals(forecaster.fh.to_absolute_index(forecaster.cutoff))


@pytest.mark.skipif(
    not run_test_for_class(TempoPFNForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "freq, expected, warns",
    [
        ("15min", "15min", False),
        ("60min", "h", False),
        ("1440min", "D", False),
        ("2min", "1min", True),
        ("20min", "15min", True),
        ("90min", "h", True),
    ],
)
def test_tempopfn_minute_frequencies(freq, expected, warns):
    """Minute multiples map to the nearest supported unit, warning if inexact."""
    offset = pd.tseries.frequencies.to_offset(freq)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        mapped = _to_tempopfn_freq(offset, None)
    assert mapped.value == expected
    assert any("approximating" in str(w.message) for w in record) == warns


@pytest.mark.skipif(
    not run_test_for_class(TempoPFNForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("length", [0, -2, True, 3.5])
def test_tempopfn_invalid_context_length(length):
    """Context length must be a positive integer."""
    forecaster = TempoPFNForecaster(model_path=None, max_context_length=length)
    with pytest.raises(ValueError, match="max_context_length"):
        forecaster.fit(load_airline())


@pytest.mark.skipif(
    not run_test_for_class(TempoPFNForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_tempopfn_unsigned_context_length():
    """An unsigned length of one retains the last row without overflow."""
    y = load_airline().to_frame()
    forecaster = TempoPFNForecaster(model_path=None, max_context_length=np.uint8(1))
    forecaster.fit(y.iloc[:-1])
    pd.testing.assert_frame_equal(forecaster._context_y, y.iloc[-2:-1])
    forecaster.update(y.iloc[-1:])
    pd.testing.assert_frame_equal(forecaster._context_y, y.iloc[-1:])


@pytest.mark.skipif(
    not run_test_for_class(TempoPFNForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_tempopfn_context_truncation_and_update():
    """Fit and overlapping updates retain only the latest context and match a refit."""
    y_full = load_airline().iloc[:50].to_frame()
    y_init = y_full.iloc[:40].copy()
    y_init.iloc[-5:] += 1  # The update should replace these five values.
    y_new = y_full.iloc[35:]  # Five overlapping months and ten new ones.

    f1 = TempoPFNForecaster(model_path=None, max_context_length=20)
    f1.fit(y_init, fh=[1, 2, 3])
    pd.testing.assert_frame_equal(f1._context_y, y_init.iloc[-20:])
    assert not np.shares_memory(f1._context_y.index.asi8, y_init.index.asi8)

    f1.update(y_new)
    pd.testing.assert_frame_equal(f1._context_y, y_full.iloc[-20:])

    f2 = f1.clone()
    f2.fit(y_full, fh=[1, 2, 3])
    pd.testing.assert_frame_equal(f1.predict(), f2.predict())

    # Refitting on a shorter series should replace the previous context.
    f1.fit(y_full.iloc[:10])
    pd.testing.assert_frame_equal(f1._context_y, y_full.iloc[:10])


@pytest.mark.skipif(
    not run_test_for_class(TempoPFNForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_tempopfn_update_without_freq():
    """A one-row update without frequency forecasts like one with frequency."""
    index = pd.date_range("2020-01-01", periods=41, freq="D")
    y = pd.Series(np.sin(np.arange(41.0)), index=index)
    y_new = pd.Series(y.iloc[-1:].to_numpy(), index=pd.DatetimeIndex([index[-1]]))
    assert y_new.index.freq is None

    forecaster = TempoPFNForecaster(model_path=None).fit(y.iloc[:-1], fh=[1, 2])
    y_pred = forecaster.update(y_new).predict()
    expected = TempoPFNForecaster(model_path=None).fit(y, fh=[1, 2]).predict()

    np.testing.assert_allclose(y_pred.to_numpy(), expected.to_numpy())
    assert (y_pred.index == expected.index).all()

    # a new fh takes its frequency from the cutoff, not from the fh seen in fit
    y_pred = forecaster.predict(fh=[1, 2, 3])
    expected = TempoPFNForecaster(model_path=None).fit(y).predict(fh=[1, 2, 3])
    np.testing.assert_allclose(y_pred.to_numpy(), expected.to_numpy())
    assert (y_pred.index == expected.index).all()


@pytest.mark.skipif(
    not run_test_for_class(TempoPFNForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "freq, expected, warns",
    [
        ("W-SUN", "W", False),
        ("W-MON", "W", True),
        ("QE-MAR", "Q", False),
        ("QE-FEB", "Q", True),
        ("QS-OCT", "Q", False),
        ("QS-FEB", "Q", True),
        ("YE-DEC", "A", False),
        ("YE-JUN", "A", True),
        ("YS-JAN", "A", False),
        ("YS-APR", "A", True),
    ],
)
def test_tempopfn_anchored_frequencies(freq, expected, warns):
    """Anchors that TempoPFN's calendar would shift give a warning."""
    offset = pd.tseries.frequencies.to_offset(freq)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        mapped = _to_tempopfn_freq(offset, None)
    assert mapped.value == expected
    assert any("anchor" in str(w.message) for w in record) == warns


@pytest.mark.skipif(
    not run_test_for_class(TempoPFNForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_tempopfn_probabilistic_consistency():
    """Median, quantiles, clamped intervals and distribution agree."""
    pytest.importorskip("skpro")
    from skpro.distributions import HistogramQPD

    forecaster = TempoPFNForecaster(model_path=None).fit(load_airline(), fh=[1, 2, 3])
    y_pred = forecaster.predict().to_numpy()
    quantiles = forecaster.predict_quantiles(alpha=[0.05, 0.1, 0.5, 0.9, 0.95])
    q = quantiles.to_numpy()

    np.testing.assert_allclose(q[:, 2], y_pred)
    assert (np.diff(q, axis=1) >= 0).all()
    # levels outside the native 0.1..0.9 grid clamp to its edges
    np.testing.assert_array_equal(q[:, 0], q[:, 1])
    np.testing.assert_array_equal(q[:, 4], q[:, 3])
    interval = forecaster.predict_interval(coverage=0.99).to_numpy()
    np.testing.assert_allclose(interval, q[:, [1, 3]])

    dist = forecaster.predict_proba()
    assert isinstance(dist, HistogramQPD)
    np.testing.assert_allclose(dist.ppf(0.5).to_numpy().ravel(), y_pred, rtol=1e-6)


def _make_daily_with_nans():
    """Deterministic daily series with 3 missing observations."""
    t = np.arange(60, dtype=np.float64)
    vals = 100.0 + 0.5 * t + 10.0 * np.sin(2.0 * np.pi * t / 7.0)
    vals[[10, 25, 42]] = np.nan
    return pd.Series(
        vals.astype(np.float32),
        index=pd.date_range("2020-01-01", periods=60, freq="D"),
        name="y",
    )


# Reference forecasts from upstream automl/TempoPFN@5969ec6 on NVIDIA L4
# (CUDA bfloat16, python 3.12.3, torch 2.6.0+cu124, triton 3.2.0, fla 0.4.0 @
# feb153a, gluonts 0.16.2, numpy 2.1.3, pandas 2.3.3, HF revision f88ff0ab).
#
# Parity measured on the same L4 session (upstream CUDA bf16 vs vendored CPU
# float32 across all 9 quantiles; adapter vs vendored CPU matched to 0.0):
#   airline_full      (132->12): med max_rel=4.67e-3, all9 max_rel=5.98e-3
#   airline_truncated  (48->12): med max_rel=3.26e-3, all9 max_rel=6.17e-3
#   daily_with_nans     (60->6): med max_rel=5.46e-4, all9 max_rel=1.32e-3
# Overall across all 270 outputs: max_rel=6.17e-3, std_rel=1.83e-3
# (6*sigma ~= 1.10e-2). The ~0.5% gap comes from bfloat16's 7-bit mantissa
# (1 ULP = 2^-7 ~= 7.8e-3) across 10 state-woven layers; rtol=1e-2, atol=1e-2
# bounds this measured precision gap while catching wrapper/vendoring bugs.
_TEMPOPFN_REVISION = "f88ff0ab3231415e48e55c9dc9d4f636e7200ea5"
_TEMPOPFN_UPSTREAM_CASES = [
    {
        "id": "airline_full",
        "series": lambda: load_airline().iloc[:-12],
        "kwargs": {},
        "horizon": 12,
        "head_median": [425.896484375, 416.77734375, 468.88671875],
        "tail_median": [454.556640625, 401.14453125, 451.951171875],
        "head_quantiles": {
            0.1: [408.9609375, 396.5849609375, 446.740234375],
            0.5: [425.896484375, 416.77734375, 468.88671875],
            0.9: [444.134765625, 433.712890625, 489.7304992675781],
        },
    },
    {
        "id": "airline_truncated",
        "series": lambda: load_airline().iloc[:-12],
        "kwargs": {"max_context_length": 48},
        "horizon": 12,
        "head_median": [404.603515625, 380.47607421875, 423.33984375],
        "tail_median": [428.2890625, 384.099609375, 422.279296875],
        "head_quantiles": {
            0.1: [370.666015625, 342.73828125, 377.5595703125],
            0.5: [404.603515625, 380.47607421875, 423.33984375],
            0.9: [439.248046875, 419.09765625, 470.7109375],
        },
    },
    {
        "id": "daily_with_nans",
        "series": _make_daily_with_nans,
        "kwargs": {},
        "horizon": 6,
        "head_median": [125.3991470336914, 121.09012603759766, 122.32127380371094],
        "tail_median": [130.90692138671875, 139.3953857421875, 142.1168670654297],
        "head_quantiles": {
            0.1: [124.62158203125, 120.31255340576172, 121.543701171875],
            0.5: [125.3991470336914, 121.09012603759766, 122.32127380371094],
            0.9: [126.11192321777344, 121.83529663085938, 123.09883880615234],
        },
    },
]


@pytest.mark.skipif(
    not run_test_for_class(TempoPFNForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_tempopfn_predictions_match_upstream_reference():
    """Full TempoPFNForecaster matches upstream CUDA bfloat16 reference outputs.

    Cases loop in one test to avoid parallel pytest-xdist download races and
    to reuse the cached 499 MB checkpoint across cases.
    """
    alphas = [0.1, 0.5, 0.9]
    for case in _TEMPOPFN_UPSTREAM_CASES:
        cid = case["id"]
        y = case["series"]()
        fh = np.arange(1, case["horizon"] + 1)

        forecaster = TempoPFNForecaster(
            device="cpu", revision=_TEMPOPFN_REVISION, **case["kwargs"]
        ).fit(y)
        y_pred = forecaster.predict(fh=fh).to_numpy().ravel()

        np.testing.assert_allclose(
            y_pred[:3],
            np.asarray(case["head_median"], dtype=np.float32),
            rtol=1e-2,
            atol=1e-2,
            err_msg=f"{cid}: head median mismatch",
        )
        np.testing.assert_allclose(
            y_pred[-3:],
            np.asarray(case["tail_median"], dtype=np.float32),
            rtol=1e-2,
            atol=1e-2,
            err_msg=f"{cid}: tail median mismatch",
        )

        q_pred = forecaster.predict_quantiles(fh=fh, alpha=alphas)
        for alpha in alphas:
            np.testing.assert_allclose(
                q_pred[(y.name, alpha)].iloc[:3].to_numpy(),
                np.asarray(case["head_quantiles"][alpha], dtype=np.float32),
                rtol=1e-2,
                atol=1e-2,
                err_msg=f"{cid}: quantile {alpha} mismatch",
            )
