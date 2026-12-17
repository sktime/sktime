# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for PatchTSTFMForecaster."""

import copy
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from skbase.base import BaseObject
from skbase.utils.dependencies import _check_estimator_deps, _check_soft_dependencies

from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.patchtst_fm import PatchTSTFMForecaster
from sktime.tests.test_switch import run_test_for_class

pytestmark = pytest.mark.skipif(
    not _check_estimator_deps(PatchTSTFMForecaster, severity="none"),
    reason="skip if required soft dependencies for PatchTSTFMForecaster are missing",
)

# Tiny offline configurations matching r1 (transformer) and r2 (overlapping conformer)
_R1_OFFLINE_CFG = {
    "context_length": 64,
    "prediction_length": 8,
    "d_patch": 4,
    "d_model": 16,
    "n_head": 2,
    "n_layer": 1,
    "pretrain_mask_cont": 2,
    "block_type": "transformer",
}

_R2_OFFLINE_CFG = {
    "context_length": 64,
    "prediction_length": 8,
    "d_patch": 4,
    "patch_stride": 2,
    "patch_loss_windowing": "hamming",
    "d_model": 16,
    "n_head": 2,
    "n_layer": 2,
    "pretrain_mask_cont": 2,
    "block_type": "conformer",
    "conv_kernel_size": [5, 3],
    "prehead_norm": True,
    "qkv_bias": False,
}


def _make_series(n=40, columns=("y",), start=0, seed=0):
    """Create a deterministic RangeIndex DataFrame for offline tests."""
    idx = pd.RangeIndex(start, start + n)
    t = np.arange(n, dtype=float)
    data = {
        col: 10.0 + 2.0 * np.sin(2.0 * np.pi * t / 12.0 + 0.5 * i) + 0.05 * t
        for i, col in enumerate(columns)
    }
    if seed:
        rng = np.random.default_rng(seed)
        for col in columns:
            data[col] = data[col] + 0.1 * rng.normal(size=n)
    return pd.DataFrame(data, index=idx)


@pytest.mark.parametrize("cfg", [_R1_OFFLINE_CFG, _R2_OFFLINE_CFG])
def test_patchtst_fm_fit_predict_offline(cfg):
    """Fit and predict point forecasts offline for both r1 and r2 architectures."""
    y = _make_series(36, columns=("a", "b"))
    forecaster = PatchTSTFMForecaster(model_path=None, config=cfg, device="cpu")
    forecaster.fit(y, fh=[1, 2, 3, 4])
    y_pred = forecaster.predict()

    assert isinstance(y_pred, pd.DataFrame)
    assert list(y_pred.columns) == ["a", "b"]
    assert list(y_pred.index) == [36, 37, 38, 39]
    assert np.all(np.isfinite(y_pred.to_numpy()))


@pytest.mark.parametrize("cfg", [_R1_OFFLINE_CFG, _R2_OFFLINE_CFG])
def test_patchtst_fm_non_contiguous_fh_and_horizon_validation(cfg):
    """Non-contiguous fh returns exact requested indices and preserves step values."""
    y = _make_series(32)
    forecaster = PatchTSTFMForecaster(model_path=None, config=cfg, device="cpu")
    forecaster.fit(y)

    full = forecaster.predict(fh=[1, 2, 3, 4, 5])
    sparse = forecaster.predict(fh=[2, 5])
    assert list(sparse.index) == [33, 36]
    pd.testing.assert_frame_equal(sparse, full.iloc[[1, 4]])

    # Exceeding model context budget minus internal minimum buffer raises ValueError.
    too_long = ForecastingHorizon([cfg["context_length"]], is_relative=True)
    with pytest.raises(ValueError, match="context_length"):
        forecaster.predict(fh=too_long)


def test_patchtst_fm_param_validation():
    """Invalid context_length or conflicting model_path+config raise ValueError."""
    y = _make_series(24)

    for bad_ctx in (0, -4, True, 3.5):
        f = PatchTSTFMForecaster(
            model_path=None,
            config=_R1_OFFLINE_CFG,
            context_length=bad_ctx,
            device="cpu",
        )
        with pytest.raises(ValueError, match="context_length"):
            f.fit(y, fh=1)

    f_conflict = PatchTSTFMForecaster(
        model_path="ibm-granite/granite-timeseries-patchtst-fm-r2",
        config=_R1_OFFLINE_CFG,
        device="cpu",
    )
    with pytest.raises(ValueError, match="config"):
        f_conflict.fit(y, fh=1)


def test_patchtst_fm_quantiles_and_proba_consistency():
    """Native quantiles, extrapolated tails, intervals, and HistogramQPD agree."""
    if not _check_soft_dependencies("skpro", severity="none"):
        pytest.skip("skpro is required for predict_proba checks")

    from skpro.distributions import HistogramQPD

    y = _make_series(32, columns=("y1", "y2"))
    forecaster = PatchTSTFMForecaster(
        model_path=None, config=_R2_OFFLINE_CFG, device="cpu"
    )
    forecaster.fit(y, fh=[1, 2, 3])

    alphas = [0.005, 0.01, 0.25, 0.5, 0.75, 0.99, 0.995]
    q_df = forecaster.predict_quantiles(alpha=alphas)

    assert isinstance(q_df.columns, pd.MultiIndex)
    for col in ("y1", "y2"):
        vals = q_df[col].to_numpy()
        # Monotonic across quantiles and clamped at outer grid bounds (0.01, 0.99)
        assert np.all(np.diff(vals, axis=1) >= -1e-6)
        np.testing.assert_allclose(q_df[(col, 0.005)], q_df[(col, 0.01)])
        np.testing.assert_allclose(q_df[(col, 0.995)], q_df[(col, 0.99)])

    intervals = forecaster.predict_interval(coverage=0.8)
    assert intervals.shape == (3, 4)

    dist = forecaster.predict_proba()
    assert isinstance(dist, HistogramQPD)
    dist_quantiles = dist.quantile([0.1, 0.5, 0.9])
    expected_q = forecaster.predict_quantiles(alpha=[0.1, 0.5, 0.9])
    np.testing.assert_allclose(
        dist_quantiles.to_numpy(), expected_q.to_numpy(), rtol=1e-5
    )

    # predict() integrates the 99 quantiles identically to HistogramQPD(tails="mass")
    np.testing.assert_allclose(
        forecaster.predict().to_numpy(), dist.mean().to_numpy(), rtol=1e-5, atol=1e-5
    )
    var_df = forecaster.predict_var()
    assert np.all(np.isfinite(var_df.to_numpy()))
    assert np.all(var_df.to_numpy() >= 0.0)


def test_patchtst_fm_missing_observations_and_channel_independence():
    """Mixed-channel NaNs yield finite forecasts and isolate each channel."""
    y = _make_series(40, columns=("a", "b"))
    y_mix = y.copy()
    y_mix.iloc[[5, 18, 29], 0] = np.nan

    forecaster = PatchTSTFMForecaster(
        model_path=None, config=_R2_OFFLINE_CFG, device="cpu"
    )
    forecaster.fit(y_mix, fh=[1, 2, 3, 4])
    pred_mix = forecaster.predict()
    quantiles = forecaster.predict_quantiles(alpha=[0.1, 0.5, 0.9])

    assert np.all(np.isfinite(pred_mix.to_numpy()))
    assert np.all(np.isfinite(quantiles.to_numpy()))

    # NaNs in channel "a" must not affect channel "b" (channel-independent)
    forecaster.fit(y[["b"]], fh=[1, 2, 3, 4])
    pred_b_only = forecaster.predict()
    np.testing.assert_allclose(
        pred_mix["b"].to_numpy(), pred_b_only["b"].to_numpy(), rtol=1e-6, atol=1e-6
    )


def test_patchtst_fm_short_constant_and_long_context_truncation():
    """Short/constant histories and context > model budget - fl behave cleanly."""
    y_short = pd.Series([5.0], index=pd.RangeIndex(1))
    f = PatchTSTFMForecaster(model_path=None, config=_R1_OFFLINE_CFG, device="cpu")
    f.fit(y_short, fh=[1, 2, 3])
    assert np.all(np.isfinite(f.predict().to_numpy()))

    y_const = pd.Series(np.full(24, 7.0), index=pd.RangeIndex(24))
    f.fit(y_const, fh=[1, 2, 3])
    assert np.all(np.isfinite(f.predict().to_numpy()))

    # For _R1_OFFLINE_CFG, context_length=64, fl=max(4, 4*2)=8 -> max history=56.
    y_long = _make_series(80)
    f.fit(y_long, fh=[1, 2, 3, 4])
    pred_long = f.predict()
    f.fit(y_long.iloc[-56:], fh=[1, 2, 3, 4])
    pd.testing.assert_frame_equal(pred_long, f.predict())

    # In-sample fh is rejected via BaseForecaster with capability:insample=False.
    with pytest.raises(NotImplementedError):
        f.predict(fh=[0])


def test_patchtst_fm_context_truncation_and_update():
    """Capability tag, overlapping updates via update_data, and cache preservation."""
    assert PatchTSTFMForecaster.get_class_tag("capability:update") is True

    y_full = _make_series(50)
    y_init = y_full.iloc[:35]
    y_new = y_full.iloc[30:]  # overlaps rows 30..34 and extends through 49

    f1 = PatchTSTFMForecaster(
        model_path=None,
        config=_R1_OFFLINE_CFG,
        context_length=20,
        device="cpu",
    )
    f1.fit(y_init, fh=[1, 2, 3])
    assert len(f1._context_y) == 20
    cached_ref = f1._cached_model

    f1.update(y_new)
    assert f1._cached_model is cached_ref
    assert len(f1._context_y) == 20
    pd.testing.assert_frame_equal(f1._context_y, y_full.iloc[-20:])

    # Fitting directly on full series matches update path when context_length=20
    f2 = f1.clone()
    f2.fit(y_full, fh=[1, 2, 3])
    pd.testing.assert_frame_equal(f1.predict(), f2.predict())


def test_patchtst_fm_clone_pickle_deepcopy_and_set_params_refit():
    """Cloning, get/set_params refit invalidation, pickling, and deepcopy work."""
    y = _make_series(32)
    forecaster = PatchTSTFMForecaster(
        model_path=None,
        config=_R1_OFFLINE_CFG,
        context_length=24,
        device="cpu",
    )
    assert BaseObject.get_params(forecaster)["context_length"] == 24
    forecaster.set_params(context_length=28)
    assert forecaster.get_params()["context_length"] == 28

    cloned = forecaster.clone()
    assert cloned.get_params() == forecaster.get_params()

    forecaster.fit(y, fh=[1, 2, 3])
    cached_r1 = forecaster._cached_model
    pred_orig = forecaster.predict()

    # Changing config via set_params and re-fitting must load the new cached model
    forecaster.set_params(config=_R2_OFFLINE_CFG)
    forecaster.fit(y, fh=[1, 2, 3])
    assert forecaster._cached_model is not cached_r1

    # Revert to r1 config to reuse cached_r1 and verify deepcopy/pickle
    forecaster.set_params(config=_R1_OFFLINE_CFG)
    forecaster.fit(y, fh=[1, 2, 3])
    assert forecaster._cached_model is cached_r1

    deep = copy.deepcopy(forecaster)
    assert deep._cached_model is None
    pred_deep = deep.predict()
    pd.testing.assert_frame_equal(pred_orig, pred_deep)
    assert deep._cached_model is forecaster._cached_model

    unpickled = pickle.loads(pickle.dumps(forecaster))
    assert unpickled._cached_model is None
    pred_pickle = unpickled.predict()
    pd.testing.assert_frame_equal(pred_orig, pred_pickle)
    assert unpickled._cached_model is forecaster._cached_model


def test_patchtst_fm_local_files_only_uncached_raises():
    """local_files_only=True rejects missing local checkpoint paths."""
    y = _make_series(24)
    f = PatchTSTFMForecaster(
        model_path="nonexistent/local/patchtst-fm-path",
        local_files_only=True,
        device="cpu",
    )
    with pytest.raises(OSError):
        f.fit(y, fh=1)


def test_patchtst_fm_pickle_random_init_fresh_process(tmp_path):
    """model_path=None preserves weights and predictions across fresh processes."""
    y = _make_series(36, columns=("a", "b"))
    forecaster = PatchTSTFMForecaster(
        model_path=None, config=_R2_OFFLINE_CFG, device="cpu"
    )
    forecaster.fit(y, fh=[1, 2, 3, 4])

    pred_orig = forecaster.predict()
    q_orig = forecaster.predict_quantiles(alpha=[0.1, 0.5, 0.9])

    pkl_path = tmp_path / "random_init_forecaster.pkl"
    pred_path = tmp_path / "pred_orig.pkl"
    q_path = tmp_path / "q_orig.pkl"
    pkl_path.write_bytes(pickle.dumps(forecaster))
    pred_path.write_bytes(pickle.dumps(pred_orig))
    q_path.write_bytes(pickle.dumps(q_orig))

    cfg_path = tmp_path / "cfg.pkl"
    y_path = tmp_path / "y.pkl"
    cfg_path.write_bytes(pickle.dumps(_R2_OFFLINE_CFG))
    y_path.write_bytes(pickle.dumps(y))

    script = f"""
import pickle
from pathlib import Path
import pandas as pd
from sktime.forecasting.patchtst_fm import PatchTSTFMForecaster

cfg = pickle.loads(Path({str(cfg_path)!r}).read_bytes())
y = pickle.loads(Path({str(y_path)!r}).read_bytes())

# Pre-populate the fresh process _multiton cache with unrelated random weights
# under the same config to confirm restoration does not collide with it.
other = PatchTSTFMForecaster(model_path=None, config=cfg, device="cpu")
other.fit(y, fh=[1, 2, 3, 4])
_ = other.predict()

raw = Path({str(pkl_path)!r}).read_bytes()
restored = pickle.loads(raw)
assert restored._cached_model is None
assert restored._serialized_state_dict is not None

# Verify chained pickling without calling predict() retains serialized weights
repickled = pickle.loads(pickle.dumps(restored))
assert repickled._cached_model is None
assert repickled._serialized_state_dict is not None

pred_restored = restored.predict()
q_restored = restored.predict_quantiles(alpha=[0.1, 0.5, 0.9])
assert restored._cached_model is not None
assert restored._cached_model is not other._cached_model

pred_repickled = repickled.predict()
pred_orig = pickle.loads(Path({str(pred_path)!r}).read_bytes())
q_orig = pickle.loads(Path({str(q_path)!r}).read_bytes())

pd.testing.assert_frame_equal(pred_restored, pred_orig)
pd.testing.assert_frame_equal(q_restored, q_orig)
pd.testing.assert_frame_equal(pred_repickled, pred_orig)
"""

    subprocess.run([sys.executable, "-c", script], check=True)  # noqa: S603


def test_patchtst_fm_pretrained_pickle_lazy_reload(tmp_path):
    """Pretrained checkpoints omit serialized weights and reload lazily."""
    from tsfm_public import PatchTSTFMConfig, PatchTSTFMForPrediction

    ckpt_dir = tmp_path / "local_patchtst_fm"
    cfg = PatchTSTFMConfig(**_R1_OFFLINE_CFG)
    PatchTSTFMForPrediction(cfg).save_pretrained(ckpt_dir)

    y = _make_series(32)
    forecaster = PatchTSTFMForecaster(
        model_path=str(ckpt_dir), local_files_only=True, device="cpu"
    )
    forecaster.fit(y, fh=[1, 2, 3])
    pred_orig = forecaster.predict()

    state = forecaster.__getstate__()
    assert state["_cached_model"] is None
    assert state["_serialized_state_dict"] is None

    pkl_path = tmp_path / "pretrained_forecaster.pkl"
    pred_path = tmp_path / "pred_orig.pkl"
    pkl_path.write_bytes(pickle.dumps(forecaster))
    pred_path.write_bytes(pickle.dumps(pred_orig))

    script = f"""
import pickle
from pathlib import Path
import pandas as pd

restored = pickle.loads(Path({str(pkl_path)!r}).read_bytes())
assert restored._cached_model is None
assert restored._serialized_state_dict is None

pred_restored = restored.predict()
assert restored._cached_model is not None

pred_orig = pickle.loads(Path({str(pred_path)!r}).read_bytes())
pd.testing.assert_frame_equal(pred_restored, pred_orig)
"""

    subprocess.run([sys.executable, "-c", script], check=True)  # noqa: S603


# ---------------------------------------------------------------------------
# Golden-output regression tests against upstream granite-tsfm checkpoints.
#
# Generated without sktime on Python 3.12.10, torch 2.11.0+cpu,
# transformers 5.27.0, granite-tsfm 0.3.12 (float32 CPU) from:
#   - r1: ibm-granite/granite-timeseries-patchtst-fm-r1
#         @ 151f9c6d576281b95c2ff784d0863bd3f12c80f1
#   - r2: ibm-granite/granite-timeseries-patchtst-fm-r2
#         @ b125275f9204d37cbb81fe47b9cf5e08a521e829
# ---------------------------------------------------------------------------
_GOLDEN_CASES = [
    (
        "ibm-granite/granite-timeseries-patchtst-fm-r1",
        "151f9c6d576281b95c2ff784d0863bd3f12c80f1",
        [
            14.143891334533691,
            13.861125946044922,
            14.303606986999512,
            15.299756050109863,
            16.647869110107422,
            17.880775451660156,
            18.796066284179688,
            19.153583526611328,
        ],
        [
            [
                14.057518005371094,
                13.772473335266113,
                14.214104652404785,
                15.197704315185547,
                16.524250030517578,
                17.7705020904541,
                18.655216217041016,
                19.003854751586914,
            ],
            [
                14.147115707397461,
                13.86477279663086,
                14.302021026611328,
                15.303455352783203,
                16.659404754638672,
                17.88178825378418,
                18.799301147460938,
                19.16195297241211,
            ],
            [
                14.231537818908691,
                13.94776725769043,
                14.390362739562988,
                15.388983726501465,
                16.760629653930664,
                17.991455078125,
                18.922992706298828,
                19.280242919921875,
            ],
        ],
        [
            14.031190872192383,
            13.772904396057129,
            14.224254608154297,
            15.238240242004395,
            16.538082122802734,
            17.868314743041992,
            18.786724090576172,
            18.99574851989746,
        ],
    ),
    (
        "ibm-granite/granite-timeseries-patchtst-fm-r2",
        "b125275f9204d37cbb81fe47b9cf5e08a521e829",
        [
            14.205409049987793,
            13.92992877960205,
            14.300004005432129,
            15.281536102294922,
            16.63724136352539,
            17.9667911529541,
            18.93376350402832,
            19.312618255615234,
        ],
        [
            [
                14.154279708862305,
                13.872404098510742,
                14.24389362335205,
                15.220342636108398,
                16.573036193847656,
                17.899269104003906,
                18.864013671875,
                19.23794937133789,
            ],
            [
                14.206916809082031,
                13.930906295776367,
                14.300618171691895,
                15.283117294311523,
                16.638233184814453,
                17.969493865966797,
                18.934326171875,
                19.31377601623535,
            ],
            [
                14.254785537719727,
                13.9822998046875,
                14.356372833251953,
                15.341001510620117,
                16.70342254638672,
                18.037797927856445,
                19.007408142089844,
                19.391056060791016,
            ],
        ],
        [
            14.221426963806152,
            13.96158218383789,
            14.324477195739746,
            15.290419578552246,
            16.640501022338867,
            17.977983474731445,
            18.955886840820312,
            19.33333396911621,
        ],
    ),
]


@pytest.mark.skipif(
    not run_test_for_class(PatchTSTFMForecaster),
    reason="run test only if softdeps are present and test_switch is enabled",
)
@pytest.mark.parametrize(
    "model_path,revision,expected_pt,expected_qs,expected_pt_nan",
    _GOLDEN_CASES,
    ids=["r1", "r2"],
)
def test_patchtst_fm_golden_upstream_parity(
    model_path, revision, expected_pt, expected_qs, expected_pt_nan
):
    """Point, quantile, and NaN-masked forecasts match upstream PatchTST-FM r1/r2."""
    t = np.arange(128, dtype=np.float32)
    series = 10.0 + 2.5 * np.sin(2.0 * np.pi * t / 12.0) + 0.05 * t
    y = pd.Series(series, index=pd.RangeIndex(128), name="target")

    y_nan = y.copy()
    y_nan.iloc[[15, 42, 99]] = np.nan

    fh = list(range(1, 9))
    forecaster = PatchTSTFMForecaster(
        model_path=model_path, revision=revision, device="cpu"
    )

    forecaster.fit(y, fh=fh)
    pt_pred = forecaster.predict()
    np.testing.assert_allclose(pt_pred.to_numpy(), expected_pt, rtol=1e-5, atol=1e-4)

    q_pred = forecaster.predict_quantiles(alpha=[0.1, 0.5, 0.9])
    for col_idx, alpha in enumerate((0.1, 0.5, 0.9)):
        np.testing.assert_allclose(
            q_pred[("target", alpha)].to_numpy(),
            expected_qs[col_idx],
            rtol=1e-5,
            atol=1e-4,
        )

    forecaster.fit(y_nan, fh=fh)
    pt_nan_pred = forecaster.predict()
    np.testing.assert_allclose(
        pt_nan_pred.to_numpy(), expected_pt_nan, rtol=1e-5, atol=1e-4
    )
