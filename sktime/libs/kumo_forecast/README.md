# `kumo_forecast` (Vendored Inference Subset of `NVIDIA/Kumo-TS`)

Private vendored inference subset of `NVIDIA/Kumo-TS` (`Kumo-Forecast/`)
maintained inside `sktime` for `KumoForecaster`, as no official PyPI package is
published.

- **Upstream repository:** https://github.com/NVIDIA/Kumo-TS
- **Pinned commit (`main`, `v1.0.1`):** `ad459475d1302fc8365e7117e39837a8ecb6a7e3`
- **Cherry-picked upstream fix (`dev`, PR `#99`):**
  `4e1ed4a2fd3dc5dc4a48659cbc6a9e7bb2a28339` (honor `input_mask` in `forecast()`
  and slide `current_mask` across autoregressive rollout steps)
- **Weights repository:** https://huggingface.co/nvidia/Kumo-Forecast
  (pinned revision `402caa11b7ff585141e912c6743026141f648892`)
- **License:** Apache-2.0 (see [LICENSE](LICENSE), which also preserves the MIT
  attribution for `MOMENT`-derived backbone layers)

## Changes From Upstream

1. **Inference-only forecasting subset:** Retained only the forecasting path of
   `BackboneModel` (`RevIN`, `Patching`, `PatchEmbedding`, `PositionalEmbedding`,
   `T5EncoderModel` encoder, `CrossChannelAttention`, `ForecastingHead`),
   standardization, checkpoint loading, and autoregressive rollout. Omitted
   training/fine-tuning loops, reconstruction/classification/embedding heads,
   DARR retrieval, the separate `kumo-forecast-1.2.0` missingness architecture,
   and NVExplain interpretability.
2. **Removed global side effects and device bugs:** Removed import-time
   `sys.modules` monkeypatching (`_register_submodules`), global RNG mutation
   (`control_randomness`), import-time CUDA/MPS probing, `nn.DataParallel`,
   default `gradient_checkpointing_enable()`, and the spurious
   `"Only reconstruction head is pre-trained"` warning.
3. **Removed temp-CSV I/O:** Replaced `tempfile.mkstemp` / `to_csv` /
   `pd.read_csv` with direct in-memory NumPy and PyTorch tensors.
4. **Removed CPU-breaking autocast:** Removed
   `torch.cuda.amp.autocast(enabled=torch.cuda.is_available())` (which fired
   even when running on `device="cpu"`). Inference runs in `float32` under
   `torch.no_grad()`.
5. **Eliminated redundant `AutonLab/MOMENT-1-large` download:** Built
   `T5EncoderModel` from the inline `MOMENT-1-large` `T5Config` dictionary
   instead of downloading 1.39 GB of `AutonLab/MOMENT-1-large` weights that
   were immediately overwritten 100% by Kumo's `.pt` checkpoint.
6. **Standard Hugging Face cache & safe checkpoint loading:** Replaced CWD
   `snapshot_download(..., local_dir=...)` with `hf_hub_download` supporting
   `revision` and `local_files_only`, loaded checkpoints via
   `torch.load(..., map_location="cpu", weights_only=True)` with `strict=True`,
   and inferred checkpoint-locked dimensions (`seq_len`, `forecast_horizon`,
   `patch_len`, `d_model`, `use_cross_channel`) directly from `state_dict`.
7. **Cherry-picked PR `#99` (`input_mask`) & short-series left-padding:**
   Passed the real `input_mask` into `patch_embedding` during `forecast()` and
   slid `current_mask` across autoregressive blocks. Series with
   `patch_len <= len(y) < seq_len` are left-padded with zeros and masked via
   `input_mask`, while `len(y) >= seq_len` remains bit-for-bit identical to
   `v1.0.1`.
8. **Hardcoded pretrained standardizer constants:** Replaced `joblib.load` of
   `standardizer.pkl` with the exact `float32` constants
   (`mean=-5.6712027`, `std=8.693313`, `eps=1e-8`), removing the `joblib`
   dependency and remote pickle surface.
9. **Stateless `RevIN`:** Dropped `ContextVar` / `WeakKeyDictionary` legacy
   statistics storage in favor of explicit `(mean, stdev)` return/pass-through.
10. **Soft-dependency isolation:** Added `_check_soft_dependencies` and
    `_safe_import` guards so importing `sktime.libs.kumo_forecast` succeeds
    without `torch`, `transformers`, or `huggingface_hub` installed.
