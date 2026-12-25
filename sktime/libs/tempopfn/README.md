# TempoPFN (vendored)

Unofficial fork of TempoPFN inference code for use by
`sktime.forecasting.tempopfn.TempoPFNForecaster`.

## Original source

- Repository: https://github.com/automl/TempoPFN
- Pinned commit: `5969ec6ddbded5a8d2976d42504c1ae436a2f1b3`
- Weights: https://huggingface.co/AutoML-org/TempoPFN
  (verified revision: `f88ff0ab3231415e48e55c9dc9d4f636e7200ea5`)
- Authors: Vladyslav Moroshan, Julien Siems, Arber Zela, Timur Carstensen, Frank Hutter
- Licenses:
  - TempoPFN code and weights: Apache 2.0 (see `LICENSE` and `__init__.py`)
  - `_fla.py`: adapted from `fla-org/flash-linear-attention` (semantics pinned
    to `feb153a3d18d0c79f63b8cbdfe257a7f2fde814b`; `naive_chunk_gated_delta_rule`
    from `31b6474d72bad421e2edcdf4d02e6c9c7a15ee57`), MIT license
  - `_gluonts_time_features.py`: vendored from `gluonts==0.16.2`, Apache 2.0

## Why vendored

TempoPFN has no PyPI package. Upstream inference depends on
`flash-linear-attention` (Triton, CUDA, bfloat16), `transformers` and `gluonts`.
This fork keeps only the files needed to forecast.

## Changes from upstream

- flash-linear-attention ops replaced by pure PyTorch in `_fla.py`, so the
  model runs on CPU (and CUDA) in `float32`.
- `transformers` dropped: `GatedDeltaProductConfig` is a plain class.
- `gluonts` dropped: the calendar helpers TempoPFN calls are vendored in
  `_gluonts_time_features.py` from `gluonts==0.16.2`. Holiday features are not
  supported (the released checkpoint has them off).
- Module-level `device` removed; tensors follow the input or the model.
- Unused branches removed: padding masks, KV cache, `fused_recurrent` mode,
  hybrid softmax attention.
- Checkpoint loaded with `torch.load(..., weights_only=True, mmap=True)` and
  `strict=True` in `loading.py`, alongside `tiny_tempopfn()` for fast tests.
- Import-time `logging.basicConfig` removed.
- Upstream `SyntaxWarning` in `gated_deltaproduct.py` (a string called as a
  function) fixed.

## Upstream behaviour kept as is

These are visible in the vendored code, but changing them would move forecasts away
from upstream, or only affects options the released checkpoint does not use.

- Index features are divided by their maximum over the history or horizon range, so
  a forecast for the same step can change slightly with the largest step requested.
- Calendars that end after 2200, or that `validate_frequency_safety` rejects, are
  moved to a safe start date.
- `use_auto_seasonality` has no effect, since the model does not pass it any values.
- `MinMaxScaler` does not skip missing values. The checkpoint uses `custom_robust`.

## Numerical parity

Verified on an NVIDIA L4 GPU against unmodified `automl/TempoPFN@5969ec6`
running `flash-linear-attention@feb153a` (`triton==3.2.0`, `torch==2.6.0+cu124`)
in `bfloat16` across three reference cases (`airline_full`, `airline_truncated`,
`daily_with_nans`; 270 quantile outputs total):

- Vendored CPU `float32` vs upstream CUDA `bfloat16`: max relative difference
  `6.17e-3`, std `1.83e-3` (bounded by `bfloat16`'s 7-bit mantissa across 10
  state-woven layers).
- `TempoPFNForecaster(device="cpu")` vs direct `sktime.libs.tempopfn` calls:
  exact match (`0.0` difference).
- Pure-PyTorch chunked kernel vs step-by-step recurrence oracle is also tested
  in `tests/test_fla_ops.py`.

## Usage

Used by `TempoPFNForecaster`. Do not import from this directory unless
maintaining the vendored code.
