# TempoPFN (vendored)

Unofficial fork of TempoPFN inference code for use by
`sktime.forecasting.tempopfn.TempoPFNForecaster`.

## Original source

- Repository: https://github.com/automl/TempoPFN
- Pinned commit: `5969ec6ddbded5a8d2976d42504c1ae436a2f1b3`
- Weights: https://huggingface.co/AutoML-org/TempoPFN
- Authors: Vladyslav Moroshan, Julien Siems, Arber Zela, Timur Carstensen, Frank Hutter
- License: Apache 2.0 (code and weights)

## Why vendored

TempoPFN has no PyPI package. Upstream inference depends on
`flash-linear-attention` (Triton, CUDA, bfloat16), `transformers` and `gluonts`.
This fork keeps only the files needed to forecast.

## Changes from upstream

- flash-linear-attention ops replaced by pure PyTorch in `_fla.py`, so the
  model runs on CPU in float32.
- `transformers` dropped: `GatedDeltaProductConfig` is a plain class.
- `gluonts` dropped: the calendar helpers TempoPFN calls are vendored in
  `_gluonts_time_features.py` from `gluonts==0.16.2`. Holiday features are not
  supported (the released checkpoint has them off).
- Module-level `device` removed; tensors follow the input or the model.
- Unused branches removed: padding masks, KV cache, `fused_recurrent` mode,
  hybrid softmax attention.
- Checkpoint loaded with `torch.load(..., weights_only=True, mmap=True)`.
- Import-time `logging.basicConfig` removed.
- Upstream `SyntaxWarning` in `gated_deltaproduct.py` (a string called as a
  function) fixed.

## Usage

Used by `TempoPFNForecaster`. Do not import from this directory unless
maintaining the vendored code.
