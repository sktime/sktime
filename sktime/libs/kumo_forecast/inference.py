# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by sktime developers for pure in-memory inference and safe loading.
"""Checkpoint loading, standardization, and autoregressive inference for Kumo."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from skbase.utils.dependencies import _safe_import

from sktime.libs.kumo_forecast.backbone import BackboneModel

torch = _safe_import("torch")

__all__ = [
    "CHECKPOINT_BASE",
    "CHECKPOINT_CROSS_CHANNEL",
    "DEFAULT_REPO_ID",
    "DEFAULT_STANDARDIZER_EPS",
    "DEFAULT_STANDARDIZER_MEAN",
    "DEFAULT_STANDARDIZER_STD",
    "Standardizer",
    "autoregressive_forecast",
    "forecast_series",
    "infer_config_from_state_dict",
    "load_model",
    "resolve_checkpoint_path",
]

DEFAULT_REPO_ID = "nvidia/Kumo-Forecast"
CHECKPOINT_CROSS_CHANNEL = "run8_best_model_cr.pt"
CHECKPOINT_BASE = "moment_head_512_6hr.pt"

# Exact float32 constants from nvidia/Kumo-Forecast/standardizer.pkl.
DEFAULT_STANDARDIZER_MEAN = -5.6712027
DEFAULT_STANDARDIZER_STD = 8.693313
DEFAULT_STANDARDIZER_EPS = 1e-8


@dataclass(frozen=True)
class Standardizer:
    """Global affine standardizer applied outside RevIN."""

    mean: np.ndarray
    std: np.ndarray
    eps: float = DEFAULT_STANDARDIZER_EPS

    @classmethod
    def default(cls) -> Standardizer:
        """Return the pretrained ``nvidia/Kumo-Forecast`` scalar standardizer."""
        return cls(
            mean=np.array([DEFAULT_STANDARDIZER_MEAN], dtype=np.float32),
            std=np.array([DEFAULT_STANDARDIZER_STD], dtype=np.float32),
            eps=DEFAULT_STANDARDIZER_EPS,
        )

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Standardize ``x`` in float32."""
        arr = np.asarray(x, dtype=np.float32)
        scale = np.asarray(self.std, dtype=np.float32) + np.float32(self.eps)
        return (arr - np.asarray(self.mean, dtype=np.float32)) / scale

    def inverse(self, x: np.ndarray) -> np.ndarray:
        """Invert standardization on ``x`` in float32."""
        arr = np.asarray(x, dtype=np.float32)
        scale = np.asarray(self.std, dtype=np.float32) + np.float32(self.eps)
        return arr * scale + np.asarray(self.mean, dtype=np.float32)


def infer_config_from_state_dict(
    state_dict: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Infer checkpoint-locked backbone dimensions from a Kumo ``state_dict``."""
    head_key = "head.linear.weight"
    embed_key = "patch_embedding.value_embedding.weight"
    if head_key not in state_dict or embed_key not in state_dict:
        raise ValueError(
            "Checkpoint state_dict is missing required Kumo keys "
            f"({head_key!r}, {embed_key!r})."
        )

    forecast_horizon, head_nf = state_dict[head_key].shape
    d_model, patch_len = state_dict[embed_key].shape
    if head_nf % d_model != 0:
        raise ValueError(
            f"Incompatible head input dimension ({head_nf}) for d_model ({d_model})."
        )
    num_patches = head_nf // d_model
    seq_len = num_patches * patch_len

    inferred: dict[str, Any] = dict(config) if config else {}
    inferred.update(
        {
            "forecast_horizon": int(forecast_horizon),
            "d_model": int(d_model),
            "patch_len": int(patch_len),
            "patch_stride_len": int(patch_len),
            "seq_len": int(seq_len),
            "use_cross_channel": any("cross_channel" in k for k in state_dict),
            "add_positional_embedding": (
                "patch_embedding.position_embedding.pe" in state_dict
            ),
            "value_embedding_bias": (
                "patch_embedding.value_embedding.bias" in state_dict
            ),
            "revin_affine": "normalizer.affine_weight" in state_dict,
        }
    )
    if inferred.get("t5_config"):
        inferred["t5_config"] = {**inferred["t5_config"], "d_model": int(d_model)}
    return inferred


def resolve_checkpoint_path(
    model_path: str | Path,
    ckpt: str = CHECKPOINT_CROSS_CHANNEL,
    revision: str | None = None,
    local_files_only: bool = False,
) -> Path:
    """Resolve a local file, local directory, or Hugging Face Hub checkpoint."""
    path = Path(model_path).expanduser()
    if path.is_file():
        return path
    if path.is_dir():
        ckpt_path = path / ckpt
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint {ckpt!r} not found inside local directory {str(path)!r}."
            )
        return ckpt_path

    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(
        repo_id=str(model_path),
        filename=ckpt,
        revision=revision,
        local_files_only=local_files_only,
    )
    return Path(downloaded)


def load_model(
    model_path: str | Path | None = DEFAULT_REPO_ID,
    ckpt: str = CHECKPOINT_CROSS_CHANNEL,
    device: str | torch.device = "cpu",
    revision: str | None = None,
    local_files_only: bool = False,
    config: dict[str, Any] | None = None,
) -> BackboneModel:
    """Build a :class:`BackboneModel` and optionally load pretrained weights.

    When ``model_path`` is ``None``, returns a randomly initialized model built
    from ``config`` (useful for fast local testing without downloads).
    """
    if model_path is None:
        model = BackboneModel(config=config)
        return model.to(device).eval()

    ckpt_path = resolve_checkpoint_path(
        model_path=model_path,
        ckpt=ckpt,
        revision=revision,
        local_files_only=local_files_only,
    )
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    inferred_config = infer_config_from_state_dict(state_dict, config=config)
    model = BackboneModel(config=inferred_config)
    # Swap loaded tensors in-place and drop state_dict to reduce peak load RAM.
    model.load_state_dict(state_dict, strict=True, assign=True)
    del state_dict
    return model.to(device).eval()


def autoregressive_forecast(
    model: BackboneModel,
    x_enc: torch.Tensor,
    input_mask: torch.Tensor,
    target_horizon: int,
) -> np.ndarray:
    """Run direct or block-autoregressive rollout in standardized space.

    Parameters
    ----------
    model : BackboneModel
        Loaded forecasting backbone in eval mode.
    x_enc : torch.Tensor
        Input tensor of shape ``[B, C, seq_len]`` in float32.
    input_mask : torch.Tensor
        Validity mask of shape ``[B, seq_len]`` (1 = observed, 0 = padded).
    target_horizon : int
        Number of future steps to forecast.

    Returns
    -------
    predictions : np.ndarray
        Float32 array of shape ``[B, C, target_horizon]``.
    """
    if target_horizon < 1:
        raise ValueError(f"target_horizon must be >= 1, got {target_horizon}.")

    batch_size, _, seq_len = x_enc.shape
    model_horizon = model.model_horizon

    with torch.no_grad():
        if target_horizon <= model_horizon:
            preds = model.forecast(x_enc=x_enc, input_mask=input_mask)
            return preds[:, :, :target_horizon].detach().cpu().numpy()

        num_iterations = int(math.ceil(target_horizon / model_horizon))
        all_predictions = []
        current_input = x_enc.clone()
        current_mask = input_mask.clone()
        remaining = target_horizon

        for _ in range(num_iterations):
            iteration_preds = model.forecast(
                x_enc=current_input, input_mask=current_mask
            ).detach()
            steps_to_use = min(model_horizon, remaining)
            all_predictions.append(iteration_preds[:, :, :steps_to_use])
            remaining -= steps_to_use

            if remaining > 0:
                extended = torch.cat([current_input, iteration_preds], dim=2)
                current_input = extended[:, :, -seq_len:]
                # Slide validity mask with the window (upstream PR #99):
                # unobserved leading rows stay masked while new predictions are valid.
                new_valid = torch.ones(
                    (batch_size, model_horizon),
                    dtype=current_mask.dtype,
                    device=current_mask.device,
                )
                current_mask = torch.cat([current_mask, new_valid], dim=1)[:, -seq_len:]

        return torch.cat(all_predictions, dim=2).cpu().numpy()


def forecast_series(
    model: BackboneModel,
    values: np.ndarray,
    horizon: int,
    standardizer: Standardizer | None = None,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Forecast a 2D series ``[T, C]`` for ``horizon`` future steps.

    If ``patch_len <= T < seq_len``, the series is left-padded with zeros and
    masked via ``input_mask`` so padded positions do not contribute to RevIN
    statistics, patch embeddings, or encoder attention.
    """
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array [T, C], got shape {arr.shape}.")

    n_steps, n_channels = arr.shape
    seq_len = model.seq_len
    patch_len = model.patch_len
    if n_steps < patch_len:
        raise ValueError(
            f"Input series has {n_steps} timepoints, but Kumo requires at least "
            f"patch_len={patch_len} observations."
        )

    observed = arr[-seq_len:]
    if standardizer is not None:
        observed = standardizer.transform(observed)

    obs_len = observed.shape[0]
    if obs_len < seq_len:
        pad_len = seq_len - obs_len
        window = np.zeros((seq_len, n_channels), dtype=np.float32)
        window[pad_len:] = observed
        mask_np = np.zeros((seq_len,), dtype=np.int64)
        mask_np[pad_len:] = 1
    else:
        window = observed
        mask_np = np.ones((seq_len,), dtype=np.int64)

    # [T, C] -> [1, C, seq_len]
    x_enc = (
        torch.from_numpy(np.ascontiguousarray(window.T))
        .unsqueeze(0)
        .to(device=device, dtype=torch.float32)
    )
    input_mask = torch.from_numpy(mask_np).unsqueeze(0).to(device=device)

    preds_bch = autoregressive_forecast(
        model=model,
        x_enc=x_enc,
        input_mask=input_mask,
        target_horizon=horizon,
    )
    preds_hc = preds_bch[0].T
    if standardizer is not None:
        preds_hc = standardizer.inverse(preds_hc)
    return preds_hc
