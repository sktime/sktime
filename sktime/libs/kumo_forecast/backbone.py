# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by sktime developers for minimal inference-only vendoring.
"""Inference-only forecasting backbone for NVIDIA Kumo Forecast.

Adapted from ``NVIDIA/Kumo-TS`` (``Kumo-Forecast/backbone.py`` at commit
``ad459475d1302fc8365e7117e39837a8ecb6a7e3``) with the ``input_mask`` fix from
upstream PR #99 (``4e1ed4a2fd3dc5dc4a48659cbc6a9e7bb2a28339``).
"""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

from skbase.utils.dependencies import _safe_import

torch = _safe_import("torch")
nn = _safe_import("torch.nn")
T5Config = _safe_import("transformers.T5Config")
T5EncoderModel = _safe_import("transformers.T5EncoderModel")

__all__ = [
    "DEFAULT_BACKBONE_CONFIG",
    "DEFAULT_T5_CONFIG",
    "BackboneModel",
    "CrossChannelAttention",
    "ForecastingHead",
    "PatchEmbedding",
    "Patching",
    "PositionalEmbedding",
    "RevIN",
    "convert_seq_to_patch_view",
]

# Inline T5Config matching AutonLab/MOMENT-1-large/config.json so checkpoints
# load without downloading the redundant 1.39 GB MOMENT-1-large weights.
DEFAULT_T5_CONFIG: dict[str, Any] = {
    "architectures": ["T5ForConditionalGeneration"],
    "d_ff": 2816,
    "d_kv": 64,
    "d_model": 1024,
    "decoder_start_token_id": 0,
    "dropout_rate": 0.1,
    "eos_token_id": 1,
    "feed_forward_proj": "gated-gelu",
    "initializer_factor": 1.0,
    "is_encoder_decoder": True,
    "layer_norm_epsilon": 1e-06,
    "model_type": "t5",
    "n_positions": 512,
    "num_decoder_layers": 24,
    "num_heads": 16,
    "num_layers": 24,
    "output_past": True,
    "pad_token_id": 0,
    "relative_attention_max_distance": 128,
    "relative_attention_num_buckets": 32,
    "tie_word_embeddings": False,
    "use_cache": True,
    "vocab_size": 32128,
}

DEFAULT_BACKBONE_CONFIG: dict[str, Any] = {
    "seq_len": 512,
    "patch_len": 8,
    "patch_stride_len": 8,
    "d_model": 1024,
    "forecast_horizon": 72,
    "use_cross_channel": True,
    "cross_channel_heads": 8,
    "cross_channel_dropout": 0.1,
    "patch_dropout": 0.1,
    "head_dropout": 0.1,
    "add_positional_embedding": True,
    "value_embedding_bias": False,
    "revin_affine": False,
    "orth_gain": 1.41,
    "t5_config": DEFAULT_T5_CONFIG,
}


def convert_seq_to_patch_view(
    mask: torch.Tensor,
    patch_len: int = 8,
    stride: int | None = None,
) -> torch.Tensor:
    """Convert a sequence-level validity mask ``[B, L]`` to patch view ``[B, P]``."""
    stride = patch_len if stride is None else stride
    unfolded = mask.unfold(dimension=-1, size=patch_len, step=stride)
    return (unfolded.sum(dim=-1) == patch_len).long()


def _nanvar(
    tensor: torch.Tensor, dim: int | None = None, keepdim: bool = False
) -> torch.Tensor:
    """Compute NaN-ignoring variance along ``dim``."""
    tensor_mean = tensor.nanmean(dim=dim, keepdim=True)
    return (tensor - tensor_mean).square().nanmean(dim=dim, keepdim=keepdim)


def _nanstd(
    tensor: torch.Tensor, dim: int | None = None, keepdim: bool = False
) -> torch.Tensor:
    """Compute NaN-ignoring standard deviation along ``dim``."""
    return _nanvar(tensor, dim=dim, keepdim=keepdim).sqrt()


class RevIN(nn.Module):
    """Stateless reversible instance normalization for inference."""

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        affine: bool = False,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(1, self.num_features, 1))
            self.affine_bias = nn.Parameter(torch.zeros(1, self.num_features, 1))

    def _get_statistics(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if mask is None:
            mask = torch.ones((x.shape[0], x.shape[-1]), device=x.device)
        n_channels = x.shape[1]
        mask_bool = mask.to(device=x.device).unsqueeze(1).expand(-1, n_channels, -1)
        masked_x = torch.where(mask_bool.bool(), x, torch.nan)
        mean = torch.nanmean(masked_x, dim=-1, keepdim=True).detach()
        stdev = _nanstd(masked_x, dim=-1, keepdim=True).detach() + self.eps
        return mean, stdev

    def normalize(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Normalize ``x`` using masked per-series statistics and return stats."""
        mean, stdev = self._get_statistics(x, mask=mask)
        normalized = (x - mean) / stdev
        if self.affine:
            normalized = normalized * self.affine_weight + self.affine_bias
        return normalized, (mean, stdev)

    def denormalize(
        self,
        x: torch.Tensor,
        statistics: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Invert normalization using ``statistics`` returned by ``normalize``."""
        mean, stdev = statistics
        if self.affine:
            x = x - self.affine_bias
            x = x / (self.affine_weight + self.eps * self.eps)
        return x * stdev + mean


class PositionalEmbedding(nn.Module):
    """Fixed sinusoidal positional embedding buffer."""

    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (
            torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)
        ).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return positional encodings matching ``x.size(2)`` patches."""
        return self.pe[:, : x.size(2)]


class PatchEmbedding(nn.Module):
    """Linear patch projection with mask token and optional sinusoidal positions."""

    def __init__(
        self,
        d_model: int = 1024,
        seq_len: int = 512,
        patch_len: int = 8,
        stride: int = 8,
        patch_dropout: float = 0.1,
        add_positional_embedding: bool = True,
        value_embedding_bias: bool = False,
        orth_gain: float | None = 1.41,
    ) -> None:
        super().__init__()
        self.patch_len = patch_len
        self.seq_len = seq_len
        self.stride = stride
        self.d_model = d_model
        self.add_positional_embedding = add_positional_embedding
        self.value_embedding = nn.Linear(patch_len, d_model, bias=value_embedding_bias)
        self.mask_embedding = nn.Parameter(torch.zeros(d_model))
        if orth_gain is not None:
            nn.init.orthogonal_(self.value_embedding.weight, gain=orth_gain)
            if value_embedding_bias:
                self.value_embedding.bias.data.zero_()
        if self.add_positional_embedding:
            self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(patch_dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Embed patched tensor ``[B, C, P, patch_len]`` with sequence ``mask``."""
        patch_mask = convert_seq_to_patch_view(
            mask, patch_len=self.patch_len, stride=self.stride
        ).unsqueeze(-1)
        n_channels = x.shape[1]
        patch_mask = (
            patch_mask.repeat_interleave(self.d_model, dim=-1)
            .unsqueeze(1)
            .repeat(1, n_channels, 1, 1)
        )
        x = patch_mask * self.value_embedding(x) + (1 - patch_mask) * (
            self.mask_embedding
        )
        if self.add_positional_embedding:
            x = x + self.position_embedding(x)
        return self.dropout(x)


class Patching(nn.Module):
    """Unfold time dimension into fixed-length patches."""

    def __init__(self, patch_len: int, stride: int) -> None:
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Unfold ``[B, C, L]`` into ``[B, C, P, patch_len]``."""
        return x.unfold(dimension=-1, size=self.patch_len, step=self.stride)


class CrossChannelAttention(nn.Module):
    """Multi-head self-attention across channels at each patch position."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply cross-channel attention to ``[B, C, P, D]``."""
        batch_size, n_channels, n_patches, d_model = x.shape
        x_r = x.permute(0, 2, 1, 3).reshape(batch_size * n_patches, n_channels, d_model)
        attn_out, _ = self.attn(x_r, x_r, x_r)
        x_r = self.norm(x_r + self.dropout(attn_out))
        return x_r.reshape(batch_size, n_patches, n_channels, d_model).permute(
            0, 2, 1, 3
        )


class ForecastingHead(nn.Module):
    """Linear forecasting head mapping flattened patch embeddings to horizon."""

    def __init__(
        self,
        head_nf: int = 1024 * 64,
        forecast_horizon: int = 72,
        head_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.dropout = nn.Dropout(head_dropout)
        self.linear = nn.Linear(head_nf, forecast_horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project ``[B, C, P, D]`` encoder outputs to ``[B, C, H]``."""
        x = self.flatten(x)
        x = self.linear(x)
        return self.dropout(x)


def _merge_backbone_config(config: dict[str, Any] | None) -> dict[str, Any]:
    """Merge user overrides onto ``DEFAULT_BACKBONE_CONFIG`` consistently."""
    merged = deepcopy(DEFAULT_BACKBONE_CONFIG)
    if not config:
        return merged

    t5_override = config.get("t5_config")
    for key, value in config.items():
        if key != "t5_config":
            merged[key] = value

    if "patch_len" in config and "patch_stride_len" not in config:
        merged["patch_stride_len"] = merged["patch_len"]

    t5_cfg = deepcopy(DEFAULT_T5_CONFIG)
    if t5_override:
        t5_cfg.update(t5_override)

    # Keep top-level d_model and t5_config["d_model"] aligned when only one is set.
    if "d_model" in config and (not t5_override or "d_model" not in t5_override):
        t5_cfg["d_model"] = merged["d_model"]
    elif t5_override and "d_model" in t5_override and "d_model" not in config:
        merged["d_model"] = t5_cfg["d_model"]

    merged["t5_config"] = t5_cfg
    return merged


class BackboneModel(nn.Module):
    """MOMENT-based T5 encoder with optional CrossChannelAttention and head.

    Attribute names match ``NVIDIA/Kumo-TS`` checkpoints so pretrained weights
    load with ``strict=True``.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__()
        cfg = _merge_backbone_config(config)
        self.config = cfg
        self.seq_len = int(cfg["seq_len"])
        self.patch_len = int(cfg["patch_len"])
        self.patch_stride_len = int(cfg["patch_stride_len"])
        self.d_model = int(cfg["d_model"])
        self.model_horizon = int(cfg["forecast_horizon"])
        self.use_cross_channel = bool(cfg["use_cross_channel"])

        if self.seq_len < self.patch_len:
            raise ValueError(
                f"seq_len ({self.seq_len}) must be >= patch_len ({self.patch_len})."
            )

        self.normalizer = RevIN(
            num_features=1,
            affine=bool(cfg["revin_affine"]),
        )
        self.tokenizer = Patching(
            patch_len=self.patch_len,
            stride=self.patch_stride_len,
        )
        self.patch_embedding = PatchEmbedding(
            d_model=self.d_model,
            seq_len=self.seq_len,
            patch_len=self.patch_len,
            stride=self.patch_stride_len,
            patch_dropout=float(cfg["patch_dropout"]),
            add_positional_embedding=bool(cfg["add_positional_embedding"]),
            value_embedding_bias=bool(cfg["value_embedding_bias"]),
            orth_gain=cfg["orth_gain"],
        )

        t5_model_config = T5Config.from_dict(cfg["t5_config"])
        self.encoder = T5EncoderModel(t5_model_config).get_encoder()

        num_patches = (
            max(self.seq_len, self.patch_len) - self.patch_len
        ) // self.patch_stride_len + 1
        self.head_nf = self.d_model * num_patches
        self.head = ForecastingHead(
            head_nf=self.head_nf,
            forecast_horizon=self.model_horizon,
            head_dropout=float(cfg["head_dropout"]),
        )

        if self.use_cross_channel:
            self.cross_channel_attn = CrossChannelAttention(
                d_model=self.d_model,
                n_heads=int(cfg["cross_channel_heads"]),
                dropout=float(cfg["cross_channel_dropout"]),
            )

    def forecast(
        self,
        *,
        x_enc: torch.Tensor,
        input_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run a single forward forecast pass on ``x_enc`` ``[B, C, seq_len]``."""
        batch_size, n_channels, seq_len = x_enc.shape
        if input_mask is None:
            input_mask = torch.ones(
                (batch_size, seq_len), dtype=torch.long, device=x_enc.device
            )

        x_enc, revin_statistics = self.normalizer.normalize(x_enc, mask=input_mask)
        x_enc = torch.nan_to_num(x_enc, nan=0.0, posinf=0.0, neginf=0.0)
        x_enc = self.tokenizer(x_enc)
        enc_in = self.patch_embedding(x_enc, mask=input_mask)

        n_patches = enc_in.shape[2]
        enc_in = enc_in.reshape((batch_size * n_channels, n_patches, self.d_model))

        patch_view_mask = convert_seq_to_patch_view(
            input_mask, self.patch_len, self.patch_stride_len
        )
        attention_mask = patch_view_mask.repeat_interleave(n_channels, dim=0)
        outputs = self.encoder(inputs_embeds=enc_in, attention_mask=attention_mask)
        enc_out = outputs.last_hidden_state
        enc_out = enc_out.reshape((-1, n_channels, n_patches, self.d_model))

        if self.use_cross_channel:
            enc_out = self.cross_channel_attn(enc_out)

        dec_out = self.head(enc_out)
        return self.normalizer.denormalize(dec_out, revin_statistics)

    def forward(
        self,
        *,
        x_enc: torch.Tensor,
        input_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Alias for :meth:`forecast`."""
        return self.forecast(x_enc=x_enc, input_mask=input_mask)
