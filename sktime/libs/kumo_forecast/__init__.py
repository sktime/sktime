"""Vendored inference subset of NVIDIA Kumo Forecast (``NVIDIA/Kumo-TS``).

Unofficial private vendor fork of ``NVIDIA/Kumo-TS`` (``Kumo-Forecast/``)
maintained in ``sktime`` until an official package is published on PyPI.

Repository: https://github.com/NVIDIA/Kumo-TS
Pinned commit: ad459475d1302fc8365e7117e39837a8ecb6a7e3 (v1.0.1)
Cherry-picked fix: 4e1ed4a2fd3dc5dc4a48659cbc6a9e7bb2a28339 (PR #99)
Original authors: NVIDIA CORPORATION & AFFILIATES (backbone derived from
Auton Lab's MIT-licensed MOMENT)

License: Apache-2.0 (see ``LICENSE`` in this directory for the full Apache-2.0
text and MOMENT MIT attribution notice).
"""

from skbase.utils.dependencies import _check_soft_dependencies

__all__ = [
    "CHECKPOINT_BASE",
    "CHECKPOINT_CROSS_CHANNEL",
    "DEFAULT_BACKBONE_CONFIG",
    "DEFAULT_REPO_ID",
    "DEFAULT_T5_CONFIG",
    "BackboneModel",
    "Standardizer",
    "autoregressive_forecast",
    "forecast_series",
    "infer_config_from_state_dict",
    "load_model",
    "resolve_checkpoint_path",
]

if _check_soft_dependencies(
    ["torch", "transformers", "huggingface_hub"], severity="none"
):
    from sktime.libs.kumo_forecast.backbone import (
        DEFAULT_BACKBONE_CONFIG,
        DEFAULT_T5_CONFIG,
        BackboneModel,
    )
    from sktime.libs.kumo_forecast.inference import (
        CHECKPOINT_BASE,
        CHECKPOINT_CROSS_CHANNEL,
        DEFAULT_REPO_ID,
        Standardizer,
        autoregressive_forecast,
        forecast_series,
        infer_config_from_state_dict,
        load_model,
        resolve_checkpoint_path,
    )
else:
    DEFAULT_REPO_ID = "nvidia/Kumo-Forecast"
    CHECKPOINT_CROSS_CHANNEL = "run8_best_model_cr.pt"
    CHECKPOINT_BASE = "moment_head_512_6hr.pt"
    DEFAULT_T5_CONFIG = {}
    DEFAULT_BACKBONE_CONFIG = {}

    class BackboneModel:
        """Placeholder for BackboneModel."""

    class Standardizer:
        """Placeholder for Standardizer."""

    def autoregressive_forecast(*args, **kwargs):
        """Act as a placeholder for autoregressive_forecast."""

    def forecast_series(*args, **kwargs):
        """Act as a placeholder for forecast_series."""

    def infer_config_from_state_dict(*args, **kwargs):
        """Act as a placeholder for infer_config_from_state_dict."""

    def load_model(*args, **kwargs):
        """Act as a placeholder for load_model."""

    def resolve_checkpoint_path(*args, **kwargs):
        """Act as a placeholder for resolve_checkpoint_path."""
