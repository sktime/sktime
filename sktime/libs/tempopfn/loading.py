"""Build TempoPFN from a Hugging Face Hub repo or local directory, or a tiny random model."""

import json
from pathlib import Path

from skbase.utils.dependencies import _safe_import

torch = _safe_import("torch")
hf_hub_download = _safe_import(
    "huggingface_hub.hf_hub_download", pkg_name="huggingface-hub"
)

from .model import TimeSeriesModel

CONFIG_FILE = "config.json"
CHECKPOINT_FILE = "models/checkpoint_38M.pth"

TINY_CONFIG = {
    "embed_size": 32,
    "num_encoder_layers": 2,
    "scaler": "custom_robust",
    "epsilon": 1e-5,
    "K_max": 25,
    "time_feature_config": {
        "use_enhanced_features": True,
        "use_holiday_features": False,
        "use_index_features": True,
        "include_seasonality_info": True,
    },
    "encoder_config": {
        "attn_mode": "chunk",
        "num_heads": 2,
        "expand_v": 1.0,
        "use_short_conv": True,
        "conv_size": 4,
        "allow_neg_eigval": True,
        "hidden_ratio": 1.0,
        "use_gate": True,
        "use_forget_gate": True,
        "num_householder": 2,
        "weaving": True,
    },
    "loss_type": "quantile",
    "quantiles": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
}


def load_tempopfn(model_path="AutoML-org/TempoPFN", device="cpu", revision=None):
    """Load the pretrained TempoPFN model.

    ``model_path`` is a local directory or a Hugging Face Hub repo id, holding
    ``config.json`` and ``models/checkpoint_38M.pth``. The checkpoint is loaded
    with ``weights_only=True`` and ``strict=True``.
    """
    path = Path(model_path).expanduser()
    if path.is_dir():
        config_path, checkpoint_path = path / CONFIG_FILE, path / CHECKPOINT_FILE
    else:
        config_path = hf_hub_download(model_path, CONFIG_FILE, revision=revision)
        checkpoint_path = hf_hub_download(model_path, CHECKPOINT_FILE, revision=revision)

    with open(config_path) as f:
        config = json.load(f)["TimeSeriesModel"]
    model = TimeSeriesModel(**config)
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True, mmap=True
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval()


def tiny_tempopfn(device="cpu"):
    """Return a small TempoPFN with fixed random weights, for fast tests."""
    with torch.random.fork_rng():
        torch.manual_seed(0)
        model = TimeSeriesModel(**TINY_CONFIG)
    return model.to(device).eval()
