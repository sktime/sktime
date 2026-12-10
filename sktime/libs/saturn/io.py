"""Loading released encoder weights from ``model.safetensors`` plus ``config.json``."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Union

from skbase.utils.dependencies import _safe_import

torch = _safe_import("torch")
load_file = _safe_import("safetensors.torch.load_file")

from .config import PRESETS, SaturnConfig
from .encoder import SaturnEncoder

WEIGHTS_NAME = "model.safetensors"
CONFIG_NAME = "config.json"
ENV_FILE = Path(__file__).with_name("models.env")


def _env_key(name: str) -> str:
    return name.upper().replace("-", "_")


def read_env_file(path: Union[str, Path] = ENV_FILE) -> Dict[str, str]:
    """Return the ``KEY=VALUE`` pairs of an env file, skipping blank lines and ``#`` comments."""
    out = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            out[key.strip()] = value.strip().strip("\"'")
    return out


def repo_id(name: str) -> str:
    """Return the Hugging Face repository of a model keyword such as ``"saturn-10m"``.

    The value comes from the environment variable ``SATURN_10M`` if set, else from ``models.env``.
    """
    if name not in PRESETS:
        raise ValueError(f"unknown model {name!r}; choose one of {sorted(PRESETS)}")
    key = _env_key(name)
    value = os.environ.get(key) or read_env_file().get(key)
    if not value:
        raise KeyError(f"{key} is not set in the environment or in {ENV_FILE}")
    return value


def _download(repo: str) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, allow_patterns=[WEIGHTS_NAME, CONFIG_NAME]))


def resolve(name_or_path: Union[str, Path]) -> Path:
    """Return a local directory holding the weights of a model.

    Accepts a model keyword (``"saturn-10m"``), a local directory, or a Hugging Face repository
    id (``"Forgis/saturn-10m"``). Keywords and repository ids are downloaded once into the local
    Hugging Face cache.
    """
    name = str(name_or_path)
    if name in PRESETS:
        return _download(repo_id(name))
    path = Path(name_or_path)
    if path.is_dir():
        return path
    if isinstance(name_or_path, str) and name.count("/") == 1 and not path.exists():
        return _download(name)
    raise FileNotFoundError(
        f"{name!r} is not a model keyword ({', '.join(sorted(PRESETS))}), a local directory, "
        "or a Hugging Face repository id such as 'Forgis/saturn-10m'")


def load_pretrained(name_or_path: Union[str, Path],
                    device: Union[str, torch.device] = "cpu") -> SaturnEncoder:
    """Build a released encoder.

    Args:
        name_or_path: a model keyword (``"saturn-1m"``, ``"saturn-10m"``, ``"saturn-20m"``), a
            Hugging Face repository id (``"Forgis/saturn-10m"``), or a local directory holding
            ``model.safetensors`` and ``config.json``.
        device: device to place the encoder on.

    Returns:
        The encoder in eval mode on ``device``.
    """
    directory = resolve(name_or_path)
    config = SaturnConfig.from_dict(json.loads((directory / CONFIG_NAME).read_text()))
    model = SaturnEncoder(config)
    model.load_state_dict(load_file(str(directory / WEIGHTS_NAME)), strict=True)
    return model.to(device).eval()
