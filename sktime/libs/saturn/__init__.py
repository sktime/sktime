"""Python implementation of the Saturn time series encoders.

Unofficial fork of the inference code from ``Forgis-Labs/Saturn``,
available at https://github.com/Forgis-Labs/Saturn.

sktime migration: 2026, December
Version ec8bcd53733269be8572d021abebbb129415add5 release: 2026, December (Forgis Labs)

Original authors: Saturn Authors, Forgis Labs

Licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0
International license (CC BY-NC-SA 4.0), which does not permit commercial use.
The full license text is in the ``LICENSE`` file in this folder, and the changes
from upstream are listed in ``README.md``.
"""

from skbase.utils.dependencies import _check_soft_dependencies

__all__ = ["PRESETS", "SaturnConfig", "SaturnEncoder", "SaturnOutput", "embed", "get_config",
           "load_pretrained"]

if _check_soft_dependencies(
    ["torch", "safetensors", "huggingface_hub"], severity="none"
):
    from .config import PRESETS, SaturnConfig, get_config
    from .encoder import SaturnEncoder, SaturnOutput, embed
    from .io import load_pretrained
else:
    PRESETS = {}

    class SaturnConfig:
        """Placeholder for SaturnConfig."""

    class SaturnEncoder:
        """Placeholder for SaturnEncoder."""

    class SaturnOutput:
        """Placeholder for SaturnOutput."""

    def embed(*args, **kwargs):
        """Act as a placeholder for embed."""

    def get_config(*args, **kwargs):
        """Act as a placeholder for get_config."""

    def load_pretrained(*args, **kwargs):
        """Act as a placeholder for load_pretrained."""
