"""Saturn time-series encoders."""

from skbase.utils.dependencies import _check_soft_dependencies

__all__ = ["PRESETS", "SaturnConfig", "SaturnEncoder", "SaturnOutput", "embed", "get_config",
           "load_pretrained"]
__version__ = "1.0.0"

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
