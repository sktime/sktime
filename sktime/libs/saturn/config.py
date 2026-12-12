"""Model configuration and the released presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict

#: Time steps per patch.
PATCH_SIZE = 16
#: Number of Transformer blocks.
N_LAYERS = 8
#: Kernel size of the convolutional stem.
CONV_KERNEL = 41
#: Number of scales of each scalar encoder in the statistics branch.
N_SCALES = 8
#: Dropout rate inside the Transformer blocks.
DROPOUT = 0.1


@dataclass(frozen=True)
class SaturnConfig:
    """Width of a Saturn encoder.

    Args:
        d_model: token width.
        n_heads: attention heads; ``d_model / n_heads`` must be even.
        d_ff: hidden width of the feed-forward layers.
    """

    d_model: int
    n_heads: int
    d_ff: int

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads or (self.d_model // self.n_heads) % 2:
            raise ValueError(
                f"d_model {self.d_model} must split into {self.n_heads} heads of even width")

    def to_dict(self) -> Dict[str, int]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, int]) -> "SaturnConfig":
        return cls(d_model=int(d["d_model"]), n_heads=int(d["n_heads"]), d_ff=int(d["d_ff"]))


PRESETS: Dict[str, SaturnConfig] = {
    "saturn-1m": SaturnConfig(d_model=96, n_heads=2, d_ff=384),
    "saturn-10m": SaturnConfig(d_model=320, n_heads=5, d_ff=1280),
    "saturn-20m": SaturnConfig(d_model=448, n_heads=7, d_ff=1792),
}


def get_config(name: str) -> SaturnConfig:
    """Return the preset ``"saturn-1m"``, ``"saturn-10m"`` or ``"saturn-20m"``."""
    try:
        return PRESETS[name]
    except KeyError:
        raise ValueError(f"unknown preset {name!r}; choose one of {sorted(PRESETS)}") from None
