"""The Saturn encoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from skbase.utils.dependencies import _safe_import

torch = _safe_import("torch")
nn = _safe_import("torch.nn")
F = _safe_import("torch.nn.functional")

from .config import DROPOUT, N_LAYERS, PATCH_SIZE, SaturnConfig
from .tokenizer import PatchTokenizer


class RotaryEmbedding(nn.Module):
    """Rotary position tables of width ``dim``; the encoder uses ``dim = d_model // n_heads``."""

    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions: torch.Tensor):
        """Return ``(cos, sin)``, each ``(len(positions), dim)``."""
        angles = positions.float().unsqueeze(-1) * self.inv_freq.unsqueeze(0)
        emb = torch.cat([angles, angles], dim=-1)
        return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat([-b, a], dim=-1)


class Block(nn.Module):
    """Pre-norm Transformer block with rotary attention and a GELU feed-forward."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = DROPOUT):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.dropout = dropout
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(d_ff, d_model), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor, rope: tuple, key_bias: torch.Tensor) -> torch.Tensor:
        """Apply attention and the feed-forward layer, each with a residual connection.

        Args:
            x: ``(B, L, d_model)`` tokens.
            rope: ``(cos, sin)`` tables, each ``(L, d_head)``.
            key_bias: ``(B, 1, 1, L)`` additive attention bias, ``-inf`` at padded keys.
        """
        B, L, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q, k, v = (t.view(B, L, self.n_heads, self.d_head).transpose(1, 2) for t in (q, k, v))
        cos, sin = rope[0][None, None], rope[1][None, None]
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=key_bias.to(q.dtype),
                                           dropout_p=self.dropout if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, L, D)))
        return x + self.mlp(self.norm2(x))


class AttentionPool(nn.Module):
    """A learned query attending over all valid tokens."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.0, batch_first=True)

    def forward(self, h: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        """Pool ``(B, L, d)`` tokens to ``(B, d)``; ``pad`` is ``(B, L)``, True = ignore."""
        out, _ = self.attn(self.query.expand(h.shape[0], -1, -1), h, h, key_padding_mask=pad)
        return out.squeeze(1)


@dataclass
class SaturnOutput:
    """Encoder outputs.

    Attributes:
        tokens: ``(B, N, C, d)`` final token grid, ``N`` patches by ``C`` channels.
        summary: ``(B, d)`` attention-pooled summary over valid tokens.
        token_pad: ``(B, N, C)`` bool, True at tokens of padded channels.
        hidden_states: per-block outputs, each ``(B, N, C, d)``, when requested.
    """

    tokens: torch.Tensor
    summary: torch.Tensor
    token_pad: torch.Tensor
    hidden_states: Optional[List[torch.Tensor]] = None

    def mean_pool(self) -> torch.Tensor:
        """Mean of the token grid over valid tokens, ``(B, d)``."""
        keep = (~self.token_pad).unsqueeze(-1).to(self.tokens.dtype)
        return (self.tokens * keep).sum(dim=(1, 2)) / keep.sum(dim=(1, 2)).clamp_min(1.0)


class SaturnEncoder(nn.Module):
    """Saturn time-series encoder.

    The input is normalised per window and channel, cut into patches of ``PATCH_SIZE`` steps and
    tokenized with one token per (patch, channel). Each channel's window mean ``mu`` and standard
    deviation ``sigma`` give a level embedding
    ``0.5 * LayerNorm(Linear([sign(mu) * log1p(|mu|), log1p(sigma)]))``, which is added to all
    tokens of that channel. ``N_LAYERS`` bidirectional rotary-attention blocks follow. The outputs
    of blocks 1, 2 and 3, minus the level embedding, are added to the inputs of blocks 8, 7 and
    6. A learned query pools the final tokens into a summary vector.

    Args:
        config: model width.
    """

    def __init__(self, config: SaturnConfig):
        super().__init__()
        d = config.d_model
        self.config = config
        self.stats_proj = nn.Linear(2, d)
        self.stats_norm = nn.LayerNorm(d)
        self.tokenizer = PatchTokenizer(d)
        self.blocks = nn.ModuleList(
            [Block(d, config.n_heads, config.d_ff) for _ in range(N_LAYERS)])
        self.rope = RotaryEmbedding(d // config.n_heads)
        self.norm = nn.LayerNorm(d)
        self.pool = AttentionPool(d, config.n_heads)

    @property
    def d_model(self) -> int:
        return self.config.d_model

    def forward(self, x: torch.Tensor, channel_mask: Optional[torch.Tensor] = None,
                return_hidden_states: bool = False) -> SaturnOutput:
        """Encode windows.

        Args:
            x: ``(B, T, C)`` raw values. ``T`` is right-padded with zeros to a multiple of
                ``PATCH_SIZE`` after normalisation.
            channel_mask: optional ``(B, C)`` bool, True = padded channel.
            return_hidden_states: also return every block's output.

        Returns:
            A ``SaturnOutput``.
        """
        B, T, C = x.shape
        dtype = self.stats_proj.weight.dtype
        # Window statistics in float32: raw sensor values overflow float16 when squared.
        x = x.float()
        mean = x.sum(dim=1) / T
        var = ((x - mean.unsqueeze(1)) ** 2).sum(dim=1) / T
        x_norm = ((x - mean.unsqueeze(1)) / (var + 1e-5).sqrt().unsqueeze(1)).to(dtype)
        if T % PATCH_SIZE:
            x_norm = F.pad(x_norm, (0, 0, 0, PATCH_SIZE - T % PATCH_SIZE))
        N = x_norm.shape[1] // PATCH_SIZE

        stats = torch.stack([torch.sign(mean) * torch.log1p(mean.abs()),
                             torch.log1p((var + 1e-6).sqrt())], dim=-1).to(dtype)
        level = self.stats_norm(self.stats_proj(stats)) * 0.5            # (B, C, d)
        level = level.repeat(1, N, 1)                                     # (B, N * C, d)

        h = self.tokenizer(x_norm)
        h = h + level.to(h.dtype)
        if channel_mask is None:
            pad = torch.zeros(B, N * C, dtype=torch.bool, device=x.device)
        else:
            pad = channel_mask.to(torch.bool).repeat(1, N)
        key_bias = torch.zeros(B, 1, 1, N * C, dtype=h.dtype, device=x.device).masked_fill(
            pad[:, None, None, :], float("-inf"))
        rope = tuple(r.to(h.dtype) for r in
                     self.rope(torch.arange(N, device=x.device).repeat_interleave(C)))

        n_skip = N_LAYERS // 2 - 1
        skips, hidden = [], []
        for i, block in enumerate(self.blocks):
            if i >= N_LAYERS - n_skip:
                h = h + skips[N_LAYERS - 1 - i]
            h = block(h, rope, key_bias)
            if return_hidden_states:
                hidden.append(h)
            if i < n_skip:
                skips.append(h - level.to(h.dtype))
        h = self.norm(h)
        summary = self.pool(h, pad)

        def grid(t: torch.Tensor) -> torch.Tensor:
            return t.reshape(B, N, C, -1)

        return SaturnOutput(tokens=grid(h), summary=summary, token_pad=pad.reshape(B, N, C),
                            hidden_states=[grid(t) for t in hidden] if return_hidden_states
                            else None)


#: Index in ``hidden_states`` of the middle block (block 4 of 8), used by ``pool="middle"``.
MIDDLE_BLOCK = N_LAYERS // 2 - 1
POOLS = ("attn", "mean", "middle")


@torch.no_grad()
def embed(model: SaturnEncoder, x, channel_mask=None, pool: str = "attn",
          batch_size: int = 256) -> torch.Tensor:
    """Embed windows with a frozen encoder.

    Args:
        model: a ``SaturnEncoder``; it is put in eval mode. It may be in float32, bfloat16 or
            float16; the input is passed as float32 and normalised in float32.
        x: ``(B, T, C)`` array or tensor of raw values.
        channel_mask: optional ``(B, C)`` bool, True = padded channel.
        pool: ``"attn"`` for the attention-pooled summary, ``"mean"`` for the mean of the valid
            tokens, ``"middle"`` for the output of the middle block (block 4 of 8, before the
            final norm) averaged over the time patches of each channel.
        batch_size: windows per forward pass.

    Returns:
        float32 tensor on the CPU: ``(B, d_model)`` for ``"attn"`` and ``"mean"``,
        ``(B, C, d_model)`` for ``"middle"``, with zeros at padded channels.
    """
    if pool not in POOLS:
        raise ValueError(f"pool must be one of {POOLS}, got {pool!r}")
    model.eval()
    device = next(model.parameters()).device
    x = torch.as_tensor(x, dtype=torch.float32)
    if channel_mask is not None:
        channel_mask = torch.as_tensor(channel_mask, dtype=torch.bool)
    out = []
    for i in range(0, x.shape[0], batch_size):
        cm = None if channel_mask is None else channel_mask[i:i + batch_size].to(device)
        o = model(x[i:i + batch_size].to(device), channel_mask=cm,
                  return_hidden_states=pool == "middle")
        if pool == "attn":
            z = o.summary
        elif pool == "mean":
            z = o.mean_pool()
        else:
            z = o.hidden_states[MIDDLE_BLOCK].mean(dim=1)
            z = z.masked_fill(o.token_pad[:, 0, :, None], 0.0)
        out.append(z.float().cpu())
    return torch.cat(out, dim=0)
