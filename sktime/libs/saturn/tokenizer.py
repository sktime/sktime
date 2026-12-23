"""Patch tokenizer: one token per (time patch, channel)."""

from __future__ import annotations

from skbase.utils.dependencies import _safe_import

torch = _safe_import("torch")
nn = _safe_import("torch.nn")
F = _safe_import("torch.nn.functional")

from .config import CONV_KERNEL, N_SCALES, PATCH_SIZE


class ScalarEncoder(nn.Module):
    """Embed a scalar by blending affine encoders defined at fixed log-spaced scales.

    For a scalar ``x`` and scales ``s_k``, encoder ``k`` computes ``z_k = x * w_k + b_k``, divides
    it by ``max(max_j |z_k[j]|, 1)`` and applies a LayerNorm. The outputs are mixed with weights
    ``softmax_k(1 / max(|log(|x| / s_k + eps)|, eps))``.

    Args:
        d_model: output width.
        n_scales: number of scales, log-spaced over ``[1e-3, 1e4]``.
        eps: offset inside the logarithm and lower bound before the reciprocal.
    """

    def __init__(self, d_model: int, n_scales: int = N_SCALES, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.register_buffer("scales", torch.logspace(-3.0, 4.0, n_scales), persistent=False)
        self.weight = nn.Parameter(torch.randn(n_scales, d_model) * 0.02)
        self.bias = nn.Parameter(torch.zeros(n_scales, d_model))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(...)`` to ``(..., d_model)``."""
        xs = x.unsqueeze(-1)
        # Blend weights in float32: 1 / eps overflows float16.
        affinity = ((xs.float().abs() / self.scales.float() + self.eps).log().abs()
                    .clamp_min(self.eps).reciprocal())
        alpha = affinity.softmax(dim=-1).unsqueeze(-1).to(x.dtype)
        z = xs.unsqueeze(-1) * self.weight + self.bias
        z = z / z.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        return (alpha * self.norm(z)).sum(dim=-2)


class PatchTokenizer(nn.Module):
    """Turn a normalised series into one token per (patch, channel).

    Three branches are fused by a linear layer and a LayerNorm:

    * signal: each patch standardised by its own mean and standard deviation, then a
      centred convolution (kernel ``CONV_KERNEL``, stride ``PATCH_SIZE``);
    * diff: the same convolution on the first difference of the standardised series;
    * stats: the per-patch mean and standard deviation, each through a ``ScalarEncoder``.

    All weights are shared across channels, so any channel count is accepted.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.signal_conv = nn.Conv1d(1, d_model, kernel_size=CONV_KERNEL, stride=PATCH_SIZE)
        self.signal_norm = nn.LayerNorm(d_model)
        self.diff_conv = nn.Conv1d(1, d_model, kernel_size=CONV_KERNEL, stride=PATCH_SIZE)
        self.diff_norm = nn.LayerNorm(d_model)
        self.mean_encoder = ScalarEncoder(d_model)
        self.std_encoder = ScalarEncoder(d_model)
        self.stats_norm = nn.LayerNorm(d_model)
        self.fuse = nn.Linear(3 * d_model, d_model)
        self.fuse_norm = nn.LayerNorm(d_model)

    def _conv_branch(self, conv: nn.Conv1d, norm: nn.LayerNorm, s: torch.Tensor) -> torch.Tensor:
        B, T, C = s.shape
        extra = CONV_KERNEL - PATCH_SIZE
        h = conv(F.pad(s.permute(0, 2, 1).reshape(B * C, 1, T), (extra // 2, extra - extra // 2)))
        h = h.reshape(B, C, self.d_model, T // PATCH_SIZE).permute(0, 3, 1, 2)
        return norm(h).reshape(B, -1, self.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Tokenize.

        Args:
            x: ``(B, T, C)`` normalised series; ``T`` is a multiple of ``PATCH_SIZE``.

        Returns:
            ``(B, N * C, d_model)`` tokens, patch-major: token ``n * C + c`` is patch ``n`` of
            channel ``c``.
        """
        B, T, C = x.shape
        N = T // PATCH_SIZE
        xp = x.reshape(B, N, PATCH_SIZE, C)
        mean = xp.mean(dim=2)
        std = xp.var(dim=2, unbiased=False).clamp_min(0).sqrt()
        s = ((xp - mean.unsqueeze(2)) / (std.unsqueeze(2) + 1e-5)).reshape(B, T, C)
        d = torch.cat([s.new_zeros(B, 1, C), s[:, 1:] - s[:, :-1]], dim=1)
        stats = self.stats_norm(self.mean_encoder(mean) + self.std_encoder(std))
        parts = [self._conv_branch(self.signal_conv, self.signal_norm, s),
                 self._conv_branch(self.diff_conv, self.diff_norm, d),
                 stats.reshape(B, N * C, self.d_model)]
        return self.fuse_norm(self.fuse(torch.cat(parts, dim=-1)))
