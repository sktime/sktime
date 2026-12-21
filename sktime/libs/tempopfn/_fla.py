"""Pure-PyTorch replacements for the flash-linear-attention ops used by TempoPFN.

TempoPFN imports these from ``fla`` (flash-linear-attention), whose kernels are
Triton-only (CUDA, bfloat16). The versions here run on any device in float32 and
reproduce the forward pass of the ``fla`` modules at the commit TempoPFN was
built against.

Repository: https://github.com/fla-org/flash-linear-attention
Semantics pinned to: feb153a3d18d0c79f63b8cbdfe257a7f2fde814b (2025-11-09)
``naive_chunk_gated_delta_rule`` copied verbatim from:
31b6474d72bad421e2edcdf4d02e6c9c7a15ee57 (``fla/ops/gated_delta_rule/naive.py``)

Code adapted from flash-linear-attention is released under the license below:

MIT License

Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from skbase.utils.dependencies import _safe_import

torch = _safe_import("torch")
nn = _safe_import("torch.nn")
F = _safe_import("torch.nn.functional")
rearrange = _safe_import("einops.rearrange", pkg_name="einops")


def _rms_norm(x, weight, eps):
    x_f = x.float()
    y = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + eps)
    return (y * weight.float()).to(x.dtype)


class RMSNorm(nn.Module):
    """RMSNorm, replaces ``fla.modules.RMSNorm`` (incl. its fused residual add)."""

    def __init__(self, hidden_size, eps=1e-5):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x, residual=None, prenorm=False, residual_in_fp32=False):
        """Normalise ``x + residual``; with ``prenorm`` also return the sum."""
        if residual is not None:
            x = x + residual
        y = _rms_norm(x, self.weight, self.eps)
        return (y, x) if prenorm else y


class FusedRMSNormGated(nn.Module):
    """RMSNorm with swish output gate, replaces ``fla.modules.FusedRMSNormGated``."""

    def __init__(self, hidden_size, eps=1e-5):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x, g):
        """Return ``rmsnorm(x) * silu(g)``."""
        return _rms_norm(x, self.weight, self.eps) * F.silu(g)


class GatedMLP(nn.Module):
    """SwiGLU MLP, replaces ``fla.modules.GatedMLP``."""

    def __init__(
        self,
        hidden_size,
        hidden_ratio=None,
        intermediate_size=None,
        hidden_act="swish",
        fuse_swiglu=True,
    ):
        super().__init__()
        if hidden_act != "swish":
            raise ValueError(f"Unsupported hidden_act: {hidden_act}")
        if hidden_ratio is None:
            hidden_ratio = 4
        if intermediate_size is None:
            intermediate_size = int(hidden_size * hidden_ratio * 2 / 3)
            intermediate_size = 256 * ((intermediate_size + 256 - 1) // 256)
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x, **kwargs):
        """Return ``down(silu(gate(x)) * up(x))``."""
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class ShortConvolution(nn.Conv1d):
    """Causal depthwise conv1d, replaces ``fla.modules.ShortConvolution``.

    Only the full-sequence forward pass is supported (no cache, no varlen).
    """

    def __init__(self, hidden_size, kernel_size, bias=False, activation="silu"):
        super().__init__(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=kernel_size,
            groups=hidden_size,
            bias=bias,
            padding=kernel_size - 1,
        )
        if activation not in (None, "silu", "swish"):
            raise ValueError(f"Activation `{activation}` not supported yet.")
        self.hidden_size = hidden_size
        self.activation = activation

    def forward(self, x):
        """Map ``x`` of shape ``[B, T, D]`` to ``[B, T, D]``; return ``(y, None)``."""
        T = x.shape[1]
        y = super().forward(x.transpose(1, 2))[..., :T].transpose(1, 2)
        if self.activation is not None:
            y = F.silu(y)
        return y, None


def l2norm(x, eps=1e-6):
    """L2-normalise the last dim, as ``fla.modules.l2norm.l2norm_fwd``."""
    x_f = x.float()
    return (x_f * torch.rsqrt(x_f.pow(2).sum(-1, keepdim=True) + eps)).to(x.dtype)


def chunk_gated_delta_product(
    q,
    k,
    v,
    g,
    beta,
    num_householder,
    scale=None,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
):
    """Gated DeltaProduct, replaces ``fla.ops.gated_delta_product``.

    Interleaves the ``num_householder`` sub-steps into one gated delta rule
    sequence (decay ``g`` on the first sub-step, query on the last), as
    ``fla.ops.gated_delta_product.chunk_ref``, and runs it chunk-wise in float32.

    Shapes: ``q [B, T, H, K]``, ``k [B, T*n, H, K]``, ``v [B, T*n, H, V]``,
    ``g [B, T, H]`` (log space) or None, ``beta [B, T*n, H]``,
    ``initial_state [B, H, K, V]``. Returns ``o [B, T, H, V]`` and the final
    state (or None).
    """
    if use_qk_l2norm_in_kernel:
        q, k = l2norm(q), l2norm(k)
    B, T, H, K = q.shape
    n = num_householder
    if scale is None:
        scale = K**-0.5

    q_new = q.new_zeros(B, T, n, H, K)
    q_new[:, :, -1] = q
    g_new = q.new_zeros(B, T, n, H, dtype=torch.float32)
    if g is not None:
        g_new[:, :, 0] = g
    o, final_state = naive_chunk_gated_delta_rule(
        q=rearrange(q_new, "b t n h d -> b (t n) h d"),
        k=k,
        v=v,
        g=rearrange(g_new, "b t n h -> b (t n) h"),
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
    )
    o = rearrange(o, "b (t n) h d -> b t n h d", n=n)[:, :, -1]
    return o.to(q.dtype).contiguous(), final_state


def naive_chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
):
    """
    Reference PyTorch implementation of chunk gated delta rule.

    Args:
        q: [B, T, H, K]
        k: [B, T, H, K]
        v: [B, T, H, V]
        g: [B, T, H]
        beta: [B, T, H]
        chunk_size: int
        scale: float, optional
        initial_state: [B, H, K, V], optional
        output_final_state: bool

    Returns:
        o: [B, T, H, V]
        final_state: [B, H, K, V] if output_final_state else None
    """
    BT = chunk_size
    if scale is None:
        scale = 1 / (q.shape[-1] ** 0.5)

    q, k, v, beta, g = map(lambda x: x.transpose(1, 2).contiguous().to(torch.float32), [q, k, v, beta, g])

    T = q.shape[-2]
    pad_len = (BT - (T % BT)) % BT
    if pad_len > 0:
        q = F.pad(q, (0, 0, 0, pad_len))
        k = F.pad(k, (0, 0, 0, pad_len))
        v = F.pad(v, (0, 0, 0, pad_len))
        beta = F.pad(beta, (0, pad_len))
        g = F.pad(g, (0, pad_len))

    q, k, v, beta, g = map(lambda x: x.to(torch.float32), [q, k, v, beta, g])
    decay = g
    chunk_size = BT
    b, h, l, d_k = q.shape
    d_v = v.shape[-1]
    q = q * scale
    v = v * beta[..., None]
    k_beta = k * beta[..., None]
    assert l % chunk_size == 0

    # note that diagonal is masked.
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=0)
    q, k, v, k_beta, decay = map(
        lambda x: rearrange(x, 'b h (n c) d -> b h n c d', c=chunk_size),
        [q, k, v, k_beta, decay.unsqueeze(-1)],
    )
    decay = decay.squeeze(-1).cumsum(-1)
    decay_exp = decay.exp()[..., None]
    L_mask = ((decay.unsqueeze(-1) - decay.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ k.transpose(-1, -2)) * L_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        attn[..., i, :i] = attn[..., i, :i].clone() + (attn[..., i, :i, None].clone() * attn[..., :i, :i].clone()).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=torch.float, device=q.device)
    attn = attn
    k_cumsum = attn @ v
    k_cumdecay = attn @ (k_beta * decay_exp)
    v = k_cumsum

    S = k.new_zeros(b, h, d_k, d_v)
    if initial_state is not None:
        S = initial_state.to(torch.float32)

    o = torch.zeros_like(v)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=1)
    for i in range(0, l // chunk_size):
        q_i, k_i, v_i = q[:, :, i], k[:, :, i], v[:, :, i]
        attn = (q_i @ k_i.transpose(-1, -2) * L_mask[:, :, i]).masked_fill_(mask, 0)
        v_prime = (k_cumdecay[:, :, i]) @ S
        v_new = v_i - v_prime
        o_inter = (q_i * decay[:, :, i, :, None].exp()) @ S
        o[:, :, i] = o_inter + attn @ v_new
        S = S * decay[:, :, i, -1, None, None].exp() + (k_i * (decay[:, :, i, -1, None] - decay[:, :, i]).exp()
                                                        [..., None]).transpose(-1, -2) @ v_new
    if not output_final_state:
        S = None

    # unpad
    o = rearrange(o, 'b h n c d -> b h (n c) d')
    o = o[:, :, :T]
    o = o.transpose(1, 2)
    return o, S
