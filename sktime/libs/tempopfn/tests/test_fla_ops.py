# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for the pure-PyTorch flash-linear-attention replacements in ``_fla``."""

import pytest
from skbase.utils.dependencies import _check_soft_dependencies

pytestmark = pytest.mark.skipif(
    not _check_soft_dependencies("torch", "einops", severity="none"),
    reason="torch / einops not installed",
)


def _recurrent_gated_delta_product(q, k, v, g, beta, scale, initial_state, n):
    """Step-by-step reference, from fla ``naive_recurrent_gated_delta_product`` (MIT).

    Source: fla-org/flash-linear-attention@31b6474,
    ``fla/ops/gated_delta_product/naive.py``.
    """
    import torch

    B, T, H, K = q.shape
    V = v.shape[-1]
    q, k, v, beta = (x.float() for x in (q, k, v, beta))
    q = q * scale
    h = initial_state
    o = torch.zeros(B, T, H, V, dtype=torch.float32)
    for i in range(T):
        h = h * g[:, i, :].exp()[..., None, None]
        for j in range(n):
            step = i * n + j
            k_ij, v_ij, beta_ij = k[:, step], v[:, step], beta[:, step]
            h = h + (v_ij - (h * k_ij[..., None]).sum(-2)).unsqueeze(-2) * k_ij[
                ..., None
            ] * beta_ij[..., None, None]
        o[:, i] = (h * q[:, i][..., None]).sum(-2)
    return o, h


@pytest.mark.parametrize("T", [70, 128])
def test_chunk_gated_delta_product_matches_recurrent(T):
    """Chunked kernel equals the step-by-step recurrence, incl. final state.

    T=70 is not a multiple of the chunk size 64 (exercises padding); the
    non-zero initial state mirrors TempoPFN's layer-to-layer state weaving.
    """
    import torch
    import torch.nn.functional as F

    from sktime.libs.tempopfn._fla import chunk_gated_delta_product, l2norm

    torch.manual_seed(0)
    B, H, K, V, n = 2, 2, 8, 8, 4
    q = torch.randn(B, T, H, K)
    k = torch.randn(B, T * n, H, K)
    v = torch.randn(B, T * n, H, V)
    g = F.logsigmoid(torch.randn(B, T, H))
    beta = torch.rand(B, T * n, H) * 2  # allow_neg_eigval: beta in (0, 2)
    h0 = torch.randn(B, H, K, V)

    o, ht = chunk_gated_delta_product(
        q, k, v, g, beta, num_householder=n, initial_state=h0,
        output_final_state=True, use_qk_l2norm_in_kernel=True,
    )
    o_ref, ht_ref = _recurrent_gated_delta_product(
        l2norm(q), l2norm(k), v, g, beta, K**-0.5, h0, n
    )

    torch.testing.assert_close(o, o_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(ht, ht_ref, rtol=1e-4, atol=1e-4)


def test_short_convolution_is_causal():
    """Output at time t does not depend on inputs after t."""
    import torch

    from sktime.libs.tempopfn._fla import ShortConvolution

    torch.manual_seed(0)
    conv = ShortConvolution(hidden_size=6, kernel_size=4)
    x = torch.randn(2, 10, 6)
    x2 = x.clone()
    x2[:, 5:] = torch.randn(2, 5, 6)

    y, _ = conv(x)
    y2, _ = conv(x2)

    assert y.shape == x.shape
    torch.testing.assert_close(y[:, :5], y2[:, :5])
    assert not torch.allclose(y[:, 5:], y2[:, 5:])


def test_gated_deltaproduct_layer_forward():
    """The vendored layer runs on CPU in float32 and returns the final state."""
    import torch

    from sktime.libs.tempopfn.gated_deltaproduct import GatedDeltaProduct

    torch.manual_seed(0)
    layer = GatedDeltaProduct(
        hidden_size=32, head_dim=8, num_heads=4, expand_v=1.0, conv_size=4,
        num_householder=2, use_forget_gate=True, allow_neg_eigval=True,
    )
    x = torch.randn(2, 10, 32)
    h0 = torch.randn(2, 4, 8, 8)

    o, ht, _ = layer(x, initial_state=h0, output_attentions=True)

    assert o.shape == x.shape
    assert ht.shape == h0.shape
    assert torch.isfinite(o).all() and torch.isfinite(ht).all()
