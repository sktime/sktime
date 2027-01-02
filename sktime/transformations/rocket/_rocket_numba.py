"""Isolated numba imports for Rocket."""

__author__ = ["angus924"]

import numpy as np
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.utils.numba.njit import njit

if _check_soft_dependencies("numba", severity="none"):
    from numba import int32, prange, uint32


@njit(
    "Tuple((float32[:],int32[:],float32[:],int32[:],int32[:],int32[:],"
    "int32[:]))(int32,int32,int32,optional(int32))",
    cache=True,
)
def _generate_kernels(n_timepoints, num_kernels, n_columns, seed):
    if seed is not None:
        np.random.seed(seed)

    candidate_lengths = np.array((7, 9, 11), dtype=np.int32)
    lengths = np.random.choice(candidate_lengths, num_kernels).astype(np.int32)

    num_channel_indices = np.zeros(num_kernels, dtype=np.int32)
    for i in range(num_kernels):
        limit = min(n_columns, lengths[i])
        num_channel_indices[i] = 2 ** np.random.uniform(0, np.log2(limit + 1))

    channel_indices = np.zeros(num_channel_indices.sum(), dtype=np.int32)

    weights = np.zeros(
        np.int32(
            np.dot(lengths.astype(np.float32), num_channel_indices.astype(np.float32))
        ),
        dtype=np.float32,
    )
    biases = np.zeros(num_kernels, dtype=np.float32)
    dilations = np.zeros(num_kernels, dtype=np.int32)
    paddings = np.zeros(num_kernels, dtype=np.int32)

    a1 = 0  # for weights
    a2 = 0  # for channel_indices

    for i in range(num_kernels):
        _length = lengths[i]
        _num_channel_indices = num_channel_indices[i]

        _weights = np.random.normal(0, 1, _num_channel_indices * _length).astype(
            np.float32
        )

        b1 = a1 + (_num_channel_indices * _length)
        b2 = a2 + _num_channel_indices

        a3 = 0  # for weights (per channel)
        for _ in range(_num_channel_indices):
            b3 = a3 + _length
            _weights[a3:b3] = _weights[a3:b3] - _weights[a3:b3].mean()
            a3 = b3

        weights[a1:b1] = _weights

        channel_indices[a2:b2] = np.random.choice(
            np.arange(0, n_columns), _num_channel_indices, replace=False
        )

        biases[i] = np.random.uniform(-1, 1)

        dilation = 2 ** np.random.uniform(
            0, np.log2((n_timepoints - 1) / (_length - 1))
        )
        dilation = np.int32(dilation)
        dilations[i] = dilation

        padding = ((_length - 1) * dilation) // 2 if np.random.randint(2) == 1 else 0
        paddings[i] = padding

        a1 = b1
        a2 = b2

    return (
        weights,
        lengths,
        biases,
        dilations,
        paddings,
        num_channel_indices,
        channel_indices,
    )


@njit(fastmath=True, cache=True)
def _apply_kernel_univariate_padded(
    X_pad, max_pad, n_timepoints, weights, length, bias, dilation, padding, sums
):
    """Apply a univariate kernel on a zero-padded series using SIMD-friendly blocks."""
    sums_u32 = sums.view(np.uint32)
    span = (length - 1) * dilation
    output_length = (n_timepoints + (2 * padding)) - span
    p0 = max_pad - padding

    _ppv = 0
    max_k = int32(-2139095041)

    t = 0
    while t + 64 <= output_length:
        for ii in range(64):
            sums[ii] = bias
        base = p0 + t
        for j in range(length):
            wj = weights[j]
            for ii in range(64):
                sums[ii] = sums[ii] + wj * X_pad[base + ii]
            base += dilation
        for ii in range(64):
            u = sums_u32[ii]
            if (u & uint32(0x7FFFFFFF)) <= uint32(0x7F800000):
                k = int32(u ^ ((uint32(0) - (u >> uint32(31))) & uint32(0x7FFFFFFF)))
                max_k = k if k > max_k else max_k
                _ppv += 1 if int32(u) > 0 else 0
        t += 64

    while t + 16 <= output_length:
        for ii in range(16):
            sums[ii] = bias
        base = p0 + t
        for j in range(length):
            wj = weights[j]
            for ii in range(16):
                sums[ii] = sums[ii] + wj * X_pad[base + ii]
            base += dilation
        for ii in range(16):
            u = sums_u32[ii]
            if (u & uint32(0x7FFFFFFF)) <= uint32(0x7F800000):
                k = int32(u ^ ((uint32(0) - (u >> uint32(31))) & uint32(0x7FFFFFFF)))
                max_k = k if k > max_k else max_k
                _ppv += 1 if int32(u) > 0 else 0
        t += 16

    while t < output_length:
        s = bias
        base = p0 + t
        for j in range(length):
            s = s + weights[j] * X_pad[base]
            base += dilation
        sums[0] = s
        u0 = sums_u32[0]
        if (u0 & uint32(0x7FFFFFFF)) <= uint32(0x7F800000):
            k0 = int32(u0 ^ ((uint32(0) - (u0 >> uint32(31))) & uint32(0x7FFFFFFF)))
            if k0 > max_k:
                max_k = k0
            if int32(u0) > 0:
                _ppv += 1
        t += 1

    max_u = uint32(max_k) ^ (
        (uint32(0) - (uint32(max_k) >> uint32(31))) & uint32(0x7FFFFFFF)
    )
    max_f = np.int32(max_u).view(np.float32)
    return np.float32(_ppv / output_length), max_f


@njit(fastmath=True, cache=True)
def _apply_kernel_multivariate_padded(
    X_pad,
    max_pad,
    n_timepoints,
    weights,
    length,
    bias,
    dilation,
    padding,
    num_channel_indices,
    channel_indices,
    sums,
):
    """Apply a multivariate kernel on a zero-padded series using SIMD blocks."""
    sums_u32 = sums.view(np.uint32)
    span = (length - 1) * dilation
    output_length = (n_timepoints + (2 * padding)) - span
    p0 = max_pad - padding

    _ppv = 0
    max_k = int32(-2139095041)

    t = 0
    while t + 32 <= output_length:
        for ii in range(32):
            sums[ii] = bias
        base = p0 + t
        for j in range(length):
            for k in range(num_channel_indices):
                wkj = weights[k, j]
                ch = channel_indices[k]
                for ii in range(32):
                    sums[ii] = sums[ii] + wkj * X_pad[ch, base + ii]
            base += dilation
        for ii in range(32):
            u = sums_u32[ii]
            if (u & uint32(0x7FFFFFFF)) <= uint32(0x7F800000):
                k = int32(u ^ ((uint32(0) - (u >> uint32(31))) & uint32(0x7FFFFFFF)))
                max_k = k if k > max_k else max_k
                _ppv += 1 if int32(u) > 0 else 0
        t += 32

    while t < output_length:
        s = bias
        base = p0 + t
        for j in range(length):
            for k in range(num_channel_indices):
                s = s + weights[k, j] * X_pad[channel_indices[k], base]
            base += dilation
        sums[0] = s
        u0 = sums_u32[0]
        if (u0 & uint32(0x7FFFFFFF)) <= uint32(0x7F800000):
            k0 = int32(u0 ^ ((uint32(0) - (u0 >> uint32(31))) & uint32(0x7FFFFFFF)))
            if k0 > max_k:
                max_k = k0
            if int32(u0) > 0:
                _ppv += 1
        t += 1

    max_u = uint32(max_k) ^ (
        (uint32(0) - (uint32(max_k) >> uint32(31))) & uint32(0x7FFFFFFF)
    )
    max_f = np.int32(max_u).view(np.float32)
    return np.float32(_ppv / output_length), max_f


@njit(fastmath=True, cache=True)
def _apply_kernels_series(
    X_i,
    weights,
    lengths,
    biases,
    dilations,
    paddings,
    num_channel_indices,
    channel_indices,
    max_pad,
    out_row,
):
    n_columns, n_timepoints = X_i.shape
    num_kernels = len(lengths)

    X_pad = np.empty((n_columns, n_timepoints + 2 * max_pad + 16), dtype=np.float32)
    for ch in range(n_columns):
        for k in range(max_pad):
            X_pad[ch, k] = np.float32(0.0)
            X_pad[ch, max_pad + n_timepoints + k] = np.float32(0.0)
        for t in range(n_timepoints):
            X_pad[ch, max_pad + t] = X_i[ch, t]

    sums = np.empty(64, dtype=np.float32)

    a1 = 0  # for weights
    a2 = 0  # for channel_indices
    a3 = 0  # for features

    for j in range(num_kernels):
        b1 = a1 + num_channel_indices[j] * lengths[j]
        b2 = a2 + num_channel_indices[j]

        if num_channel_indices[j] == 1:
            ppv, mx = _apply_kernel_univariate_padded(
                X_pad[channel_indices[a2]],
                max_pad,
                n_timepoints,
                weights[a1:b1],
                lengths[j],
                biases[j],
                dilations[j],
                paddings[j],
                sums,
            )
        else:
            _weights = weights[a1:b1].reshape((num_channel_indices[j], lengths[j]))
            ppv, mx = _apply_kernel_multivariate_padded(
                X_pad,
                max_pad,
                n_timepoints,
                _weights,
                lengths[j],
                biases[j],
                dilations[j],
                paddings[j],
                num_channel_indices[j],
                channel_indices[a2:b2],
                sums,
            )

        out_row[a3] = ppv
        out_row[a3 + 1] = mx

        a1 = b1
        a2 = b2
        a3 += 2


@njit(
    "float32[:,:](float32[:,:,:],Tuple((float32[::1],int32[:],float32[:],"
    "int32[:],int32[:],int32[:],int32[:])))",
    parallel=True,
    fastmath=True,
    cache=True,
)
def _apply_kernels(X, kernels):
    (
        weights,
        lengths,
        biases,
        dilations,
        paddings,
        num_channel_indices,
        channel_indices,
    ) = kernels

    n_instances, _, _ = X.shape
    num_kernels = len(lengths)

    max_pad = 0
    for j in range(num_kernels):
        if paddings[j] > max_pad:
            max_pad = paddings[j]

    _X = np.empty(
        (n_instances, num_kernels * 2), dtype=np.float32
    )  # 2 features per kernel

    for i in prange(n_instances):
        _apply_kernels_series(
            X[i],
            weights,
            lengths,
            biases,
            dilations,
            paddings,
            num_channel_indices,
            channel_indices,
            max_pad,
            _X[i],
        )

    return _X
