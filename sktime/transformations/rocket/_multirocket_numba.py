"""Isolated numba imports for MultiRocket."""

import numpy as np
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.utils.numba.njit import njit

if _check_soft_dependencies("numba", severity="none"):
    from numba import prange, uint32


@njit(fastmath=False, parallel=True, cache=True)
def _nan_to_num_inplace(X):
    """Replace NaN with 0 and +/-inf with finite float32 bounds in-place."""
    n_rows, n_cols = X.shape
    max_f32 = np.float32(np.finfo(np.float32).max)
    for i in prange(n_rows):
        for j in range(n_cols):
            v = X[i, j]
            if not np.isfinite(v):
                if np.isnan(v):
                    X[i, j] = np.float32(0.0)
                elif v > 0:
                    X[i, j] = max_f32
                else:
                    X[i, j] = -max_f32


@njit(fastmath=False, cache=True)
def _radix_sort_f32(
    vals, offset, n, idx_out, sorted_vals, keys, keys_tmp, idx_tmp, counts
):
    """4-pass 8-bit LSD ping-pong radix sort on finite float32 vals[offset:offset+n].

    Produces strictly IEEE-754 ordered indices in idx_out[:n_valid] and values in
    sorted_vals[:n_valid], normalizing -0.0 to +0.0 and skipping NaNs.
    """
    v_u32 = vals.view(np.uint32)
    n_valid = 0
    for i in range(n):
        u = v_u32[offset + i]
        if (u & uint32(0x7FFFFFFF)) > uint32(0x7F800000):
            continue
        if u == uint32(0x80000000):
            u = uint32(0)
        mask = uint32(0xFFFFFFFF) if (u & uint32(0x80000000)) else uint32(0x80000000)
        keys[n_valid] = u ^ mask
        idx_out[n_valid] = i
        n_valid += 1

    if n_valid == 0:
        return 0

    src_k = keys
    dst_k = keys_tmp
    src_i = idx_out
    dst_i = idx_tmp
    for p in range(4):
        shift = uint32(p * 8)
        for b in range(256):
            counts[b] = 0
        for i in range(n_valid):
            counts[(src_k[i] >> shift) & uint32(0xFF)] += 1
        s = 0
        for b in range(256):
            c = counts[b]
            counts[b] = s
            s += c
        if p == 3:
            for i in range(n_valid):
                k = src_k[i]
                bucket = (k >> shift) & uint32(0xFF)
                pos = counts[bucket]
                counts[bucket] = pos + 1
                dst_k[pos] = k
                dst_i[pos] = src_i[i]
                sorted_vals[pos] = vals[offset + src_i[i]]
            src_i, dst_i = dst_i, src_i
        else:
            for i in range(n_valid):
                k = src_k[i]
                bucket = (k >> shift) & uint32(0xFF)
                pos = counts[bucket]
                counts[bucket] = pos + 1
                dst_k[pos] = k
                dst_i[pos] = src_i[i]
            src_k, dst_k = dst_k, src_k
            src_i, dst_i = dst_i, src_i
    if src_i is not idx_out:
        for i in range(n_valid):
            idx_out[i] = src_i[i]
    return n_valid


@njit(fastmath=False, cache=True)
def _insertion_argsort_f32(arr, start, n, ord_out):
    for i in range(n):
        ord_out[i] = i
    for i in range(1, n):
        key_idx = ord_out[i]
        key_val = arr[start + key_idx]
        j = i - 1
        while j >= 0 and arr[start + ord_out[j]] > key_val:
            ord_out[j + 1] = ord_out[j]
            j -= 1
        ord_out[j + 1] = key_idx


@njit(fastmath=False, cache=True)
def _pool_multirocket(
    C,
    offset,
    n_c,
    biases,
    feature_index_start,
    num_features_this_dilation,
    out0,
    out1,
    out2,
    out3,
    keys,
    keys_tmp,
    idx_buf,
    idx_tmp,
    sorted_vals,
    ord_b,
    suf_val,
    suf_idx,
    counts,
    prev_pos,
    next_pos,
    lspv_by_T,
    k_lo_arr,
    original_implementation,
):
    if n_c <= 0:
        for feature_count in range(num_features_this_dilation):
            fi = feature_index_start + feature_count
            out0[fi] = np.float32(0.0)
            out1[fi] = np.float32(0.0)
            out2[fi] = np.float32(0.0)
            out3[fi] = np.float32(-1.0)
        return

    use_radix = False
    if not original_implementation and (
        num_features_this_dilation >= 22
        or (n_c >= 600 and num_features_this_dilation * n_c >= 8000)
    ):
        has_nan_bias = False
        for bi in range(num_features_this_dilation):
            if np.isnan(biases[feature_index_start + bi]):
                has_nan_bias = True
                break
        if not has_nan_bias:
            n_valid = _radix_sort_f32(
                C, offset, n_c, idx_buf, sorted_vals, keys, keys_tmp, idx_tmp, counts
            )
            if n_valid == n_c:
                use_radix = True
                sv = np.float64(0.0)
                si = np.int64(0)
                for k in range(n_c - 1, -1, -1):
                    sv += sorted_vals[k]
                    si += idx_buf[k]
                    suf_val[k] = sv
                    suf_idx[k] = si

                _insertion_argsort_f32(
                    biases, feature_index_start, num_features_this_dilation, ord_b
                )

                k_lo = 0
                k_hi = 0
                for bi in range(num_features_this_dilation):
                    fi = feature_index_start + ord_b[bi]
                    b = biases[fi]
                    while k_lo < n_c and sorted_vals[k_lo] < b:
                        k_lo += 1
                    while k_hi < n_c and sorted_vals[k_hi] <= b:
                        k_hi += 1
                    k_lo_arr[bi] = k_lo
                    ppv = n_c - k_hi
                    if ppv > 0:
                        out0[fi] = np.float32(ppv / n_c)
                        out2[fi] = np.float32(
                            (suf_val[k_hi] + ppv * np.float64(b)) / ppv
                        )
                        out3[fi] = np.float32(suf_idx[k_hi] / ppv)
                    else:
                        out0[fi] = np.float32(0.0)
                        out2[fi] = np.float32(0.0)
                        out3[fi] = np.float32(-1.0)

                # Backward O(n_c) doubly-linked-list sweep for exact LSPV
                for j in range(n_c):
                    prev_pos[j] = j - 1
                    next_pos[j] = j + 1
                max_stretch = 1 if n_c > 1 else 0
                lspv_by_T[n_c] = max_stretch
                for k in range(n_c - 1, -1, -1):
                    u = idx_buf[k]
                    L = prev_pos[u]
                    R = next_pos[u]
                    next_pos[L] = R
                    prev_pos[R] = L
                    left_p = 0 if L == -1 else L
                    right_p = (n_c - 1) if R == n_c else R
                    g = right_p - left_p
                    if g > max_stretch:
                        max_stretch = g
                    lspv_by_T[k] = max_stretch

                for bi in range(num_features_this_dilation):
                    out1[feature_index_start + ord_b[bi]] = np.float32(
                        lspv_by_T[k_lo_arr[bi]]
                    )

    if not use_radix:
        _c = C[offset : offset + n_c]
        for feature_count in range(num_features_this_dilation):
            fi = feature_index_start + feature_count
            _bias = biases[fi]

            ppv = 0
            last_val = 0
            max_stretch = 0
            mean_index = 0
            mean = 0.0

            for j in range(n_c):
                v = _c[j]
                if v > _bias:
                    ppv += 1
                    mean_index += j
                    mean += v + _bias
                elif v < _bias:
                    stretch = j - last_val
                    if stretch > max_stretch:
                        max_stretch = stretch
                    last_val = j
            stretch = n_c - 1 - last_val
            if stretch > max_stretch:
                max_stretch = stretch

            out0[fi] = np.float32(ppv / n_c)
            out1[fi] = np.float32(max_stretch)
            out2[fi] = np.float32(mean / ppv if ppv > 0 else 0.0)
            out3[fi] = np.float32(mean_index / ppv if ppv > 0 else -1.0)


@njit(fastmath=True, cache=True)
def _transform_series(
    _X,
    _X1,
    indices,
    dilations,
    num_features_per_dilation,
    biases,
    dilations1,
    num_features_per_dilation1,
    biases1,
    num_kernels,
    num_dilations,
    num_dilations1,
    num_features,
    num_features1,
    n_features_per_transform,
    input_length,
    end_length1,
    original_implementation,
    features_row,
):
    A = -_X  # A = alpha * X = -X
    G = _X + _X + _X  # G = gamma * X = 3X
    max_nf = num_features if num_features >= num_features1 else num_features1
    max_nf_dil = 1
    for d_i in range(num_dilations):
        if num_features_per_dilation[d_i] > max_nf_dil:
            max_nf_dil = num_features_per_dilation[d_i]
    for d_i in range(num_dilations1):
        if num_features_per_dilation1[d_i] > max_nf_dil:
            max_nf_dil = num_features_per_dilation1[d_i]

    # Pre-allocate L1/L2-resident scratch buffers once per series
    buf = np.empty((4, max_nf), dtype=np.float32)

    # Scratch buffers for O(n log n) radix + backward-DLL pooling
    keys = np.empty(input_length, dtype=np.uint32)
    keys_tmp = np.empty(input_length, dtype=np.uint32)
    idx_buf = np.empty(input_length, dtype=np.int32)
    idx_tmp = np.empty(input_length, dtype=np.int32)
    sorted_vals = np.empty(input_length, dtype=np.float32)
    ord_b = np.empty(max_nf_dil, dtype=np.int32)
    suf_val = np.empty(input_length, dtype=np.float64)
    suf_idx = np.empty(input_length, dtype=np.int64)
    counts = np.empty(256, dtype=np.int32)
    prev_pos = np.empty(input_length + 1, dtype=np.int32)
    next_pos = np.empty(input_length + 1, dtype=np.int32)
    lspv_by_T = np.empty(input_length + 1, dtype=np.int32)
    k_lo_arr = np.empty(max_nf_dil, dtype=np.int32)

    # Base series
    feature_index_start = 0

    for dilation_index in range(num_dilations):
        _padding0 = dilation_index % 2

        dilation = dilations[dilation_index]
        padding = ((9 - 1) * dilation) // 2

        num_features_this_dilation = num_features_per_dilation[dilation_index]

        C_alpha = np.zeros(input_length, dtype=np.float32)
        C_alpha[:] = A

        C_gamma = np.zeros((9, input_length), dtype=np.float32)
        C_gamma[9 // 2] = G

        start = dilation
        end = input_length - padding

        for gamma_index in range(9 // 2):
            C_alpha[-end:] = C_alpha[-end:] + A[:end]
            C_gamma[gamma_index, -end:] = G[:end]

            end += dilation

        for gamma_index in range(9 // 2 + 1, 9):
            C_alpha[:-start] = C_alpha[:-start] + A[start:]
            C_gamma[gamma_index, :-start] = G[start:]

            start += dilation

        n_trimmed = input_length - 2 * padding

        for kernel_index in range(num_kernels):
            feature_index_end = feature_index_start + num_features_this_dilation

            _padding1 = (_padding0 + kernel_index) % 2

            index_0, index_1, index_2 = indices[kernel_index]

            C = C_alpha + C_gamma[index_0] + C_gamma[index_1] + C_gamma[index_2]

            if _padding1 == 0:
                _pool_multirocket(
                    C,
                    0,
                    input_length,
                    biases,
                    feature_index_start,
                    num_features_this_dilation,
                    buf[0],
                    buf[1],
                    buf[2],
                    buf[3],
                    keys,
                    keys_tmp,
                    idx_buf,
                    idx_tmp,
                    sorted_vals,
                    ord_b,
                    suf_val,
                    suf_idx,
                    counts,
                    prev_pos,
                    next_pos,
                    lspv_by_T,
                    k_lo_arr,
                    original_implementation,
                )
            else:
                _pool_multirocket(
                    C,
                    padding,
                    n_trimmed,
                    biases,
                    feature_index_start,
                    num_features_this_dilation,
                    buf[0],
                    buf[1],
                    buf[2],
                    buf[3],
                    keys,
                    keys_tmp,
                    idx_buf,
                    idx_tmp,
                    sorted_vals,
                    ord_b,
                    suf_val,
                    suf_idx,
                    counts,
                    prev_pos,
                    next_pos,
                    lspv_by_T,
                    k_lo_arr,
                    original_implementation,
                )

            feature_index_start = feature_index_end

    # Contiguous burst copy from L2 staging buffer to output
    for f in range(num_features):
        features_row[f] = buf[0, f]
        features_row[f + num_features] = buf[1, f]
        features_row[f + 2 * num_features] = buf[2, f]
        features_row[f + 3 * num_features] = buf[3, f]

    # First order difference
    A1 = -_X1  # A = alpha * X = -X
    G1 = _X1 + _X1 + _X1  # G = gamma * X = 3X
    len1 = input_length - 1

    feature_index_start = 0

    for dilation_index in range(num_dilations1):
        _padding0 = dilation_index % 2

        dilation = dilations1[dilation_index]
        padding = ((9 - 1) * dilation) // 2

        num_features_this_dilation = num_features_per_dilation1[dilation_index]

        C_alpha1 = np.zeros(len1, dtype=np.float32)
        C_alpha1[:] = A1

        C_gamma1 = np.zeros((9, len1), dtype=np.float32)
        C_gamma1[9 // 2] = G1

        start = dilation
        end = end_length1 - padding

        for gamma_index in range(9 // 2):
            C_alpha1[-end:] = C_alpha1[-end:] + A1[:end]
            C_gamma1[gamma_index, -end:] = G1[:end]

            end += dilation

        for gamma_index in range(9 // 2 + 1, 9):
            C_alpha1[:-start] = C_alpha1[:-start] + A1[start:]
            C_gamma1[gamma_index, :-start] = G1[start:]

            start += dilation

        n_trimmed1 = len1 - 2 * padding

        for kernel_index in range(num_kernels):
            feature_index_end = feature_index_start + num_features_this_dilation

            _padding1 = (_padding0 + kernel_index) % 2

            index_0, index_1, index_2 = indices[kernel_index]

            C = C_alpha1 + C_gamma1[index_0] + C_gamma1[index_1] + C_gamma1[index_2]

            if _padding1 == 0:
                _pool_multirocket(
                    C,
                    0,
                    len1,
                    biases1,
                    feature_index_start,
                    num_features_this_dilation,
                    buf[0],
                    buf[1],
                    buf[2],
                    buf[3],
                    keys,
                    keys_tmp,
                    idx_buf,
                    idx_tmp,
                    sorted_vals,
                    ord_b,
                    suf_val,
                    suf_idx,
                    counts,
                    prev_pos,
                    next_pos,
                    lspv_by_T,
                    k_lo_arr,
                    original_implementation,
                )
            else:
                _pool_multirocket(
                    C,
                    padding,
                    n_trimmed1,
                    biases1,
                    feature_index_start,
                    num_features_this_dilation,
                    buf[0],
                    buf[1],
                    buf[2],
                    buf[3],
                    keys,
                    keys_tmp,
                    idx_buf,
                    idx_tmp,
                    sorted_vals,
                    ord_b,
                    suf_val,
                    suf_idx,
                    counts,
                    prev_pos,
                    next_pos,
                    lspv_by_T,
                    k_lo_arr,
                    original_implementation,
                )

            feature_index_start = feature_index_end

    for f in range(num_features1):
        end = f + n_features_per_transform
        features_row[end] = buf[0, f]
        features_row[end + num_features] = buf[1, f]
        features_row[end + 2 * num_features] = buf[2, f]
        features_row[end + 3 * num_features] = buf[3, f]


@njit(
    "float32[:,:](float64[:,:],float64[:,:],Tuple((int32[:],int32[:],float32[:])),"
    "Tuple((int32[:],int32[:],float32[:])),boolean)",
    fastmath=True,
    parallel=True,
    cache=True,
)
def _transform(
    X,
    X1,
    parameters,
    parameters1,
    original_implementation=False,
):
    num_examples, input_length = X.shape

    dilations, num_features_per_dilation, biases = parameters
    dilations1, num_features_per_dilation1, biases1 = parameters1

    # equivalent to:
    # >>> from itertools import combinations
    # >>> indices = np.array(
    #   [_ for _ in combinations(np.arange(9), 3)], dtype = np.int32
    # )
    indices = np.array(
        (
            0,
            1,
            2,
            0,
            1,
            3,
            0,
            1,
            4,
            0,
            1,
            5,
            0,
            1,
            6,
            0,
            1,
            7,
            0,
            1,
            8,
            0,
            2,
            3,
            0,
            2,
            4,
            0,
            2,
            5,
            0,
            2,
            6,
            0,
            2,
            7,
            0,
            2,
            8,
            0,
            3,
            4,
            0,
            3,
            5,
            0,
            3,
            6,
            0,
            3,
            7,
            0,
            3,
            8,
            0,
            4,
            5,
            0,
            4,
            6,
            0,
            4,
            7,
            0,
            4,
            8,
            0,
            5,
            6,
            0,
            5,
            7,
            0,
            5,
            8,
            0,
            6,
            7,
            0,
            6,
            8,
            0,
            7,
            8,
            1,
            2,
            3,
            1,
            2,
            4,
            1,
            2,
            5,
            1,
            2,
            6,
            1,
            2,
            7,
            1,
            2,
            8,
            1,
            3,
            4,
            1,
            3,
            5,
            1,
            3,
            6,
            1,
            3,
            7,
            1,
            3,
            8,
            1,
            4,
            5,
            1,
            4,
            6,
            1,
            4,
            7,
            1,
            4,
            8,
            1,
            5,
            6,
            1,
            5,
            7,
            1,
            5,
            8,
            1,
            6,
            7,
            1,
            6,
            8,
            1,
            7,
            8,
            2,
            3,
            4,
            2,
            3,
            5,
            2,
            3,
            6,
            2,
            3,
            7,
            2,
            3,
            8,
            2,
            4,
            5,
            2,
            4,
            6,
            2,
            4,
            7,
            2,
            4,
            8,
            2,
            5,
            6,
            2,
            5,
            7,
            2,
            5,
            8,
            2,
            6,
            7,
            2,
            6,
            8,
            2,
            7,
            8,
            3,
            4,
            5,
            3,
            4,
            6,
            3,
            4,
            7,
            3,
            4,
            8,
            3,
            5,
            6,
            3,
            5,
            7,
            3,
            5,
            8,
            3,
            6,
            7,
            3,
            6,
            8,
            3,
            7,
            8,
            4,
            5,
            6,
            4,
            5,
            7,
            4,
            5,
            8,
            4,
            6,
            7,
            4,
            6,
            8,
            4,
            7,
            8,
            5,
            6,
            7,
            5,
            6,
            8,
            5,
            7,
            8,
            6,
            7,
            8,
        ),
        dtype=np.int32,
    ).reshape(84, 3)

    num_kernels = len(indices)
    num_dilations = len(dilations)
    num_dilations1 = len(dilations1)

    num_features = num_kernels * np.sum(num_features_per_dilation)
    num_features1 = num_kernels * np.sum(num_features_per_dilation1)

    features = np.empty(
        (num_examples, (num_features + num_features1) * 4),
        dtype=np.float32,
    )
    n_features_per_transform = np.int64(features.shape[1] / 2)

    # the original implementation sizes the differenced pass's convolution
    # windows from the undifferenced length; see the class docstring
    end_length1 = input_length if original_implementation else input_length - 1

    for example_index in prange(num_examples):
        _transform_series(
            X[example_index],
            X1[example_index],
            indices,
            dilations,
            num_features_per_dilation,
            biases,
            dilations1,
            num_features_per_dilation1,
            biases1,
            num_kernels,
            num_dilations,
            num_dilations1,
            num_features,
            num_features1,
            n_features_per_transform,
            input_length,
            end_length1,
            original_implementation,
            features[example_index],
        )

    return features


@njit(
    "float32[:](float64[:,:],int32[:],int32[:],float32[:],optional(int64))",
    fastmath=True,
    parallel=False,
    cache=True,
)
def _fit_biases(X, dilations, num_features_per_dilation, quantiles, seed):
    if seed is not None:
        np.random.seed(seed)

    num_examples, input_length = X.shape

    # equivalent to:
    # >>> from itertools import combinations
    # >>> indices = np.array(
    #   [_ for _ in combinations(np.arange(9), 3)], dtype = np.int32
    # )
    indices = np.array(
        (
            0,
            1,
            2,
            0,
            1,
            3,
            0,
            1,
            4,
            0,
            1,
            5,
            0,
            1,
            6,
            0,
            1,
            7,
            0,
            1,
            8,
            0,
            2,
            3,
            0,
            2,
            4,
            0,
            2,
            5,
            0,
            2,
            6,
            0,
            2,
            7,
            0,
            2,
            8,
            0,
            3,
            4,
            0,
            3,
            5,
            0,
            3,
            6,
            0,
            3,
            7,
            0,
            3,
            8,
            0,
            4,
            5,
            0,
            4,
            6,
            0,
            4,
            7,
            0,
            4,
            8,
            0,
            5,
            6,
            0,
            5,
            7,
            0,
            5,
            8,
            0,
            6,
            7,
            0,
            6,
            8,
            0,
            7,
            8,
            1,
            2,
            3,
            1,
            2,
            4,
            1,
            2,
            5,
            1,
            2,
            6,
            1,
            2,
            7,
            1,
            2,
            8,
            1,
            3,
            4,
            1,
            3,
            5,
            1,
            3,
            6,
            1,
            3,
            7,
            1,
            3,
            8,
            1,
            4,
            5,
            1,
            4,
            6,
            1,
            4,
            7,
            1,
            4,
            8,
            1,
            5,
            6,
            1,
            5,
            7,
            1,
            5,
            8,
            1,
            6,
            7,
            1,
            6,
            8,
            1,
            7,
            8,
            2,
            3,
            4,
            2,
            3,
            5,
            2,
            3,
            6,
            2,
            3,
            7,
            2,
            3,
            8,
            2,
            4,
            5,
            2,
            4,
            6,
            2,
            4,
            7,
            2,
            4,
            8,
            2,
            5,
            6,
            2,
            5,
            7,
            2,
            5,
            8,
            2,
            6,
            7,
            2,
            6,
            8,
            2,
            7,
            8,
            3,
            4,
            5,
            3,
            4,
            6,
            3,
            4,
            7,
            3,
            4,
            8,
            3,
            5,
            6,
            3,
            5,
            7,
            3,
            5,
            8,
            3,
            6,
            7,
            3,
            6,
            8,
            3,
            7,
            8,
            4,
            5,
            6,
            4,
            5,
            7,
            4,
            5,
            8,
            4,
            6,
            7,
            4,
            6,
            8,
            4,
            7,
            8,
            5,
            6,
            7,
            5,
            6,
            8,
            5,
            7,
            8,
            6,
            7,
            8,
        ),
        dtype=np.int32,
    ).reshape(84, 3)

    num_kernels = len(indices)
    num_dilations = len(dilations)

    num_features = num_kernels * np.sum(num_features_per_dilation)

    biases = np.empty(num_features, dtype=np.float32)
    C_alpha = np.empty(input_length, dtype=np.float32)
    C_gamma = np.empty((9, input_length), dtype=np.float32)

    feature_index_start = 0

    for dilation_index in range(num_dilations):
        dilation = dilations[dilation_index]
        padding = ((9 - 1) * dilation) // 2

        num_features_this_dilation = num_features_per_dilation[dilation_index]

        for kernel_index in range(num_kernels):
            feature_index_end = feature_index_start + num_features_this_dilation

            _X = X[np.random.randint(num_examples)]

            A = -_X  # A = alpha * X = -X
            G = _X + _X + _X  # G = gamma * X = 3X

            C_alpha[:] = A
            C_gamma[:] = np.float32(0.0)
            C_gamma[9 // 2] = G

            start = dilation
            end = input_length - padding

            for gamma_index in range(9 // 2):
                C_alpha[-end:] = C_alpha[-end:] + A[:end]
                C_gamma[gamma_index, -end:] = G[:end]

                end += dilation

            for gamma_index in range(9 // 2 + 1, 9):
                C_alpha[:-start] = C_alpha[:-start] + A[start:]
                C_gamma[gamma_index, :-start] = G[start:]

                start += dilation

            index_0, index_1, index_2 = indices[kernel_index]

            C = C_alpha + C_gamma[index_0] + C_gamma[index_1] + C_gamma[index_2]

            biases[feature_index_start:feature_index_end] = np.quantile(
                C, quantiles[feature_index_start:feature_index_end]
            )

            feature_index_start = feature_index_end

    return biases


def _fit_dilations(input_length, num_features, max_dilations_per_kernel):
    num_kernels = 84

    if num_features < 84:
        num_features = 84

    num_features_per_kernel = num_features // num_kernels
    true_max_dilations_per_kernel = min(
        num_features_per_kernel, max_dilations_per_kernel
    )
    multiplier = num_features_per_kernel / true_max_dilations_per_kernel

    max_exponent = np.log2((input_length - 1) / (9 - 1))
    dilations, num_features_per_dilation = np.unique(
        np.logspace(0, max_exponent, true_max_dilations_per_kernel, base=2).astype(
            np.int32
        ),
        return_counts=True,
    )
    num_features_per_dilation = (num_features_per_dilation * multiplier).astype(
        np.int32
    )  # this is a vector

    remainder = num_features_per_kernel - np.sum(num_features_per_dilation)
    i = 0
    while remainder > 0:
        num_features_per_dilation[i] += 1
        remainder -= 1
        i = (i + 1) % len(num_features_per_dilation)

    return dilations, num_features_per_dilation


# low-discrepancy sequence to assign quantiles to kernel/dilation combinations
def _quantiles(n):
    return np.array(
        [(_ * ((np.sqrt(5) + 1) / 2)) % 1 for _ in range(1, n + 1)], dtype=np.float32
    )
