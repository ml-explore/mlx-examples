# Copyright © 2026 Apple Inc.

"""
Rotary Position Embedding (RoPE) for 3D video transformers.

Implements 3-axis RoPE for temporal, height, and width dimensions.
Uses mx.fast.rope or a fused Metal kernel for packed QKV projections.
"""

import math
import re
from functools import lru_cache
from typing import Tuple

import mlx.core as mx
from einops import rearrange


def get_rope_dimensions(head_dim: int) -> Tuple[int, int, int]:
    """
    Get the dimension split for 3D RoPE.

    - Frame: d - 4*(d//6)
    - Height: 2*(d//6)
    - Width: 2*(d//6)
    """
    d = head_dim
    frame_dim = d - 4 * (d // 6)
    height_dim = 2 * (d // 6)
    width_dim = 2 * (d // 6)
    return frame_dim, height_dim, width_dim


@mx.compile
def _rope_3d(x, f, h, w, frame_dim, height_dim, width_dim, theta):
    B = x.shape[0]

    x_frame = x[..., :frame_dim]
    x_height = x[..., frame_dim : frame_dim + height_dim]
    x_width = x[..., frame_dim + height_dim :]

    # Frame RoPE
    x_frame = rearrange(x_frame, "B (f hw) n d -> (B hw) n f d", f=f)
    x_frame = mx.fast.rope(
        x_frame, dims=frame_dim, traditional=True, base=theta, scale=1.0, offset=0
    )
    x_frame = rearrange(x_frame, "(B hw) n f d -> B (f hw) n d", B=B, f=f)

    # Height RoPE
    x_height = rearrange(x_height, "B (f h w) n d -> (B f w) n h d", f=f, h=h, w=w)
    x_height = mx.fast.rope(
        x_height, dims=height_dim, traditional=True, base=theta, scale=1.0, offset=0
    )
    x_height = rearrange(x_height, "(B f w) n h d -> B (f h w) n d", B=B, f=f, w=w)

    # Width RoPE
    x_width = rearrange(x_width, "B (f h w) n d -> (B f h) n w d", f=f, h=h, w=w)
    x_width = mx.fast.rope(
        x_width, dims=width_dim, traditional=True, base=theta, scale=1.0, offset=0
    )
    x_width = rearrange(x_width, "(B f h) n w d -> B (f h w) n d", B=B, f=f, h=h)

    return mx.concatenate([x_frame, x_height, x_width], axis=-1)


def rope_apply(
    x: mx.array,
    grid_sizes: list,
    head_dim: int,
    theta: float = 10000.0,
) -> mx.array:
    """
    Apply 3D RoPE using mx.fast.rope with reshapes.

    Args:
        x: Tensor of shape [B, L, H, D]
        grid_sizes: List of [frames, height, width] per batch element
        head_dim: Dimension per attention head
        theta: RoPE base frequency

    Returns:
        Rotated tensor with same shape as x
    """
    f, h, w = grid_sizes[0]

    frame_dim, height_dim, width_dim = get_rope_dimensions(head_dim)

    return _rope_3d(x, f, h, w, frame_dim, height_dim, width_dim, theta)


# MLX 0.32.5 fixed vmap and JVP over custom kernels (ml-explore/mlx#4612).
_can_fuse = mx.metal.is_available() and tuple(
    map(int, re.findall(r"\d+", mx.__version__)[:3])
) >= (0, 32, 5)


# One threadgroup normalizes a full query or key row across all heads.
_norm_rope_source = """
    constexpr uint groups = Threads / 32;
    constexpr uint steps = (Dim + 4 * Threads - 1) / (4 * Threads);
    uint col = thread_position_in_grid.x * 4;
    uint row = thread_position_in_grid.y;
    uint is_key = thread_position_in_grid.z;
    uint lane = thread_index_in_simdgroup;
    uint simd = simdgroup_index_in_threadgroup;
    auto weight = is_key ? wk : wq;
    auto out = (is_key ? k : q) + size_t(row) * Dim;
    auto x = qkv + (size_t(row) * 3 + is_key) * Dim;

    // Match MLX RMSNorm's four values per thread and reduction order.
    float values[steps][4];
    float sum = 0;
    for (uint i = 0; i < steps; i++) {
        uint start = col + 4 * Threads * i;
        if (start >= Dim) break;
        for (uint j = 0; j < 4; j++) {
            float v = x[start + j];
            values[i][j] = v;
            sum += v * v;
        }
    }
    threadgroup float partials[groups];
    sum = simd_sum(sum);
    if (lane == 0) partials[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < groups ? partials[lane] : 0.0f);
    float inv = metal::precise::rsqrt(sum / Dim + eps);

    // Each 128-wide head has 22 frame, 21 height and 21 width pairs.
    uint token = row % qkv_shape[1];
    uint y = token / width;
    for (uint i = 0; i < steps; i++) {
        uint start = col + 4 * Threads * i;
        if (start >= Dim) break;
        for (uint j = 0; j < 4; j += 2) {
            uint offset = start + j;
            uint pair = (offset % 128) / 2;
            uint pos = pair < 22 ? y / height :
                       pair < 43 ? y % height : token % width;
            uint axis_start = pair < 22 ? 0 : pair < 43 ? 22 : 43;
            float freq = float(pair - axis_start) / (pair < 22 ? 22 : 21);
            float angle = pos * metal::exp2(-freq * log2_base);
            float c = metal::fast::cos(angle);
            float s = metal::fast::sin(angle);

            // Round after normalization and weighting, just as in RMSNorm.
            float a = T(T(values[i][j] * inv) * T(weight[offset]));
            float b = T(T(values[i][j + 1] * inv) * T(weight[offset + 1]));
            out[offset] = T(a * c - b * s);
            out[offset + 1] = T(a * s + b * c);
        }
    }
"""


@lru_cache(maxsize=1)
def _get_norm_rope_kernel():
    return mx.fast.metal_kernel(
        name="wan_qk_norm_rope",
        input_names=["qkv", "wq", "wk", "height", "width", "eps", "log2_base"],
        output_names=["q", "k"],
        source=_norm_rope_source,
    )


def qk_norm_rope(qkv, norm_q, norm_k, grid_sizes, head_dim):
    """Normalize and rotate Q and K directly from the packed projection."""
    batch, length, packed_dim = qkv.shape
    dim = packed_dim // 3
    shape = (batch, length, dim // head_dim, head_dim)
    frames, height, width = grid_sizes[0]
    eps_q, eps_k = norm_q.eps, norm_k.eps
    wq, wk = norm_q.weight, norm_k.weight

    def reference(x, wq, wk):
        q, k, _ = mx.split(x, 3, axis=-1)
        q = mx.fast.rms_norm(q, wq, eps_q).reshape(shape)
        k = mx.fast.rms_norm(k, wk, eps_k).reshape(shape)
        return rope_apply(q, grid_sizes, head_dim), rope_apply(k, grid_sizes, head_dim)

    if not (
        _can_fuse
        and mx.default_device() == mx.gpu
        and head_dim == 128
        and dim in (1536, 5120)
        and packed_dim == 3 * dim
        and wq.shape == wk.shape == (dim,)
        and eps_q == eps_k
        and wq.dtype == wk.dtype
        and wq.dtype in (mx.float16, mx.bfloat16, mx.float32)
        and qkv.dtype in (mx.float16, mx.bfloat16, mx.float32)
        and batch > 0
        and min(frames, height, width) > 0
        and length == frames * height * width
    ):
        return reference(qkv, wq, wk)

    @mx.custom_function
    def fused(x, wq, wk):
        dtype = mx.result_type(x, wq)
        threads = min(dim // 4, 1024)
        kernel = _get_norm_rope_kernel()
        return tuple(
            kernel(
                inputs=[x, wq, wk, height, width, eps_q, math.log2(10000.0)],
                template=[("T", dtype), ("Dim", dim), ("Threads", threads)],
                grid=(threads, batch * length, 2),
                threadgroup=(threads, 1, 1),
                output_shapes=[shape, shape],
                output_dtypes=[dtype, dtype],
            )
        )

    # Keep the native MLX transforms for training and vectorization.
    @fused.vjp
    def vjp(primals, cotangents, _):
        return mx.vjp(reference, primals, cotangents)[1]

    @fused.jvp
    def jvp(primals, tangents):
        tangents = [
            mx.zeros_like(x) if dx is None else dx for x, dx in zip(primals, tangents)
        ]
        return mx.jvp(reference, primals, tangents)[1]

    @fused.vmap
    def vmap(inputs, axes):
        return mx.vmap(reference, in_axes=axes)(*inputs), (0, 0)

    return fused(qkv, wq, wk)
