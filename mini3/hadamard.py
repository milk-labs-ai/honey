"""Exact orthogonal blockwise Walsh-Hadamard transform (FWHT) and 2/3-bit quantizers.

Implements Sylvester Walsh-Hadamard orthogonal matrices H_B (H_B^T H_B = I, zero
stored parameters) with optional deterministic Rademacher sign flips D = diag(+-1),
plus unrotated and Hadamard-rotated 2-bit and 3-bit groupwise quantizers.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache

import torch

from .codec import dequantize_tensor, quantize_tensor_chunked

# Exact Lloyd-Max optimal codebooks for standard normal N(0, 1)
# 2-bit (4 levels): MSE = 0.11748 on N(0, 1)
LLOYD_MAX_2BIT = (-1.5104176, -0.4527800, 0.4527800, 1.5104176)
# 3-bit (8 levels): MSE = 0.03454 on N(0, 1)
LLOYD_MAX_3BIT = (
    -2.1519457,
    -1.3439093,
    -0.7560052,
    -0.2450942,
    0.2450942,
    0.7560052,
    1.3439093,
    2.1519457,
)
# Centered uniform grids
UNIFORM_2BIT = (-1.5, -0.5, 0.5, 1.5)
UNIFORM_3BIT = (-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5)


@lru_cache(maxsize=16)
def hadamard_matrix(block_size: int) -> torch.Tensor:
    """Return normalized Sylvester Walsh-Hadamard matrix H of shape [B, B] in FP32.

    Satisfies H == H.T and H.T @ H == I exactly up to FP32 precision.
    """
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a power of 2, got {block_size}")
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < block_size:
        top = torch.cat([h, h], dim=1)
        bot = torch.cat([h, -h], dim=1)
        h = torch.cat([top, bot], dim=0)
    return (h / (block_size ** 0.5)).contiguous()


def fwht_butterfly(x: torch.Tensor, block_size: int) -> torch.Tensor:
    """Reference O(N log B) in-place butterfly FWHT along the last dimension."""
    if x.shape[-1] % block_size != 0:
        raise ValueError(f"Last dim {x.shape[-1]} not divisible by block_size {block_size}")
    orig_shape = x.shape
    y = x.to(torch.float32).reshape(-1, block_size).clone()
    h = 1
    while h < block_size:
        y = y.view(-1, block_size // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack([a + b, a - b], dim=2).reshape(-1, block_size)
        h *= 2
    y *= block_size ** -0.5
    return y.reshape(orig_shape)


def deterministic_signs(dim: int, key: str) -> torch.Tensor:
    """Deterministic Rademacher sign vector in {-1.0, +1.0} of length `dim` (0 stored params)."""
    seed = int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "little")
    g = torch.Generator().manual_seed(seed & ((1 << 63) - 1))
    bits = torch.randint(0, 2, (dim,), generator=g, dtype=torch.int8)
    return (bits.to(torch.float32) * 2.0 - 1.0).contiguous()


def apply_blockwise_hadamard(
    w: torch.Tensor,
    block_size: int,
    signs: torch.Tensor | None = None,
    inverse: bool = False,
) -> torch.Tensor:
    """Apply exact orthogonal blockwise Walsh-Hadamard transform along last dimension.

    Forward:  W' = (W * signs) @ H^T
    Inverse:  W  = (W' @ H) * signs
    Since H = H^T = H^{-1}, (W @ H^T) @ H == W.
    """
    in_dim = w.shape[-1]
    eff_block = min(block_size, in_dim)
    if in_dim % eff_block != 0:
        raise ValueError(f"in_dim {in_dim} not divisible by block_size {eff_block}")
    h = hadamard_matrix(eff_block).to(device=w.device, dtype=torch.float32)
    orig_shape = w.shape
    x = w.to(torch.float32)
    if signs is not None:
        signs = signs.to(device=w.device, dtype=torch.float32)
    if not inverse:
        if signs is not None:
            x = x * signs
        y = torch.matmul(x.reshape(-1, eff_block), h)
        return y.reshape(orig_shape)
    else:
        y = torch.matmul(x.reshape(-1, eff_block), h).reshape(orig_shape)
        if signs is not None:
            y = y * signs
        return y


def quantize_dequantize_rtn_2bit_maxabs(
    w: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """2-bit centered uniform RTN with unclipped max-abs FP16 scale: levels {-1.5, -0.5, 0.5, 1.5}."""
    orig_shape = w.shape
    in_dim = w.shape[-1]
    num_groups = in_dim // group_size
    w32 = w.to(torch.float32).reshape(-1, num_groups, group_size)
    max_abs = w32.abs().amax(dim=-1)
    scales = torch.clamp(max_abs / 1.5, min=1e-7).to(torch.float16).to(torch.float32).unsqueeze(-1)
    u = torch.clamp(torch.round(w32 / scales + 1.5), 0.0, 3.0)
    w_hat = (u - 1.5) * scales
    return w_hat.reshape(orig_shape)


def quantize_dequantize_codebook_mse(
    w: torch.Tensor,
    codebook: tuple[float, ...],
    group_size: int = 128,
    n_iters: int = 4,
    scale_dtype: torch.dtype = torch.float16,
    chunk_rows: int = 8192,
) -> torch.Tensor:
    """Groupwise symmetric codebook quantizer with alternating MSE-optimal scale per group.

    Works for 2-bit (4 levels) or 3-bit (8 levels), uniform or Lloyd-Max, with zero
    extra parameters beyond one scale per group.
    """
    orig_shape = w.shape
    in_dim = w.shape[-1]
    num_groups = in_dim // group_size
    w2d = w.to(torch.float32).reshape(-1, in_dim)
    total_rows = w2d.shape[0]
    out = torch.empty_like(w2d)

    cb = torch.tensor(codebook, dtype=torch.float32)
    # Midpoints for fast nearest-centroid assignment
    mids = 0.5 * (cb[:-1] + cb[1:])
    # Initial scale: rms(w) / rms(cb_unit) -> for Lloyd-Max N(0,1), rms(cb) ~ 0.94; for uniform 2-bit, ~0.996
    init_scale_factor = 1.0 if len(codebook) == 4 and abs(cb[0] + 1.5104) < 0.01 else (
        0.9957 if len(codebook) == 4 else (
            1.0 if abs(cb[0] + 2.1519) < 0.01 else 0.5860
        )
    )

    for r0 in range(0, total_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, total_rows)
        g = w2d[r0:r1].reshape(-1, num_groups, group_size)
        rms = g.square().mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-7)
        s = rms * init_scale_factor
        for _ in range(n_iters):
            idx = torch.bucketize(g / s, mids)
            q = cb[idx]
            denom = q.square().sum(dim=-1, keepdim=True).clamp(min=1e-12)
            s = (g * q).sum(dim=-1, keepdim=True) / denom
            s = s.clamp(min=1e-7)
        # Round scale to stored precision, then do final assignment with stored scale
        s_stored = s.to(scale_dtype).to(torch.float32).clamp(min=1e-7)
        idx = torch.bucketize(g / s_stored, mids)
        q = cb[idx]
        out[r0:r1] = (q * s_stored).reshape(-1, in_dim)

    return out.reshape(orig_shape)


def quantize_dequantize_asym_2bit_mse(
    w: torch.Tensor,
    group_size: int = 128,
    n_iters: int = 4,
    chunk_rows: int = 8192,
) -> torch.Tensor:
    """2-bit asymmetric affine quantizer: w_hat = u * s + z, u in {0, 1, 2, 3}, FP16 s & z."""
    orig_shape = w.shape
    in_dim = w.shape[-1]
    num_groups = in_dim // group_size
    w2d = w.to(torch.float32).reshape(-1, in_dim)
    total_rows = w2d.shape[0]
    out = torch.empty_like(w2d)

    for r0 in range(0, total_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, total_rows)
        g = w2d[r0:r1].reshape(-1, num_groups, group_size)
        mean = g.mean(dim=-1, keepdim=True)
        std = (g - mean).square().mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-7)
        s = std * 0.9957
        z = mean - 1.5 * s
        for _ in range(n_iters):
            u = torch.clamp(torch.round((g - z) / s), 0.0, 3.0)
            # Closed-form 2x2 least squares for (s, z) minimizing ||g - (u*s + z)||^2
            u_mean = u.mean(dim=-1, keepdim=True)
            g_mean = g.mean(dim=-1, keepdim=True)
            du = u - u_mean
            dg = g - g_mean
            var_u = du.square().sum(dim=-1, keepdim=True)
            s_new = torch.where(var_u > 1e-12, (du * dg).sum(dim=-1, keepdim=True) / var_u.clamp(min=1e-12), s)
            s = s_new.clamp(min=1e-7)
            z = g_mean - s * u_mean
        s_stored = s.to(torch.float16).to(torch.float32).clamp(min=1e-7)
        z_stored = z.to(torch.float16).to(torch.float32)
        u = torch.clamp(torch.round((g - z_stored) / s_stored), 0.0, 3.0)
        out[r0:r1] = (u * s_stored + z_stored).reshape(-1, in_dim)

    return out.reshape(orig_shape)


def quantize_dequantize_mini3(w: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    """Exact Mini 3-bit RTN quantize + dequantize in FP32."""
    packed, scales, _ = quantize_tensor_chunked(w.to(torch.bfloat16), group_size=group_size, chunk_rows=8192)
    return dequantize_tensor(packed, scales, group_size=group_size, dtype=torch.float32)


def rotated_reconstruct(
    w_bf16: torch.Tensor,
    quant_fn,
    block_size: int | None = 128,
    randomize_key: str | None = None,
) -> torch.Tensor:
    """Apply optional blockwise FWHT, quantize+dequantize, invert FWHT, return BF16."""
    if block_size is None:
        return quant_fn(w_bf16.to(torch.float32)).to(torch.bfloat16)
    signs = deterministic_signs(w_bf16.shape[-1], randomize_key) if randomize_key is not None else None
    w_rot = apply_blockwise_hadamard(w_bf16, block_size=block_size, signs=signs, inverse=False)
    w_rot_hat = quant_fn(w_rot)
    w_hat = apply_blockwise_hadamard(w_rot_hat, block_size=block_size, signs=signs, inverse=True)
    return w_hat.to(torch.bfloat16)
