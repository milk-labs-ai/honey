"""Bit-exact RHT-128 2-bit Lloyd-Max (g=128, Q8 group scale + FP16 row super-scale) codec.

Storage layout per row of length `in_dim` (must be divisible by 128):
  - `packed`:    uint8  [(*leading), in_dim // 4]   (4 2-bit codes per byte, LSB-first)
  - `qscales`:   uint8  [(*leading), in_dim // 128] (8-bit group scale in 1..255)
  - `row_scale`: float16 [(*leading), 1]            (per-row FP16 super-scale)
Effective bit-width on Qwen4-35B-A3B MoE experts:
  - gate_up_proj [256, 1024, 2048]: 2 + 8/128 + 16/2048 = 2.0703 bpw
  - down_proj    [256, 2048,  512]: 2 + 8/128 + 16/512  = 2.0938 bpw
  - param-weighted average across all 80 MoE tensors:   = 2.0781 bpw (7.79 GiB total)
RHT-128 signs are deterministically regenerated from blake2b(orig_key) (zero extra bytes).
"""

from __future__ import annotations

import torch

from .hadamard import LLOYD_MAX_2BIT, apply_blockwise_hadamard, deterministic_signs

FORMAT_VERSION_RHT2 = "rht128-lloyd2-g128-q8-v1"
GROUP_SIZE_RHT2 = 128


def pack_2bit(codes: torch.Tensor) -> torch.Tensor:
    """Pack uint8 codes in 0..3 (last dim divisible by 4) into uint8 bytes (4 codes/byte, LSB-first)."""
    if codes.shape[-1] % 4 != 0:
        raise ValueError(f"Last dim must be divisible by 4, got {codes.shape[-1]}")
    u = codes.reshape(*codes.shape[:-1], -1, 4).to(torch.uint8)
    return (u[..., 0] | (u[..., 1] << 2) | (u[..., 2] << 4) | (u[..., 3] << 6)).contiguous()


def unpack_2bit(packed: torch.Tensor) -> torch.Tensor:
    """Unpack uint8 bytes back to uint8 codes in 0..3."""
    b = packed.unsqueeze(-1)
    shifts = torch.tensor([0, 2, 4, 6], dtype=torch.uint8, device=packed.device)
    return ((b >> shifts) & 0x3).reshape(*packed.shape[:-1], -1)


def quantize_rht128_2bit_q8(
    weight: torch.Tensor,
    orig_key: str,
    group_size: int = GROUP_SIZE_RHT2,
    n_iters: int = 4,
    chunk_rows: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Quantize an N-D BF16/FP32 weight tensor into (packed_u8, qscales_u8, row_scale_f16, rse)."""
    if weight.ndim < 2:
        raise ValueError(f"Expected ndim >= 2, got {tuple(weight.shape)}")
    leading = weight.shape[:-1]
    in_dim = weight.shape[-1]
    if in_dim % group_size != 0 or in_dim % 128 != 0:
        raise ValueError(f"in_dim ({in_dim}) must be divisible by 128 and group_size ({group_size})")

    total_rows = 1
    for d in leading:
        total_rows *= d
    w2d = weight.reshape(total_rows, in_dim)
    num_groups = in_dim // group_size

    signs = deterministic_signs(in_dim, orig_key)
    cb = torch.tensor(LLOYD_MAX_2BIT, dtype=torch.float32)
    mids = 0.5 * (cb[:-1] + cb[1:])

    packed_out = torch.empty((total_rows, in_dim // 4), dtype=torch.uint8)
    qscales_out = torch.empty((total_rows, num_groups), dtype=torch.uint8)
    row_scale_out = torch.empty((total_rows, 1), dtype=torch.float16)

    sq_err = 0.0
    sq_norm = 0.0

    for r0 in range(0, total_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, total_rows)
        chunk = w2d[r0:r1]
        w_rot = apply_blockwise_hadamard(chunk, 128, signs=signs, inverse=False)
        g = w_rot.to(torch.float32).reshape(-1, num_groups, group_size)

        s = g.square().mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-7)
        for _ in range(n_iters):
            idx = torch.bucketize(g / s, mids)
            q = cb[idx]
            denom = q.square().sum(dim=-1, keepdim=True).clamp(min=1e-12)
            s = ((g * q).sum(dim=-1, keepdim=True) / denom).clamp(min=1e-7)

        # Quantize group scales to uint8 with per-row FP16 super-scale
        rmax_f16 = s.amax(dim=1, keepdim=True).clamp(min=1e-7).to(torch.float16)
        rmax_f32 = rmax_f16.to(torch.float32)
        qs_u8 = torch.clamp(torch.round(s / rmax_f32 * 255.0), 1.0, 255.0).to(torch.uint8)
        s_eff = (qs_u8.to(torch.float32) * (rmax_f32 / 255.0)).clamp(min=1e-7)

        idx = torch.bucketize(g / s_eff, mids).to(torch.uint8)
        packed_out[r0:r1] = pack_2bit(idx.reshape(-1, in_dim))
        qscales_out[r0:r1] = qs_u8.squeeze(-1)
        row_scale_out[r0:r1] = rmax_f16.squeeze(-1)

        # Exact reconstruction error
        q_rot = (cb[idx.long()] * s_eff).reshape(-1, in_dim)
        w_hat = apply_blockwise_hadamard(q_rot, 128, signs=signs, inverse=True).to(torch.bfloat16)
        orig64 = chunk.to(torch.float64)
        diff64 = orig64 - w_hat.to(torch.float64)
        sq_err += float((diff64 * diff64).sum().item())
        sq_norm += float((orig64 * orig64).sum().item())

    rse = (sq_err / sq_norm) if sq_norm > 0.0 else 0.0
    return (
        packed_out.reshape(*leading, in_dim // 4).contiguous(),
        qscales_out.reshape(*leading, num_groups).contiguous(),
        row_scale_out.reshape(*leading, 1).contiguous(),
        rse,
    )


def dequantize_rht128_2bit_q8(
    packed: torch.Tensor,
    qscales: torch.Tensor,
    row_scale: torch.Tensor,
    orig_key: str,
    group_size: int = GROUP_SIZE_RHT2,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Reconstruct N-D weight tensor from (packed_u8, qscales_u8, row_scale_f16)."""
    leading = qscales.shape[:-1]
    num_groups = qscales.shape[-1]
    in_dim = num_groups * group_size
    total_rows = 1
    for d in leading:
        total_rows *= d

    cb = torch.tensor(LLOYD_MAX_2BIT, dtype=torch.float32, device=packed.device)
    codes = unpack_2bit(packed.reshape(total_rows, -1)).long().reshape(total_rows, num_groups, group_size)
    s_eff = qscales.reshape(total_rows, num_groups, 1).to(torch.float32) * (
        row_scale.reshape(total_rows, 1, 1).to(torch.float32) / 255.0
    )
    q_rot = (cb[codes] * s_eff).reshape(total_rows, in_dim)
    signs = deterministic_signs(in_dim, orig_key).to(packed.device)
    w_hat = apply_blockwise_hadamard(q_rot, 128, signs=signs, inverse=True)
    return w_hat.to(dtype).reshape(*leading, in_dim)
