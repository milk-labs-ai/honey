"""Mini 3-bit round-to-nearest (RTN) groupwise codec.

Binary format (per Mini-LLM-Handoff.docx):
- Group size: 128 contiguous columns within each output row of W[out, in].
- Scale: s = fp16(max(max(group) / 3, -min(group) / 4, 1e-7)), computed in FP32
  and rounded to FP16 before choosing codes.
- Codes: q = clamp(round_to_even(fp32(group) / fp32(s)), -4, 3), u = q + 4 in 0..7.
- Packing: 8 3-bit unsigned codes -> 3 bytes, little-endian (code j occupies bits 3j..3j+2).
  Codes [0, 1, 2, 3, 4, 5, 6, 7] pack to hex bytes 88 C6 FA.
- Storage: 48 code bytes + 2 FP16 scale bytes = 50 bytes per 128 weights (3.125 bpw).
- Reconstruction: w_hat = bf16(fp32(u - 4) * fp32(s)).
"""

from __future__ import annotations

import torch

GROUP_SIZE = 128
PACKED_BYTES_PER_GROUP = 48  # 128 weights / 8 * 3 bytes
FORMAT_VERSION = "mini3-rtn-g128-v1"


def pack_codes(codes: torch.Tensor) -> torch.Tensor:
    """Pack unsigned 3-bit codes (0..7) along the last dimension (must be divisible by 8).

    Returns contiguous uint8 tensor with last dimension (N // 8) * 3.
    """
    if codes.shape[-1] % 8 != 0:
        raise ValueError(f"Last dimension must be divisible by 8, got {codes.shape[-1]}")
    u = codes.to(torch.int32).reshape(*codes.shape[:-1], -1, 8)
    packed24 = (
        u[..., 0]
        | (u[..., 1] << 3)
        | (u[..., 2] << 6)
        | (u[..., 3] << 9)
        | (u[..., 4] << 12)
        | (u[..., 5] << 15)
        | (u[..., 6] << 18)
        | (u[..., 7] << 21)
    )
    b0 = (packed24 & 0xFF).to(torch.uint8)
    b1 = ((packed24 >> 8) & 0xFF).to(torch.uint8)
    b2 = ((packed24 >> 16) & 0xFF).to(torch.uint8)
    out = torch.stack((b0, b1, b2), dim=-1)
    return out.reshape(*codes.shape[:-1], -1).contiguous()


def unpack_codes(packed: torch.Tensor) -> torch.Tensor:
    """Unpack uint8 little-endian 3-bit codes back to unsigned uint8 values in 0..7.

    Input last dimension must be divisible by 3. Output last dimension is (B // 3) * 8.
    """
    if packed.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 packed tensor, got {packed.dtype}")
    if packed.shape[-1] % 3 != 0:
        raise ValueError(f"Packed last dimension must be divisible by 3, got {packed.shape[-1]}")
    triples = packed.reshape(*packed.shape[:-1], -1, 3).to(torch.int32)
    packed24 = triples[..., 0] | (triples[..., 1] << 8) | (triples[..., 2] << 16)
    shifts = torch.arange(0, 24, 3, device=packed.device, dtype=torch.int32)
    codes = ((packed24.unsqueeze(-1) >> shifts) & 0x7).to(torch.uint8)
    return codes.reshape(*packed.shape[:-1], -1)


def quantize_matrix(weight: torch.Tensor, group_size: int = GROUP_SIZE) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight matrix W[out, in] into (packed_uint8, scales_fp16).

    Raises ValueError on non-2D input, unsupported width, nonfinite input, or scale overflow.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {tuple(weight.shape)}")
    out_features, in_features = weight.shape
    if in_features % group_size != 0:
        raise ValueError(f"in_features ({in_features}) not divisible by group_size ({group_size})")
    if not torch.isfinite(weight).all():
        raise ValueError("Input weight contains nonfinite values (NaN or Inf)")

    num_groups = in_features // group_size
    w_fp32 = weight.to(torch.float32).reshape(out_features, num_groups, group_size)

    g_max = w_fp32.amax(dim=-1)
    g_min = w_fp32.amin(dim=-1)
    s_fp32 = torch.maximum(g_max / 3.0, -g_min / 4.0)
    s_fp32 = torch.clamp(s_fp32, min=1e-7)
    scales = s_fp32.to(torch.float16)

    if not torch.isfinite(scales).all():
        raise ValueError("Scale overflow when rounding to FP16")

    # Round-to-even in FP32 using the FP16-rounded scale
    s_eval = scales.to(torch.float32).unsqueeze(-1)
    q = torch.clamp(torch.round(w_fp32 / s_eval), -4.0, 3.0)
    u = (q + 4.0).to(torch.uint8).reshape(out_features, in_features)

    packed = pack_codes(u)
    return packed.contiguous(), scales.contiguous()


def dequantize_rows(
    packed_rows: torch.Tensor,
    scales_rows: torch.Tensor,
    group_size: int = GROUP_SIZE,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize a slice of rows [rows, packed_cols] and [rows, num_groups] -> [rows, in]."""
    u = unpack_codes(packed_rows)
    rows, num_groups = scales_rows.shape
    q = u.to(torch.float32).reshape(rows, num_groups, group_size) - 4.0
    w_fp32 = q * scales_rows.to(torch.float32).unsqueeze(-1)
    return w_fp32.reshape(rows, num_groups * group_size).to(dtype)


def dequantize_matrix(
    packed: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = GROUP_SIZE,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize a full packed matrix back to [out, in] in the requested dtype (default BF16)."""
    return dequantize_rows(packed, scales, group_size=group_size, dtype=dtype)


def quantize_tensor_chunked(
    weight: torch.Tensor,
    group_size: int = GROUP_SIZE,
    chunk_rows: int = 8192,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Quantize an N-D tensor (*leading, in_features) in bounded-RAM row chunks.

    Returns (packed_uint8, scales_fp16, rel_sq_err) with shapes:
      packed: (*leading, (in_features // 8) * 3)
      scales: (*leading, in_features // group_size)
    Mathematically identical to quantize_matrix on every row, while keeping peak
    intermediate memory bounded for large 3D MoE expert and n-gram tensors.
    """
    if weight.ndim < 2:
        raise ValueError(f"Expected ndim >= 2, got shape {tuple(weight.shape)}")
    leading = weight.shape[:-1]
    in_features = weight.shape[-1]
    if in_features % group_size != 0:
        raise ValueError(f"in_features ({in_features}) not divisible by group_size ({group_size})")

    total_rows = 1
    for d in leading:
        total_rows *= d
    w2d = weight.reshape(total_rows, in_features)

    packed_cols = (in_features // 8) * 3
    num_groups = in_features // group_size
    packed_out = torch.empty((total_rows, packed_cols), dtype=torch.uint8)
    scales_out = torch.empty((total_rows, num_groups), dtype=torch.float16)

    sq_err_sum = 0.0
    sq_norm_sum = 0.0
    for r0 in range(0, total_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, total_rows)
        chunk = w2d[r0:r1]
        p, s = quantize_matrix(chunk, group_size=group_size)
        packed_out[r0:r1] = p
        scales_out[r0:r1] = s
        rec = dequantize_rows(p, s, group_size=group_size, dtype=torch.bfloat16)
        orig64 = chunk.to(torch.float64)
        diff64 = orig64 - rec.to(torch.float64)
        sq_err_sum += float((diff64 * diff64).sum().item())
        sq_norm_sum += float((orig64 * orig64).sum().item())

    rse = (sq_err_sum / sq_norm_sum) if sq_norm_sum > 0.0 else 0.0
    return (
        packed_out.reshape(*leading, packed_cols).contiguous(),
        scales_out.reshape(*leading, num_groups).contiguous(),
        rse,
    )


def dequantize_tensor(
    packed: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = GROUP_SIZE,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize an N-D packed tensor (*leading, packed_cols) back to (*leading, in_features)."""
    leading = scales.shape[:-1]
    num_groups = scales.shape[-1]
    total_rows = 1
    for d in leading:
        total_rows *= d
    out = dequantize_rows(
        packed.reshape(total_rows, packed.shape[-1]),
        scales.reshape(total_rows, num_groups),
        group_size=group_size,
        dtype=dtype,
    )
    return out.reshape(*leading, num_groups * group_size)


def relative_squared_error(original: torch.Tensor, reconstructed: torch.Tensor) -> float:
    """Compute ||W - W_hat||_F^2 / ||W||_F^2 in FP64."""
    orig = original.to(torch.float64)
    rec = reconstructed.to(torch.float64)
    diff = orig - rec
    denom = float((orig * orig).sum().item())
    if denom == 0.0:
        return 0.0
    return float((diff * diff).sum().item()) / denom
