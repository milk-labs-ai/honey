"""Non-uniform NormalFloat / 1D Lloyd-Max groupwise quantization codec.

Implements exact 1D Lloyd-Max optimal centroids for N(0, 1) (zero data fitting,
global lookup table of M float32 centroids = 4*M bytes) and optional empirical
Lloyd-Max centroids, with either absmax or RMS + alternating least squares (ALS)
FP16 group scaling.

Bit accounting (group_size g, M levels):
- NF2 (M=4):  2.0000 code bits + 16/g scale bits -> 2.1250 bpw (g=128)
- NF5 (M=5):  7/3 = 2.3333 code bits (3 weights in 7 bits, 5^3=125<=128) + 16/g -> 2.4583 bpw (g=128)
- NF6 (M=6):  8/3 = 2.6667 code bits (3 weights in 8 bits, 6^3=216<=256) + 16/g -> 2.7917 bpw (g=128)
- NF3 (M=8):  3.0000 code bits + 16/g scale bits -> 3.1250 bpw (g=128)
- NF4 (M=16): 4.0000 code bits + 16/g scale bits -> 4.1250 bpw (g=128)
"""

from __future__ import annotations

import math
from functools import lru_cache

import torch

GROUP_SIZE = 128


def _std_normal_pdf(x: torch.Tensor) -> torch.Tensor:
    return torch.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _std_normal_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


@lru_cache(maxsize=32)
def gaussian_lloyd_max_centroids(num_levels: int, n_iters: int = 500) -> tuple[float, ...]:
    """Compute exact 1D Lloyd-Max optimal centroids for N(0, 1) via analytical moments.

    For interval [a, b] under standard normal density phi(x):
      E[X | a <= X <= b] = (phi(a) - phi(b)) / (Phi(b) - Phi(a))
    Converges to machine precision in < 200 iterations.
    """
    if num_levels < 2:
        raise ValueError("num_levels must be >= 2")

    # Initialize symmetrically using quantiles of N(0, 1)
    probs = torch.linspace(0.5 / num_levels, 1.0 - 0.5 / num_levels, num_levels, dtype=torch.float64)
    centroids = torch.erfinv(2.0 * probs - 1.0) * math.sqrt(2.0)

    for _ in range(n_iters):
        # Decision boundaries are midpoints between adjacent centroids
        mids = 0.5 * (centroids[:-1] + centroids[1:])
        lo = torch.cat([torch.tensor([-float("inf")], dtype=torch.float64), mids])
        hi = torch.cat([mids, torch.tensor([float("inf")], dtype=torch.float64)])

        pdf_lo = torch.where(torch.isfinite(lo), _std_normal_pdf(lo), torch.zeros_like(lo))
        pdf_hi = torch.where(torch.isfinite(hi), _std_normal_pdf(hi), torch.zeros_like(hi))
        cdf_lo = torch.where(torch.isfinite(lo), _std_normal_cdf(lo), torch.zeros_like(lo))
        cdf_hi = torch.where(torch.isfinite(hi), _std_normal_cdf(hi), torch.ones_like(hi))

        prob = torch.clamp(cdf_hi - cdf_lo, min=1e-15)
        new_centroids = (pdf_lo - pdf_hi) / prob
        # Enforce exact symmetry around 0
        new_centroids = 0.5 * (new_centroids - torch.flip(new_centroids, dims=[0]))
        if torch.max(torch.abs(new_centroids - centroids)).item() < 1e-13:
            centroids = new_centroids
            break
        centroids = new_centroids

    return tuple(float(c) for c in centroids.tolist())


def theoretical_gaussian_mse(centroids: tuple[float, ...]) -> float:
    """Compute exact E[(X - Q(X))^2] for X ~ N(0, 1) and given sorted centroids."""
    c = torch.tensor(centroids, dtype=torch.float64)
    mids = 0.5 * (c[:-1] + c[1:])
    lo = torch.cat([torch.tensor([-float("inf")], dtype=torch.float64), mids])
    hi = torch.cat([mids, torch.tensor([float("inf")], dtype=torch.float64)])
    cdf_lo = torch.where(torch.isfinite(lo), _std_normal_cdf(lo), torch.zeros_like(lo))
    cdf_hi = torch.where(torch.isfinite(hi), _std_normal_cdf(hi), torch.ones_like(hi))
    prob = cdf_hi - cdf_lo
    # For optimal Lloyd-Max centroids, E[(X - c)^2] = E[X^2] - sum_k p_k c_k^2 = 1 - E[Q(X)^2]
    # More generally, compute exact piecewise second moment:
    pdf_lo = torch.where(torch.isfinite(lo), _std_normal_pdf(lo), torch.zeros_like(lo))
    pdf_hi = torch.where(torch.isfinite(hi), _std_normal_pdf(hi), torch.zeros_like(hi))
    lo_pdf = torch.where(torch.isfinite(lo), lo * pdf_lo, torch.zeros_like(lo))
    hi_pdf = torch.where(torch.isfinite(hi), hi * pdf_hi, torch.zeros_like(hi))
    m1 = pdf_lo - pdf_hi
    m2 = prob + lo_pdf - hi_pdf
    mse = (m2 - 2.0 * c * m1 + (c * c) * prob).sum().item()
    return float(mse)


def fit_empirical_lloyd_max(
    samples_norm: torch.Tensor,
    num_levels: int,
    n_iters: int = 50,
    symmetric: bool = True,
) -> tuple[float, ...]:
    """Fit 1D Lloyd-Max centroids on RMS-normalized empirical weight samples."""
    x = samples_norm.to(torch.float32).reshape(-1)
    c = torch.tensor(gaussian_lloyd_max_centroids(num_levels), dtype=torch.float32)
    for _ in range(n_iters):
        mids = 0.5 * (c[:-1] + c[1:])
        idx = torch.bucketize(x, mids)
        new_c = torch.empty_like(c)
        for k in range(num_levels):
            mask = idx == k
            if mask.any():
                new_c[k] = x[mask].mean()
            else:
                new_c[k] = c[k]
        if symmetric:
            new_c = 0.5 * (new_c - torch.flip(new_c, dims=[0]))
        if torch.max(torch.abs(new_c - c)).item() < 1e-6:
            c = new_c
            break
        c = new_c
    return tuple(float(v) for v in c.tolist())


def quantize_dequantize_nf(
    weight: torch.Tensor,
    centroids: tuple[float, ...],
    group_size: int = GROUP_SIZE,
    scale_mode: str = "als",
    als_iters: int = 3,
    chunk_rows: int = 8192,
) -> torch.Tensor:
    """Groupwise non-uniform quantization + dequantization returning BF16 tensor.

    scale_mode:
      - 'absmax': QLoRA-style absmax scale with centroids normalized to [-1, 1].
      - 'rms': per-group RMS scale s = fp16(sqrt(mean(w^2))).
      - 'als': initialize s = RMS, then alternate nearest-centroid assignment and
               optimal least-squares FP16 scale s = fp16(sum(w * c_q) / sum(c_q^2)).
    """
    leading = weight.shape[:-1]
    in_features = weight.shape[-1]
    if in_features % group_size != 0:
        raise ValueError(f"in_features ({in_features}) not divisible by group_size ({group_size})")

    total_rows = 1
    for d in leading:
        total_rows *= d
    w2d = weight.reshape(total_rows, in_features)
    num_groups = in_features // group_size

    c = torch.tensor(centroids, dtype=torch.float32)
    if scale_mode == "absmax":
        c = c / c.abs().max()
    mids = 0.5 * (c[:-1] + c[1:])

    out = torch.empty_like(w2d, dtype=torch.bfloat16)

    for r0 in range(0, total_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, total_rows)
        w = w2d[r0:r1].to(torch.float32).reshape(-1, num_groups, group_size)

        if scale_mode == "absmax":
            s = w.abs().amax(dim=-1).clamp(min=1e-7).to(torch.float16)
            s_eval = s.to(torch.float32).unsqueeze(-1)
            idx = torch.bucketize(w / s_eval, mids)
            w_hat = c[idx] * s_eval
        elif scale_mode == "rms":
            s = w.pow(2).mean(dim=-1).sqrt().clamp(min=1e-7).to(torch.float16)
            s_eval = s.to(torch.float32).unsqueeze(-1)
            idx = torch.bucketize(w / s_eval, mids)
            w_hat = c[idx] * s_eval
        elif scale_mode == "als":
            s_fp32 = w.pow(2).mean(dim=-1).sqrt().clamp(min=1e-7)
            for _ in range(als_iters):
                idx = torch.bucketize(w / s_fp32.unsqueeze(-1), mids)
                q = c[idx]
                denom = (q * q).sum(dim=-1).clamp(min=1e-12)
                s_fp32 = ((w * q).sum(dim=-1) / denom).clamp(min=1e-7)
            # Round scale to FP16, then pick optimal codes for the FP16 scale
            s = s_fp32.to(torch.float16)
            s_eval = s.to(torch.float32).unsqueeze(-1)
            idx = torch.bucketize(w / s_eval, mids)
            w_hat = c[idx] * s_eval
        else:
            raise ValueError(f"Unknown scale_mode: {scale_mode}")

        out[r0:r1] = w_hat.reshape(r1 - r0, in_features).to(torch.bfloat16)

    return out.reshape(*leading, in_features)


def quantize_dequantize_adaptive_nf2_nf3(
    weight: torch.Tensor,
    centroids_nf2: tuple[float, ...],
    centroids_nf3: tuple[float, ...],
    frac_nf3: float,
    group_size: int = GROUP_SIZE,
    als_iters: int = 3,
    chunk_rows: int = 8192,
) -> torch.Tensor:
    """Adaptive per-group mixed NF2/NF3 quantization.

    Each group of `group_size` weights uses 1 metadata bit (1/g bpw = 0.0078125 bpw for g=128)
    to select either NF2 (2.125 bpw) or NF3 (3.125 bpw). Within each tensor, the top
    `frac_nf3` fraction of groups by MSE reduction (err_nf2 - err_nf3) are promoted to NF3.
    Effective bpw = (2.0 + frac_nf3) + 16/g + 1/g.
    """
    if frac_nf3 <= 0.0:
        return quantize_dequantize_nf(weight, centroids_nf2, group_size=group_size, scale_mode="als", als_iters=als_iters, chunk_rows=chunk_rows)
    if frac_nf3 >= 1.0:
        return quantize_dequantize_nf(weight, centroids_nf3, group_size=group_size, scale_mode="als", als_iters=als_iters, chunk_rows=chunk_rows)

    w_nf2 = quantize_dequantize_nf(weight, centroids_nf2, group_size=group_size, scale_mode="als", als_iters=als_iters, chunk_rows=chunk_rows)
    w_nf3 = quantize_dequantize_nf(weight, centroids_nf3, group_size=group_size, scale_mode="als", als_iters=als_iters, chunk_rows=chunk_rows)

    leading = weight.shape[:-1]
    in_features = weight.shape[-1]
    num_groups = in_features // group_size

    w32 = weight.to(torch.float32).reshape(-1, num_groups, group_size)
    e2 = (w32 - w_nf2.to(torch.float32).reshape(-1, num_groups, group_size)).pow(2).sum(dim=-1)
    e3 = (w32 - w_nf3.to(torch.float32).reshape(-1, num_groups, group_size)).pow(2).sum(dim=-1)
    gain = (e2 - e3).reshape(-1)

    n_groups_total = gain.numel()
    k = max(1, min(n_groups_total - 1, int(round(frac_nf3 * n_groups_total))))
    thresh = torch.kthvalue(gain, n_groups_total - k).values
    use_nf3 = (gain > thresh).reshape(-1, num_groups, 1)

    out = torch.where(
        use_nf3,
        w_nf3.reshape(-1, num_groups, group_size),
        w_nf2.reshape(-1, num_groups, group_size),
    )
    return out.reshape(*leading, in_features)


def bpw_for_nf(num_levels: int, group_size: int = GROUP_SIZE) -> float:
    """Exact storage bits per weight including FP16 group scale and practical byte packing."""
    code_bits_map = {
        4: 2.0,          # 4 weights per byte
        5: 7.0 / 3.0,    # 3 weights in 7 bits (5^3 = 125 <= 128), 24 weights in 7 bytes
        6: 8.0 / 3.0,    # 3 weights in 1 byte (6^3 = 216 <= 256)
        8: 3.0,          # 8 weights in 3 bytes (same as Mini 3-bit)
        16: 4.0,         # 2 weights per byte
    }
    if num_levels not in code_bits_map:
        raise ValueError(f"Unsupported num_levels={num_levels}")
    return code_bits_map[num_levels] + 16.0 / group_size
