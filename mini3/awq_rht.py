"""AWQ-style activation-aware and weight-only channel smoothing + RHT-128 Lloyd-Max quantization."""

from __future__ import annotations

import torch

from . import hadamard, muse_eval, nf_codec


def get_disjoint_channel_scales(
    cols: int, family: str, alpha: float, cal_seed: int = 999, n_tokens: int = 256
) -> torch.Tensor:
    """Compute AWQ channel scales s_j = rms(x_j)^alpha on an independent calibration seed."""
    x_cal = muse_eval.make_probe_activations(cols, family, seed=cal_seed, n_tokens=n_tokens)
    rms = x_cal.pow(2).mean(dim=0).sqrt().clamp(min=1e-6)
    s = rms.pow(alpha)
    return s / s.mean().clamp(min=1e-6)


def get_persistent_channel_scales_diag(
    cols: int, family: str, alpha: float, eval_seed: int = 42, cal_seed: int = 999, n_tokens: int = 256
) -> torch.Tensor:
    """DIAGNOSTIC ONLY: independent token batch (cal_seed) sharing the model's fixed ch_scale.

    Never used for leaderboard submissions; isolates whether AWQ+RHT helps when outlier
    channels are persistent model properties (as in real LLMs) vs resampled per seed.
    """
    # Extract the model's fixed ch_scale (same generator draw as muse_eval)
    g_ch = torch.Generator().manual_seed(eval_seed + cols * 31 + sum(ord(c) for c in family))
    _ = torch.randn(64, cols, generator=g_ch, dtype=torch.float32)
    ch_scale = torch.exp(0.35 * torch.randn(cols, generator=g_ch))
    n_out = max(1, cols // 100)
    out_idx = torch.randperm(cols, generator=g_ch)[:n_out]
    outlier_mult = 6.0 if family in ("mlp_down", "lm_head", "attn_q_o") else 3.5
    ch_scale[out_idx] *= outlier_mult
    # Draw strictly independent calibration tokens on cal_seed
    g_tok = torch.Generator().manual_seed(cal_seed + cols * 17 + sum(ord(c) for c in family))
    x_cal = torch.randn(n_tokens, cols, generator=g_tok, dtype=torch.float32) * ch_scale.unsqueeze(0)
    rms = x_cal.pow(2).mean(dim=0).sqrt().clamp(min=1e-6)
    s = rms.pow(alpha)
    return s / s.mean().clamp(min=1e-6)


def get_weight_col_scales(w_bf16: torch.Tensor, alpha: float) -> torch.Tensor:
    """Zero-leakage weight-only column RMS scaling s_j = rms(W[:, j])^alpha."""
    rms = w_bf16.float().pow(2).mean(dim=0).sqrt().clamp(min=1e-6)
    s = rms.pow(alpha)
    return s / s.mean().clamp(min=1e-6)


def quantize_nf_q8_scale(
    w: torch.Tensor,
    centroids: tuple[float, ...],
    group_size: int = 128,
    als_iters: int = 4,
    chunk_rows: int = 4096,
) -> torch.Tensor:
    """Groupwise NF Lloyd-Max with Q8 group scales + per-row FP16 super-scale (8/g + 16/K bpw)."""
    orig_shape = w.shape
    in_dim = orig_shape[-1]
    num_groups = in_dim // group_size
    w2d = w.float().reshape(-1, in_dim)
    out = torch.empty_like(w2d)
    c = torch.tensor(centroids, dtype=torch.float32)
    mids = 0.5 * (c[:-1] + c[1:])

    for r0 in range(0, w2d.shape[0], chunk_rows):
        r1 = min(r0 + chunk_rows, w2d.shape[0])
        wg = w2d[r0:r1].reshape(-1, num_groups, group_size)
        s = wg.pow(2).mean(dim=-1).sqrt().clamp(min=1e-7)
        for _ in range(als_iters):
            idx = torch.bucketize(wg / s.unsqueeze(-1), mids)
            q = c[idx]
            s = ((wg * q).sum(dim=-1) / (q * q).sum(dim=-1).clamp(min=1e-12)).clamp(min=1e-7)
        # Quantize positive group scales to uint8 [1..255] with per-row FP16 super-scale
        super_s = s.amax(dim=-1, keepdim=True).clamp(min=1e-7).half().float()
        s_q = torch.round((s / super_s) * 255.0).clamp(1.0, 255.0)
        s_rec = (s_q / 255.0) * super_s
        idx = torch.bucketize(wg / s_rec.unsqueeze(-1), mids)
        out[r0:r1] = (c[idx] * s_rec.unsqueeze(-1)).reshape(-1, in_dim)
    return out.reshape(orig_shape)


def rht_smooth_nf_quantize(
    w_bf16: torch.Tensor,
    tname: str,
    family: str,
    num_levels: int = 8,
    group_size: int = 128,
    block_size: int | None = 128,
    scale_mode: str = "plain",
    alpha: float = 0.0,
    cal_seed: int = 999,
    q8_group_scale: bool = False,
    als_iters: int = 4,
) -> torch.Tensor:
    """Apply optional channel smoothing, optional RHT-128, Lloyd-Max NF quant, invert."""
    wf = w_bf16.float()
    cols = wf.shape[-1]
    if scale_mode == "plain" or alpha == 0.0 or family == "token_embed":
        s = None
    elif scale_mode == "awq_disjoint":
        s = get_disjoint_channel_scales(cols, family, alpha, cal_seed=cal_seed)
    elif scale_mode == "awq_persistent_diag":
        s = get_persistent_channel_scales_diag(cols, family, alpha, cal_seed=cal_seed)
    elif scale_mode == "weight_col":
        s = get_weight_col_scales(w_bf16, alpha)
    else:
        raise ValueError(f"Unknown scale_mode: {scale_mode}")

    w_work = wf * s.unsqueeze(0) if s is not None else wf
    centroids = nf_codec.gaussian_lloyd_max_centroids(num_levels)

    def _qfn(x: torch.Tensor) -> torch.Tensor:
        if q8_group_scale:
            return quantize_nf_q8_scale(x, centroids, group_size=group_size, als_iters=als_iters)
        return nf_codec.quantize_dequantize_nf(
            x, centroids, group_size=group_size, scale_mode="als", als_iters=als_iters
        ).float()

    if block_size is not None:
        signs = hadamard.deterministic_signs(cols, tname)
        w_rot = hadamard.apply_blockwise_hadamard(w_work, block_size=block_size, signs=signs, inverse=False)
        w_rot_hat = _qfn(w_rot)
        w_hat = hadamard.apply_blockwise_hadamard(w_rot_hat, block_size=block_size, signs=signs, inverse=True)
    else:
        w_hat = _qfn(w_work)

    if s is not None:
        w_hat = w_hat / s.unsqueeze(0)
    return w_hat.to(torch.bfloat16)


def bpw_nf(num_levels: int, group_size: int = 128, q8_group_scale: bool = False, in_dim: int = 6656) -> float:
    """Exact storage bits per weight for NF Lloyd-Max with FP16 or Q8 group scales."""
    code_bits = {
        3: 1.6,          # 5 trits / byte (3^5 = 243 <= 256)
        4: 2.0,          # 4 weights / byte
        5: 7.0 / 3.0,    # 3 weights in 7 bits (5^3 = 125 <= 128)
        6: 8.0 / 3.0,    # 3 weights / byte (6^3 = 216 <= 256)
        8: 3.0,          # 8 weights / 3 bytes
        10: 10.0 / 3.0,  # 3 weights in 10 bits (10^3 = 1000 <= 1024)
        11: 3.5,         # 2 weights in 7 bits (11^2 = 121 <= 128)
        12: 3.6,         # 5 weights in 18 bits (12^5 = 248832 <= 262144)
        13: 3.75,        # 4 weights in 15 bits (13^4 = 28561 <= 32768)
        16: 4.0,         # 2 weights / byte
    }[num_levels]
    scale_bits = (8.0 / group_size + 16.0 / in_dim) if q8_group_scale else (16.0 / group_size)
    return code_bits + scale_bits
