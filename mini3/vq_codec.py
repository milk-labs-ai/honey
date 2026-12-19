"""Universal 2D/3D Gaussian LBG Vector Quantization + Q4/Q8 micro-block scales + exact bit-packing."""

from __future__ import annotations

import math
import torch

from mini3.hadamard import apply_blockwise_hadamard, deterministic_signs

# Exact fixed-width bit-packing specs: (dim, K) -> (vectors_per_pack, bits_per_pack)
# Verified: K ** vectors_per_pack <= 2 ** bits_per_pack
PACK_SPECS: dict[tuple[int, int], tuple[int, int]] = {
    # 2D-VQ (dim=2)
    (2, 64):  (1, 6),   # 6 / 2 = 3.0000 bpw
    (2, 90):  (2, 13),  # 90^2 = 8100 <= 8192 -> 13 / 4 = 3.2500 bpw
    (2, 101): (3, 20),  # 101^3 = 1030301 <= 1048576 -> 20 / 6 = 3.3333 bpw
    (2, 107): (4, 27),  # 107^4 = 131079601 <= 134217728 -> 27 / 8 = 3.3750 bpw
    (2, 128): (1, 7),   # 7 / 2 = 3.5000 bpw
    (2, 181): (2, 15),  # 181^2 = 32761 <= 32768 -> 15 / 4 = 3.7500 bpw
    (2, 256): (1, 8),   # 8 / 2 = 4.0000 bpw
    # 3D-VQ (dim=3, all even K for exact antipodal symmetry C = [C+, -C+])
    (3, 512):  (1, 9),   # 9 / 3 = 3.0000 bpw
    (3, 644):  (3, 28),  # 644^3 = 267089984 <= 268435456 -> 28 / 9 = 3.1111 bpw
    (3, 724):  (2, 19),  # 724^2 = 524176 <= 524288 -> 19 / 6 = 3.1667 bpw
    (3, 812):  (3, 29),  # 812^3 = 535387328 <= 536870912 -> 29 / 9 = 3.2222 bpw
    (3, 1024): (1, 10),  # 10 / 3 = 3.3333 bpw
    (3, 1290): (3, 31),  # 1290^3 = 2146689000 <= 2147483648 -> 31 / 9 = 3.4444 bpw
    (3, 1448): (2, 21),  # 1448^2 = 2096704 <= 2097152 -> 21 / 6 = 3.5000 bpw
    (3, 2048): (1, 11),  # 11 / 3 = 3.6667 bpw
}

# Exact per-family input dimensions in Muse-Glimmer-1.5-30B (attn_q_o has 52 q_proj K=6656 + 52 o_proj K=4096)
FAMILY_DIMS: dict[str, list[tuple[int, float]]] = {
    "mlp_gate_up": [(6656, 1.0)],
    "mlp_down":    [(19968, 1.0)],
    "attn_q_o":    [(6656, 0.5), (4096, 0.5)],
    "attn_kv":     [(6656, 1.0)],
    "attn_gate":   [(6656, 1.0)],
    "lm_head":     [(6656, 1.0)],
}


def code_bpw(dim: int, K: int) -> float:
    n_vec, bits = PACK_SPECS[(dim, K)]
    assert K ** n_vec <= (1 << bits), f"Invalid pack spec for dim={dim}, K={K}"
    return bits / (n_vec * dim)


def exact_family_bpw(dim: int, K: int, group_size: int, scale_mode: str, family: str) -> float:
    """Exact packed bits per weight including vector padding, pack alignment, group scales, and row headers."""
    n_vec, bits = PACK_SPECS[(dim, K)]
    if scale_mode == "q8":
        s_bits, h_bits = 8, 16
    elif scale_mode == "q4":
        s_bits, h_bits = 4, 32
    elif scale_mode == "q3":
        s_bits, h_bits = 3, 32
    elif scale_mode == "fp16":
        s_bits, h_bits = 16, 0
    else:
        raise ValueError(f"Unknown scale_mode={scale_mode}")

    total_bpw = 0.0
    for k_in, frac in FAMILY_DIMS[family]:
        n_vecs_row = math.ceil(k_in / dim)
        n_packs_row = math.ceil(n_vecs_row / n_vec)
        code_bits_row = n_packs_row * bits
        n_groups_row = math.ceil(k_in / group_size)
        scale_bits_row = n_groups_row * s_bits + h_bits
        total_bpw += frac * (code_bits_row + scale_bits_row) / k_in
    return total_bpw


def pack_vq_indices(idx: torch.Tensor, dim: int, K: int) -> tuple[bytes, int]:
    """Exact mixed-radix fixed-width bit-packer for VQ indices [0, K-1]."""
    n_vec, bits = PACK_SPECS[(dim, K)]
    flat = idx.reshape(-1).to(torch.int64).tolist()
    orig_len = len(flat)
    rem = orig_len % n_vec
    if rem:
        flat.extend([0] * (n_vec - rem))

    # Pack each group of n_vec indices into one `bits`-wide integer, then into a byte stream
    bit_acc = 0
    bit_len = 0
    out = bytearray()
    for i in range(0, len(flat), n_vec):
        val = 0
        for j in range(n_vec):
            v = flat[i + j]
            if v < 0 or v >= K:
                raise ValueError(f"Index {v} out of range [0, {K})")
            val = val * K + v
        bit_acc |= (val << bit_len)
        bit_len += bits
        while bit_len >= 8:
            out.append(bit_acc & 0xFF)
            bit_acc >>= 8
            bit_len -= 8
    if bit_len > 0:
        out.append(bit_acc & 0xFF)
    return bytes(out), orig_len


def unpack_vq_indices(buf: bytes, orig_len: int, dim: int, K: int) -> torch.Tensor:
    """Exact inverse of pack_vq_indices."""
    n_vec, bits = PACK_SPECS[(dim, K)]
    n_packs = math.ceil(orig_len / n_vec)
    mask = (1 << bits) - 1
    out: list[int] = []
    byte_pos = 0
    bit_acc = 0
    bit_len = 0
    n_bytes = len(buf)

    for _ in range(n_packs):
        while bit_len < bits and byte_pos < n_bytes:
            bit_acc |= buf[byte_pos] << bit_len
            bit_len += 8
            byte_pos += 1
        val = bit_acc & mask
        bit_acc >>= bits
        bit_len -= bits
        digits = [0] * n_vec
        for j in range(n_vec - 1, -1, -1):
            digits[j] = val % K
            val //= K
        out.extend(digits)
    return torch.tensor(out[:orig_len], dtype=torch.int64)


def fit_2d_gaussian_vq(K: int, n_restarts: int = 4, n_iters: int = 70, seed: int = 0) -> tuple[torch.Tensor, float]:
    """Fit universal K-centroid 2D VQ codebook for isotropic N(0, I_2) via polar quadrature LBG."""
    r = torch.linspace(0.03, 5.2, 80, dtype=torch.float32)
    th = torch.linspace(0.0, 2.0 * math.pi, 145, dtype=torch.float32)[:-1]
    rr, tt = torch.meshgrid(r, th, indexing="ij")
    pts = torch.stack([rr * torch.cos(tt), rr * torch.sin(tt)], dim=-1).reshape(-1, 2)
    wts = (rr * torch.exp(-0.5 * rr * rr)).reshape(-1)
    wts = wts / wts.sum()
    pts_n2 = (pts * pts).sum(dim=-1, keepdim=True)

    best_cb, best_mse = None, float("inf")
    g = torch.Generator().manual_seed(seed + K * 97)
    for trial in range(n_restarts):
        if trial == 0:
            u = (torch.arange(K, dtype=torch.float32) + 0.5) / K
            rad = torch.sqrt(-2.0 * torch.log(1.0 - 0.96 * u))
            ang = torch.arange(K, dtype=torch.float32) * (math.pi * (3.0 - math.sqrt(5.0)))
            cb = torch.stack([rad * torch.cos(ang), rad * torch.sin(ang)], dim=-1)
        else:
            cb = pts[torch.multinomial(wts, K, replacement=False, generator=g)].clone()
        for _ in range(n_iters):
            cb_n2 = (cb * cb).sum(dim=-1).unsqueeze(0)
            assign = (pts_n2 + cb_n2 - 2.0 * (pts @ cb.t())).argmin(dim=-1)
            new_cb = torch.zeros_like(cb)
            w_sum = torch.zeros(K, dtype=torch.float32)
            w_sum.scatter_add_(0, assign, wts)
            new_cb[:, 0].scatter_add_(0, assign, wts * pts[:, 0])
            new_cb[:, 1].scatter_add_(0, assign, wts * pts[:, 1])
            mask = w_sum > 1e-10
            new_cb[mask] /= w_sum[mask].unsqueeze(-1)
            new_cb[~mask] = cb[~mask]
            if (new_cb - cb).abs().max().item() < 1e-5:
                cb = new_cb
                break
            cb = new_cb
        cb_n2 = (cb * cb).sum(dim=-1).unsqueeze(0)
        mse = float((wts * (pts_n2 + cb_n2 - 2.0 * (pts @ cb.t())).amin(dim=-1)).sum().item() / 2.0)
        if mse < best_mse:
            best_mse, best_cb = mse, cb.contiguous()
    return best_cb, best_mse


def fit_3d_gaussian_vq_antipodal(
    K: int,
    n_samples: int = 160_000,
    n_iters: int = 35,
    seed: int = 0,
    chunk_size: int = 20_000,
) -> tuple[torch.Tensor, float]:
    """Fit centrally symmetric (antipodal) K-centroid 3D Gaussian VQ codebook for N(0, I_3).

    Returns half-codebook `cb_half` of shape [K // 2, 3], representing full codebook [cb_half, -cb_half].
    Antipodal symmetry halves nearest-neighbor FLOPs and guarantees exact zero-mean symmetry.
    """
    assert K % 2 == 0
    M = K // 2
    g = torch.Generator().manual_seed(seed + K * 131)
    pts = torch.randn(n_samples, 3, generator=g, dtype=torch.float32)
    # Initialize M centroids on Fibonacci hemisphere shells matching chi(3) radial quantiles
    # Exact chi(3) inverse CDF approximated via sorted sample radii quantiles
    radii = pts.norm(dim=-1)
    q_idx = torch.linspace(0.02, 0.995, M)
    r_shells = torch.quantile(radii, q_idx)
    # Fibonacci hemisphere directions (z >= 0)
    idx = torch.arange(M, dtype=torch.float32) + 0.5
    z = idx / M  # [0, 1]
    r_xy = torch.sqrt((1.0 - z * z).clamp(min=0.0))
    phi = idx * (math.pi * (3.0 - math.sqrt(5.0)))
    dirs = torch.stack([r_xy * torch.cos(phi), r_xy * torch.sin(phi), z], dim=-1)
    # Shuffle radial shells across directions so every shell covers the hemisphere evenly
    perm = torch.randperm(M, generator=g)
    cb = (dirs * r_shells[perm].unsqueeze(-1)).contiguous()

    for it in range(n_iters):
        cb_t = cb.t().contiguous()
        half_n2 = 0.5 * (cb * cb).sum(dim=-1)  # [M]
        sum_pts = torch.zeros_like(cb)
        counts = torch.zeros(M, dtype=torch.float32)

        for s0 in range(0, n_samples, chunk_size):
            x = pts[s0:s0 + chunk_size]  # [B, 3]
            dots = x @ cb_t  # [B, M]
            scores = dots.abs() - half_n2.unsqueeze(0)
            best_j = scores.argmax(dim=-1)  # [B]
            best_dot = dots.gather(1, best_j.unsqueeze(-1)).squeeze(-1)
            sgn = torch.where(best_dot >= 0, 1.0, -1.0).unsqueeze(-1)
            x_signed = x * sgn
            counts.scatter_add_(0, best_j, torch.ones_like(best_dot))
            sum_pts.index_add_(0, best_j, x_signed)

        mask = counts > 0
        new_cb = cb.clone()
        new_cb[mask] = sum_pts[mask] / counts[mask].unsqueeze(-1)
        # Re-seed any dead centroid by splitting the highest-count centroid slightly
        if (~mask).any():
            dead = (~mask).nonzero(as_tuple=False).squeeze(-1)
            top = counts.argsort(descending=True)[: len(dead)]
            new_cb[dead] = new_cb[top] + 0.05 * torch.randn(len(dead), 3, generator=g)
        shift = (new_cb - cb).abs().max().item()
        cb = new_cb
        if shift < 1e-4 and it >= 10:
            break

    # Evaluate exact per-dimension MSE on a held-out 80,000-sample N(0, I_3) validation set
    g_val = torch.Generator().manual_seed(99991 + K)
    val = torch.randn(80_000, 3, generator=g_val, dtype=torch.float32)
    cb_t = cb.t().contiguous()
    half_n2 = 0.5 * (cb * cb).sum(dim=-1)
    sq_err = 0.0
    for s0 in range(0, val.shape[0], chunk_size):
        x = val[s0:s0 + chunk_size]
        dots = x @ cb_t
        best_j = (dots.abs() - half_n2.unsqueeze(0)).argmax(dim=-1)
        best_dot = dots.gather(1, best_j.unsqueeze(-1)).squeeze(-1)
        sgn = torch.where(best_dot >= 0, 1.0, -1.0).unsqueeze(-1)
        q = cb[best_j] * sgn
        sq_err += float((x - q).square().sum().item())
    mse = sq_err / (val.shape[0] * 3.0)
    return cb.contiguous(), mse


def _quantize_scales(s: torch.Tensor, scale_mode: str) -> torch.Tensor:
    """Quantize positive group scales s of shape [R, G, 1, 1] per row."""
    if scale_mode == "fp16":
        return s.to(torch.float16).to(torch.float32).clamp(min=1e-7)
    if scale_mode == "q8":
        rmax = s.amax(dim=1, keepdim=True).clamp(min=1e-7).to(torch.float16).to(torch.float32)
        qs = torch.clamp(torch.round(s / rmax * 255.0), 1.0, 255.0)
        return (qs * (rmax / 255.0)).clamp(min=1e-7)
    if scale_mode in ("q4", "q3"):
        qmax = 15.0 if scale_mode == "q4" else 7.0
        smin = s.amin(dim=1, keepdim=True).to(torch.float16).to(torch.float32)
        smax = s.amax(dim=1, keepdim=True).to(torch.float16).to(torch.float32)
        step = ((smax - smin) / qmax).clamp(min=1e-8)
        qs = torch.clamp(torch.round((s - smin) / step), 0.0, qmax)
        return (smin + qs * step).clamp(min=1e-7)
    raise ValueError(f"Unknown scale_mode={scale_mode}")


def quantize_prerot_2dvq(
    w_rot: torch.Tensor,
    cb: torch.Tensor,
    group_size: int = 64,
    scale_mode: str = "q4",
    n_iters: int = 3,
    chunk_rows: int = 128,
) -> torch.Tensor:
    """Quantize already-rotated weights with 2D-VQ and micro-block scales."""
    rows, in_dim = w_rot.shape
    assert in_dim % group_size == 0 and group_size % 2 == 0
    num_groups = in_dim // group_size
    pairs_per_g = group_size // 2

    cb_f = cb.to(torch.float32)
    cb_t = cb_f.t().contiguous()
    half_n2 = 0.5 * (cb_f * cb_f).sum(dim=-1)

    out = torch.empty_like(w_rot, dtype=torch.float32)
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        g = w_rot[r0:r1].reshape(-1, num_groups, pairs_per_g, 2)
        s = g.square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp(min=1e-7)
        for _ in range(n_iters):
            idx = ((g / s) @ cb_t - half_n2).argmax(dim=-1)
            q = cb_f[idx]
            denom = q.square().sum(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
            s = ((g * q).sum(dim=(-2, -1), keepdim=True) / denom).clamp(min=1e-7)
        s_eff = _quantize_scales(s, scale_mode)
        idx = ((g / s_eff) @ cb_t - half_n2).argmax(dim=-1)
        out[r0:r1] = (cb_f[idx] * s_eff).reshape(-1, in_dim)
    return out


def quantize_prerot_3dvq(
    w_rot: torch.Tensor,
    cb_half: torch.Tensor,
    group_size: int = 60,
    scale_mode: str = "q4",
    n_iters: int = 3,
    chunk_rows: int = 64,
) -> torch.Tensor:
    """Quantize already-rotated weights with antipodal 3D-VQ and micro-block scales.

    Supports arbitrary row width `in_dim` by masking trailing zeros in the final partial group.
    """
    assert group_size % 3 == 0
    rows, in_dim = w_rot.shape
    num_groups = math.ceil(in_dim / group_size)
    padded_dim = num_groups * group_size
    pad_cols = padded_dim - in_dim
    triples_per_g = group_size // 3

    cb_f = cb_half.to(torch.float32)  # [M, 3]
    cb_t = cb_f.t().contiguous()      # [3, M]
    half_n2 = 0.5 * (cb_f * cb_f).sum(dim=-1)  # [M]

    # Build valid-element mask [1, G, T, 3] so padded trailing zeros do not bias last-group scale
    mask_1d = torch.zeros(padded_dim, dtype=torch.float32)
    mask_1d[:in_dim] = 1.0
    mask = mask_1d.reshape(1, num_groups, triples_per_g, 3)
    valid_cnt = mask.sum(dim=(-2, -1), keepdim=True).clamp(min=1.0)

    out = torch.empty_like(w_rot, dtype=torch.float32)
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        wr = w_rot[r0:r1]
        if pad_cols > 0:
            wr = torch.nn.functional.pad(wr, (0, pad_cols))
        g = wr.reshape(-1, num_groups, triples_per_g, 3)
        s = (g.square() * mask).sum(dim=(-2, -1), keepdim=True).div(valid_cnt).sqrt().clamp(min=1e-7)

        for _ in range(n_iters):
            p = (g / s).reshape(-1, 3)
            dots = p @ cb_t
            best_j = (dots.abs() - half_n2.unsqueeze(0)).argmax(dim=-1)
            best_dot = dots.gather(1, best_j.unsqueeze(-1)).squeeze(-1)
            sgn = torch.where(best_dot >= 0, 1.0, -1.0).unsqueeze(-1)
            q = (cb_f[best_j] * sgn).reshape_as(g)
            denom = (q.square() * mask).sum(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
            s = ((g * q * mask).sum(dim=(-2, -1), keepdim=True) / denom).clamp(min=1e-7)

        s_eff = _quantize_scales(s, scale_mode)
        p = (g / s_eff).reshape(-1, 3)
        dots = p @ cb_t
        best_j = (dots.abs() - half_n2.unsqueeze(0)).argmax(dim=-1)
        best_dot = dots.gather(1, best_j.unsqueeze(-1)).squeeze(-1)
        sgn = torch.where(best_dot >= 0, 1.0, -1.0).unsqueeze(-1)
        q_rot = ((cb_f[best_j] * sgn).reshape_as(g) * s_eff).reshape(-1, padded_dim)
        out[r0:r1] = q_rot[:, :in_dim]
    return out


def make_rht_vq_quantizer(
    dim: int,
    cb: torch.Tensor,
    group_size: int,
    scale_mode: str = "q4",
    block_size: int | None = 128,
    n_iters: int = 3,
):
    """Build an official end-to-end quantizer callable `(w_bf16, tname) -> w_hat_bf16`."""
    def _quant(w_bf16: torch.Tensor, tname: str) -> torch.Tensor:
        orig_shape = w_bf16.shape
        in_dim = orig_shape[-1]
        w2d = w_bf16.reshape(-1, in_dim)
        if block_size is not None:
            signs = deterministic_signs(in_dim, tname)
            w_rot = apply_blockwise_hadamard(w2d, block_size, signs=signs, inverse=False)
        else:
            signs = None
            w_rot = w2d.float()
        if dim == 2:
            q_rot = quantize_prerot_2dvq(w_rot, cb, group_size=group_size, scale_mode=scale_mode, n_iters=n_iters)
        elif dim == 3:
            q_rot = quantize_prerot_3dvq(w_rot, cb, group_size=group_size, scale_mode=scale_mode, n_iters=n_iters)
        else:
            raise ValueError(f"Unsupported dim={dim}")
        if block_size is not None:
            w_hat = apply_blockwise_hadamard(q_rot, block_size, signs=signs, inverse=True)
        else:
            w_hat = q_rot
        return w_hat.to(torch.bfloat16).reshape(orig_shape)
    return _quant
