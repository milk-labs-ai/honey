"""Deterministic VRAM and quality evaluation harness for Qwen/Qwen4-35B-A3B.

Every optimization idea in the hillclimb imports this module so all candidates are
scored on the exact same frozen BF16 probe weights, exact same realistic activation
samples, and exact same 1,466-tensor full-model VRAM accounting (batch=1, ctx=4096).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import torch

from .codec import GROUP_SIZE, dequantize_tensor, quantize_tensor_chunked
from .safetensors_io import load_single_tensor

MANIFEST_PATH = Path("checkpoints/Qwen4-35B-A3B-mini3-tier3/mini3_manifest.json")
AUDIT_PATH = Path("results/qwen4_35b_a3b_audit.json")
PROBE_ST_PATH = Path("data/qwen4_bf16_probe/probe_weights.safetensors")
PROBE_META_PATH = Path("data/qwen4_bf16_probe/probe_meta.json")
GIB = 1024 ** 3

# Exact parameter counts per family in Qwen/Qwen4-35B-A3B (from 33-shard audit)
FAMILY_WEIGHTS = {
    "moe_routed_experts": 32_212_254_720,
    "ngram_embeddings": 20_480_458_752,
    "gated_deltanet_proj": 1_010_565_120,
    "token_embed": 508_559_360,
    "lm_head": 508_559_360,
    "other_weights": 363_331_584,
    "sparse_attn_proj": 285_736_960,
    "moe_shared_experts": 125_829_120,
}

# Fixed runtime VRAM components at batch=1, ctx=4096
# 10 Sparse Attention layers * 2 (K,V) * 2 KV heads * 256 dim * 4096 tokens * 2 B = 83.89 MB
# + 10 Sparse Attention indexer K * 1 head * 128 dim * 4096 tokens * 2 B = 10.49 MB
SPARSE_ATTN_KV_BF16_BYTES = 10 * 4096 * (2 * 2 * 256 + 1 * 128) * 2
# 30 Gated DeltaNet layers * (32 * 128 * 128 * 4 B FP32 state + 8192 * 4 * 2 B conv1d state)
DELTANET_STATE_FP32_BYTES = 30 * (32 * 128 * 128 * 4 + 8192 * 4 * 2)
BASE_CUDA_CONTEXT_BYTES = int(0.25 * GIB)  # CUDA context, activations, last-token logits


def make_probe_activations(in_dim: int, n_tokens: int = 64, seed: int = 2026) -> torch.Tensor:
    """Generate deterministic LLM-like activations (Gaussian + heavy-tailed outlier channels)."""
    g = torch.Generator().manual_seed(seed + in_dim)
    x = torch.randn((n_tokens, in_dim), generator=g, dtype=torch.float32)
    # 2% outlier channels scaled by 6x (characteristic of LLM transformer hidden states)
    n_out = max(1, in_dim // 50)
    out_idx = torch.randperm(in_dim, generator=g)[:n_out]
    x[:, out_idx] *= 6.0
    return x


def compute_runtime_vram_bytes(
    kv_bits: float = 16.0,
    deltanet_state_bits: float = 32.0,
    tile_rows: int = 64,
    max_in_dim: int = 8192,
    fused_kernel: bool = False,
) -> int:
    """Compute non-weight runtime GPU VRAM (bytes) at batch=1, ctx=4096."""
    kv_bytes = int(SPARSE_ATTN_KV_BF16_BYTES * (kv_bits / 16.0))
    state_bytes = int(DELTANET_STATE_FP32_BYTES * (deltanet_state_bits / 32.0))
    # Stream3 tiled dequantization buffer: holds one BF16 tile [tile_rows, max_in_dim]
    scratch_bytes = 0 if fused_kernel else (tile_rows * max_in_dim * 2)
    return kv_bytes + state_bytes + scratch_bytes + BASE_CUDA_CONTEXT_BYTES


def compute_full_model_vram(
    family_bpw: dict[str, float],
    family_gpu_fraction: dict[str, float] | None = None,
    kv_bits: float = 16.0,
    deltanet_state_bits: float = 32.0,
    tile_rows: int = 64,
    fused_kernel: bool = False,
) -> dict[str, float]:
    """Compute exact full-model GPU VRAM (GiB) from the audited 1,466-tensor inventory.

    family_bpw: effective bits per weight for each quantized family when resident on GPU.
      Families not listed default to Tier 3 baseline (Mini 3-bit 3.125 bpw for eligible
      projections, BF16 16.0 bpw for token_embed, lm_head, routers, norms).
    family_gpu_fraction: fraction of each family resident in GPU VRAM (default 1.0;
      0.0 for CPU-offloaded or dropped; e.g. 0.25 for hot-expert GPU cache).
    """
    audit = json.loads(AUDIT_PATH.read_text())
    fams = audit["families"]
    gpu_frac = family_gpu_fraction or {}

    # Tier 3 default bytes per family
    tier3_quant_fams = {
        "moe_routed_experts",
        "ngram_embeddings",
        "gated_deltanet_proj",
        "mtp_head",
        "vision_encoder",
        "other_weights",
        "sparse_attn_proj",
        "moe_shared_experts",
    }

    total_gpu_weight_bytes = 0.0
    per_family_gib: dict[str, float] = {}

    for cat, info in fams.items():
        frac = float(gpu_frac.get(cat, 1.0))
        if frac <= 0.0:
            per_family_gib[cat] = 0.0
            continue

        if cat in family_bpw:
            bpw = float(family_bpw[cat])
            elig_params = int(info["elig_128_params"])
            inelig_bytes = int(info["bf16_bytes"]) - elig_params * 2
            # For families kept BF16 in audit (like token_embed/lm_head), elig_128_params == params
            cat_bytes = (elig_params * bpw / 8.0) + max(0, inelig_bytes)
        elif cat in tier3_quant_fams:
            cat_bytes = float(info["mini3_bytes"])
        else:
            cat_bytes = float(info["bf16_bytes"])

        gpu_bytes = cat_bytes * frac
        total_gpu_weight_bytes += gpu_bytes
        per_family_gib[cat] = round(gpu_bytes / GIB, 4)

    runtime_bytes = compute_runtime_vram_bytes(
        kv_bits=kv_bits,
        deltanet_state_bits=deltanet_state_bits,
        tile_rows=tile_rows,
        fused_kernel=fused_kernel,
    )
    static_gib = total_gpu_weight_bytes / GIB
    total_gib = (total_gpu_weight_bytes + runtime_bytes) / GIB
    return {
        "static_gpu_weights_gib": round(static_gib, 4),
        "runtime_vram_gib": round(runtime_bytes / GIB, 4),
        "gpu_vram_gib": round(total_gib, 4),
        "per_family_gpu_gib": per_family_gib,
    }


def evaluate_probe_quality(
    reconstruct_fn: Callable[[str, str, torch.Tensor], torch.Tensor],
) -> dict:
    """Evaluate weight RSE and activation-space output error on the frozen BF16 probe.

    reconstruct_fn(tensor_name, family, weight_bf16) -> w_hat_bf16 (same shape as weight_bf16).
    """
    meta = json.loads(PROBE_META_PATH.read_text())
    family_rse_lists: dict[str, list[float]] = {}
    family_out_err_lists: dict[str, list[float]] = {}
    per_tensor: dict[str, dict] = {}

    for entry in meta["probes"]:
        name = entry["name"]
        family = entry["family"]
        w_bf16 = load_single_tensor(PROBE_ST_PATH, name)
        w_hat = reconstruct_fn(name, family, w_bf16)
        assert w_hat.shape == w_bf16.shape, f"Shape mismatch for {name}: {w_hat.shape} != {w_bf16.shape}"

        w32 = w_bf16.to(torch.float32)
        h32 = w_hat.to(torch.float32)
        diff = w32 - h32
        rse = float((diff * diff).sum().item() / max(float((w32 * w32).sum().item()), 1e-12))

        # Output error ||X W^T - X W_hat^T||_F / ||X W^T||_F
        if family in ("ngram_embeddings", "token_embed"):
            # Embeddings are row lookups: output error equals normalized row reconstruction error
            out_rel_err = float(rse ** 0.5)
        elif w32.ndim == 3:
            # 3D MoE expert tensor [E, out, in]
            x = make_probe_activations(w32.shape[-1], n_tokens=32)
            # Evaluate across all E probe experts
            y_ref = torch.einsum("ti,eoi->teo", x, w32)
            y_hat = torch.einsum("ti,eoi->teo", x, h32)
            ydiff = y_ref - y_hat
            out_rel_err = float(
                (ydiff * ydiff).sum().sqrt().item() / max(float((y_ref * y_ref).sum().sqrt().item()), 1e-12)
            )
        else:
            x = make_probe_activations(w32.shape[-1], n_tokens=64)
            y_ref = x @ w32.T
            y_hat = x @ h32.T
            ydiff = y_ref - y_hat
            out_rel_err = float(
                (ydiff * ydiff).sum().sqrt().item() / max(float((y_ref * y_ref).sum().sqrt().item()), 1e-12)
            )

        family_rse_lists.setdefault(family, []).append(rse)
        family_out_err_lists.setdefault(family, []).append(out_rel_err)
        per_tensor[name] = {
            "family": family,
            "rse": round(rse, 6),
            "output_rel_err": round(out_rel_err, 6),
        }

    # Parameter-weighted averages across all 8 LM families
    total_w = sum(FAMILY_WEIGHTS.values())
    weighted_rse = 0.0
    weighted_out_err = 0.0
    per_family = {}
    for fam, w_count in FAMILY_WEIGHTS.items():
        f_rse = sum(family_rse_lists[fam]) / len(family_rse_lists[fam])
        f_out = sum(family_out_err_lists[fam]) / len(family_out_err_lists[fam])
        weighted_rse += f_rse * (w_count / total_w)
        weighted_out_err += f_out * (w_count / total_w)
        per_family[fam] = {"rse": round(f_rse, 6), "output_rel_err": round(f_out, 6)}

    return {
        "probe_weighted_rse": round(weighted_rse, 6),
        "probe_output_rel_err": round(weighted_out_err, 6),
        "per_family": per_family,
        "per_tensor": per_tensor,
    }


def tier3_baseline_reconstruct(name: str, family: str, w_bf16: torch.Tensor) -> torch.Tensor:
    """Reference Tier 3 Mini 3-bit reconstruction (token_embed & lm_head stay BF16)."""
    if family in ("token_embed", "lm_head"):
        return w_bf16
    packed, scales, _ = quantize_tensor_chunked(w_bf16, group_size=GROUP_SIZE, chunk_rows=8192)
    return dequantize_tensor(packed, scales, group_size=GROUP_SIZE, dtype=torch.bfloat16)
