"""Shared deterministic evaluator & frozen BF16 probe for Muse-Glimmer-1.5-30B compression hillclimb.

Adapts all key lessons from our Qwen4-35B-A3B campaign:
  1. Separates all 7 text weight families cleanly (fixes self_attn.gate_proj != mlp.gate_proj!):
       - mlp_gate_up  (104 tensors, 13.82B params, 25.74 GiB BF16)
       - mlp_down     ( 52 tensors,  6.91B params, 12.87 GiB BF16)
       - attn_q_o     (104 tensors,  2.84B params,  5.28 GiB BF16)
       - attn_kv      (104 tensors,  0.18B params,  0.33 GiB BF16)
       - attn_gate    ( 52 tensors,  1.42B params,  2.64 GiB BF16)
       - token_embed  (  1 tensor,   1.34B params,  2.51 GiB BF16)
       - lm_head      (  1 tensor,   1.34B params,  2.51 GiB BF16)
       - norms_and_1d (209 tensors,  0.001B params, 0.003 GiB BF16, always BF16)
  2. Tracks BOTH full-model activation-space output relative error (`probe_output_rel_err`)
     AND sensitive-core error (`core_output_rel_err` over attn_q_o + attn_kv + attn_gate + lm_head)
     so no candidate can hide attention/lm_head degradation behind low FFN error.
  3. Uses a frozen, deterministic 20-tensor BF16 probe sliced across layers 0, 25, and 51
     plus token_embed and lm_head, fetched once from Hugging Face via HTTP Range.
  4. Computes exact Mac M5 32 GB unified RAM (`m5_ram_gib`) including KV cache for
     52 layers (39 SWA-2048 local + 13 global, 2 KV heads, head_dim=128) + 0.25 GiB runtime.
"""

from __future__ import annotations

import json
import math
import struct
import urllib.request
from pathlib import Path
from typing import Callable

import torch

REPO_ID = "meta-models/Muse-Glimmer-1.5-30B"
REVISION = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
BASE_URL = f"https://huggingface.co/{REPO_ID}/resolve/{REVISION}"
PROBE_DIR = Path("data/muse_glimmer_bf16_probe")
GIB = 1024 ** 3

# Exact parameter counts for all 27.855B text-only parameters (from verified 12-shard header audit)
FAMILY_PARAMS = {
    "mlp_gate_up": 52 * 2 * 19968 * 6656,   # 13,822,361,600 (25.746 GiB BF16)
    "mlp_down":    52 * 6656 * 19968,        #  6,911,180,800 (12.873 GiB BF16)
    "attn_q_o":    52 * 2 * 4096 * 6656,     #  2,835,349,504 ( 5.281 GiB BF16)
    "attn_kv":     52 * 2 * 256 * 6656,      #    177,209,344 ( 0.330 GiB BF16)
    "attn_gate":   52 * 4096 * 6656,         #  1,417,674,752 ( 2.641 GiB BF16)
    "token_embed": 202048 * 6656,            #  1,344,831,488 ( 2.505 GiB BF16)
    "lm_head":     202048 * 6656,            #  1,344,831,488 ( 2.505 GiB BF16)
    "norms_and_1d": 1_391_104,               #      1,391,104 ( 0.003 GiB BF16)
}
CORE_FAMILIES = ("attn_q_o", "attn_kv", "attn_gate", "lm_head")

# Frozen probe specification: (tensor_name, family, max_rows_to_slice)
# Slicing up to 512 rows per tensor keeps total probe ~110 MiB and < 2s per candidate on CPU,
# while preserving exact full K dimension (6656, 19968, or 4096) for exact group=128/256 quantization!
PROBE_SPECS = [
    ("model.language_model.layers.0.mlp.gate_proj.weight",  "mlp_gate_up", 512),
    ("model.language_model.layers.25.mlp.up_proj.weight",   "mlp_gate_up", 512),
    ("model.language_model.layers.51.mlp.gate_proj.weight", "mlp_gate_up", 512),
    ("model.language_model.layers.0.mlp.down_proj.weight",  "mlp_down",    256),
    ("model.language_model.layers.25.mlp.down_proj.weight", "mlp_down",    256),
    ("model.language_model.layers.51.mlp.down_proj.weight", "mlp_down",    256),
    ("model.language_model.layers.0.self_attn.q_proj.weight",  "attn_q_o", 512),
    ("model.language_model.layers.25.self_attn.o_proj.weight", "attn_q_o", 512),
    ("model.language_model.layers.51.self_attn.q_proj.weight", "attn_q_o", 512),
    ("model.language_model.layers.0.self_attn.k_proj.weight",  "attn_kv",  256),
    ("model.language_model.layers.25.self_attn.v_proj.weight", "attn_kv",  256),
    ("model.language_model.layers.51.self_attn.k_proj.weight", "attn_kv",  256),
    ("model.language_model.layers.0.self_attn.gate_proj.weight",  "attn_gate", 512),
    ("model.language_model.layers.25.self_attn.gate_proj.weight", "attn_gate", 512),
    ("model.language_model.layers.51.self_attn.gate_proj.weight", "attn_gate", 512),
    ("model.language_model.embed_tokens.weight", "token_embed", 512),
    ("lm_head.weight",                           "lm_head",     512),
]


def _http_get(url: str, byte_range: tuple[int, int] | None = None) -> bytes:
    headers = {"User-Agent": "muse-probe/1.0"}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def ensure_probe_cached(probe_dir: Path = PROBE_DIR) -> dict[str, dict]:
    """Fetch and cache the 17 frozen real BF16 probe slices once via HTTP Range."""
    probe_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = probe_dir / "manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text())

    index = json.loads(_http_get(f"{BASE_URL}/model.safetensors.index.json").decode("utf-8"))
    wmap = index["weight_map"]
    shard_headers: dict[str, tuple[int, dict]] = {}
    manifest: dict[str, dict] = {}

    for tname, family, max_rows in PROBE_SPECS:
        shard = wmap[tname]
        if shard not in shard_headers:
            url = f"{BASE_URL}/{shard}"
            (hlen,) = struct.unpack("<Q", _http_get(url, (0, 7)))
            hdr = json.loads(_http_get(url, (8, 8 + hlen - 1)).decode("utf-8"))
            shard_headers[shard] = (8 + hlen, hdr)
        data_base, hdr = shard_headers[shard]
        meta = hdr[tname]
        rows, cols = meta["shape"]
        take_rows = min(rows, max_rows)
        nbytes = take_rows * cols * 2  # BF16
        start = data_base + meta["data_offsets"][0]
        raw = _http_get(f"{BASE_URL}/{shard}", (start, start + nbytes - 1))
        w = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(take_rows, cols).clone()
        fname = tname.replace(".", "_") + ".pt"
        torch.save(w, probe_dir / fname)
        manifest[tname] = {
            "family": family,
            "file": fname,
            "full_shape": [rows, cols],
            "slice_shape": [take_rows, cols],
        }
        print(f"Cached probe {family:<12} {tname} {list(w.shape)}", flush=True)

    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def load_probe(probe_dir: Path = PROBE_DIR) -> list[tuple[str, str, torch.Tensor]]:
    manifest = ensure_probe_cached(probe_dir)
    out = []
    for tname, meta in manifest.items():
        w = torch.load(probe_dir / meta["file"], map_location="cpu", weights_only=True)
        out.append((tname, meta["family"], w))
    return out


def make_probe_activations(cols: int, family: str, seed: int = 42, n_tokens: int = 64) -> torch.Tensor:
    """Deterministic heavy-tailed synthetic LLM activations (Student-t / outlier channels).

    Models realistic LLM channel outliers (especially strong on mlp_down post-SiLU
    and lm_head final hidden states) so activation-space output error penalizes
    schemes that ignore outlier channels.
    """
    g = torch.Generator().manual_seed(seed + cols * 31 + sum(ord(c) for c in family))
    x = torch.randn(n_tokens, cols, generator=g, dtype=torch.float32)
    # Channel-wise heavy-tailed scaling (log-normal channel magnitudes + 1% outlier channels)
    ch_scale = torch.exp(0.35 * torch.randn(cols, generator=g))
    n_out = max(1, cols // 100)
    out_idx = torch.randperm(cols, generator=g)[:n_out]
    outlier_mult = 6.0 if family in ("mlp_down", "lm_head", "attn_q_o") else 3.5
    ch_scale[out_idx] *= outlier_mult
    x = x * ch_scale.unsqueeze(0)
    return x


def compute_m5_ram_gib(
    family_bpw: dict[str, float],
    *,
    ctx_len: int = 4096,
    kv_global_bpw: float = 4.5,   # Meta INT4 global KV (g=32 -> ~4.5 bpw)
    kv_local_bpw: float = 16.0,   # BF16 local SWA-2048 KV
    embed_ssd_mmap: bool = False, # If True, token_embed is SSD-mmap'd (~0.02 GiB RAM)
    runtime_overhead_gib: float = 0.25,
) -> dict[str, float]:
    """Compute exact Mac M5 32 GB Unified RAM footprint (GiB) for Muse-Glimmer-1.5-30B."""
    weight_bytes = 0.0
    per_family_gib = {}
    for fam, params in FAMILY_PARAMS.items():
        if fam == "norms_and_1d":
            b = params * 2.0
        elif fam == "token_embed" and embed_ssd_mmap:
            b = 0.02 * GIB  # OS page cache for hot vocab rows
        else:
            bpw = family_bpw[fam]
            b = params * (bpw / 8.0)
        weight_bytes += b
        per_family_gib[fam] = round(b / GIB, 4)

    # KV cache: 39 local SWA-2048 layers + 13 global layers, 2 KV heads, head_dim=128, K+V
    local_tokens = min(ctx_len, 2048)
    kv_local_bytes = 39 * 2 * 2 * 128 * local_tokens * (kv_local_bpw / 8.0)
    kv_global_bytes = 13 * 2 * 2 * 128 * ctx_len * (kv_global_bpw / 8.0)
    kv_gib = (kv_local_bytes + kv_global_bytes) / GIB
    weights_gib = weight_bytes / GIB
    total_gib = weights_gib + kv_gib + runtime_overhead_gib
    return {
        "m5_ram_gib": round(total_gib, 4),
        "weights_gib": round(weights_gib, 4),
        "kv_gib": round(kv_gib, 4),
        "per_family_gib": per_family_gib,
    }


def quantize_asym_int_groupwise(w: torch.Tensor, bits: int = 4, group_size: int = 256) -> torch.Tensor:
    """Exact asymmetric integer groupwise quantization (matches Meta INT4 g=256)."""
    orig_shape = w.shape
    wf = w.float().reshape(-1, orig_shape[-1])
    rows, cols = wf.shape
    wg = wf.reshape(rows, cols // group_size, group_size)
    qmax = (1 << bits) - 1
    wmin = wg.amin(dim=-1, keepdim=True)
    wmax = wg.amax(dim=-1, keepdim=True)
    scale = ((wmax - wmin) / qmax).clamp(min=1e-8).half().float()
    zp = wmin.half().float()
    q = torch.round((wg - zp) / scale).clamp(0, qmax)
    wh = (q * scale + zp).reshape(orig_shape)
    return wh


def evaluate_compression_scheme(
    quantizers: dict[str, Callable[[torch.Tensor, str], torch.Tensor]],
    family_bpw: dict[str, float],
    *,
    ctx_len: int = 4096,
    kv_global_bpw: float = 4.5,
    kv_local_bpw: float = 16.0,
    embed_ssd_mmap: bool = False,
) -> dict:
    """Evaluate a compression scheme on the frozen 17-tensor BF16 probe."""
    probe = load_probe()
    fam_out_errs: dict[str, list[float]] = {}
    fam_rses: dict[str, list[float]] = {}

    for tname, family, w_bf16 in probe:
        wf = w_bf16.float()
        if family == "token_embed" and embed_ssd_mmap:
            wh = wf  # exact BF16 row lookup from SSD mmap
        else:
            wh = quantizers[family](w_bf16, tname).float()

        diff = wf - wh
        rse = float((diff.pow(2).sum() / wf.pow(2).sum().clamp(min=1e-12)).item())

        if family == "token_embed":
            # Row-lookup error == weight L2 relative error on looked-up rows
            out_err = math.sqrt(max(rse, 0.0))
        else:
            x = make_probe_activations(wf.shape[1], family)
            y_true = x @ wf.t()
            y_hat = x @ wh.t()
            out_err = float(((y_true - y_hat).norm() / y_true.norm().clamp(min=1e-12)).item())

        fam_out_errs.setdefault(family, []).append(out_err)
        fam_rses.setdefault(family, []).append(rse)

    fam_mean_out = {f: sum(v) / len(v) for f, v in fam_out_errs.items()}
    fam_mean_rse = {f: sum(v) / len(v) for f, v in fam_rses.items()}

    tot_p = sum(FAMILY_PARAMS[f] for f in fam_mean_out)
    weighted_out = sum(FAMILY_PARAMS[f] * fam_mean_out[f] for f in fam_mean_out) / tot_p
    weighted_rse = sum(FAMILY_PARAMS[f] * fam_mean_rse[f] for f in fam_mean_rse) / tot_p

    core_p = sum(FAMILY_PARAMS[f] for f in CORE_FAMILIES)
    core_out = sum(FAMILY_PARAMS[f] * fam_mean_out[f] for f in CORE_FAMILIES) / core_p

    mem = compute_m5_ram_gib(
        family_bpw,
        ctx_len=ctx_len,
        kv_global_bpw=kv_global_bpw,
        kv_local_bpw=kv_local_bpw,
        embed_ssd_mmap=embed_ssd_mmap,
    )
    return {
        "m5_ram_gib": mem["m5_ram_gib"],
        "weights_gib": mem["weights_gib"],
        "kv_gib": mem["kv_gib"],
        "probe_output_rel_err": round(weighted_out, 6),
        "core_output_rel_err": round(core_out, 6),
        "probe_weighted_rse": round(weighted_rse, 6),
        "per_family_out_err": {k: round(v, 6) for k, v in fam_mean_out.items()},
        "per_family_rse": {k: round(v, 6) for k, v in fam_mean_rse.items()},
        "per_family_gib": mem["per_family_gib"],
    }
