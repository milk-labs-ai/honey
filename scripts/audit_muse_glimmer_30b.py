"""Audit meta-models/Muse-Glimmer-1.5-30B tensor layout and RHT-128 compression tiers.

Reads config.json, model.safetensors.index.json, and all 12 SafeTensors shard JSON
headers via HTTP Range (< 500 KB total transfer). Records exact family breakdown and
Mac M5 32 GB compression tiers to results/muse_glimmer_30b_audit.json and Qualia tables.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import struct
import urllib.request
from collections import defaultdict
from pathlib import Path

REPO_ID = "meta-models/Muse-Glimmer-1.5-30B"
BASE_URL = f"https://huggingface.co/{REPO_ID}/resolve/main"
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "I64": 8, "I32": 4, "U8": 1, "I8": 1}
GIB = 1024 ** 3


def http_get(url: str, byte_range: tuple[int, int] | None = None) -> bytes:
    headers = {"User-Agent": "muse-audit/1.0"}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def fetch_shard_header(shard_name: str) -> tuple[str, dict]:
    url = f"{BASE_URL}/{shard_name}"
    (hlen,) = struct.unpack("<Q", http_get(url, (0, 7)))
    hdr = json.loads(http_get(url, (8, 8 + hlen - 1)).decode("utf-8"))
    hdr.pop("__metadata__", None)
    return shard_name, hdr


def classify_tensor(name: str, shape: list[int], dtype: str) -> str:
    low = name.lower()
    if "vision" in low or "visual" in low or "projector" in low or "multi_modal_projector" in low:
        return "vision_and_projector"
    if "embed_tokens" in low:
        return "token_embed"
    if "lm_head" in low:
        return "lm_head"
    if len(shape) < 2 or "norm" in low or dtype not in ("BF16", "F16", "F32"):
        return "norms_and_1d"
    if "mlp" in low or "feed_forward" in low or "gate_proj" in low or "up_proj" in low or "down_proj" in low:
        return "dense_ffn"
    if "attn" in low or "q_proj" in low or "k_proj" in low or "v_proj" in low or "o_proj" in low:
        return "attention_proj"
    return "other_weights"


async def main() -> None:
    import qualia

    meta = json.loads(http_get(f"https://huggingface.co/api/models/{REPO_ID}").decode("utf-8"))
    revision = meta["sha"]
    index = json.loads(http_get(f"{BASE_URL}/model.safetensors.index.json").decode("utf-8"))
    shards = sorted(set(index["weight_map"].values()))
    print(f"Auditing {REPO_ID} @ {revision} ({len(shards)} shards)...", flush=True)

    all_tensors: dict[str, dict] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for sname, hdr in pool.map(fetch_shard_header, shards):
            for k, v in hdr.items():
                all_tensors[k] = {"shard": sname, "dtype": v["dtype"], "shape": v["shape"]}

    fam = defaultdict(lambda: {
        "count": 0, "params": 0, "bf16_bytes": 0,
        "elig_128_count": 0, "elig_128_params": 0,
        "examples": [], "inelig_examples": [],
    })

    for name, info in sorted(all_tensors.items()):
        shape, dtype = info["shape"], info["dtype"]
        numel = 1
        for d in shape:
            numel *= d
        b = numel * DTYPE_BYTES.get(dtype, 2)
        cat = classify_tensor(name, shape, dtype)
        f = fam[cat]
        f["count"] += 1
        f["params"] += numel
        f["bf16_bytes"] += b
        elig = (dtype in ("BF16", "F16", "F32") and len(shape) >= 2 and shape[-1] % 128 == 0)
        if elig:
            f["elig_128_count"] += 1
            f["elig_128_params"] += numel
        elif len(f["inelig_examples"]) < 4:
            f["inelig_examples"].append({"name": name, "shape": shape, "dtype": dtype})
        if len(f["examples"]) < 5:
            f["examples"].append({"name": name, "shape": shape, "dtype": dtype})

    print(f"\nTotal tensors: {len(all_tensors)}")
    print(f"{'Family':<24} {'Count':>6} {'Params(B)':>10} {'BF16 GiB':>10} {'Elig128':>10}")
    fam_rows = []
    for cat, f in sorted(fam.items(), key=lambda kv: -kv[1]["bf16_bytes"]):
        print(f"{cat:<24} {f['count']:>6} {f['params']/1e9:>10.3f} {f['bf16_bytes']/GIB:>10.3f} {f['elig_128_count']:>4}/{f['count']:<4}")
        fam_rows.append({
            "family": cat,
            "tensor_count": f["count"],
            "params_billions": round(f["params"] / 1e9, 4),
            "bf16_gib": round(f["bf16_bytes"] / GIB, 4),
            "eligible_g128_count": f["elig_128_count"],
        })

    def calc_tier(name: str, bpw_map: dict[str, float], drop: set[str]) -> dict:
        tot_b = 0.0
        kept_p = 0
        for cat, f in fam.items():
            if cat in drop:
                continue
            kept_p += f["params"]
            if cat in bpw_map:
                bpw = bpw_map[cat]
                elig_p = f["elig_128_params"]
                inelig_b = f["bf16_bytes"] - elig_p * 2
                tot_b += elig_p * (bpw / 8.0) + max(0, inelig_b)
            else:
                tot_b += f["bf16_bytes"]
        return {
            "tier": name,
            "kept_params_b": round(kept_p / 1e9, 3),
            "weights_gib": round(tot_b / GIB, 2),
            "eff_bpw": round(tot_b * 8.0 / max(kept_p, 1), 2),
        }

    tiers = [
        calc_tier("full_bf16_baseline", {}, set()),
        calc_tier("text_only_bf16", {}, {"vision_and_projector"}),
        calc_tier("text_bf16_attn_emb_rht3_ffn", {"dense_ffn": 3.125}, {"vision_and_projector"}),
        calc_tier("text_bf16_attn_emb_rht2_ffn", {"dense_ffn": 2.078}, {"vision_and_projector"}),
        calc_tier("text_rht4_attn_emb_rht3_ffn", {"dense_ffn": 3.125, "attention_proj": 4.125, "token_embed": 4.125, "lm_head": 4.125}, {"vision_and_projector"}),
        calc_tier("text_rht4_attn_emb_rht2_ffn", {"dense_ffn": 2.078, "attention_proj": 4.125, "token_embed": 4.125, "lm_head": 4.125}, {"vision_and_projector"}),
        calc_tier("multimodal_rht4_core_rht3_ffn", {"dense_ffn": 3.125, "attention_proj": 4.125, "token_embed": 4.125, "lm_head": 4.125, "vision_and_projector": 4.125}, set()),
    ]

    print("\n=== Muse-Glimmer-1.5-30B Compression Tiers ===")
    print(f"{'Tier':<34} {'Params(B)':>10} {'Weights GiB':>12} {'Eff BPW':>8}")
    for t in tiers:
        print(f"{t['tier']:<34} {t['kept_params_b']:>10.3f} {t['weights_gib']:>12.2f} {t['eff_bpw']:>8.2f}")

    Path("results/muse_glimmer_30b_audit.json").write_text(
        json.dumps({"repo": REPO_ID, "revision": revision, "shards": len(shards), "families": dict(fam), "tiers": tiers}, indent=2)
    )

    t1 = qualia.table("muse-glimmer-30b-families")
    r1 = await t1.write(fam_rows, row_ids=[r["family"] for r in fam_rows])
    t2 = qualia.table("muse-glimmer-30b-tiers")
    r2 = await t2.write(tiers, row_ids=[t["tier"] for t in tiers])
    print("Wrote Qualia tables:", r1["claim_id"], r2["claim_id"])


if __name__ == "__main__":
    asyncio.run(main())
