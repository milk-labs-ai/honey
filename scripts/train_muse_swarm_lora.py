"""End-to-end RHT-512 16D Joint-RayGS E8xE8 Compression + Swarm Core-LoRA SFT for Muse-Glimmer-1.5-30B.

Runs on 1x A100 80 GB:
  1. Streams all 12 BF16 SafeTensors shards of meta-models/Muse-Glimmer-1.5-30B 1-by-1
     (deleting each temp shard immediately), compressing all 52 text layers + lm_head
     on GPU with our winning RHT-512 16D Joint-RayGS E8xE8 codec (10.2008 GiB Mac M5 RAM,
     C-8c46c2fb4690) while keeping token_embed in exact BF16 on CPU (SSD-mmap target).
  2. Attaches rank-16 Swarm LoRA to all 260 attention projections (q_proj, k_proj, v_proj,
     o_proj, self_attn.gate_proj) and trains on FineSwarms-Math with exact native
     assistant_only_loss masking (SmolSwarm-9B recipe).
  3. Logs live metrics to a local JSONL file `muse-glimmer-swarm-lora-sft`.
  4. Saves the standalone Swarm LoRA adapter to
     checkpoints/Muse-Glimmer-1.5-30B-swarm-lora/swarm_lora.safetensors
     and exports the merged compressed metadata + adapted core weights to
     checkpoints/Muse-Glimmer-1.5-30B-rht512-e8xe8-swarm/.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file
from tqdm import tqdm
from transformers import AutoConfig, AutoTokenizer
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerRMSNorm,
    MuseGlimmerTextModel,
    MuseGlimmerTextRotaryEmbedding,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mini3.e8_codec import (
    MUSE_WINNING_BTOT,
    classify_muse_tensor,
    dequantize_tensor_rht512_e8xe8,
    quantize_tensor_rht512_e8xe8,
)

REPO_ID = "meta-models/Muse-Glimmer-1.5-30B"
REV = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
PARQUET_PATH = Path("data/fineswarms_qwen4_sft/train-00000-of-00001.parquet")
SPLIT_DIR = Path("data/fineswarms_muse_sft")
ADAPTER_DIR = Path("checkpoints/Muse-Glimmer-1.5-30B-swarm-lora")
MERGED_DIR = Path("checkpoints/Muse-Glimmer-1.5-30B-rht512-e8xe8-swarm")
TEMP_SHARD_DIR = Path(".cache/muse_tmp_shards")
LOCAL_E8_CACHE = Path(".cache/muse_e8_cache")


class E8Linear(nn.Module):
    """Frozen RHT-512 16D Joint-RayGS E8xE8 linear layer with on-the-fly GPU dequantization."""

    def __init__(self, p2_int8: torch.Tensor, g_idx: torch.Tensor, row_s: torch.Tensor, tname: str, b_tot: int):
        super().__init__()
        self.register_buffer("p2_int8", p2_int8, persistent=True)
        self.register_buffer("g_idx", g_idx, persistent=True)
        self.register_buffer("row_s", row_s, persistent=True)
        self.tname = tname
        self.b_tot = b_tot
        self.out_features, self.in_features = p2_int8.shape

    def dequantize(self) -> torch.Tensor:
        return dequantize_tensor_rht512_e8xe8(
            self.p2_int8, self.g_idx, self.row_s, self.tname, self.b_tot, out_dtype=torch.bfloat16
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize()
        return F.linear(x, w)


class E8LoRALinear(nn.Module):
    """Frozen RHT-512 16D E8xE8 linear layer + trainable BF16 rank-r LoRA adapter."""

    def __init__(self, base: E8Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = alpha / rank
        dev = base.p2_int8.device
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.bfloat16, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.bfloat16, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        delta = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
        return y + delta


class CPUEmbedding(nn.Module):
    """Exact BF16 token_embed kept on CPU RAM with MuseGlimmerRMSNorm (models Mac M5 SSD-mmap)."""

    def __init__(self, weight_cpu: torch.Tensor, norm_eps: float = 1e-5):
        super().__init__()
        self.weight_cpu = weight_cpu  # [vocab, hidden] bfloat16 on CPU
        self.embed_norm = MuseGlimmerRMSNorm(eps=norm_eps, with_scale=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        ids_cpu = input_ids.detach().to("cpu")
        emb = F.embedding(ids_cpu, self.weight_cpu).to(device=input_ids.device, dtype=torch.bfloat16, non_blocking=True)
        return self.embed_norm(emb)


def set_submodule(root: nn.Module, path: str, mod: nn.Module) -> None:
    parts = path.split(".")
    cur = root
    for p in parts[:-1]:
        cur = getattr(cur, p)
    setattr(cur, parts[-1], mod)


def load_or_stream_compress_muse(device: torch.device) -> tuple[MuseGlimmerTextModel, E8Linear, dict]:
    """Stream-compress all 12 shards on GPU (caching to LOCAL_E8_CACHE for instant restarts)."""
    t0 = time.time()
    TEMP_SHARD_DIR.mkdir(parents=True, exist_ok=True)
    LOCAL_E8_CACHE.mkdir(parents=True, exist_ok=True)
    cfg = AutoConfig.from_pretrained(REPO_ID, revision=REV)
    tcfg = cfg.text_config
    tcfg._attn_implementation = "sdpa"

    with torch.device("meta"):
        model = MuseGlimmerTextModel(tcfg)

    idx_path = hf_hub_download(REPO_ID, "model.safetensors.index.json", revision=REV, local_dir=str(TEMP_SHARD_DIR))
    wmap = json.loads(Path(idx_path).read_text())["weight_map"]
    shards = sorted(set(wmap.values()))

    lm_head_mod: E8Linear | None = None
    quant_stats = {"tensors": 0, "sum_rse_num": 0.0, "sum_rse_den": 0.0}

    for sname in tqdm(shards, desc="Stream-compress Muse shards"):
        cache_file = LOCAL_E8_CACHE / (sname + ".e8.pt")
        if cache_file.exists():
            pack = torch.load(cache_file, map_location="cpu", weights_only=True)
        else:
            local_shard = hf_hub_download(REPO_ID, sname, revision=REV, local_dir=str(TEMP_SHARD_DIR))
            pack = {}
            with safe_open(local_shard, framework="pt", device="cpu") as f:
                for k in f.keys():
                    sl = f.get_slice(k)
                    fam = classify_muse_tensor(k, list(sl.get_shape()))
                    if fam == "vision_and_projector":
                        continue
                    w = f.get_tensor(k)
                    if fam in MUSE_WINNING_BTOT:
                        bt = MUSE_WINNING_BTOT[fam]
                        w_gpu = w.to(device=device, dtype=torch.bfloat16)
                        p2, g, s = quantize_tensor_rht512_e8xe8(w_gpu, k, bt, chunk_rows=1024)
                        pack[k] = ("e8", bt, p2.cpu(), g.cpu(), s.cpu())
                        del w_gpu, p2, g, s
                    else:
                        pack[k] = ("raw", w.to(torch.bfloat16).cpu())
            torch.save(pack, cache_file)
            try:
                os.remove(local_shard)
            except OSError:
                pass

        for k, entry in pack.items():
            if entry[0] == "e8":
                _, bt, p2, g, s = entry
                mod = E8Linear(p2.to(device), g.to(device), s.to(device), k, bt)
                if k == "lm_head.weight":
                    lm_head_mod = mod
                else:
                    sub = k.replace("model.language_model.", "").removesuffix(".weight")
                    set_submodule(model, sub, mod)
                quant_stats["tensors"] += 1
            else:
                _, w_raw = entry
                if k == "model.language_model.embed_tokens.weight":
                    model.embed_tokens = CPUEmbedding(w_raw, norm_eps=tcfg.rms_norm_eps)
                else:
                    sub = k.replace("model.language_model.", "")
                    parts = sub.split(".")
                    cur = model
                    for p in parts[:-1]:
                        cur = getattr(cur, p)
                    setattr(cur, parts[-1], nn.Parameter(w_raw.to(device), requires_grad=False))
        del pack
        gc.collect()
        torch.cuda.empty_cache()

    model.rotary_emb = MuseGlimmerTextRotaryEmbedding(config=tcfg).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    assert lm_head_mod is not None
    vram_gib = torch.cuda.memory_allocated() / (1024**3)
    print(f"Loaded RHT-512 16D E8xE8 Muse-Glimmer on CUDA in {time.time()-t0:.1f}s | GPU allocated: {vram_gib:.2f} GiB", flush=True)
    return model, lm_head_mod, quant_stats


def attach_attention_lora(model: MuseGlimmerTextModel, rank: int = 16, alpha: float = 32.0) -> tuple[list[nn.Parameter], int]:
    """Attach rank-r LoRA to all 260 attention projections (q, k, v, o, self_attn.gate_proj)."""
    targets = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj")
    params: list[nn.Parameter] = []
    n_attached = 0
    for layer in model.layers:
        attn = layer.self_attn
        for name in targets:
            if hasattr(attn, name) and isinstance(getattr(attn, name), E8Linear):
                wrapped = E8LoRALinear(getattr(attn, name), rank=rank, alpha=alpha)
                setattr(attn, name, wrapped)
                params.extend([wrapped.lora_A, wrapped.lora_B])
                n_attached += 1
    n_params = sum(p.numel() for p in params)
    print(f"Attached rank-{rank} Swarm LoRA to {n_attached} attention projections ({n_params/1e6:.2f}M trainable params).", flush=True)
    return params, n_attached


def chunked_lm_head_loss(
    hidden: torch.Tensor,
    labels: torch.Tensor,
    lm_head: E8Linear,
    output_multiplier: float,
    softcap: float | None,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Memory-efficient exact shifted cross-entropy with Muse-Glimmer softcapping."""
    h = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
    y = labels[:, 1:].reshape(-1)
    valid = y != -100
    n_valid = int(valid.sum().item())
    if n_valid == 0:
        return hidden.sum() * 0.0
    h_val = h[valid]
    y_val = y[valid]
    w_lm = lm_head.dequantize()
    total_loss = torch.zeros((), dtype=torch.float32, device=hidden.device)
    for i in range(0, n_valid, chunk_size):
        hi = h_val[i:i + chunk_size]
        yi = y_val[i:i + chunk_size]
        logits = F.linear(hi, w_lm).float() * output_multiplier
        if softcap is not None and softcap > 0:
            logits = torch.tanh(logits / softcap) * softcap
        total_loss = total_loss + F.cross_entropy(logits, yi, reduction="sum")
    return total_loss / n_valid


def tokenize_example(tok, msgs_json: str, max_seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    msgs = json.loads(msgs_json) if isinstance(msgs_json, str) else msgs_json
    out = tok.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=False,
        return_assistant_tokens_mask=True, return_dict=True,
    )
    ids = list(out["input_ids"])[:max_seq_len]
    mask = list(out["assistant_masks"])[:max_seq_len]
    labels = [tid if m == 1 else -100 for tid, m in zip(ids, mask)]
    return torch.tensor([ids], dtype=torch.long), torch.tensor([labels], dtype=torch.long)


@torch.no_grad()
def evaluate_val_loss(
    model: MuseGlimmerTextModel,
    lm_head: E8Linear,
    tok,
    msgs_col,
    val_rows: list[dict],
    max_seq_len: int,
    device: torch.device,
    output_multiplier: float,
    softcap: float | None,
) -> float:
    model.eval()
    losses = []
    for rec in val_rows:
        ids, labels = tokenize_example(tok, msgs_col[rec["row_idx"]].as_py(), max_seq_len)
        if (labels[:, 1:] != -100).sum().item() == 0:
            continue
        out = model(input_ids=ids.to(device), use_cache=False)
        loss = chunked_lm_head_loss(out.last_hidden_state, labels.to(device), lm_head, output_multiplier, softcap)
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / max(len(losses), 1)


async def main() -> None:
    from scripts.local_metrics import LocalMetrics

    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=25)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-seq-len", type=int, default=10240)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--val-count", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--table-name", type=str, default="muse-glimmer-swarm-lora-sft")
    args = ap.parse_args()

    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(REPO_ID, revision=REV)
    pq_tbl = pq.read_table(PARQUET_PATH)
    msgs_col = pq_tbl["messages"]

    all_train = [r for r in json.loads((SPLIT_DIR / "split_16k_train.json").read_text()) if r["muse_tokens"] <= args.max_seq_len]
    all_val = [r for r in json.loads((SPLIT_DIR / "split_16k_val.json").read_text()) if r["muse_tokens"] <= args.max_seq_len][:args.val_count]
    print(f"Muse-Glimmer FineSwarms-Math Swarm LoRA SFT: {len(all_train)} train, {len(all_val)} val <= {args.max_seq_len} tok", flush=True)

    model, lm_head, _ = load_or_stream_compress_muse(device)
    tcfg = model.config
    out_mult = float(getattr(tcfg, "output_multiplier", 1.0))
    softcap = getattr(tcfg, "final_logit_softcapping", None)

    lora_params, n_attached = attach_attention_lora(model, rank=args.rank, alpha=args.rank * 2.0)
    opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=0.01)

    run_id = f"m{int(time.time())}"
    log_tbl = LocalMetrics(Path("results") / f"{args.table_name}.jsonl")
    t_start = time.time()

    val_loss_0 = evaluate_val_loss(model, lm_head, tok, msgs_col, all_val, args.max_seq_len, device, out_mult, softcap)
    print(f"[Step 000] Baseline held-out FineSwarms val_loss={val_loss_0:.4f} (PPL={math.exp(val_loss_0):.3f})", flush=True)
    await log_tbl.write([{
        "step": 0, "train_loss": round(val_loss_0, 5), "val_loss": round(val_loss_0, 5),
        "val_ppl": round(math.exp(val_loss_0), 4), "lr": 0.0, "grad_norm": 0.0,
        "vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3), "elapsed_sec": 0.0,
    }], row_ids=[f"{run_id}_step_0000"])

    val_loss_last = val_loss_0
    nonfinite = 0
    tr_idx = 0
    pbar = tqdm(range(1, args.max_steps + 1), desc="Muse Swarm LoRA SFT")
    for step in pbar:
        # Cosine LR with 3-step warmup
        if step <= 3:
            lr_now = args.lr * (step / 3.0)
        else:
            prog = (step - 3) / max(args.max_steps - 3, 1)
            lr_now = args.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        used = 0
        while used < args.grad_accum:
            rec = all_train[tr_idx % len(all_train)]
            tr_idx += 1
            ids, labels = tokenize_example(tok, msgs_col[rec["row_idx"]].as_py(), args.max_seq_len)
            if (labels[:, 1:] != -100).sum().item() == 0:
                continue
            out = model(input_ids=ids.to(device), use_cache=False)
            loss = chunked_lm_head_loss(out.last_hidden_state, labels.to(device), lm_head, out_mult, softcap) / args.grad_accum
            if not torch.isfinite(loss):
                nonfinite += 1
                if nonfinite >= 5:
                    raise RuntimeError("5 non-finite losses; aborting.")
                continue
            loss.backward()
            step_loss += float(loss.item()) * args.grad_accum
            used += 1
            del out, loss

        gnorm = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
        opt.step()
        step_loss /= max(used, 1)
        vram_gib = torch.cuda.max_memory_allocated() / (1024**3)
        pbar.set_postfix(loss=f"{step_loss:.3f}", vram=f"{vram_gib:.1f}G")

        rec_row = {
            "step": step, "train_loss": round(step_loss, 5), "val_loss": None, "val_ppl": None,
            "lr": round(lr_now, 7), "grad_norm": round(gnorm, 4),
            "vram_gib": round(vram_gib, 3), "elapsed_sec": round(time.time() - t_start, 1),
        }
        if step % args.eval_every == 0 or step == args.max_steps:
            val_loss_last = evaluate_val_loss(model, lm_head, tok, msgs_col, all_val, args.max_seq_len, device, out_mult, softcap)
            rec_row["val_loss"] = round(val_loss_last, 5)
            rec_row["val_ppl"] = round(math.exp(val_loss_last), 4)
            print(f"[Step {step:03d}/{args.max_steps}] train_loss={step_loss:.4f} | val_loss={val_loss_last:.4f} (PPL={math.exp(val_loss_last):.3f}) | gnorm={gnorm:.3f} | vram={vram_gib:.2f} GiB", flush=True)
        await log_tbl.write([rec_row], row_ids=[f"{run_id}_step_{step:04d}"])

    # Export standalone Swarm LoRA adapter + merged E8-requantized attention metadata
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    adapter_sd = {}
    merged_attn_sd = {}
    for li, layer in enumerate(model.layers):
        attn = layer.self_attn
        for name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"):
            mod = getattr(attn, name)
            if isinstance(mod, E8LoRALinear):
                prefix = f"model.language_model.layers.{li}.self_attn.{name}"
                adapter_sd[f"{prefix}.lora_A"] = mod.lora_A.detach().cpu().contiguous()
                adapter_sd[f"{prefix}.lora_B"] = mod.lora_B.detach().cpu().contiguous()
                # Merge LoRA into dequantized weight and re-quantize with RHT-512 16D E8xE8 (zero extra RAM!)
                w_merged = mod.base.dequantize().float() + (mod.lora_B.float() @ mod.lora_A.float()) * mod.scale
                p2, g, s = quantize_tensor_rht512_e8xe8(w_merged.to(torch.bfloat16), f"{prefix}.weight", mod.base.b_tot)
                merged_attn_sd[f"{prefix}.p2_int8"] = p2.cpu()
                merged_attn_sd[f"{prefix}.g_idx"] = g.cpu()
                merged_attn_sd[f"{prefix}.row_s"] = s.cpu()

    adapter_path = ADAPTER_DIR / "swarm_lora.safetensors"
    save_file(adapter_sd, str(adapter_path), metadata={"rank": str(args.rank), "alpha": str(args.rank * 2), "base_model": REPO_ID, "compression": "rht512_16d_joint_raygs_e8xe8"})
    merged_attn_path = MERGED_DIR / "merged_attention_e8xe8.safetensors"
    save_file(merged_attn_sd, str(merged_attn_path))

    # Copy tokenizer & configs into MERGED_DIR
    for cfg_name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "LICENSE"):
        try:
            hf_hub_download(REPO_ID, cfg_name, revision=REV, local_dir=str(MERGED_DIR))
        except Exception:
            pass

    val_ppl_before = round(math.exp(val_loss_0), 4)
    val_ppl_after = round(math.exp(val_loss_last), 4)
    peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    adapter_mib = round(adapter_path.stat().st_size / (1024**2), 2)
    summary = {
        "steps": args.max_steps, "max_seq_len": args.max_seq_len, "rank": args.rank,
        "val_loss_before": round(val_loss_0, 5), "val_ppl_before": val_ppl_before,
        "val_loss_after": round(val_loss_last, 5), "val_ppl_after": val_ppl_after,
        "val_ppl_improvement_pct": round(100.0 * (val_ppl_before - val_ppl_after) / val_ppl_before, 2),
        "peak_vram_gib": peak_vram_gib, "elapsed_sec": round(time.time() - t_start, 1),
        "adapter_path": str(adapter_path), "adapter_mib": adapter_mib,
        "adapter_sha256": hashlib.sha256(adapter_path.read_bytes()).hexdigest(),
        "merged_attn_path": str(merged_attn_path),
    }
    (MERGED_DIR / "swarm_sft_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== MUSE-GLIMMER SWARM LORA SFT COMPLETE ===")
    print(json.dumps(summary, indent=2))

    muse_swarm_val_ppl_before = val_ppl_before
    muse_swarm_val_ppl_after = val_ppl_after
    muse_swarm_peak_vram_gib = peak_vram_gib


if __name__ == "__main__":
    asyncio.run(main())
