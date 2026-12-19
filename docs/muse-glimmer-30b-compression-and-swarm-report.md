# Muse-Glimmer-1.5-30B Compression Hillclimb & Mac M5 Swarm LoRA SFT Report

**Historical experiment.** The memory and concurrency figures below are projections, not measured M5 results. In the final packed format, `mlp_down` and `attn_gate` use 52 bits per 16 values rather than the historical 51-bit candidates.

**Target Model**: `meta-models/Muse-Glimmer-1.5-30B` (pinned commit `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`, Apache-2.0, `27.855B` text params / `51.88 GiB` text BF16, `55.46 GiB` full BF16).  
**Target Deployment**: Mac M5 32 GB Unified RAM — **7+ concurrent coding agents at 100k context** (`~13.2 GiB` total RAM with INT4 global KV, leaving `>10.5 GiB` headroom).

---

## 1. 11-Run, 3-Layer Compression Hillclimb Summary

All candidates were evaluated on the exact same frozen 17-tensor BF16 probe spanning all 7 text weight families (`mlp_gate_up`, `mlp_down`, `attn_q_o`, `attn_kv`, `attn_gate`, `token_embed`, `lm_head`) and required to beat **Meta's official Asymmetric INT4 (`g=256`, `4.125 bpw`, `13.7186 GiB`)** on **BOTH** full-model output error (`<= 0.122343`) AND sensitive-core error (`attn_q_o + attn_kv + attn_gate + lm_head <= 0.117638`):

| Layer | Approach | Projected M5 RAM (4k ctx) | Probe Err (`<=0.1223`) | Core Err (`<=0.1176`) | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| 0 | Meta official Asym INT4 `g=256` (`4.125 bpw`) | `13.7186 GiB` | `0.122343` | `0.117638` | Baseline |
| 1 | RHT-128 NF11/NF4 + SSD-mmap `token_embed` | `11.5205 GiB` | `0.121993` | `0.105015` | `-2.20 GiB` |
| 2 | RHT-128 M10/M12 Q8 (tighter bit-packing) | `11.4164 GiB` | `0.122304` | `0.115110` | `-2.30 GiB` |
| 1 | RHT-128 Clean Core + `g=64` Q4 affine scales | `11.3696 GiB` | `0.122266` | `0.107821` | `-2.35 GiB` |
| 1 | RHT-128 Universal 2D Gaussian LBG VQ | `11.0561 GiB` | `0.122168` | `0.115089` | `-2.66 GiB` |
| 2 | RHT-128 8D Radially Companded E8 Lattice VQ | `10.5377 GiB` | `0.122081` | `0.116304` | `-3.18 GiB` |
| 3 | RHT-512 8D EL-Bennett E8 + Q3/Q4-chi scales | `10.4671 GiB` | `0.122186` | `0.116815` | `-3.25 GiB` |
| **3 (Fixed-Width Champion)** | **RHT-512 16D Fixed-Width Joint-RayGS `E8 × E8` (1 FP16 scale/row)** | **`10.2008 GiB`** | **`0.122339`** | **`0.116889`** | **`-3.52 GiB / -25.6%`, zero Huffman/group scales** |
| 3 (VLC Champion) | RHT-128 Canonical Huffman Prefix-Coded E8 | `10.1842 GiB` | `0.122340` | `0.116750` | Within `0.14 GiB` of `10.04 GiB` E8 entropy bound |

**Winning Bit Allocation (`mini3/e8_codec.py`, `10.2008 GiB`)**:
- `mlp_gate_up`: `50/16` (`3.1250 bpw`), `mlp_down`: `51/16` (`3.1875 bpw`), `attn_gate`: `51/16` (`3.1875 bpw`)
- `attn_q_o`: `53/16` (`3.3125 bpw`), `attn_kv`: `55/16` (`3.4375 bpw`), `lm_head`: `56/16` (`3.5000 bpw`)
- `token_embed`: Exact BF16 via SSD-mmap (`0.02 GiB` RAM, `0.000` error) with `MuseGlimmerRMSNorm` preserved.

---

## 2. Swarm LoRA SFT Results (`FineSwarms-Math`, 1× A100 80 GB)

Trained rank-16 LoRA (`38.34M` trainable params across all `260` attention projections: `q_proj, k_proj, v_proj, o_proj, self_attn.gate_proj`) directly on the compressed 52-layer RHT-512 16D Joint-RayGS `E8 × E8` model (`160` full multi-turn Legion transcripts up to `10,240` tokens, native `return_assistant_tokens_mask=True`, `grad_accum=4`, `lr=1e-4` cosine, `59.47 GiB` peak VRAM, `58 min` ≈ `~$3.03`):

| Step | Held-Out Val Loss | Held-Out Val PPL | Grad Norm |
| ---: | ---: | ---: | ---: |
| 0 (Base compressed Muse-Glimmer) | `0.46446` | `1.5912` | — |
| 5 | `0.4058` | `1.5005` | `0.266` |
| 10 | `0.3896` | `1.4764` | `17.000` |
| 15 | `0.3811` | `1.4639` | `0.262` |
| 20 | `0.3778` | `1.4591` | `0.246` |
| 25 | `0.3755` | `1.4557` | `0.205` |
| 30 | `0.3742` | `1.4538` | `0.214` |
| 35 | `0.3735` | `1.4528` | `0.219` |
| **40 (Adapter active, before merge)** | **`0.37303`** | **`1.4521 (-8.74%)`** | **`0.184`** |


The final loss and perplexity were measured before merging and re-quantization. This run did not re-score the merged checkpoint.

---

## 3. Artifacts Delivered

- **Standalone Swarm LoRA Adapter**: `checkpoints/Muse-Glimmer-1.5-30B-swarm-lora/swarm_lora.safetensors` (`73.19 MiB`, SHA-256 `bfd40525da9e6a8e...`).
- **Merged & Re-quantized Attention Core**: `checkpoints/Muse-Glimmer-1.5-30B-rht512-e8xe8-swarm/merged_attention_e8xe8.safetensors`.
- **Reusable Codec & Training Scripts**: `mini3/e8_codec.py`, `mini3/hadamard.py`, `mini3/muse_eval.py`, `scripts/train_muse_swarm_lora.py`, `scripts/prepare_fineswarms_muse_sft.py`.
- **Self-Contained ZIP Export**: `exports/muse-glimmer-30b-m5-swarm-kit.zip`.
