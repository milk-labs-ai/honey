# Option B: Running Swarm-Merged RHT-512 / 16D E8xE8 Muse-Glimmer-1.5-30B on Mac M5 32 GB

This folder runs our **exact trained Swarm-merged `RHT-512 / 16D Joint-RayGS E8xE8` model** (`meta-models/Muse-Glimmer-1.5-30B` @ `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`, `10.20 GiB` Mac M5 RAM + `73.2 MiB` Swarm LoRA merged into all 260 attention projections with zero extra RAM).

## 1. Verified Checksums
- `checkpoints/Muse-Glimmer-1.5-30B-swarm-lora/swarm_lora.safetensors`
  - SHA-256: `bfd40525da9e6a8eff918751d72719fe14d739959fc93dd92d122b8db287e00f`

## 2. Clean Setup & Launch on Your Mac M5 32 GB

```bash
# 1) Install Apple Silicon MLX + PyTorch MPS + Transformers
pip install mlx torch transformers safetensors huggingface_hub

# 2) Build the full 52-layer Swarm-merged RHT-512/E8xE8 checkpoint locally
#    (streams the 12 pinned HF shards 1-by-1, verifies Swarm LoRA SHA-256, merges all 260
#     attention adapters into E8xE8, deletes each raw shard immediately)
python mac_m5_mlx/run_muse_e8_swarm.py --setup --device mps

# 3) Benchmark the exact RHT-512 + 16D E8xE8 Metal kernel on your Mac M5 GPU
python mac_m5_mlx/fwht_512_e8_metal.py --bench

# 4) Run the reproducible KV-cached autoregressive decode TPS benchmark (1 vs 7 streams)
python scripts/benchmark_muse_decode_tps.py --device mps --n-layers 4 --prompt-len 512 --decode-steps 16
```

*(Note: Mac M5 Metal/MPS execution and throughput have not been run on Apple Silicon hardware inside this Linux workspace and remain unverified until executed on your Mac M5; Linux CPU end-to-end verification and checksum checks are verified in `results/muse_decode_tps_measured.json`.)*
