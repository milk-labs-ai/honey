# Experimental Mac M5 research scripts

These scripts target the separate unpacked research format. The historical 10.20 GiB figure was a projection. No Apple Silicon throughput or RAM measurement has been verified here. For the published packed checkpoint, use the [Honey MLX loader](../docs/RUNTIMES.md#mlx) or the [Linux CPU reference](../README.md#packed-cpu-quickstart).

## 1. Verified Checksums
- `checkpoints/Muse-Glimmer-1.5-30B-swarm-lora/swarm_lora.safetensors`
  - SHA-256: `bfd40525da9e6a8eff918751d72719fe14d739959fc93dd92d122b8db287e00f`

## 2. Scope of the benchmark

The [CPU benchmark](../results/muse_decode_tps_measured.json) measures one layer. The 52-layer rates in that file are extrapolations. The original Mac setup requires a locally supplied adapter and a separate rebuild from base weights.
