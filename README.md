# Honey 30B 🍯

Experimental Milk Labs research on shrinking Meta Muse-Glimmer-1.5-30B for local, collaborative agents. Honey combines blockwise randomized Hadamard transforms (RHT-512), joint 16-dimensional E8×E8 lattice quantization, and a rank-16 swarm LoRA trained on FineSwarms-Math.

**Status: pre-release.** The full merged checkpoint and fresh-load validation are pending. This repository contains the reference implementation and research evidence, not a ready-to-download 30B checkpoint. Planned model ID: `milk-labs/Honey-30B-Muse-Glimmer-1.5-E8`.

## Research results

| Metric | Reported result | Scope |
|---|---:|---|
| Estimated packed RAM at 4k context | 13.7186 → 10.2008 GiB (−25.6%) | Fixed-width packing projection; not actual measured shard or peak runtime memory |
| Activation probe relative error | 0.122343 → 0.122339 | Frozen 17-tensor probe; not full-model accuracy |
| Sensitive-core probe error | 0.117638 → 0.116889 | Same probe |
| Held-out FineSwarms-Math perplexity | 1.5912 → 1.4521 | Research run; does not establish swarm task accuracy |

The exported reference codec currently stores integer lattice coordinates, gain indices and FP16 row scales. It does **not** implement the proposed compact fixed-width enumeration on disk. Actual checkpoint size and resident memory must be measured; the projected 10.20 GiB is not a shipping claim. See [format notes](docs/FORMAT.md) and [original experiment report](docs/muse-glimmer-30b-compression-and-swarm-report.md).

## Runtime and setup

- Base model: `meta-models/Muse-Glimmer-1.5-30B` pinned to `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`.
- Reference runtime: PyTorch CPU/CUDA/MPS; the separate Metal/MLX kernel is experimental and physical Apple M5 measurements are pending.
- Text only: the rebuild deliberately omits vision/projector tensors. No standard Transformers/GGUF drop-in compatibility is claimed.
- Python 3.12 recommended. Install PyTorch appropriate for your hardware and the dependencies in `requirements.txt`. Full dependency lock and platform parity are pending.

Once the adapter is available, place it at `checkpoints/Muse-Glimmer-1.5-30B-swarm-lora/swarm_lora.safetensors` (SHA-256 below). The rebuild is intensive and requires disk for the output and one upstream shard at a time. It is not run automatically.

```sh
python -m pip install -r requirements.txt
python mac_m5_mlx/run_muse_e8_swarm.py --setup --device cpu
python scripts/verify_checkpoint.py checkpoints/Muse-Glimmer-1.5-30B-rht512-e8xe8-swarm
python mac_m5_mlx/run_muse_e8_swarm.py --streaming --device cpu --prompt 'The capital of France is'
```

The streaming path verifies the manifest and computes a one-token full-layer forward pass. It is not multi-token serving. The other reference loader is experimental; no production use or long-context capacity is guaranteed.

Adapter SHA-256: `bfd40525da9e6a8eff918751d72719fe14d739959fc93dd92d122b8db287e00f`.

## Release gates

1. Obtain all 12 rebuilt shards, config/tokenizer, manifest and per-file hashes; verify 52 layers and 260 LoRA projections.
2. Confirm actual stored bit-width, disk bytes and peak runtime memory; implement and validate packing if needed.
3. Fresh-load multi-token generation and matched held-out evaluation against the original and official INT4; separately benchmark NVIDIA and physical Apple Silicon.
4. Audit code/data provenance, preserve upstream license and notices, pin dependencies, then publish versioned weights and model card.

## License and attribution

The intended license for Milk Labs contributions is Apache-2.0; upstream Meta model is [Apache-2.0](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), with original notices retained. Training uses [FineSwarms-Math](https://huggingface.co/datasets/HuggingFaceSwarms/FineSwarms-Math) (Apache-2.0), including AoPS problems from [NVIDIA Nemotron-SFT-Math-v4](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Math-v4) (AoPS-derived samples CC-BY-4.0). See [NOTICE](NOTICE). No complete weights or training transcripts included here.
