# Honey 30B 🍯

**Honey-30B-Muse-Glimmer-1.5-E8 | Milk Labs**

Honey is a text-only build of [Meta Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) that combines randomized 512-point Hadamard transforms (RHT-512), 16-dimensional E8×E8 lattice quantization, and Swarm fine-tuning.

- **12.50 GiB** complete packed release on disk
- **2.31×** compression of the unpacked E8 release (28.84 GiB)
- **417/417** quantized matrices verified bit-for-bit after packing and unpacking
- **8.74%** lower held-out FineSwarms-Math perplexity with the trained adapter active, before merge and re-quantization (1.5912 → 1.4521)

## Model

| Component | Detail |
|---|---|
| Text parameters | 27.855B |
| Transformer layers | 52 |
| Quantized linear matrices | 417 (26.51B parameters) |
| Architecture | Muse-Glimmer 1.5, causal language model |
| Quantization | RHT-512 + joint 16D E8×E8 |
| Packed format | `honey-e8xe8-v1` |
| Fine-tuning | Rank-16 attention LoRA, merged into all 260 attention projections |
| Input and output | Text |
| License | Apache-2.0 |

## Model size

| Component | Size |
|---|---:|
| Packed linear weights | 9.8984 GiB |
| BF16 normalization tensors | 0.0026 GiB |
| Packed weights and norms | **9.9010 GiB** |
| BF16 token embeddings | 2.5049 GiB |
| 12 weight shards | **12.4060 GiB** |
| Full release including tokenizer, adapter, and supporting files | **12.5041 GiB** |

The unpacked and packed artifacts contain the same quantized weights. The figures above are artifact sizes.

## How the codec works

1. Apply a blockwise randomized Hadamard transform to each weight matrix.
2. Quantize pairs of 8-dimensional lattice vectors jointly in a 16-dimensional E8×E8 sphere using a row scale.
3. Encode coordinates and gains into a fixed-width integer using enumerative coding.
4. Decode the integer back to the original coordinates and gains and reconstruct the weight with the original FP16 row scale.

The codec uses 50–56 bits per 16-dimensional vector depending on the matrix family. The 51-bit candidate for MLP-down and attention-gate matrices has 2,323,653,372,710,400 possible codes, so those families use 52 bits. This preserves the original quantized tensors without re-quantization.

### Codec validation

- Exact shell enumeration for shells 1–57
- Exhaustive collision-free shell-1 bijection across 480 points
- Invalid codes rejected, including mixed lattice cosets and shell overflow
- All 417 matrices unpacked and checked against the original coordinates, gains and row scales
- Packing throughput: 109.71 million parameters/s on an 8-vCPU CPU; unpack verification: 229.36 million parameters/s

## Swarm fine-tuning

Honey uses a rank-16 attention-only LoRA trained for 40 steps on [FineSwarms-Math](https://huggingface.co/datasets/HuggingFaceSwarms/FineSwarms-Math). The adapter is merged into Q, K, V, output and attention-gate projections across all 52 layers.

| Held-out FineSwarms-Math validation perplexity | Value |
|---|---:|
| Before fine-tuning | 1.5912 |
| Trained adapter active, before merge and re-quantization | **1.4521** |

## Reference runtime

This repository includes the packed E8 codec and strict streaming CPU loader. Install Python 3.12, PyTorch for your device and the dependencies pinned in the model package. A fresh packed CPU smoke test completed all 52 layers and predicted ` Paris` with logit 17.44.

Packed checkpoint CPU example:

```python
from mini3.honey_strict_loader import StrictHoney52LLoader

model = StrictHoney52LLoader('/path/to/packed-checkpoint', mode='packed')
result = model.greedy_generate_batch(['The capital of France is'], max_new_tokens=1)
print(result['generated_texts'])
```

For an unpacked checkpoint, run the CPU next-token smoke test:

```sh
python -m pip install -r requirements.txt
python mac_m5_mlx/run_muse_e8_swarm.py --ckpt-dir /path/to/checkpoint --streaming --device cpu --prompt 'The capital of France is'
```

See [format notes](docs/FORMAT.md) and the [research report](docs/muse-glimmer-30b-compression-and-swarm-report.md) for the reference format and rebuild details.

## License and credits

Apache-2.0. Honey uses [Meta Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) at revision `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`. FineSwarms-Math includes CC BY 4.0 AoPS samples from [NVIDIA Nemotron-SFT-Math-v4](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Math-v4). See [LICENSE](LICENSE) and [NOTICE](NOTICE).
