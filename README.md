# Honey 30B 🍯

**Honey-30B-Muse-Glimmer-1.5-E8 | Milk Labs**

Honey is a text-only build of [Meta Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) that combines randomized 512-point Hadamard transforms (RHT-512), 16-dimensional E8×E8 lattice quantization, and Swarm fine-tuning.

- **12.50 GiB** complete packed release on disk
- **2.31×** compression of the unpacked E8 release (28.84 GiB)
- **417/417** quantized matrices verified bit-for-bit after packing and unpacking
- **8.74%** lower held-out FineSwarms-Math perplexity with the trained adapter active, before merge and re-quantization (1.5912 → 1.4521)

## Choose a runtime

| Runtime | Weights | Start here |
|---|---|---|
| Ollama or llama.cpp | [15.86 GiB GGUF](https://huggingface.co/milk-labs/Honey-30B-Muse-Glimmer-1.5-GGUF) | [Download and run](docs/RUNTIMES.md#download-the-gguf). No conversion needed. |
| MLX-LM with the Honey loader | [12.50 GiB E8](https://huggingface.co/milk-labs/Honey-30B-Muse-Glimmer-1.5-E8) | [MLX setup](docs/RUNTIMES.md#mlx). Tested on Linux CPU. Apple silicon is experimental. |
| PyTorch reference | Same E8 release | [Linux CPU quickstart](#packed-cpu-quickstart) |

**Why does Hugging Face show 12B for E8 and 28B for GGUF?** Both releases contain the same 27.855B-parameter text model. The 30B name comes from the original multimodal model. The Hub counts 11.97 billion stored values in E8 because groups of 16 weights share a compressed code. The GGUF metadata describes the full matrix dimensions.

The GGUF is larger because it converts the E8 weights to a format supported by more runtimes. This additional quantization can change outputs. Each version already includes the attention adapter. The size and evaluation tables below refer to E8.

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

The merged, re-quantized release has no reported held-out perplexity here. Exact packing preserves the quantized tensors and does not measure model quality.

## Direct comparison with Meta BF16 (text-only pilot)

| Metric | Meta BF16 | Released Honey | Change |
|---|---:|---:|---:|
| Perplexity (lower is better) | 9.3003 | 9.8115 | +5.50% |
| Next-token top-1 accuracy | 53.94% | 52.60% | −1.33 percentage points |

Both models were evaluated on the same 3,072 next-token targets in 32 evenly spaced 128-token windows from the WikiText-2 raw test split, with the first 32 tokens of each window used as conditioning context. The evaluation used all 52 text layers, identical token IDs and FP32 arithmetic on an NVIDIA A100 80 GB. Meta weights were BF16; Honey weights were decoded from the released packed checkpoint with its merged adapter. Top-1 predictions agreed on 86.56% of targets. The paired window-bootstrap 95% interval for the increase in perplexity was +3.31% to +7.92%.

This measures the combined effect of the released quantization and fine-tuning on a short-context language-modeling sample. It is not a general reasoning, coding, multimodal or official INT4 accuracy comparison. The separate 57% disk reduction from packing the existing E8 representation added no quantization error.

Checkpoint revisions: Meta `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`; Honey `7698363c2cfba38bbfa19438ca61043409a7cdb6`. Dataset: [WikiText-2 raw test](https://huggingface.co/datasets/Salesforce/wikitext). Token-window SHA-256: `35cb71d9fa9690557bc5a7eb0be7db2c3f819a22fc532bfc6a8b9913a4bdf5d8`.

## Packed CPU quickstart

The checkpoint requires the Honey runtime. The upstream configuration still lists a vision architecture, but this release accepts raw text only. The image encoder and projector are absent. Use the custom loader below. The attention adapter is already merged, so leave `swarm_lora.safetensors` unloaded.

Use Linux x86-64 with Python 3.12, uv, Bash, curl, GNU coreutils and GCC with OpenMP. Run from a writable checkout because the codec builds a shared library in `mini3/`. Allow room for 12.5041 GiB of downloads plus the Python environment and caches.

```bash
bash setup_packed.sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python generate_packed.py checkpoint \
  --prompt 'The capital of France is' --prompt 'The capital of Japan is' \
  --prompt 'Hello' --max-new-tokens 2
```

The setup script creates a fresh environment, uses the PyTorch CPU wheel index for torch, installs the remaining pinned packages, compiles the codec, and verifies 23 files against the manifest at [checkpoint revision 7698363](https://huggingface.co/milk-labs/Honey-30B-Muse-Glimmer-1.5-E8/tree/7698363c2cfba38bbfa19438ca61043409a7cdb6). Keep the checkpoint outside version control.

The last output line contains JSON with generated IDs, decoded continuations, first-step top logits, elapsed seconds and process peak RSS in GiB on Linux. The loader left-pads prompts, greedily emits exactly the requested token count, and recomputes the full prefix through 52 layers per step. It has no KV cache or early EOS stop. This CPU reference path can take minutes per step.

The 9.9010 GiB figure counts packed matrices and norms assuming they stay resident. The 2.5049 GiB embedding is memory-mapped. Actual RAM use also depends on mapped pages, unpacked layer buffers, activations, sequence length, batch size and the runtime. Neither weight figure establishes a minimum RAM requirement.

### Verified output

On Linux with four CPU cores and a 16 GiB memory limit, the three prompts above had lengths of 6, 6 and 2 tokens. Both steps passed all 52 layers with finite hidden states and logits. The continuations were ` Paris.`, ` Tokyo.` and `, I`. The batch took 828.3 seconds with 11.583 GiB peak process RSS. This short smoke test does not establish throughput or memory needs for longer contexts.

The separate unpacked research scripts require a different checkpoint. See [format notes](docs/FORMAT.md) and the [research report](docs/muse-glimmer-30b-compression-and-swarm-report.md) for the reference format and rebuild details.

## License and credits

Apache-2.0. Honey uses [Meta Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) at revision `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`. FineSwarms-Math includes CC BY 4.0 AoPS samples from [NVIDIA Nemotron-SFT-Math-v4](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Math-v4). See [LICENSE](LICENSE) and [NOTICE](NOTICE).
