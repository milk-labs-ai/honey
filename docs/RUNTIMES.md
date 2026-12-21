# Running Honey 30B locally

Use the original E8 release for MLX or PyTorch. For Ollama or llama.cpp, download the ready-to-run GGUF. Both formats already include the attention adapter.

| Runtime | Download | What to expect |
|---|---|---|
| [CPU reference](../README.md#packed-cpu-quickstart) | [Original E8](https://huggingface.co/milk-labs/Honey-30B-Muse-Glimmer-1.5-E8), 12.50 GiB | Linux x86-64 with PyTorch. Slow, straightforward check of the original weights. |
| [MLX](#mlx) | Original E8, 12.50 GiB | Honey loader with MLX-LM layers and a CPU decoder. Experimental on Apple silicon. |
| [llama.cpp](#llamacpp) or [Ollama](#ollama) | [GGUF](https://huggingface.co/milk-labs/Honey-30B-Muse-Glimmer-1.5-GGUF), 15.86 GiB | One file. The additional quantization can change outputs. |

These are file sizes. Leave extra memory for computation, the operating system and the context. Begin with short raw prompts. The examples check text continuation. They do not establish chat, tool use, long-context quality or Apple GPU performance.

## MLX

For Apple silicon, use a native arm64 shell, macOS 15 or later, Python 3.12, [uv](https://docs.astral.sh/uv/) and the Xcode Command Line Tools. Run `xcode-select --install` if `cc` is missing. Clone the repository or start at the third command from an existing checkout of this revision.

```sh
git clone https://github.com/milk-labs-ai/honey.git
cd honey
uv venv --python 3.12 .venv-mlx
uv pip install --python .venv-mlx/bin/python -r requirements-mlx.txt
.venv-mlx/bin/python -m honey_runtime.mlx --prompt 'The capital of France is' --max-new-tokens 2
```

The first run fetches the pinned E8 release into the Hugging Face cache. To reuse a complete download, including its checksum manifest, pass the directory directly.

```sh
.venv-mlx/bin/python -m honey_runtime.mlx ./checkpoint --offline --prompt 'The capital of Japan is' --max-new-tokens 2
```

Expect ` Paris.` and ` Tokyo.` in the Linux CPU check. The loader verifies the full release before generation. It compiles the C decoder into a temporary directory and reads packed weights in tiles on every token. Short prompts can take minutes. Increasing context or batch size uses more memory.

Use `honey_runtime.mlx.load()` for Python integration. The stock `mlx_lm.load` and Transformers loaders do not decode Honey's packed matrices. The older [Mac experiments](../mac_m5_mlx/README_MAC_M5.md) target a different format.

The MLX tests used MLX 0.33.0 and MLX-LM 0.32.2 with the Linux CPU backend. Dependency resolution was checked for arm64 macOS 15 and 26. A physical Mac and Metal are still untested.

## Download the GGUF

With the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) installed, run these commands in a new directory. This downloads the model and the matching Modelfile. To convert E8 yourself, skip the download and [build the GGUF](#build-the-gguf) instead.

```sh
hf download milk-labs/Honey-30B-Muse-Glimmer-1.5-GGUF --local-dir .
shasum -a 256 -c SHA256SUMS.txt
```

On Linux you can also use `sha256sum -c SHA256SUMS.txt`.

## llama.cpp

Use a build with Muse Glimmer support. The Linux CPU test used b13581.

```sh
llama-completion -m Honey-30B-Q4_0.gguf -p 'The capital of France is' \
  -n 2 -c 256 -b 32 -ub 32 -t 4 --temp 0 --no-warmup --no-repack \
  --no-conversation --no-display-prompt --offline
```

The result should start with ` Paris`. Increase `-n` to generate more tokens.

## Ollama

Tested on Linux CPU with Ollama 0.40.25. Start Ollama first, then run these from the directory containing the downloaded GGUF and Modelfile. The included Modelfile uses a 512-token context and plain text completion.

```sh
ollama create honey:q4_0 -f Modelfile
curl -sS http://localhost:11434/api/generate -d '{
  "model":"honey:q4_0",
  "prompt":"The capital of Japan is",
  "raw":true,
  "stream":false,
  "options":{"temperature":0,"num_predict":2}
}'
```

Look for ` Tokyo` in the response. Use a different local model name in both commands if you already have one called `honey:q4_0`.

Allow disk space for a second model copy during import. The 32 GB Linux CPU test used Ollama with one parallel request and weight repacking disabled.

### Low-memory Linux CPU setup

On a 9.7 GiB Linux CPU host, loading with the default memory settings failed. The same file generated text with memory mapping enabled. This can be very slow. With no other Ollama server on the same port, start the server in a separate terminal.

```sh
OLLAMA_NUM_PARALLEL=1 LLAMA_ARG_REPACK=0 ollama serve
```

After importing the model as above, try the following request.

```sh
curl -sS http://localhost:11434/api/generate -d '{
  "model":"honey:q4_0",
  "prompt":"The capital of Japan is",
  "raw":true,
  "stream":false,
  "options":{"temperature":0,"num_predict":2,"use_mmap":true,"num_gpu":0,"num_thread":4,"num_ctx":512}
}'
```

To generate a longer continuation, raise `num_predict` within the available context.

## Build the GGUF

This step is optional. Use Python 3.12, uv and a C compiler. Allow space for the E8 download (12.50 GiB), the GGUF output (15.86 GiB) and the Python environment. The exporter refuses to overwrite existing files. If you already cloned Honey, start at the third command from the repository root.

```sh
git clone https://github.com/milk-labs-ai/honey.git
cd honey
uv venv --python 3.12 .venv-gguf
uv pip install --python .venv-gguf/bin/python -r requirements-gguf.txt
.venv-gguf/bin/python -m honey_runtime.export_gguf --out Honey-30B-Q4_0.gguf
```

As with MLX, add `./checkpoint --offline` to reuse the verified release. The converter reverses Honey's rotations, converts the attention layout and normalization conventions, then writes 731 GGUF tensors. Projections use Q4_0, the embedding and output use Q8_0, and norms use FP32. The published E8 benchmark does not measure this conversion.

Both Linux CPU builds and the public download produced the same checksum. Compare your file with `shasum -a 256 Honey-30B-Q4_0.gguf`. Other platforms may differ.

```text
88c3df4b24c82651c205e096b9b3619d17cea706632af58a31695c4f91c65f03  Honey-30B-Q4_0.gguf
```

Run the [llama.cpp](#llamacpp) and [Ollama](#ollama) examples from the repository root with the GGUF beside the Modelfile.

## Run the small tests

With both optional requirements installed in one environment, run `python -m unittest discover -s tests -v`. These tests run without downloading a model. Tests for missing optional packages are skipped. Use the generation commands above to check a full checkpoint.
