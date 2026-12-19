#!/usr/bin/env bash
# Run from a writable Honey checkout on Linux x86-64.
set -euo pipefail
repo=milk-labs/Honey-30B-Muse-Glimmer-1.5-E8
rev=7698363c2cfba38bbfa19438ca61043409a7cdb6
manifest=2be86101ee8254bda3a30539e563c0c0ef7255b3c10f596c009d44a11fdbd36d
mkdir -p checkpoint
cd checkpoint
for file in SHA256SUMS.txt requirements-pinned.txt; do
    curl -fsSL --retry 3 "https://huggingface.co/$repo/resolve/$rev/$file" -o "$file"
done
echo "$manifest  SHA256SUMS.txt" | sha256sum -c -
grep '  requirements-pinned.txt$' SHA256SUMS.txt | sha256sum -c -
cd ..
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
uv pip install --python .venv/bin/python -r checkpoint/requirements-pinned.txt
uv pip check --python .venv/bin/python
.venv/bin/python -c 'from mini3.honey_strict_loader import StrictHoney52LLoader; from mini3.honey_e8_pack import _load_lib; _load_lib()'
.venv/bin/hf download "$repo" --revision "$rev" --local-dir checkpoint
cd checkpoint
echo "$manifest  SHA256SUMS.txt" | sha256sum -c -
sha256sum -c SHA256SUMS.txt
