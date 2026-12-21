"""Shared, read-only E8×E8 decoder for the published Honey checkpoint."""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL_ID = "milk-labs/Honey-30B-Muse-Glimmer-1.5-E8"
REVISION = "7698363c2cfba38bbfa19438ca61043409a7cdb6"
# The later model card changes NOTICE. Weight, tokenizer and config bytes are identical.
MANIFESTS = {
    "2be86101ee8254bda3a30539e563c0c0ef7255b3c10f596c009d44a11fdbd36d",
    "a9c41d4796b0c601c699e5a35e2657bb46c701e9ab13a7f45f8cbb01d1c6124f",
}


def checkpoint_path(source=MODEL_ID, *, local_files_only=False):
    if str(source) == MODEL_ID:
        from huggingface_hub import snapshot_download

        source = snapshot_download(MODEL_ID, revision=REVISION, local_files_only=local_files_only)
    return Path(source).expanduser().resolve()


def verify(root):
    manifest = (root / "SHA256SUMS.txt").read_bytes()
    if hashlib.sha256(manifest).hexdigest() not in MANIFESTS:
        raise ValueError("Expected Honey 30B E8 v1 SHA256SUMS.txt")
    for line in manifest.decode().splitlines():
        digest, name = line.split("  ", 1)
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Bad checksum for {name}")


@lru_cache(maxsize=1)
def _codec():
    source = Path(__file__).resolve().parents[1] / "mini3" / "honey_e8_pack.c"
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / ("codec.dylib" if sys.platform == "darwin" else "codec.so")
        kind = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        subprocess.run([os.environ.get("CC", "cc"), "-O3", "-fPIC", kind, str(source),
                        "-o", str(lib)], check=True)
        native = ct.CDLL(str(lib))
        native.honey_e8_init_tables.argtypes = []
        native.honey_e8_init_tables.restype = None
        native.honey_e8_init_tables()
        unpack = native.honey_e8_unpack_batch
        unpack.argtypes = [ct.c_void_p, ct.c_int64, ct.c_int, ct.c_int, ct.c_int,
                           ct.c_void_p, ct.c_void_p]
        unpack.restype = ct.c_int
        return unpack


def signs(key, width):
    """Reproduce CPU torch.randint(0, 2, dtype=int8) for the pinned release."""
    seed = int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "little")
    bits = np.random.RandomState(seed & 0xFFFFFFFF).randint(0, 2, width, dtype=np.int64)
    return (bits * 2 - 1).astype(np.float32)


# Frozen FP32 chi16_lloyd_max(k) centroids from mini3/e8_codec.py, seed 12345.
CENTROIDS = {
    7: [
        0.6563217639923096, 0.7906457185745239, 0.8936077952384949,
        0.9876739978790283, 1.084679126739502, 1.1988236904144287,
        1.3543899059295654,
    ],
    8: [
        0.6491996645927429, 0.7750564813613892, 0.8673197627067566,
        0.9493861198425293, 1.0328408479690552, 1.1184321641921997,
        1.2218173742294312, 1.3696362972259521,
    ],
    9: [
        0.6363206505775452, 0.7536524534225464, 0.8392951488494873,
        0.9153347611427307, 0.989181637763977, 1.0656468868255615,
        1.149783730506897, 1.2473708391189575, 1.3866276741027832,
    ],
    10: [
        0.6193380355834961, 0.7253730297088623, 0.8053994178771973,
        0.8761860132217407, 0.9427327513694763, 1.0127671957015991,
        1.085208535194397, 1.166269302368164, 1.2603334188461304,
        1.3944209814071655,
    ],
}


class PackedWeights:
    """Validate once, map read-only shards and unpack bounded row blocks."""

    def __init__(self, source=MODEL_ID, *, workers=None, local_files_only=False):
        self.root = checkpoint_path(source, local_files_only=local_files_only)
        verify(self.root)
        self.config = json.loads((self.root / "config.json").read_text())
        metadata = json.loads((self.root / "honey_e8_codec_manifest.json").read_text())
        self.specs = metadata["tensors"]
        self.arrays = {}
        types = {"U8": "u1", "F16": "<f2", "BF16": "<u2"}
        for shard in metadata["shards"]:
            path = self.root / shard
            with path.open("rb") as f:
                size = int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(size))
            mapping = np.memmap(path, mode="r", dtype=np.uint8)
            for key, entry in header.items():
                if key == "__metadata__":
                    continue
                begin, end = entry["data_offsets"]
                raw = mapping[8 + size + begin:8 + size + end]
                self.arrays[key] = raw.view(types[entry["dtype"]]).reshape(entry["shape"])
        self.unpack = _codec()
        self.workers = workers if workers is not None else min(8, os.cpu_count() or 1)
        self._pool = ThreadPoolExecutor(max_workers=self.workers)

    def close(self):
        self._pool.shutdown()
        self.arrays.clear()

    def bf16(self, key, rows=slice(None)):
        raw = self.arrays[key][rows]
        return (raw.astype(np.uint32) << 16).view(np.float32)

    def decode(self, key, start, end):
        """Return signed doubled coordinates, gain indices and row scales."""
        s = self.specs[key]
        rows, cols = s["shape"]
        if not 0 <= start < end <= rows:
            raise ValueError(f"Invalid row range for {key}")
        width = cols // 16
        # All release matrices contain a whole number of eight-code groups per row.
        row_bytes = width // 8 * s["packed_bits"]
        source = self.arrays[key + ".packed"]
        if width % 8 or source.size != rows * row_bytes:
            raise ValueError(f"Invalid payload size for {key}")
        n = end - start
        q = np.empty((n, cols), dtype=np.int8)
        g = np.empty((n, width), dtype=np.uint8)
        stride = (n + self.workers - 1) // self.workers

        def part(i):
            count = min(n - i, stride) * width
            return self.unpack(source.ctypes.data + (start + i) * row_bytes, count,
                               s["k_g"], s["max_r2"], s["packed_bits"],
                               q.ctypes.data + i * cols, g.ctypes.data + i * width)

        results = list(self._pool.map(part, range(0, n, stride)))
        if any(results):
            raise ValueError(f"Invalid packed code in {key}")
        return q, g, self.arrays[key + ".row_s"][start:end].astype(np.float32)
