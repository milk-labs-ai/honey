"""SSD-backed mmap PLE n-gram embedding loader for Mac M5 32 GB Unified RAM.

Qwen4-35B-A3B's Layer-1 PLE n-gram table has 160,003,584 rows x 128 dims (38.15 GiB BF16,
split across 128 shards of 1,250,028 rows each). Each token accesses only 16 rows
(4 KB total in BF16). Using OS mmap with MADV_RANDOM keeps wired RAM near 0 GiB while
serving exact BF16 PLE lookups directly from Apple Silicon's NVMe SSD, optionally
accelerated by a small in-RAM LRU cache for frequent code bigrams/trigrams.
"""

from __future__ import annotations

import mmap
import os
import struct
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch


class MmapPLEStore:
    """Memory-mapped reader over the 128 PLE n-gram SafeTensors shards (BF16 or packed)."""

    SHARD_ROWS = 1_250_028
    DIM = 128
    ROW_BYTES_BF16 = 256  # 128 * 2 bytes

    def __init__(
        self,
        shard_dir: str | Path,
        shard_file_map: dict[int, tuple[str, int]],
        lru_capacity_rows: int = 65_536,  # 16 MiB RAM cache for hot code n-grams
    ) -> None:
        """
        shard_file_map: maps PLE shard index k (0..127) -> (filename, byte_offset_of_tensor_data).
        """
        self.shard_dir = Path(shard_dir)
        self.shard_file_map = shard_file_map
        self.lru_capacity = lru_capacity_rows
        self._lru: OrderedDict[int, bytes] = OrderedDict()
        self._files: dict[str, object] = {}
        self._mmaps: dict[str, mmap.mmap] = {}

        for fname, _ in set(shard_file_map.values()):
            if fname not in self._mmaps:
                f = open(self.shard_dir / fname, "rb")
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                if hasattr(mmap, "MADV_RANDOM"):
                    mm.madvise(mmap.MADV_RANDOM)
                self._files[fname] = f
                self._mmaps[fname] = mm

    def lookup_rows_bf16(self, flat_ngram_ids: torch.Tensor) -> torch.Tensor:
        """Gather exact BF16 rows [N, 128] for arbitrary 1D int64 ngram_ids."""
        ids = flat_ngram_ids.reshape(-1).tolist()
        out = bytearray(len(ids) * self.ROW_BYTES_BF16)
        row_b = self.ROW_BYTES_BF16

        for i, gid in enumerate(ids):
            cached = self._lru.get(gid)
            if cached is not None:
                self._lru.move_to_end(gid)
                out[i * row_b : (i + 1) * row_b] = cached
                continue

            k = gid // self.SHARD_ROWS
            local_row = gid % self.SHARD_ROWS
            fname, base_off = self.shard_file_map[k]
            mm = self._mmaps[fname]
            pos = base_off + local_row * row_b
            raw = mm[pos : pos + row_b]
            out[i * row_b : (i + 1) * row_b] = raw

            if self.lru_capacity > 0:
                self._lru[gid] = raw
                if len(self._lru) > self.lru_capacity:
                    self._lru.popitem(last=False)

        t = torch.frombuffer(out, dtype=torch.bfloat16).reshape(len(ids), self.DIM)
        return t.clone()

    def close(self) -> None:
        for mm in self._mmaps.values():
            mm.close()
        for f in self._files.values():
            f.close()
        self._mmaps.clear()
        self._files.clear()
