"""Zero-dependency, streaming SafeTensors reader and writer for PyTorch tensors.

Reads one tensor at a time via file seek (never loading a full 4 GB shard into RAM),
and writes spec-compliant SafeTensors files directly to disk with optional metadata.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import BinaryIO, Iterator

import torch

ST_TO_TORCH = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}

TORCH_TO_ST = {v: k for k, v in ST_TO_TORCH.items()}


def read_safetensors_header(path: str | Path) -> tuple[dict, int]:
    """Return (header_dict, data_base_offset) for a SafeTensors file."""
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len).decode("utf-8"))
    return header, 8 + header_len


def iter_safetensors(path: str | Path) -> Iterator[tuple[str, str, list[int], torch.Tensor]]:
    """Yield (name, st_dtype, shape, tensor) one tensor at a time in file order."""
    header, data_base = read_safetensors_header(path)
    items = [(k, v) for k, v in header.items() if k != "__metadata__"]
    items.sort(key=lambda kv: kv[1]["data_offsets"][0])

    with open(path, "rb") as f:
        for name, info in items:
            st_dtype = info["dtype"]
            shape = list(info["shape"])
            start, end = info["data_offsets"]
            nbytes = end - start
            f.seek(data_base + start)
            buf = bytearray(nbytes)
            mv = memoryview(buf)
            read_so_far = 0
            while read_so_far < nbytes:
                n = f.readinto(mv[read_so_far:])
                if not n:
                    raise EOFError(f"Unexpected EOF reading {name} from {path}")
                read_so_far += n
            if st_dtype not in ST_TO_TORCH:
                raise ValueError(f"Unsupported SafeTensors dtype {st_dtype} for {name}")
            if nbytes == 0:
                tensor = torch.empty(shape, dtype=ST_TO_TORCH[st_dtype])
            else:
                tensor = torch.frombuffer(buf, dtype=ST_TO_TORCH[st_dtype]).reshape(shape)
            yield name, st_dtype, shape, tensor


def load_single_tensor(path: str | Path, name: str) -> torch.Tensor:
    """Load one named tensor from a SafeTensors file without reading the rest."""
    header, data_base = read_safetensors_header(path)
    info = header[name]
    st_dtype = info["dtype"]
    shape = list(info["shape"])
    start, end = info["data_offsets"]
    nbytes = end - start
    with open(path, "rb") as f:
        f.seek(data_base + start)
        buf = bytearray(f.read(nbytes))
    return torch.frombuffer(buf, dtype=ST_TO_TORCH[st_dtype]).reshape(shape)


def _tensor_raw_bytes(t: torch.Tensor) -> memoryview:
    t_cpu = t.detach().cpu().contiguous()
    # View raw storage bytes via uint8 untyped storage
    nbytes = t_cpu.numel() * t_cpu.element_size()
    if nbytes == 0:
        return memoryview(b"")
    u8 = t_cpu.view(torch.uint8).reshape(-1)
    return memoryview(u8.numpy())


def write_safetensors(
    path: str | Path,
    tensors: dict[str, torch.Tensor],
    metadata: dict[str, str] | None = None,
) -> tuple[int, str]:
    """Write tensors to a spec-compliant SafeTensors file.

    Returns (file_size_bytes, sha256_hex).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")

    ordered_keys = sorted(tensors.keys())
    header: dict = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    offset = 0
    for k in ordered_keys:
        t = tensors[k]
        st_dtype = TORCH_TO_ST[t.dtype]
        nbytes = int(t.numel() * t.element_size())
        header[k] = {
            "dtype": st_dtype,
            "shape": list(t.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header to 8-byte alignment with spaces (standard safetensors convention)
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes += b" " * pad
    prefix = struct.pack("<Q", len(header_bytes))

    hasher = hashlib.sha256()
    total_written = 0
    with open(tmp_path, "wb") as f:
        f.write(prefix)
        hasher.update(prefix)
        total_written += len(prefix)

        f.write(header_bytes)
        hasher.update(header_bytes)
        total_written += len(header_bytes)

        for k in ordered_keys:
            mv = _tensor_raw_bytes(tensors[k])
            if len(mv):
                # Write in 16 MiB slices to keep hashing + I/O smooth
                step = 16 * 1024 * 1024
                for pos in range(0, len(mv), step):
                    chunk = mv[pos : pos + step]
                    f.write(chunk)
                    hasher.update(chunk)
                    total_written += len(chunk)

    tmp_path.replace(path)
    return total_written, hasher.hexdigest()
