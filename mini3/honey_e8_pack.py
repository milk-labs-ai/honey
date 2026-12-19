"""Python/PyTorch wrapper for the lossless fixed-width enumerative E8xE8 codec (honey-e8xe8-v1).

Auto-compiles `mini3/honey_e8_pack.c` into `mini3/libhoney_e8_pack.so` (or `.dylib` on macOS)
on first import if not already built. Guarantees bit-exact lossless round-trip of
`(p2_int8, g_idx, row_s)` at exact `ceil((rows * cols / 16) * b_tot / 8)` bytes.
"""

from __future__ import annotations

import ctypes
import platform
import subprocess
from pathlib import Path

import torch

from mini3.e8_codec import JOINT_OPT_SPEC

CODEC_VERSION = "honey-e8xe8-v1"
_HERE = Path(__file__).resolve().parent
_C_SRC = _HERE / "honey_e8_pack.c"
_LIB_EXT = ".dylib" if platform.system() == "Darwin" else ".so"
_LIB_PATH = _HERE / f"libhoney_e8_pack{_LIB_EXT}"
_LIB: ctypes.CDLL | None = None


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    if (not _LIB_PATH.exists()) or (_C_SRC.stat().st_mtime > _LIB_PATH.stat().st_mtime):
        if platform.system() == "Darwin":
            cmd = ["clang", "-O3", "-shared", "-fPIC", str(_C_SRC), "-o", str(_LIB_PATH)]
        else:
            cmd = ["gcc", "-O3", "-fopenmp", "-shared", "-fPIC", str(_C_SRC), "-o", str(_LIB_PATH)]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(_LIB_PATH))
    lib.honey_e8_init_tables.argtypes = []
    lib.honey_e8_init_tables.restype = None

    lib.honey_e8_get_n8.argtypes = [ctypes.c_int]
    lib.honey_e8_get_n8.restype = ctypes.c_uint64
    lib.honey_e8_get_n16.argtypes = [ctypes.c_int]
    lib.honey_e8_get_n16.restype = ctypes.c_uint64
    lib.honey_e8_get_s16.argtypes = [ctypes.c_int]
    lib.honey_e8_get_s16.restype = ctypes.c_uint64

    lib.honey_e8_rank_one_16d.argtypes = [
        ctypes.c_void_p, ctypes.c_uint8, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)
    ]
    lib.honey_e8_rank_one_16d.restype = ctypes.c_int

    lib.honey_e8_unrank_one_16d.argtypes = [
        ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)
    ]
    lib.honey_e8_unrank_one_16d.restype = ctypes.c_int

    lib.honey_e8_pack_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.honey_e8_pack_batch.restype = ctypes.c_int

    lib.honey_e8_unpack_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.honey_e8_unpack_batch.restype = ctypes.c_int

    lib.honey_e8_init_tables()
    _LIB = lib
    return lib


def get_shell_counts(m: int) -> tuple[int, int, int]:
    """Return exact (N8(m), N16(m), S16(m)) from the compiled DP tables."""
    lib = _load_lib()
    return int(lib.honey_e8_get_n8(m)), int(lib.honey_e8_get_n16(m)), int(lib.honey_e8_get_s16(m))


def packed_bits_for_spec(b_tot: int) -> int:
    """Exact lossless fixed-width bit count ceil(log2(K_g * (S16(M) - 1))) for a JOINT_OPT_SPEC entry.

    Note: JOINT_OPT_SPEC[51] has K_g=8, max_r2=76 (M=38), whose exact cardinality is
    2,323,653,372,710,400 = 2^51.0453, requiring 52 bits for lossless fixed-width packing
    without re-quantizing the immutable reference checkpoint.
    """
    if b_tot not in JOINT_OPT_SPEC:
        raise ValueError(f"Unsupported b_tot={b_tot}; expected one of {sorted(JOINT_OPT_SPEC)}")
    k_g, max_r2 = JOINT_OPT_SPEC[b_tot]
    _, _, s16 = get_shell_counts(max_r2 // 2)
    total_codes = k_g * (s16 - 1)
    return (total_codes - 1).bit_length()


def pack_e8xe8_tensor(p2_int8: torch.Tensor, g_idx: torch.Tensor, b_tot: int) -> tuple[torch.Tensor, int]:
    """Losslessly pack (p2_int8 [rows, cols], g_idx [rows, cols//16]) -> (uint8 bitstream, packed_bits)."""
    if b_tot not in JOINT_OPT_SPEC:
        raise ValueError(f"Unsupported b_tot={b_tot}; expected one of {sorted(JOINT_OPT_SPEC)}")
    if p2_int8.dtype != torch.int8 or g_idx.dtype != torch.uint8:
        raise TypeError(f"Expected (int8, uint8), got ({p2_int8.dtype}, {g_idx.dtype})")
    if p2_int8.ndim != 2 or g_idx.ndim != 2:
        raise ValueError(f"Expected 2D tensors, got {p2_int8.shape} and {g_idx.shape}")
    rows, cols = p2_int8.shape
    if cols % 16 != 0 or g_idx.shape != (rows, cols // 16):
        raise ValueError(f"Shape mismatch: p2={p2_int8.shape}, g_idx={g_idx.shape}")

    packed_bits = packed_bits_for_spec(b_tot)
    p2_c = p2_int8.detach().to("cpu", dtype=torch.int8).contiguous()
    g_c = g_idx.detach().to("cpu", dtype=torch.uint8).contiguous()
    n_vecs = rows * (cols // 16)
    n_bytes = (n_vecs * packed_bits + 7) // 8
    packed = torch.empty((n_bytes,), dtype=torch.uint8)

    k_g, max_r2 = JOINT_OPT_SPEC[b_tot]
    lib = _load_lib()
    rc = lib.honey_e8_pack_batch(
        p2_c.data_ptr(), g_c.data_ptr(), ctypes.c_int64(n_vecs),
        ctypes.c_int(k_g), ctypes.c_int(max_r2), ctypes.c_int(packed_bits),
        packed.data_ptr(),
    )
    if rc != 0:
        err_map = {
            -1: "g_idx >= K_g out of bounds",
            -2: "mixed even/odd coordinates inside 8D E8 half",
            -3: "E8 coordinate sum mod 4 != 0 parity violation",
            -4: "E8 squared norm not divisible by 8",
            -5: "16D vector is zero or exceeds max_r2 spherical shell",
            -6: "encoded integer exceeds packed_bits bit capacity",
        }
        raise ValueError(f"honey_e8_pack_batch rejected input (rc={rc}: {err_map.get(rc, 'unknown')})")
    return packed, packed_bits


def unpack_e8xe8_tensor(
    packed: torch.Tensor,
    rows: int,
    cols: int,
    b_tot: int,
    packed_bits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Losslessly unpack uint8 bitstream -> exact (p2_int8 [rows, cols], g_idx [rows, cols//16])."""
    if b_tot not in JOINT_OPT_SPEC:
        raise ValueError(f"Unsupported b_tot={b_tot}")
    if packed.dtype != torch.uint8 or packed.ndim != 1:
        raise TypeError(f"Expected 1D uint8 packed tensor, got {packed.dtype} {packed.shape}")
    if cols % 16 != 0:
        raise ValueError(f"cols={cols} must be divisible by 16")

    pb = packed_bits_for_spec(b_tot) if packed_bits is None else int(packed_bits)
    n_vecs = rows * (cols // 16)
    expected_bytes = (n_vecs * pb + 7) // 8
    if packed.numel() != expected_bytes:
        raise ValueError(f"Packed byte length {packed.numel()} != expected {expected_bytes} for ({rows},{cols}) @ packed_bits={pb}")

    packed_c = packed.detach().to("cpu", dtype=torch.uint8).contiguous()
    p2_out = torch.empty((rows, cols), dtype=torch.int8)
    g_out = torch.empty((rows, cols // 16), dtype=torch.uint8)

    k_g, max_r2 = JOINT_OPT_SPEC[b_tot]
    lib = _load_lib()
    rc = lib.honey_e8_unpack_batch(
        packed_c.data_ptr(), ctypes.c_int64(n_vecs),
        ctypes.c_int(k_g), ctypes.c_int(max_r2), ctypes.c_int(pb),
        p2_out.data_ptr(), g_out.data_ptr(),
    )
    if rc != 0:
        raise ValueError(f"honey_e8_unpack_batch rejected corrupted code (rc={rc})")
    return p2_out, g_out
