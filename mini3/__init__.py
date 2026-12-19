"""Mini 3-bit RTN groupwise quantization codec and tiled streaming linear layer."""

from .codec import (
    GROUP_SIZE,
    PACKED_BYTES_PER_GROUP,
    FORMAT_VERSION,
    pack_codes,
    unpack_codes,
    quantize_matrix,
    quantize_tensor_chunked,
    dequantize_matrix,
    dequantize_rows,
    dequantize_tensor,
    relative_squared_error,
)
from .linear import Stream3Linear

__all__ = [
    "GROUP_SIZE",
    "PACKED_BYTES_PER_GROUP",
    "FORMAT_VERSION",
    "pack_codes",
    "unpack_codes",
    "quantize_matrix",
    "quantize_tensor_chunked",
    "dequantize_matrix",
    "dequantize_rows",
    "dequantize_tensor",
    "relative_squared_error",
    "Stream3Linear",
]
