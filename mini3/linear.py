"""Tiled streaming linear layer (Stream3) for Mini 3-bit weights.

Reconstructs at most `tile_rows` output rows at a time so a full dense weight matrix
is never materialized in memory during forward passes.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .codec import GROUP_SIZE, dequantize_rows, quantize_matrix


class Stream3Linear(nn.Module):
    """Bias-free (or optional bias) Linear replacement using Mini 3-bit packed weights."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        packed: torch.Tensor,
        scales: torch.Tensor,
        bias: torch.Tensor | None = None,
        group_size: int = GROUP_SIZE,
        tile_rows: int = 64,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.tile_rows = tile_rows
        self.compute_dtype = compute_dtype

        expected_packed_cols = (in_features // 8) * 3
        expected_groups = in_features // group_size
        if tuple(packed.shape) != (out_features, expected_packed_cols):
            raise ValueError(
                f"packed shape {tuple(packed.shape)} != ({out_features}, {expected_packed_cols})"
            )
        if tuple(scales.shape) != (out_features, expected_groups):
            raise ValueError(
                f"scales shape {tuple(scales.shape)} != ({out_features}, {expected_groups})"
            )

        self.register_buffer("packed", packed.contiguous())
        self.register_buffer("scales", scales.contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.contiguous())
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        group_size: int = GROUP_SIZE,
        tile_rows: int = 64,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> "Stream3Linear":
        packed, scales = quantize_matrix(linear.weight.detach(), group_size=group_size)
        bias = linear.bias.detach().clone() if linear.bias is not None else None
        return cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            packed=packed,
            scales=scales,
            bias=bias,
            group_size=group_size,
            tile_rows=tile_rows,
            compute_dtype=compute_dtype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.in_features).to(self.compute_dtype)
        out = torch.empty(
            (x_2d.shape[0], self.out_features),
            device=x.device,
            dtype=self.compute_dtype,
        )
        for row_start in range(0, self.out_features, self.tile_rows):
            row_end = min(row_start + self.tile_rows, self.out_features)
            w_tile = dequantize_rows(
                self.packed[row_start:row_end],
                self.scales[row_start:row_end],
                group_size=self.group_size,
                dtype=self.compute_dtype,
            )
            b_tile = (
                self.bias[row_start:row_end].to(self.compute_dtype)
                if self.bias is not None
                else None
            )
            out[:, row_start:row_end] = F.linear(x_2d, w_tile, b_tile)
        return out.reshape(*orig_shape, self.out_features)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"group_size={self.group_size}, tile_rows={self.tile_rows}, "
            f"bias={self.bias is not None}"
        )
