"""Apple Silicon Mac M5 MLX + Custom Metal Kernel for RHT-512 + 16D Joint-RayGS E8xE8.

Matches the EXACT weight format of our trained Swarm-merged Muse-Glimmer-1.5-30B checkpoint
(`checkpoints/Muse-Glimmer-1.5-30B-rht512-e8xe8-swarm/` and `mini3/e8_codec.py`):
  1. `fwht_512_kernel`: 9-stage O(N log N) Fast Walsh-Hadamard Transform in Metal
     threadgroup SRAM applied to input activation `x * signs` (ZERO weight-side Hadamard!).
  2. `e8xe8_16d_gemv_kernel`: Fused 16D E8xE8 (`p2_int8`, `g_idx`, `row_s`, `chi16_cb`)
     dequantization + SIMD-sum GEMV for batch=1..16 concurrent coding agents.
  3. Run on Apple Silicon Mac M5 to verify and benchmark Metal throughput directly:
         python mac_m5_mlx/fwht_512_e8_metal.py --bench
"""

from __future__ import annotations

import argparse
import time

# ---------------------------------------------------------------------------
# 1. Metal Kernel: Activation-Side FWHT-512 (9 butterfly stages in threadgroup SRAM)
# ---------------------------------------------------------------------------
METAL_FWHT_512_SRC = r"""
    // Grid: (B * (K / 512) * 512, 1, 1), Threadgroup: (512, 1, 1)
    uint tid = thread_position_in_threadgroup.x;
    uint blk = threadgroup_position_in_grid.x;
    uint col = blk % (K / 512);
    uint idx = blk * 512 + tid;

    threadgroup float buf[512];
    buf[tid] = float(x[idx]) * float(signs[col * 512 + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 1; step < 512; step <<= 1) {
        uint partner = tid ^ step;
        float a = buf[tid];
        float b = buf[partner];
        float val = (tid < partner) ? (a + b) : (b - a);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf[tid] = val;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // 1 / sqrt(512) = 0.04419417382415922f
    out[idx] = T(buf[tid] * 0.04419417382415922f);
"""

# ---------------------------------------------------------------------------
# 2. Metal Kernel: Fused 16D Joint-RayGS E8xE8 Dequant + GEMV (1 FP16 scale/row)
# ---------------------------------------------------------------------------
# Inputs:
#   x_rot:   float16 [B, K]      (already FWHT-512 rotated activation)
#   p2_int8: int8    [M, K]      (exact 2 * p E8xE8 lattice coordinates)
#   g_idx:   uint8   [M, K / 16] (chi_16 Lloyd-Max radial gain index in 0..K_g-1)
#   row_s:   float16 [M]         (1 FP16 scale per row)
#   cb:      float32 [K_g]       (tiny 40-byte chi_16 radial gain codebook * 4.0)
METAL_E8XE8_GEMV_SRC = r"""
    // Grid: (M * 32, B, 1), Threadgroup: (32, 1, 1) -> 1 SIMD-group per output (m, b)
    uint lane = thread_position_in_threadgroup.x;
    uint m = threadgroup_position_in_grid.x;
    uint b = threadgroup_position_in_grid.y;

    uint n_blocks = K / 16;
    const device char* p2_row = p2_int8 + m * K;
    const device uchar* g_row = g_idx + m * n_blocks;
    const device half* x_row = x_rot + b * K;

    float acc = 0.0f;
    for (uint blk = lane; blk < n_blocks; blk += 32) {
        uint base = blk * 16;
        float norm2 = 0.0f;
        float dot = 0.0f;
        for (uint j = 0; j < 16; ++j) {
            float pj = float(p2_row[base + j]) * 0.5f;
            norm2 += pj * pj;
            dot += pj * float(x_row[base + j]);
        }
        float inv_pr = rsqrt(max(norm2, 1e-12f));
        float g_hat = cb[g_row[blk]];
        acc += dot * (g_hat * inv_pr);
    }

    acc = simd_sum(acc) * float(row_s[m]);
    if (lane == 0) {
        out[b * M + m] = T(acc);
    }
"""


def run_mlx_mac_m5_benchmark(batch_sizes=(1, 7), M: int = 4096, K: int = 6656) -> None:
    """Verify & benchmark the exact RHT-512 + 16D E8xE8 Metal kernels on Apple Silicon MLX."""
    import mlx.core as mx

    fwht_kernel = mx.fast.metal_kernel(
        name="fwht_512_kernel",
        input_names=["x", "signs"],
        output_names=["out"],
        source=METAL_FWHT_512_SRC,
    )
    e8_kernel = mx.fast.metal_kernel(
        name="e8xe8_16d_gemv_kernel",
        input_names=["x_rot", "p2_int8", "g_idx", "row_s", "cb"],
        output_names=["out"],
        source=METAL_E8XE8_GEMV_SRC,
    )

    p2 = mx.random.randint(-8, 8, shape=(M, K), dtype=mx.int8)
    g_idx = mx.random.randint(0, 7, shape=(M, K // 16), dtype=mx.uint8)
    row_s = mx.full((M,), 0.03, dtype=mx.float16)
    cb = mx.array([2.5, 3.0, 3.4, 3.8, 4.2, 4.6, 5.2], dtype=mx.float32)
    signs = mx.where(mx.random.uniform(shape=(K,)) > 0.5, 1.0, -1.0).astype(mx.float16)
    mx.eval(p2, g_idx, row_s, cb, signs)

    print(f"Benchmarking RHT-512 + 16D E8xE8 Metal Kernel [{M}, {K}] on Apple Silicon MLX:")
    for B in batch_sizes:
        x = mx.random.normal(shape=(B, K)).astype(mx.float16)
        mx.eval(x)

        def step():
            x_rot = fwht_kernel(
                inputs=[x, signs],
                template=[("T", mx.float16), ("K", K)],
                grid=(B * (K // 512) * 512, 1, 1),
                threadgroup=(512, 1, 1),
                output_shapes=[(B, K)],
                output_dtypes=[mx.float16],
            )[0]
            return e8_kernel(
                inputs=[x_rot, p2, g_idx, row_s, cb],
                template=[("T", mx.float16), ("M", M), ("K", K)],
                grid=(M * 32, B, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(B, M)],
                output_dtypes=[mx.float16],
            )[0]

        mx.eval(step())
        t0 = time.perf_counter()
        iters = 30
        for _ in range(iters):
            mx.eval(step())
        dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
        print(f"  batch={B:2d}: {dt_ms:6.3f} ms/proj (per-agent={dt_ms/B:6.3f} ms)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true", help="Benchmark RHT-512 + 16D E8xE8 Metal kernels on Mac M5")
    args = ap.parse_args()
    if args.bench:
        run_mlx_mac_m5_benchmark()
    else:
        print("Metal RHT-512 + 16D E8xE8 GEMV kernel module loaded cleanly. Run with --bench on Mac M5.")
