// SPDX-License-Identifier: Apache-2.0
//
// SM120 (Blackwell RTX PRO 6000 / gb202) CUDA Helper Kernels for KVB2-FP8 Brick Assembly.
//
// Designed to compile to a standalone cubin via:
//   nvcc --cubin -arch=sm_120a -O3 -use_fast_math kvb2_fp8_mrope_shift.cu -o kvb2_fp8_mrope_shift.cubin
// and load lazily in Helios Rust via `cuModuleLoadData` on the offload Green Context stream
// (mirroring `helios/src/offload/transfer/gpu_codec.rs`).
//
// Kernels:
//   1. `kvb2_mount_k_mrope_fp8`        : Pre-RoPE BF16 rotary dims [0..63] -> Qwen4 interleaved
//                                        partial MRoPE (11,11,10), theta=1e7 -> FP8 E4M3FN with
//                                        `k_descale`, fused with zero-re-quant direct copy of
//                                        NoPE FP8 dims [64..255] into paged `main_k_cache`.
//   2. `kvb2_shift_compressed_k_mrope` : Rotates rotary dims of `compressed_k_cache` BF16 records
//                                        (16 records/page) by `delta_pos = pos_target - orig_pos_offset`.
//   3. `kvb2_compose_gdn_state`        : Composes `gdn.{L}.recurrent` (32, 128, 128) FP32 inside
//                                        `STATE_ROWS`: NAIVE_ZERO (0), NAIVE_LAST (1), or
//                                        normalized DECAY_BLEND (2, default gamma=0.65).
//   4. `kvb2_shift_main_k_fp8_inplace` : Rotates FP8 E4M3FN rotary dims [0..63] of paged
//                                        `main_k_cache` (`kv-*-key`) in-place by `delta_pos`
//                                        (commutes identically with per-layer scalar `k_descale`;
//                                        NoPE dims [64..255] are untouched).
//   5. `kvb2_batch_copy_shift_main_k_fp8`     : Batched 1-launch copy + FP8 MRoPE shift across all
//                                               `kv-*-key` planes x all pages (vectorized uint4 NoPE).
//   6. `kvb2_batch_copy_pages_u128`           : Batched 1-launch uint4 page copy across all
//                                               position-invariant planes (`kv-*-value`) x all pages.
//   7. `kvb2_batch_copy_shift_selector_bf16`  : Batched 1-launch copy + BF16 MRoPE shift across all
//                                               `kv-*-selector` planes x all pages.
//   8. `kvb2_batch_compose_gdn_state`         : Batched 1-launch weighted FP32 linear combination
//                                               across all GDN `recurrent` spans x all bricks.
//   9. `kvb2_batch_stitch_local_rings`        : Batched 1-launch uint4 local sliding-window ring
//                                               stitch/roll (`pos mod ring_pages`) across all
//                                               local K/V rings in `STATE_ROWS` (Inkling 2).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

namespace {

static constexpr float FP8_E4M3_MAX_FINITE = 448.0f;

// Interleaved 3-axis MRoPE axis selector matching Qwen4 / hyperflare-recipes
// (`head_norm_rope.py:85-88`, mrope_section = (11, 11, 10), half_rot = 32):
//   - pair % 3 == 1 && pair < 3 * mrope_s1 -> axis 1 (height)
//   - pair % 3 == 2 && pair < 3 * mrope_s2 -> axis 2 (width)
//   - otherwise                            -> axis 0 (temporal)
__device__ __forceinline__ int qwen4_mrope_axis(int pair, int mrope_s1, int mrope_s2) {
    const int rem = pair % 3;
    if (rem == 1 && pair < 3 * mrope_s1) {
        return 1;
    }
    if (rem == 2 && pair < 3 * mrope_s2) {
        return 2;
    }
    return 0;
}

// Compute exact inverse frequency for rotary pair `pair in [0, rotary_dim/2)`:
//   inv_freq(p) = 1.0 / (theta ^ (2*p / rotary_dim))
__device__ __forceinline__ float rope_inv_freq(int pair, int rotary_dim, float rope_theta) {
    const float exponent = -((2.0f * static_cast<float>(pair)) / static_cast<float>(rotary_dim));
    return powf(rope_theta, exponent);
}

// Quantize FP32 value using `inv_descale = 1.0f / k_descale` into saturated FP8 E4M3FN byte.
__device__ __forceinline__ uint8_t quantize_fp8_e4m3fn(float val, float inv_descale) {
    float scaled = val * inv_descale;
    scaled = fminf(fmaxf(scaled, -FP8_E4M3_MAX_FINITE), FP8_E4M3_MAX_FINITE);
    const __nv_fp8_storage_t raw = __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint8_t>(raw);
}

// BF16 rounding step mirroring `head_norm_rope.py:96-99` (`(x*cos).bf16 + (partner*sin).bf16`).
__device__ __forceinline__ float round_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

}  // namespace

// ============================================================================
// Kernel 1: kvb2_mount_k_mrope_fp8
// ============================================================================
//
// Grid  : dim3(n_tokens * n_kv_heads)   (1 block per (token, kv_head))
// Block : dim3(256)                     (or any blockDim.x >= 32; strided safely)
//
// Tensor layouts:
//   - k_rotary_bf16 : [n_tokens, n_kv_heads, rotary_dim]             (BF16, pre-RoPE dims 0..63)
//   - k_nope_fp8    : [n_tokens, n_kv_heads, head_dim - rotary_dim]  (FP8 E4M3FN, dims 64..255)
//   - main_k_cache  : [max_pages, page_tokens, n_kv_heads, head_dim] (FP8 E4M3FN, paged Helios cache)
//   - page_table    : [n_pages] int32 physical PageId per logical brick page
//   - pos_ids_3d    : optional [n_tokens, 3] int64 3-axis positions; if nullptr, uses
//                     (pos_target + tok) on all 3 axes (standard 1D text sequence).
//                     If non-null, adds `pos_target` shift to each axis coordinate.
//
extern "C" __global__ void kvb2_mount_k_mrope_fp8(
    const __nv_bfloat16* __restrict__ k_rotary_bf16,
    const uint8_t* __restrict__ k_nope_fp8,
    uint8_t* __restrict__ main_k_cache,
    const int32_t* __restrict__ page_table,
    const int64_t* __restrict__ pos_ids_3d,
    int64_t pos_target,
    int32_t n_tokens,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t head_dim,
    int32_t rotary_dim,
    float k_descale,
    float rope_theta,
    int32_t mrope_s0,
    int32_t mrope_s1,
    int32_t mrope_s2
) {
    (void)mrope_s0;  // axis 0 fills all remaining rotary pairs beyond s1 (axis 1) and s2 (axis 2)
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t total_rows = static_cast<int64_t>(n_tokens) * static_cast<int64_t>(n_kv_heads);
    if (row >= total_rows) {
        return;
    }

    const int32_t tok = static_cast<int32_t>(row / n_kv_heads);
    const int32_t head = static_cast<int32_t>(row % n_kv_heads);
    const int32_t logical_page = tok / page_tokens;
    const int32_t slot_in_page = tok % page_tokens;
    const int64_t phys_page = static_cast<int64_t>(page_table[logical_page]);
    if (phys_page < 0) {
        return;
    }

    const int32_t half_rot = rotary_dim >> 1;
    const int32_t nope_dim = head_dim - rotary_dim;
    const float inv_descale = (k_descale > 0.0f) ? (1.0f / k_descale) : 1.0f;

    const __nv_bfloat16* src_rot = k_rotary_bf16 + row * static_cast<int64_t>(rotary_dim);
    const uint8_t* src_nope = k_nope_fp8 + row * static_cast<int64_t>(nope_dim);
    uint8_t* dst_k = main_k_cache
        + ((phys_page * static_cast<int64_t>(page_tokens) + static_cast<int64_t>(slot_in_page))
               * static_cast<int64_t>(n_kv_heads)
           + static_cast<int64_t>(head))
              * static_cast<int64_t>(head_dim);

    // 1. Rotary dims [0..rotary_dim-1]: load pre-RoPE BF16 pairs (p, p + half_rot),
    //    apply interleaved Qwen4 partial MRoPE at target position, quantize once to FP8 E4M3FN.
    for (int p = static_cast<int>(threadIdx.x); p < half_rot; p += static_cast<int>(blockDim.x)) {
        const int axis = qwen4_mrope_axis(p, mrope_s1, mrope_s2);
        int64_t pos = pos_target + static_cast<int64_t>(tok);
        if (pos_ids_3d != nullptr) {
            pos = pos_ids_3d[static_cast<int64_t>(tok) * 3 + axis] + pos_target;
        }
        if (pos < 0) {
            pos = 0;
        }

        const float inv_f = rope_inv_freq(p, rotary_dim, rope_theta);
        const float angle = static_cast<float>(pos) * inv_f;
        float s_val = 0.0f;
        float c_val = 1.0f;
        __sincosf(angle, &s_val, &c_val);
        c_val = round_bf16(c_val);
        s_val = round_bf16(s_val);

        const float x0 = __bfloat162float(src_rot[p]);
        const float x1 = __bfloat162float(src_rot[p + half_rot]);

        // NeoX half-rotation:
        //   r0 = x0 * cos - x1 * sin
        //   r1 = x1 * cos + x0 * sin
        const float r0 = round_bf16(round_bf16(x0 * c_val) + round_bf16((-x1) * s_val));
        const float r1 = round_bf16(round_bf16(x1 * c_val) + round_bf16(x0 * s_val));

        dst_k[p] = quantize_fp8_e4m3fn(r0, inv_descale);
        dst_k[p + half_rot] = quantize_fp8_e4m3fn(r1, inv_descale);
    }

    // 2. NoPE dims [rotary_dim..head_dim-1]: direct FP8 E4M3FN copy with ZERO dequant/requant.
    for (int d = static_cast<int>(threadIdx.x); d < nope_dim; d += static_cast<int>(blockDim.x)) {
        dst_k[rotary_dim + d] = src_nope[d];
    }
}

// ============================================================================
// Kernel 2: kvb2_shift_compressed_k_mrope
// ============================================================================
//
// Rotates rotary dims [0..rotary_dim-1] of `compressed_k_cache` BF16 records
// (16 pooled 4-token records per 64-token page) by `delta_pos = pos_target - orig_pos_offset`.
//
// Grid  : dim3(n_records * n_heads)   (n_records = n_pages * records_per_page, e.g. n_pages * 16)
// Block : dim3(128)                   (or any blockDim.x >= 32; strided safely)
//
// Supports both in-place (`dst == src`, `dst_page_table == nullptr`) and paged scatter
// (`dst_page_table != nullptr`, copying NoPE dims [rotary_dim..compressed_head_dim-1] verbatim).
//
extern "C" __global__ void kvb2_shift_compressed_k_mrope(
    const __nv_bfloat16* __restrict__ src_compressed_k,
    __nv_bfloat16* __restrict__ dst_compressed_k,
    const int32_t* __restrict__ dst_page_table,
    const int64_t* __restrict__ delta_pos_3d,
    int64_t pos_target,
    int64_t orig_pos_offset,
    int32_t n_records,
    int32_t records_per_page,
    int32_t n_heads,
    int32_t compressed_head_dim,
    int32_t rotary_dim,
    float rope_theta,
    int32_t mrope_s0,
    int32_t mrope_s1,
    int32_t mrope_s2
) {
    (void)mrope_s0;
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t total_rows = static_cast<int64_t>(n_records) * static_cast<int64_t>(n_heads);
    if (row >= total_rows) {
        return;
    }

    const int32_t rec = static_cast<int32_t>(row / n_heads);
    const int32_t head = static_cast<int32_t>(row % n_heads);
    const int32_t half_rot = rotary_dim >> 1;
    const int64_t scalar_delta = pos_target - orig_pos_offset;

    const __nv_bfloat16* src_row = src_compressed_k + row * static_cast<int64_t>(compressed_head_dim);
    __nv_bfloat16* dst_row = nullptr;
    if (dst_page_table != nullptr) {
        const int32_t logical_page = rec / records_per_page;
        const int32_t slot_in_page = rec % records_per_page;
        const int64_t phys_page = static_cast<int64_t>(dst_page_table[logical_page]);
        if (phys_page < 0) {
            return;
        }
        dst_row = dst_compressed_k
            + ((phys_page * static_cast<int64_t>(records_per_page) + static_cast<int64_t>(slot_in_page))
                   * static_cast<int64_t>(n_heads)
               + static_cast<int64_t>(head))
                  * static_cast<int64_t>(compressed_head_dim);
    } else {
        dst_row = dst_compressed_k + row * static_cast<int64_t>(compressed_head_dim);
    }

    // 1. Rotate rotary pairs (p, p + half_rot) by delta_pos
    for (int p = static_cast<int>(threadIdx.x); p < half_rot; p += static_cast<int>(blockDim.x)) {
        const int axis = qwen4_mrope_axis(p, mrope_s1, mrope_s2);
        const int64_t dpos = (delta_pos_3d != nullptr)
            ? delta_pos_3d[static_cast<int64_t>(rec) * 3 + axis]
            : scalar_delta;

        const float x0 = __bfloat162float(src_row[p]);
        const float x1 = __bfloat162float(src_row[p + half_rot]);

        if (dpos == 0) {
            dst_row[p] = __float2bfloat16_rn(x0);
            dst_row[p + half_rot] = __float2bfloat16_rn(x1);
            continue;
        }

        const float inv_f = rope_inv_freq(p, rotary_dim, rope_theta);
        const float angle = static_cast<float>(dpos) * inv_f;
        float s_val = 0.0f;
        float c_val = 1.0f;
        __sincosf(angle, &s_val, &c_val);

        const float r0 = x0 * c_val - x1 * s_val;
        const float r1 = x1 * c_val + x0 * s_val;
        dst_row[p] = __float2bfloat16_rn(r0);
        dst_row[p + half_rot] = __float2bfloat16_rn(r1);
    }

    // 2. Copy NoPE tail dims verbatim when writing out-of-place
    if (dst_row != src_row) {
        for (int d = rotary_dim + static_cast<int>(threadIdx.x);
             d < compressed_head_dim;
             d += static_cast<int>(blockDim.x)) {
            dst_row[d] = src_row[d];
        }
    }
}

// ============================================================================
// Kernel 3: kvb2_compose_gdn_state
// ============================================================================
//
// Composes `gdn.{L}.recurrent` (32, 128, 128) FP32 matrices inside Helios `STATE_ROWS`.
//
// Modes:
//   0 = NAIVE_ZERO  : dst[i] = 0.0f  (H1 default for multi-file modular assembly + H2 Back Binder)
//   1 = NAIVE_LAST  : dst[i] = src_b[i]  (Law #7 single-file / last-brick continuation)
//   2 = DECAY_BLEND : normalized convex blend with default gamma = 0.65f:
//                       g = clamp(gamma, 0.0f, 1.0f)
//                       dst[i] = renorm_scale * (g * src_a[i] + (1.0f - g) * src_b[i])
//                     (pass renorm_scale = 1.0f for unit-sum convex blend)
//
// Grid  : dim3((n_elements + 255) / 256)   (for 1 layer: 32*128*128 = 524,288 FP32 elements)
// Block : dim3(256)
//
extern "C" __global__ void kvb2_compose_gdn_state(
    float* __restrict__ dst_recurrent,
    const float* __restrict__ src_a_recurrent,
    const float* __restrict__ src_b_recurrent,
    int64_t n_elements,
    int32_t mode,
    float gamma,
    float renorm_scale
) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x)
                        + static_cast<int64_t>(threadIdx.x);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);

    if (mode == 0) {
        // NAIVE_ZERO
        for (int64_t i = tid; i < n_elements; i += stride) {
            dst_recurrent[i] = 0.0f;
        }
        return;
    }

    if (mode == 1) {
        // NAIVE_LAST
        for (int64_t i = tid; i < n_elements; i += stride) {
            dst_recurrent[i] = (src_b_recurrent != nullptr) ? src_b_recurrent[i] : 0.0f;
        }
        return;
    }

    if (mode == 2) {
        // Normalized DECAY_BLEND (default gamma = 0.65f, convex weights summing to 1.0f)
        const float g = fminf(fmaxf(gamma, 0.0f), 1.0f);
        const float one_minus_g = 1.0f - g;
        const float scale = (renorm_scale > 0.0f && isfinite(renorm_scale)) ? renorm_scale : 1.0f;
        const float w_a = scale * g;
        const float w_b = scale * one_minus_g;

        for (int64_t i = tid; i < n_elements; i += stride) {
            const float a = (src_a_recurrent != nullptr) ? src_a_recurrent[i] : 0.0f;
            const float b = (src_b_recurrent != nullptr) ? src_b_recurrent[i] : 0.0f;
            dst_recurrent[i] = fmaf(w_a, a, w_b * b);
        }
    }
}

// ============================================================================
// Kernel 4: kvb2_shift_main_k_fp8_inplace
// ============================================================================
//
// In-place MRoPE position shift on FP8 E4M3FN `main_k_cache` (`kv-{L}-key`) page data:
//   - Shape : [n_tokens, n_kv_heads, head_dim] (e.g. [64, 2, 256], 32,768 B/page)
//   - Rotates rotary dims [0..rotary_dim-1] (`[0..63]`) by `delta_pos = pos_target - orig_pos_offset`
//     using Qwen4 interleaved partial MRoPE `(11, 11, 10)`, `theta = 1e7`.
//   - Leaves NoPE dims `[rotary_dim..head_dim-1]` (`[64..255]`) untouched.
//   - Because 2D orthogonal rotation R(delta) commutes identically with per-layer scalar `k_descale`
//     (`R(delta) * (k_fp8 * s) / s == R(delta) * k_fp8`), no per-layer `k_descale` lookup is needed.
//
// Grid  : dim3(n_tokens * n_kv_heads)
// Block : dim3(32)   (or any blockDim.x >= 32; strided safely over half_rot)
//
extern "C" __global__ void kvb2_shift_main_k_fp8_inplace(
    uint8_t* __restrict__ main_k_page,
    int64_t delta_pos,
    int32_t n_tokens,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    float rope_theta,
    int32_t mrope_s0,
    int32_t mrope_s1,
    int32_t mrope_s2
) {
    (void)mrope_s0;
    (void)mrope_s1;
    (void)mrope_s2;
    if (delta_pos == 0) {
        return;
    }
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t total_rows = static_cast<int64_t>(n_tokens) * static_cast<int64_t>(n_kv_heads);
    if (row >= total_rows) {
        return;
    }

    const int32_t half_rot = rotary_dim >> 1;
    uint8_t* row_ptr = main_k_page + row * static_cast<int64_t>(head_dim);

    for (int p = static_cast<int>(threadIdx.x); p < half_rot; p += static_cast<int>(blockDim.x)) {
        const float x0 = __half2float(
            __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(row_ptr[p]), __NV_E4M3)
        );
        const float x1 = __half2float(
            __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(row_ptr[p + half_rot]), __NV_E4M3)
        );

        const float inv_f = rope_inv_freq(p, rotary_dim, rope_theta);
        const float angle = static_cast<float>(delta_pos) * inv_f;
        float s_val = 0.0f;
        float c_val = 1.0f;
        __sincosf(angle, &s_val, &c_val);

        const float r0 = x0 * c_val - x1 * s_val;
        const float r1 = x1 * c_val + x0 * s_val;

        row_ptr[p] = quantize_fp8_e4m3fn(r0, 1.0f);
        row_ptr[p + half_rot] = quantize_fp8_e4m3fn(r1, 1.0f);
    }
}

// ============================================================================
// Kernel 5: kvb2_batch_copy_shift_main_k_fp8
// ============================================================================
//
// Fused 1-launch copy + FP8 E4M3FN MRoPE shift across ALL `kv-*-key` planes x ALL pages.
//
// Grid  : dim3(n_pages * page_tokens * n_kv_heads, n_planes)
// Block : dim3(64)  (Warp 0 rotates rotary dims [0..rotary_dim); Warp 1 copies NoPE via uint4)
//
extern "C" __global__ void kvb2_batch_copy_shift_main_k_fp8(
    const uint64_t* __restrict__ plane_ptrs,
    const uint32_t* __restrict__ src_pages,
    const uint32_t* __restrict__ dst_pages,
    const int64_t* __restrict__ delta_pos,
    int32_t n_planes,
    int32_t n_pages,
    uint64_t unit_bytes,
    int32_t page_tokens,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    float rope_theta
) {
    const int32_t plane_idx = static_cast<int32_t>(blockIdx.y);
    if (plane_idx >= n_planes) {
        return;
    }
    const int64_t rows_per_page = static_cast<int64_t>(page_tokens) * static_cast<int64_t>(n_kv_heads);
    const int64_t total_rows = static_cast<int64_t>(n_pages) * rows_per_page;
    const int64_t row_in_plane = static_cast<int64_t>(blockIdx.x);
    if (row_in_plane >= total_rows) {
        return;
    }

    const int32_t page_idx = static_cast<int32_t>(row_in_plane / rows_per_page);
    const int32_t row_in_page = static_cast<int32_t>(row_in_plane % rows_per_page);
    const uint64_t base_addr = plane_ptrs[plane_idx];
    const uint64_t row_offset = static_cast<uint64_t>(row_in_page) * static_cast<uint64_t>(head_dim);
    const uint8_t* src_row = reinterpret_cast<const uint8_t*>(
        base_addr + static_cast<uint64_t>(src_pages[page_idx]) * unit_bytes + row_offset
    );
    uint8_t* dst_row = reinterpret_cast<uint8_t*>(
        base_addr + static_cast<uint64_t>(dst_pages[page_idx]) * unit_bytes + row_offset
    );

    const int64_t dpos = delta_pos[page_idx];
    const int tid = static_cast<int>(threadIdx.x);

    if (dpos == 0) {
        // Fast path: pure vectorized 16B copy of the entire head_dim row.
        const int n_vecs = head_dim >> 4;
        const uint4* src_v = reinterpret_cast<const uint4*>(src_row);
        uint4* dst_v = reinterpret_cast<uint4*>(dst_row);
        for (int v = tid; v < n_vecs; v += static_cast<int>(blockDim.x)) {
            dst_v[v] = src_v[v];
        }
        const int tail_start = n_vecs << 4;
        for (int d = tail_start + tid; d < head_dim; d += static_cast<int>(blockDim.x)) {
            dst_row[d] = src_row[d];
        }
        return;
    }

    const int32_t half_rot = rotary_dim >> 1;
    const int32_t nope_dim = head_dim - rotary_dim;

    // Partition 2 warps when blockDim.x >= 64 so rotary shift and NoPE uint4 copy overlap.
    if (blockDim.x >= 64) {
        if (tid < 32) {
            for (int p = tid; p < half_rot; p += 32) {
                const float x0 = __half2float(
                    __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(src_row[p]), __NV_E4M3)
                );
                const float x1 = __half2float(
                    __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(src_row[p + half_rot]), __NV_E4M3)
                );
                const float inv_f = rope_inv_freq(p, rotary_dim, rope_theta);
                const float angle = static_cast<float>(dpos) * inv_f;
                float s_val = 0.0f;
                float c_val = 1.0f;
                __sincosf(angle, &s_val, &c_val);
                const float r0 = x0 * c_val - x1 * s_val;
                const float r1 = x1 * c_val + x0 * s_val;
                dst_row[p] = quantize_fp8_e4m3fn(r0, 1.0f);
                dst_row[p + half_rot] = quantize_fp8_e4m3fn(r1, 1.0f);
            }
        } else {
            const int wtid = tid - 32;
            const int wstride = static_cast<int>(blockDim.x) - 32;
            const int n_vecs = nope_dim >> 4;
            const uint4* src_v = reinterpret_cast<const uint4*>(src_row + rotary_dim);
            uint4* dst_v = reinterpret_cast<uint4*>(dst_row + rotary_dim);
            for (int v = wtid; v < n_vecs; v += wstride) {
                dst_v[v] = src_v[v];
            }
            const int tail_start = rotary_dim + (n_vecs << 4);
            for (int d = tail_start + wtid; d < head_dim; d += wstride) {
                dst_row[d] = src_row[d];
            }
        }
    } else {
        for (int p = tid; p < half_rot; p += static_cast<int>(blockDim.x)) {
            const float x0 = __half2float(
                __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(src_row[p]), __NV_E4M3)
            );
            const float x1 = __half2float(
                __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(src_row[p + half_rot]), __NV_E4M3)
            );
            const float inv_f = rope_inv_freq(p, rotary_dim, rope_theta);
            const float angle = static_cast<float>(dpos) * inv_f;
            float s_val = 0.0f;
            float c_val = 1.0f;
            __sincosf(angle, &s_val, &c_val);
            const float r0 = x0 * c_val - x1 * s_val;
            const float r1 = x1 * c_val + x0 * s_val;
            dst_row[p] = quantize_fp8_e4m3fn(r0, 1.0f);
            dst_row[p + half_rot] = quantize_fp8_e4m3fn(r1, 1.0f);
        }
        for (int d = rotary_dim + tid; d < head_dim; d += static_cast<int>(blockDim.x)) {
            dst_row[d] = src_row[d];
        }
    }
}

// ============================================================================
// Kernel 6: kvb2_batch_copy_pages_u128
// ============================================================================
//
// Fused 1-launch vectorized uint4 (16B) page copy across ALL position-invariant planes
// (`kv-*-value`, etc.) x ALL pages.
//
// Grid  : dim3(n_pages, n_planes)
// Block : dim3(256)
//
extern "C" __global__ void kvb2_batch_copy_pages_u128(
    const uint64_t* __restrict__ plane_ptrs,
    const uint32_t* __restrict__ src_pages,
    const uint32_t* __restrict__ dst_pages,
    int32_t n_planes,
    int32_t n_pages,
    uint64_t unit_bytes
) {
    const int32_t plane_idx = static_cast<int32_t>(blockIdx.y);
    const int32_t page_idx = static_cast<int32_t>(blockIdx.x);
    if (plane_idx >= n_planes || page_idx >= n_pages) {
        return;
    }

    const uint64_t base_addr = plane_ptrs[plane_idx];
    const uint64_t src_addr = base_addr + static_cast<uint64_t>(src_pages[page_idx]) * unit_bytes;
    const uint64_t dst_addr = base_addr + static_cast<uint64_t>(dst_pages[page_idx]) * unit_bytes;
    if (src_addr == dst_addr) {
        return;
    }

    const uint64_t n_vecs = unit_bytes >> 4;
    const uint4* src_v = reinterpret_cast<const uint4*>(src_addr);
    uint4* dst_v = reinterpret_cast<uint4*>(dst_addr);
    for (uint64_t v = static_cast<uint64_t>(threadIdx.x); v < n_vecs; v += static_cast<uint64_t>(blockDim.x)) {
        dst_v[v] = src_v[v];
    }
    const uint64_t tail_start = n_vecs << 4;
    if (tail_start < unit_bytes) {
        const uint8_t* src_b = reinterpret_cast<const uint8_t*>(src_addr);
        uint8_t* dst_b = reinterpret_cast<uint8_t*>(dst_addr);
        for (uint64_t i = tail_start + static_cast<uint64_t>(threadIdx.x);
             i < unit_bytes;
             i += static_cast<uint64_t>(blockDim.x)) {
            dst_b[i] = src_b[i];
        }
    }
}

// ============================================================================
// Kernel 7: kvb2_batch_copy_shift_selector_bf16
// ============================================================================
//
// Fused 1-launch copy + BF16 MRoPE shift across ALL `kv-*-selector` (`compressed_k`) planes
// x ALL pages (16 records/page, compressed_head_dim=128, rotary_dim=64).
//
// Grid  : dim3(n_pages * recs_per_page, n_planes)
// Block : dim3(64)
//
extern "C" __global__ void kvb2_batch_copy_shift_selector_bf16(
    const uint64_t* __restrict__ plane_ptrs,
    const uint32_t* __restrict__ src_pages,
    const uint32_t* __restrict__ dst_pages,
    const int64_t* __restrict__ delta_pos,
    int32_t n_planes,
    int32_t n_pages,
    uint64_t unit_bytes,
    int32_t recs_per_page,
    int32_t compressed_head_dim,
    int32_t rotary_dim,
    float rope_theta
) {
    const int32_t plane_idx = static_cast<int32_t>(blockIdx.y);
    if (plane_idx >= n_planes) {
        return;
    }
    const int64_t total_recs = static_cast<int64_t>(n_pages) * static_cast<int64_t>(recs_per_page);
    const int64_t rec_global = static_cast<int64_t>(blockIdx.x);
    if (rec_global >= total_recs) {
        return;
    }

    const int32_t page_idx = static_cast<int32_t>(rec_global / recs_per_page);
    const int32_t rec_in_page = static_cast<int32_t>(rec_global % recs_per_page);
    const uint64_t base_addr = plane_ptrs[plane_idx];
    const uint64_t row_bytes = static_cast<uint64_t>(compressed_head_dim) * 2ULL;
    const uint64_t row_offset = static_cast<uint64_t>(rec_in_page) * row_bytes;
    const __nv_bfloat16* src_row = reinterpret_cast<const __nv_bfloat16*>(
        base_addr + static_cast<uint64_t>(src_pages[page_idx]) * unit_bytes + row_offset
    );
    __nv_bfloat16* dst_row = reinterpret_cast<__nv_bfloat16*>(
        base_addr + static_cast<uint64_t>(dst_pages[page_idx]) * unit_bytes + row_offset
    );

    const int64_t dpos = delta_pos[page_idx];
    const int tid = static_cast<int>(threadIdx.x);

    if (dpos == 0) {
        const uint64_t n_vecs = row_bytes >> 4;
        const uint4* src_v = reinterpret_cast<const uint4*>(src_row);
        uint4* dst_v = reinterpret_cast<uint4*>(dst_row);
        for (uint64_t v = static_cast<uint64_t>(tid); v < n_vecs; v += static_cast<uint64_t>(blockDim.x)) {
            dst_v[v] = src_v[v];
        }
        return;
    }

    const int32_t half_rot = rotary_dim >> 1;
    const uint64_t nope_bytes = static_cast<uint64_t>(compressed_head_dim - rotary_dim) * 2ULL;

    if (blockDim.x >= 64) {
        if (tid < 32) {
            for (int p = tid; p < half_rot; p += 32) {
                const float x0 = __bfloat162float(src_row[p]);
                const float x1 = __bfloat162float(src_row[p + half_rot]);
                const float inv_f = rope_inv_freq(p, rotary_dim, rope_theta);
                const float angle = static_cast<float>(dpos) * inv_f;
                float s_val = 0.0f;
                float c_val = 1.0f;
                __sincosf(angle, &s_val, &c_val);
                const float r0 = x0 * c_val - x1 * s_val;
                const float r1 = x1 * c_val + x0 * s_val;
                dst_row[p] = __float2bfloat16_rn(r0);
                dst_row[p + half_rot] = __float2bfloat16_rn(r1);
            }
        } else {
            const int wtid = tid - 32;
            const int wstride = static_cast<int>(blockDim.x) - 32;
            const uint64_t n_vecs = nope_bytes >> 4;
            const uint4* src_v = reinterpret_cast<const uint4*>(src_row + rotary_dim);
            uint4* dst_v = reinterpret_cast<uint4*>(dst_row + rotary_dim);
            for (uint64_t v = static_cast<uint64_t>(wtid); v < n_vecs; v += static_cast<uint64_t>(wstride)) {
                dst_v[v] = src_v[v];
            }
            const int tail_start = rotary_dim + static_cast<int>((n_vecs << 4) >> 1);
            for (int d = tail_start + wtid; d < compressed_head_dim; d += wstride) {
                dst_row[d] = src_row[d];
            }
        }
    } else {
        for (int p = tid; p < half_rot; p += static_cast<int>(blockDim.x)) {
            const float x0 = __bfloat162float(src_row[p]);
            const float x1 = __bfloat162float(src_row[p + half_rot]);
            const float inv_f = rope_inv_freq(p, rotary_dim, rope_theta);
            const float angle = static_cast<float>(dpos) * inv_f;
            float s_val = 0.0f;
            float c_val = 1.0f;
            __sincosf(angle, &s_val, &c_val);
            const float r0 = x0 * c_val - x1 * s_val;
            const float r1 = x1 * c_val + x0 * s_val;
            dst_row[p] = __float2bfloat16_rn(r0);
            dst_row[p + half_rot] = __float2bfloat16_rn(r1);
        }
        for (int d = rotary_dim + tid; d < compressed_head_dim; d += static_cast<int>(blockDim.x)) {
            dst_row[d] = src_row[d];
        }
    }
}

// ============================================================================
// Kernel 8: kvb2_batch_compose_gdn_state
// ============================================================================
//
// Fused 1-launch weighted FP32 linear combination across ALL GDN recurrent spans x ALL bricks:
//   dst[span][i] = sum_{b=0}^{n_bricks-1} brick_weights[b] * src[b][span][i]
// Handles NAIVE_ZERO (`n_bricks == 0`), NAIVE_LAST (`n_bricks == 1, w = [1.0]`), and
// exact normalized DECAY_BLEND (`w[0] = g^(N-1)`, `w[k] = (1-g)*g^(N-1-k)`).
//
// Grid  : dim3(blocks_per_span, n_spans)
// Block : dim3(256)
//
extern "C" __global__ void kvb2_batch_compose_gdn_state(
    uint64_t dst_row_ptr,
    const uint64_t* __restrict__ src_row_ptrs,
    const float* __restrict__ brick_weights,
    int32_t n_bricks,
    const uint64_t* __restrict__ span_offsets,
    const int64_t* __restrict__ span_n_fp32,
    int32_t n_spans
) {
    const int32_t span_idx = static_cast<int32_t>(blockIdx.y);
    if (span_idx >= n_spans) {
        return;
    }

    const uint64_t off = span_offsets[span_idx];
    const int64_t n_elems = span_n_fp32[span_idx];
    float* dst = reinterpret_cast<float*>(dst_row_ptr + off);

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x)
                        + static_cast<int64_t>(threadIdx.x);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);

    if (n_bricks <= 0) {
        for (int64_t i = tid; i < n_elems; i += stride) {
            dst[i] = 0.0f;
        }
        return;
    }

    for (int64_t i = tid; i < n_elems; i += stride) {
        float acc = 0.0f;
        for (int32_t b = 0; b < n_bricks; ++b) {
            const float* src = reinterpret_cast<const float*>(src_row_ptrs[b] + off);
            acc = fmaf(brick_weights[b], src[i], acc);
        }
        dst[i] = acc;
    }
}

// ============================================================================
// Kernel 9: kvb2_batch_stitch_local_rings
// ============================================================================
//
// Fused 1-launch vectorized uint4 stitch/roll of local sliding-window K/V rings inside
// `STATE_ROWS` (e.g. Inkling 2 Mini: 40 local visits x {K, V} = 80 rings of 9 x 128 KiB pages,
// where logical page `p` lives at ring slot `p mod 9`).
//
// Each copy entry `c in [0, n_ring_copies)` copies one full ring page (`ring_page_bytes`,
// 16-byte aligned) from `(src_row_ptrs[c] + ring_offsets[r] + src_ring_slots[c] * ring_page_bytes)`
// to `(dst_row_ptr + ring_offsets[r] + dst_ring_slots[c] * ring_page_bytes)` across all
// `n_rings` rings in parallel.
//
// Grid  : dim3(n_ring_copies, n_rings)
// Block : dim3(256)
//
extern "C" __global__ void kvb2_batch_stitch_local_rings(
    uint64_t dst_row_ptr,
    const uint64_t* __restrict__ ring_offsets,
    const uint64_t* __restrict__ src_row_ptrs,
    const uint32_t* __restrict__ src_ring_slots,
    const uint32_t* __restrict__ dst_ring_slots,
    int32_t n_rings,
    int32_t n_ring_copies,
    uint64_t ring_page_bytes
) {
    const int32_t ring_idx = static_cast<int32_t>(blockIdx.y);
    const int32_t copy_idx = static_cast<int32_t>(blockIdx.x);
    if (ring_idx >= n_rings || copy_idx >= n_ring_copies) {
        return;
    }

    const uint64_t ring_off = ring_offsets[ring_idx];
    const uint64_t src_addr = src_row_ptrs[copy_idx]
        + ring_off
        + static_cast<uint64_t>(src_ring_slots[copy_idx]) * ring_page_bytes;
    const uint64_t dst_addr = dst_row_ptr
        + ring_off
        + static_cast<uint64_t>(dst_ring_slots[copy_idx]) * ring_page_bytes;
    if (src_addr == dst_addr) {
        return;
    }

    const uint64_t n_vecs = ring_page_bytes >> 4;
    const uint4* src_v = reinterpret_cast<const uint4*>(src_addr);
    uint4* dst_v = reinterpret_cast<uint4*>(dst_addr);
    for (uint64_t v = static_cast<uint64_t>(threadIdx.x);
         v < n_vecs;
         v += static_cast<uint64_t>(blockDim.x)) {
        dst_v[v] = src_v[v];
    }
}

