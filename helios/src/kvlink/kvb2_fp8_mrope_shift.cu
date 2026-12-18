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
//  10. `kvb2_batch_gdn_ortho_gram`            : Batched FP64 KxK per-head Gram matrix kernel
//                                               `G[h, i, j] = <delta_i[h], delta_j[h]>` across
//                                               all GDN recurrent heads (zero PCIe round-trip).
//  11. `kvb2_batch_gdn_ortho_solve`           : Batched 1-warp-per-head FP64 Gram-space solver
//                                               for `jepa_gdn_ortho_norm` (2-pass MGS) and
//                                               `jepa_gdn_ortho_sym_norm` (Lowdin cyclic Jacobi)
//                                               with exact per-head Frobenius norm matching.
//  12. `kvb2_batch_gdn_ortho_apply`           : Batched FP64-accumulated per-head linear apply
//                                               `dst = gamma_gdn * (warm + sum_b alpha[h, b] * delta_b)`
//                                               with exact 0.0-ULP bypass when `gamma_gdn == 1.0`.
//  13. `keystone_flash_3way_autoboost_kernel` : Exact O(N) 3-way FlashDecoding `(O, lse)` combine
//      & `keystone_flash_3way_autoboost_bf16_kernel`
//                                               with Relevance-Gated Soft-Clamped AutoBoost (A9),
//                                               Bayram `head_exempt_mask`, `PRISM-V` `v_scale_k`,
//                                               and bit-exact `b_eff == 1.0` bypass.
//  14. `lightning_fp8_nope_stage1_scan`       : Fused SM120 FP8 E4M3FN NoPE Stage-1 Lightning
//                                               Indexer scan up to 5,000,000+ tokens (64-bit
//                                               pointer arithmetic, on-the-fly FP8 dequant in
//                                               registers, per-block max+argmax, ReLU-safe
//                                               cold-brick-sink masking, zero key mutation).
//  15. `lightning_virtual_mrope_scatter`      : Fused top-K virtual MRoPE scatter from archived
//                                               FP8 key bank into resident VRAM pages with clean
//                                               brick-scoped virtual positions + `brick_gap`
//                                               without mutating the cold archive.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

namespace {

static constexpr float FP8_E4M3_MAX_FINITE = 448.0f;
static constexpr int32_t KVB2_GDN_ORTHO_MAX_K = 32;
static constexpr double JEPA_GDN_ORTHO_EPS = 1e-8;
static constexpr double JEPA_GDN_ORTHO_REL_TOL = 1e-6;
static constexpr double JEPA_GDN_LOWDIN_EIG_TOL = 1e-6;

__device__ __forceinline__ double warp_reduce_sum_f64(double val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ double warp_reduce_max_f64(double val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const double other = __shfl_down_sync(0xFFFFFFFFu, val, offset);
        val = (other > val) ? other : val;
    }
    return val;
}

template <int32_t K_FIXED>
__device__ __forceinline__ void gdn_ortho_gram_fixed(
    const float* const* s_src,
    const float* warm_ptr,
    int64_t d,
    double* g_out,
    double smem_warp[8][36]
) {
    constexpr int32_t N_PAIRS = (K_FIXED * (K_FIXED + 1)) / 2;
    double acc[N_PAIRS];
#pragma unroll
    for (int32_t p = 0; p < N_PAIRS; ++p) {
        acc[p] = 0.0;
    }

    const int tid = static_cast<int>(threadIdx.x);
    if (warm_ptr != nullptr) {
        for (int64_t idx = tid; idx < d; idx += 256) {
            const float wf = warm_ptr[idx];
            double delta[K_FIXED];
#pragma unroll
            for (int32_t b = 0; b < K_FIXED; ++b) {
                delta[b] = static_cast<double>(s_src[b][idx] - wf);
            }
            int32_t p = 0;
#pragma unroll
            for (int32_t i = 0; i < K_FIXED; ++i) {
#pragma unroll
                for (int32_t j = i; j < K_FIXED; ++j) {
                    acc[p] = fma(delta[i], delta[j], acc[p]);
                    ++p;
                }
            }
        }
    } else {
        for (int64_t idx = tid; idx < d; idx += 256) {
            double delta[K_FIXED];
#pragma unroll
            for (int32_t b = 0; b < K_FIXED; ++b) {
                delta[b] = static_cast<double>(s_src[b][idx]);
            }
            int32_t p = 0;
#pragma unroll
            for (int32_t i = 0; i < K_FIXED; ++i) {
#pragma unroll
                for (int32_t j = i; j < K_FIXED; ++j) {
                    acc[p] = fma(delta[i], delta[j], acc[p]);
                    ++p;
                }
            }
        }
    }

    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
#pragma unroll
    for (int32_t p = 0; p < N_PAIRS; ++p) {
        const double wsum = warp_reduce_sum_f64(acc[p]);
        if (lane_id == 0) {
            smem_warp[warp_id][p] = wsum;
        }
    }
    __syncthreads();

    if (tid < N_PAIRS) {
        double total = 0.0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            total += smem_warp[w][tid];
        }
        int32_t rem = tid;
        int32_t i = 0;
        while (rem >= (K_FIXED - i)) {
            rem -= (K_FIXED - i);
            ++i;
        }
        const int32_t j = i + rem;
        g_out[i * K_FIXED + j] = total;
        g_out[j * K_FIXED + i] = total;
    }
}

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

// ============================================================================
// Kernel 10: kvb2_batch_gdn_ortho_gram
// ============================================================================
//
// Computes the symmetric FP64 K x K per-head Gram matrix:
//   G[h, i, j] = sum_{idx=0}^{d-1} delta_i[h, idx] * delta_j[h, idx]
// where `delta_b[h, idx] = S_b[h, idx] - S_warm[h, idx]` (if `warm_row_ptr != 0`)
// or `S_b[h, idx]` (otherwise), across all GDN recurrent heads in ONE launch.
//
// Grid  : dim3(total_heads)   (1 block per independent head; 960 blocks for Qwen4-35B)
// Block : dim3(256)           (8 warps; specialized zero-spill register fast path for K <= 8)
//
extern "C" __global__ void kvb2_batch_gdn_ortho_gram(
    const uint64_t* __restrict__ active_row_ptrs,
    uint64_t warm_row_ptr,
    int32_t n_bricks,
    const uint64_t* __restrict__ head_byte_offsets,
    const int64_t* __restrict__ head_n_elems,
    int32_t total_heads,
    double* __restrict__ gram_out
) {
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= total_heads || n_bricks <= 0 || n_bricks > KVB2_GDN_ORTHO_MAX_K) {
        return;
    }

    __shared__ const float* s_src[KVB2_GDN_ORTHO_MAX_K];
    __shared__ double smem_warp[8][36];

    const int tid = static_cast<int>(threadIdx.x);
    const uint64_t h_off = head_byte_offsets[h];
    const int64_t d = head_n_elems[h];
    if (tid < n_bricks) {
        s_src[tid] = reinterpret_cast<const float*>(active_row_ptrs[tid] + h_off);
    }
    __syncthreads();

    const float* warm_ptr = (warm_row_ptr != 0ULL)
        ? reinterpret_cast<const float*>(warm_row_ptr + h_off)
        : nullptr;
    double* g_out = gram_out
        + static_cast<int64_t>(h) * static_cast<int64_t>(n_bricks) * static_cast<int64_t>(n_bricks);

    switch (n_bricks) {
        case 2:
            gdn_ortho_gram_fixed<2>(s_src, warm_ptr, d, g_out, smem_warp);
            return;
        case 3:
            gdn_ortho_gram_fixed<3>(s_src, warm_ptr, d, g_out, smem_warp);
            return;
        case 4:
            gdn_ortho_gram_fixed<4>(s_src, warm_ptr, d, g_out, smem_warp);
            return;
        case 5:
            gdn_ortho_gram_fixed<5>(s_src, warm_ptr, d, g_out, smem_warp);
            return;
        case 6:
            gdn_ortho_gram_fixed<6>(s_src, warm_ptr, d, g_out, smem_warp);
            return;
        case 7:
            gdn_ortho_gram_fixed<7>(s_src, warm_ptr, d, g_out, smem_warp);
            return;
        case 8:
            gdn_ortho_gram_fixed<8>(s_src, warm_ptr, d, g_out, smem_warp);
            return;
        default:
            break;
    }

    // General tiled 4x4 upper-triangle path for K == 1 or 9 <= K <= 32 (zero register spill).
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    for (int32_t bi = 0; bi < n_bricks; bi += 4) {
        const int32_t ni = (bi + 4 <= n_bricks) ? 4 : (n_bricks - bi);
        for (int32_t bj = bi; bj < n_bricks; bj += 4) {
            const int32_t nj = (bj + 4 <= n_bricks) ? 4 : (n_bricks - bj);
            double acc[16];
#pragma unroll
            for (int32_t k = 0; k < 16; ++k) {
                acc[k] = 0.0;
            }

            if (warm_ptr != nullptr) {
                for (int64_t idx = tid; idx < d; idx += 256) {
                    const float wf = warm_ptr[idx];
                    double di[4];
                    double dj[4];
#pragma unroll
                    for (int32_t r = 0; r < 4; ++r) {
                        di[r] = (r < ni) ? static_cast<double>(s_src[bi + r][idx] - wf) : 0.0;
                    }
#pragma unroll
                    for (int32_t c = 0; c < 4; ++c) {
                        dj[c] = (c < nj) ? static_cast<double>(s_src[bj + c][idx] - wf) : 0.0;
                    }
#pragma unroll
                    for (int32_t r = 0; r < 4; ++r) {
#pragma unroll
                        for (int32_t c = 0; c < 4; ++c) {
                            acc[r * 4 + c] = fma(di[r], dj[c], acc[r * 4 + c]);
                        }
                    }
                }
            } else {
                for (int64_t idx = tid; idx < d; idx += 256) {
                    double di[4];
                    double dj[4];
#pragma unroll
                    for (int32_t r = 0; r < 4; ++r) {
                        di[r] = (r < ni) ? static_cast<double>(s_src[bi + r][idx]) : 0.0;
                    }
#pragma unroll
                    for (int32_t c = 0; c < 4; ++c) {
                        dj[c] = (c < nj) ? static_cast<double>(s_src[bj + c][idx]) : 0.0;
                    }
#pragma unroll
                    for (int32_t r = 0; r < 4; ++r) {
#pragma unroll
                        for (int32_t c = 0; c < 4; ++c) {
                            acc[r * 4 + c] = fma(di[r], dj[c], acc[r * 4 + c]);
                        }
                    }
                }
            }

#pragma unroll
            for (int32_t k = 0; k < 16; ++k) {
                const double wsum = warp_reduce_sum_f64(acc[k]);
                if (lane_id == 0) {
                    smem_warp[warp_id][k] = wsum;
                }
            }
            __syncthreads();

            if (tid < 16) {
                const int32_t r = tid >> 2;
                const int32_t c = tid & 3;
                const int32_t gi = bi + r;
                const int32_t gj = bj + c;
                if (r < ni && c < nj && gj >= gi) {
                    double total = 0.0;
#pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        total += smem_warp[w][tid];
                    }
                    g_out[gi * n_bricks + gj] = total;
                    g_out[gj * n_bricks + gi] = total;
                }
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// Kernel 11: kvb2_batch_gdn_ortho_solve
// ============================================================================
//
// Solves per-head delta combination coefficients `alpha[h, 0..K]` purely from the FP64
// Gram matrix `G[h, :, :]` so `dst = warm + sum_b alpha[h, b] * delta_b` matches the host
// reference (`compose_gdn_ortho_single_head_mgs` / `compose_gdn_ortho_single_head_lowdin`)
// including exact per-head Frobenius norm matching (`norm_preserve`) and degenerate/collinear
// rank truncation.
//
// Grid  : dim3(total_heads)   (1 warp per head)
// Block : dim3(32)
//
extern "C" __global__ void kvb2_batch_gdn_ortho_solve(
    const double* __restrict__ gram_in,
    int32_t n_bricks,
    int32_t total_heads,
    int32_t symmetric,
    double* __restrict__ alpha_out
) {
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= total_heads || n_bricks <= 0 || n_bricks > KVB2_GDN_ORTHO_MAX_K) {
        return;
    }

    // 16.5 KiB static shared memory per block (fits 6+ blocks/SM on SM120):
    // - MGS    : s_m0 = Q[r, a], s_m1 = P[r, a] = (G @ Q_r)[a], s_v0 = c[a], s_v1 = total_c[a]
    // - Lowdin : s_m0 = A[i, j] (cosine Gram), s_m1 = V[i, j] (eigvecs), s_v0 = norms[i], s_v1 = z_scaled[m]
    __shared__ double s_m0[KVB2_GDN_ORTHO_MAX_K * KVB2_GDN_ORTHO_MAX_K];
    __shared__ double s_m1[KVB2_GDN_ORTHO_MAX_K * KVB2_GDN_ORTHO_MAX_K];
    __shared__ double s_v0[KVB2_GDN_ORTHO_MAX_K];
    __shared__ double s_v1[KVB2_GDN_ORTHO_MAX_K];

    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    const int32_t k = n_bricks;
    const double* G = gram_in
        + static_cast<int64_t>(h) * static_cast<int64_t>(k) * static_cast<int64_t>(k);
    double* a_out = alpha_out + static_cast<int64_t>(h) * static_cast<int64_t>(k);

    if (k == 1) {
        if (lane == 0) {
            a_out[0] = 1.0;
        }
        return;
    }

    if (symmetric == 0) {
        // Sequential two-pass Modified Gram-Schmidt in Gram-matrix coefficient space.
        if (lane < k) {
            s_v1[lane] = 0.0;
        }
        __syncwarp();

        double sum_delta_norms = 0.0;
        int32_t r = 0;

        for (int32_t i = 0; i < k; ++i) {
            const double d_norm = sqrt(fmax(G[i * k + i], 0.0));
            sum_delta_norms += d_norm;

            if (lane < k) {
                s_v0[lane] = (lane == i) ? 1.0 : 0.0;
            }
            __syncwarp();

            if (r > 0) {
                for (int32_t pass = 0; pass < 2; ++pass) {
                    for (int32_t m = 0; m < r; ++m) {
                        const double term = (lane <= i)
                            ? (s_v0[lane] * s_m1[m * k + lane])
                            : 0.0;
                        double proj = warp_reduce_sum_f64(term);
                        proj = __shfl_sync(0xFFFFFFFFu, proj, 0);
                        if (lane <= i) {
                            s_v0[lane] -= proj * s_m0[m * k + lane];
                        }
                        __syncwarp();
                    }
                }
            }

            double gc_a = 0.0;
            if (lane <= i) {
                const double* g_row = G + lane * k;
                for (int32_t b = 0; b <= i; ++b) {
                    gc_a = fma(g_row[b], s_v0[b], gc_a);
                }
            }
            double u_norm_sq = warp_reduce_sum_f64((lane <= i) ? (s_v0[lane] * gc_a) : 0.0);
            u_norm_sq = __shfl_sync(0xFFFFFFFFu, u_norm_sq, 0);
            const double u_norm = sqrt(fmax(u_norm_sq, 0.0));
            const double thresh = fmax(JEPA_GDN_ORTHO_EPS, JEPA_GDN_ORTHO_REL_TOL * d_norm);

            if (u_norm > thresh) {
                const double inv_norm = 1.0 / u_norm;
                if (lane < k) {
                    if (lane <= i) {
                        s_v1[lane] += s_v0[lane];
                        s_m0[r * k + lane] = s_v0[lane] * inv_norm;
                    } else {
                        s_m0[r * k + lane] = 0.0;
                    }
                }
                __syncwarp();

                if (lane < k) {
                    const double* g_row = G + lane * k;
                    double p_val = 0.0;
                    for (int32_t b = 0; b <= i; ++b) {
                        p_val = fma(g_row[b], s_m0[r * k + b], p_val);
                    }
                    s_m1[r * k + lane] = p_val;
                }
                __syncwarp();
                r += 1;
            }
        }

        double gt_a = 0.0;
        if (lane < k) {
            const double* g_row = G + lane * k;
            for (int32_t b = 0; b < k; ++b) {
                gt_a = fma(g_row[b], s_v1[b], gt_a);
            }
        }
        double cur_norm_sq = warp_reduce_sum_f64((lane < k) ? (s_v1[lane] * gt_a) : 0.0);
        cur_norm_sq = __shfl_sync(0xFFFFFFFFu, cur_norm_sq, 0);
        const double cur_norm = sqrt(fmax(cur_norm_sq, 0.0));
        const double target_norm = sum_delta_norms / static_cast<double>(k);
        const double scale = (cur_norm > JEPA_GDN_ORTHO_EPS) ? (target_norm / cur_norm) : 0.0;

        if (lane < k) {
            a_out[lane] = s_v1[lane] * scale;
        }
        return;
    }

    // Order-invariant Lowdin symmetric orthogonalization via cyclic Jacobi eigendecomposition.
    if (lane < k) {
        s_v0[lane] = sqrt(fmax(G[lane * k + lane], 0.0));
    }
    __syncwarp();

    for (int32_t i = 0; i < k; ++i) {
        if (lane < k) {
            const double di = s_v0[i];
            const double dj = s_v0[lane];
            double cij = 0.0;
            if (di > JEPA_GDN_ORTHO_EPS && dj > JEPA_GDN_ORTHO_EPS) {
                cij = G[i * k + lane] / (di * dj);
            }
            s_m0[i * k + lane] = cij;
            s_m1[i * k + lane] = (i == lane) ? 1.0 : 0.0;
        }
    }
    __syncwarp();

    constexpr int32_t MAX_SWEEPS = 100;
    constexpr double OFFDIAG_TOL = 1e-14;

    for (int32_t sweep = 0; sweep < MAX_SWEEPS; ++sweep) {
        double local_max = 0.0;
        if (lane < k) {
            for (int32_t q = lane + 1; q < k; ++q) {
                const double v = fabs(s_m0[lane * k + q]);
                if (v > local_max) {
                    local_max = v;
                }
            }
        }
        double max_off = warp_reduce_max_f64(local_max);
        max_off = __shfl_sync(0xFFFFFFFFu, max_off, 0);
        if (max_off <= OFFDIAG_TOL) {
            break;
        }

        for (int32_t p = 0; p < k; ++p) {
            for (int32_t q = p + 1; q < k; ++q) {
                const double apq = s_m0[p * k + q];
                if (fabs(apq) <= 1e-15) {
                    continue;
                }
                const double app = s_m0[p * k + p];
                const double aqq = s_m0[q * k + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double hyp = hypot(tau, 1.0);
                const double t = (tau >= 0.0)
                    ? (1.0 / (tau + hyp))
                    : (-1.0 / (-tau + hyp));
                const double c = 1.0 / hypot(t, 1.0);
                const double s = t * c;

                if (lane < k) {
                    if (lane != p && lane != q) {
                        const double arp = s_m0[lane * k + p];
                        const double arq = s_m0[lane * k + q];
                        const double nrp = c * arp - s * arq;
                        const double nrq = s * arp + c * arq;
                        s_m0[lane * k + p] = nrp;
                        s_m0[p * k + lane] = nrp;
                        s_m0[lane * k + q] = nrq;
                        s_m0[q * k + lane] = nrq;
                    }
                    const double vrp = s_m1[lane * k + p];
                    const double vrq = s_m1[lane * k + q];
                    s_m1[lane * k + p] = c * vrp - s * vrq;
                    s_m1[lane * k + q] = s * vrp + c * vrq;
                }
                if (lane == 0) {
                    s_m0[p * k + p] = app - t * apq;
                    s_m0[q * k + q] = aqq + t * apq;
                    s_m0[p * k + q] = 0.0;
                    s_m0[q * k + p] = 0.0;
                }
                __syncwarp();
            }
        }
    }

    const double eig_tol = fmax(JEPA_GDN_ORTHO_EPS, JEPA_GDN_LOWDIN_EIG_TOL);
    double z_scaled = 0.0;
    double z_active_sq = 0.0;
    if (lane < k) {
        const double ev = s_m0[lane * k + lane];
        double z_m = 0.0;
        for (int32_t j = 0; j < k; ++j) {
            z_m = fma(s_m1[j * k + lane], s_v0[j], z_m);
        }
        if (ev > eig_tol) {
            z_scaled = z_m / sqrt(ev);
            z_active_sq = z_m * z_m;
        }
        s_v1[lane] = z_scaled;
    }
    __syncwarp();

    double cur_norm_sq = warp_reduce_sum_f64((lane < k) ? z_active_sq : 0.0);
    cur_norm_sq = __shfl_sync(0xFFFFFFFFu, cur_norm_sq, 0);
    const double cur_norm = sqrt(fmax(cur_norm_sq, 0.0));

    double sum_norms = warp_reduce_sum_f64((lane < k) ? s_v0[lane] : 0.0);
    sum_norms = __shfl_sync(0xFFFFFFFFu, sum_norms, 0);
    const double target_norm = sum_norms / static_cast<double>(k);
    const double scale = (cur_norm > JEPA_GDN_ORTHO_EPS) ? (target_norm / cur_norm) : 0.0;

    if (lane < k) {
        double w_i = 0.0;
        for (int32_t m = 0; m < k; ++m) {
            w_i = fma(s_m1[lane * k + m], s_v1[m], w_i);
        }
        const double d_i = s_v0[lane];
        a_out[lane] = (d_i > JEPA_GDN_ORTHO_EPS) ? (scale * (w_i / d_i)) : 0.0;
    }
}

// ============================================================================
// Kernel 12: kvb2_batch_gdn_ortho_apply
// ============================================================================
//
// Applies solved per-head FP64 delta weights `alpha[h, 0..K]` across all GDN recurrent heads,
// with optional mount-boundary GDN state damping `gdn_damping_gamma in [0.0, 1.0]`:
//   dst[h, idx] = gdn_damping_gamma * (warm[h, idx] + sum_{b=0}^{K-1} alpha[h, b] * delta_b)
// (or `gdn_damping_gamma * sum_b alpha[h, b] * S_b[h, idx]` when `warm_row_ptr == 0`).
// When `gdn_damping_gamma == 1.0`, takes the exact bit-identical undamped path.
// NOTE (A7b Table 42): GDN state damping is applied ONCE at mount boundary to carried `S_0`
// (altering carried state amplitude relative to fresh query writes `k_t v_t^T`), NEVER per-token
// pre-`RMSNormGated` (which is scale-invariant and destroys Rank-1 / scalar pre-norm edits).
//
// Grid  : dim3(blocks_per_head, total_heads)
// Block : dim3(256)
//
extern "C" __global__ void kvb2_batch_gdn_ortho_apply(
    uint64_t dst_row_ptr,
    const uint64_t* __restrict__ active_row_ptrs,
    uint64_t warm_row_ptr,
    int32_t n_bricks,
    const uint64_t* __restrict__ head_byte_offsets,
    const int64_t* __restrict__ head_n_elems,
    int32_t total_heads,
    const double* __restrict__ alpha_in,
    double gdn_damping_gamma
) {
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    if (h >= total_heads || n_bricks <= 0 || n_bricks > KVB2_GDN_ORTHO_MAX_K) {
        return;
    }

    __shared__ const float* s_src[KVB2_GDN_ORTHO_MAX_K];
    __shared__ double s_alpha[KVB2_GDN_ORTHO_MAX_K];

    const uint64_t h_off = head_byte_offsets[h];
    const int64_t d = head_n_elems[h];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < n_bricks) {
        s_src[tid] = reinterpret_cast<const float*>(active_row_ptrs[tid] + h_off);
        s_alpha[tid] = alpha_in[static_cast<int64_t>(h) * static_cast<int64_t>(n_bricks) + tid];
    }
    __syncthreads();

    float* dst_ptr = reinterpret_cast<float*>(dst_row_ptr + h_off);
    const int64_t start = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + tid;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);

    if (gdn_damping_gamma <= 0.0) {
        for (int64_t idx = start; idx < d; idx += stride) {
            dst_ptr[idx] = 0.0f;
        }
        return;
    }

    const float* warm_ptr = (warm_row_ptr != 0ULL)
        ? reinterpret_cast<const float*>(warm_row_ptr + h_off)
        : nullptr;
    const bool apply_damp = (gdn_damping_gamma != 1.0);

    if (warm_ptr != nullptr) {
        for (int64_t idx = start; idx < d; idx += stride) {
            const float wf = warm_ptr[idx];
            double acc = 0.0;
            for (int32_t b = 0; b < n_bricks; ++b) {
                const float delta = s_src[b][idx] - wf;
                acc = fma(s_alpha[b], static_cast<double>(delta), acc);
            }
            const double val = static_cast<double>(wf) + acc;
            dst_ptr[idx] = static_cast<float>(apply_damp ? (gdn_damping_gamma * val) : val);
        }
    } else {
        for (int64_t idx = start; idx < d; idx += stride) {
            double acc = 0.0;
            for (int32_t b = 0; b < n_bricks; ++b) {
                acc = fma(s_alpha[b], static_cast<double>(s_src[b][idx]), acc);
            }
            dst_ptr[idx] = static_cast<float>(apply_damp ? (gdn_damping_gamma * acc) : acc);
        }
    }
}

// ============================================================================
// Kernel 13: keystone_flash_3way_autoboost_kernel (& _bf16_kernel)
// ============================================================================
//
// Exact O(N) 3-way FlashDecoding `(O, lse)` combine epilogue for QSA / full-attention layers:
//   - Partitions KV into Rest `R` (BOS + KVD_SYSTEM_PRIMER + recent turns + query),
//     Keystone anchor `K`, and Carried bricks `C`.
//   - Modes:
//       0 = static          : fixed `balance`
//       1 = ratio_clip      : clip(psi_target / (p_k + delta), 1.0, max(S - eps_carry, p_k) / (p_k + delta))
//       2 = exact_target    : exact SpotLight odds-ratio target with soft-clamp floor `eps_carry`
//       3 = gated_autoboost : Wave 5 A9 3-FMA relevance-gated soft-clamped AutoBoost:
//                               b_raw     = psi_target / (p_k + delta)
//                               b_soft    = max(S - eps_carry, p_k) / (p_k + delta)
//                               b_clamped = clip(b_raw, 1.0, max(min(b_cap, b_soft), 1.0))
//                               b_eff     = 1.0 + (b_clamped - 1.0) * p_k / (p_k + tau_gate)
//   - Bayram per-query-head exclusion mask (`head_exempt_mask[row % num_q_heads] != 0`):
//       pins exact-copy retrieval heads strictly to `b_eff = 1.0f, v_k_eff = 1.0f` with zero GQA collision.
//   - `PRISM-V` anchor steering (`v_scale_k >= 1.0f`):
//       scales `O_k` inside the LSE merge without perturbing softmax weights (`p'_K, p'_C, p_R`).
//   - Bit-exact bypass: when `b_eff == 1.0f` and `v_k_eff == 1.0f`, skips division completely so
//       weights are literally `(z_k, z_c, z_r) / z_tot`.
//
// Grid  : dim3(num_rows)   (num_rows = B * Q * H_q)
// Block : dim3(256)        (strided safely for any head_dim D, e.g. D=256 on Qwen4)
//
namespace {

template <typename OutT>
__device__ __forceinline__ OutT keystone_cast_out(float val);

template <>
__device__ __forceinline__ float keystone_cast_out<float>(float val) {
    return val;
}

template <>
__device__ __forceinline__ __nv_bfloat16 keystone_cast_out<__nv_bfloat16>(float val) {
    return __float2bfloat16_rn(val);
}

template <typename OutT>
__device__ __forceinline__ void keystone_flash_3way_autoboost_impl(
    const float* __restrict__ O_k,
    const float* __restrict__ lse_k,
    const float* __restrict__ O_c,
    const float* __restrict__ lse_c,
    const float* __restrict__ O_r,
    const float* __restrict__ lse_r,
    OutT* __restrict__ O_out,
    float* __restrict__ lse_out,
    const uint8_t* __restrict__ head_exempt_mask,
    int32_t mode,
    float balance,
    float psi_target,
    float eps_carry,
    float delta,
    float tau_gate,
    float b_cap,
    float v_scale_k,
    int32_t num_rows,
    int32_t num_q_heads,
    int32_t head_dim
) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= num_rows || head_dim <= 0) {
        return;
    }

    const float lk = (lse_k != nullptr) ? lse_k[row] : -INFINITY;
    const float lc = (lse_c != nullptr) ? lse_c[row] : -INFINITY;
    const float lr = (lse_r != nullptr) ? lse_r[row] : -INFINITY;

    const float m = fmaxf(fmaxf(lk, lc), lr);
    const bool all_empty = isinf(m) && (m < 0.0f);
    const float m_safe = all_empty ? 0.0f : m;

    const float z_k = (isinf(lk) && lk < 0.0f) ? 0.0f : __expf(lk - m_safe);
    const float z_c = (isinf(lc) && lc < 0.0f) ? 0.0f : __expf(lc - m_safe);
    const float z_r = (isinf(lr) && lr < 0.0f) ? 0.0f : __expf(lr - m_safe);
    const float z_tot = z_k + z_c + z_r;
    const float z_tot_safe = fmaxf(z_tot, 1e-38f);

    const float s_num = z_k + z_c;
    const float inv_z_tot = 1.0f / z_tot_safe;
    const float p_k = z_k * inv_z_tot;
    const float p_c = z_c * inv_z_tot;
    const float S = s_num * inv_z_tot;
    constexpr float EPS = 1e-12f;

    float b_eff = 1.0f;
    if (mode == 0) {
        b_eff = balance;
    } else if (mode == 1) {
        if (p_k > EPS && p_c > EPS && psi_target > 0.0f) {
            const float denom_d = p_k + delta;
            const float b_raw = psi_target / denom_d;
            const float b_max = fmaxf(fmaxf(S - eps_carry, p_k) / denom_d, 1.0f);
            b_eff = fminf(fmaxf(b_raw, 1.0f), b_max);
        }
    } else if (mode == 2) {
        if (p_k > EPS && p_c > EPS && psi_target > p_k) {
            const float psi_hi = fmaxf(S - eps_carry, p_k);
            const float psi_star = fmaxf(fminf(fmaxf(psi_target, 0.0f), psi_hi), p_k);
            const float rem_c = fmaxf(S - psi_star, EPS);
            const float b_exact = (psi_star * p_c) / fmaxf(rem_c * p_k, EPS);
            b_eff = fmaxf(b_exact, 1.0f);
        }
    } else {
        // mode == 3: Wave 5 A9 Relevance-Gated Soft-Clamped Keystone-AutoBoost
        if (p_k > EPS && p_c > EPS && psi_target > 0.0f) {
            const float denom_d = p_k + delta;
            const float b_raw = psi_target / denom_d;
            const float b_soft = fmaxf(S - eps_carry, p_k) / denom_d;
            const float b_hi = fmaxf(fminf(b_cap, b_soft), 1.0f);
            const float b_clamped = fminf(fmaxf(b_raw, 1.0f), b_hi);
            const float gate = p_k / (p_k + fmaxf(tau_gate, 1e-12f));
            b_eff = fmaf(b_clamped - 1.0f, gate, 1.0f);
        }
    }

    float v_k_eff = v_scale_k;
    if (head_exempt_mask != nullptr && num_q_heads > 0) {
        const int32_t h = row % num_q_heads;
        if (head_exempt_mask[h] != 0u) {
            b_eff = 1.0f;
            v_k_eff = 1.0f;
        }
    }

    // Bit-exact `b_eff == 1.0f` guard: skips division so weights are literally `z_k, z_c`.
    float w_k = z_k;
    float w_c = z_c;
    if (b_eff != 1.0f) {
        const float denom = fmaf(b_eff, z_k, z_c);
        if (denom > EPS) {
            const float alpha_c = s_num / denom;
            const float alpha_k = b_eff * alpha_c;
            w_k = alpha_k * z_k;
            w_c = alpha_c * z_c;
        }
    }
    const float w_k_v = (v_k_eff != 1.0f) ? (w_k * v_k_eff) : w_k;

    const int64_t row_base = static_cast<int64_t>(row) * static_cast<int64_t>(head_dim);
    const bool has_k = (O_k != nullptr) && (z_k > 0.0f);
    const bool has_c = (O_c != nullptr) && (z_c > 0.0f);
    const bool has_r = (O_r != nullptr) && (z_r > 0.0f);

    for (int32_t d = static_cast<int32_t>(threadIdx.x);
         d < head_dim;
         d += static_cast<int32_t>(blockDim.x)) {
        const int64_t idx = row_base + static_cast<int64_t>(d);
        float out_val = 0.0f;
        if (z_tot > 0.0f) {
            const float ok = has_k ? O_k[idx] : 0.0f;
            const float oc = has_c ? O_c[idx] : 0.0f;
            const float or_ = has_r ? O_r[idx] : 0.0f;
            out_val = fmaf(w_k_v, ok, fmaf(w_c, oc, z_r * or_)) * inv_z_tot;
        }
        O_out[idx] = keystone_cast_out<OutT>(out_val);
    }

    if (lse_out != nullptr && threadIdx.x == 0) {
        lse_out[row] = (z_tot > 0.0f) ? (m_safe + logf(z_tot)) : -INFINITY;
    }
}

}  // namespace

extern "C" __global__ void keystone_flash_3way_autoboost_kernel(
    const float* __restrict__ O_k,
    const float* __restrict__ lse_k,
    const float* __restrict__ O_c,
    const float* __restrict__ lse_c,
    const float* __restrict__ O_r,
    const float* __restrict__ lse_r,
    float* __restrict__ O_out,
    float* __restrict__ lse_out,
    const uint8_t* __restrict__ head_exempt_mask,
    int32_t mode,
    float balance,
    float psi_target,
    float eps_carry,
    float delta,
    float tau_gate,
    float b_cap,
    float v_scale_k,
    int32_t num_rows,
    int32_t num_q_heads,
    int32_t head_dim
) {
    keystone_flash_3way_autoboost_impl<float>(
        O_k, lse_k, O_c, lse_c, O_r, lse_r,
        O_out, lse_out, head_exempt_mask,
        mode, balance, psi_target, eps_carry, delta, tau_gate, b_cap, v_scale_k,
        num_rows, num_q_heads, head_dim
    );
}

extern "C" __global__ void keystone_flash_3way_autoboost_bf16_kernel(
    const float* __restrict__ O_k,
    const float* __restrict__ lse_k,
    const float* __restrict__ O_c,
    const float* __restrict__ lse_c,
    const float* __restrict__ O_r,
    const float* __restrict__ lse_r,
    __nv_bfloat16* __restrict__ O_out,
    float* __restrict__ lse_out,
    const uint8_t* __restrict__ head_exempt_mask,
    int32_t mode,
    float balance,
    float psi_target,
    float eps_carry,
    float delta,
    float tau_gate,
    float b_cap,
    float v_scale_k,
    int32_t num_rows,
    int32_t num_q_heads,
    int32_t head_dim
) {
    keystone_flash_3way_autoboost_impl<__nv_bfloat16>(
        O_k, lse_k, O_c, lse_c, O_r, lse_r,
        O_out, lse_out, head_exempt_mask,
        mode, balance, psi_target, eps_carry, delta, tau_gate, b_cap, v_scale_k,
        num_rows, num_q_heads, head_dim
    );
}

// ============================================================================
// Kernel 14: lightning_fp8_nope_stage1_scan
// ============================================================================
//
// Fused SM120 FP8 E4M3FN Stage-1 Lightning Indexer scan (A8-Kernel + arm3 NoPE-only):
//   score(l, t) = sum_{h=0}^{H-1} w[l, h] * ReLU(descale[l, t / page_size] *
//                                                sum_{d=nope_start}^{nope_end-1} q[l, h, d] * fp8_e4m3(K[l, t, d]))
//
// Invariants:
//   - Strict 64-bit (`int64_t` / `uint64_t`) pointer indexing so `10 x 5,000,000 x 128`
//     (6.40 GB FP8 bank) never overflows signed 32-bit offsets.
//   - On-the-fly register FP8 E4M3FN -> FP32 dequantization (never materializes a full-bank
//     FP32 copy, keeping 5M indexer VRAM at ~5.96 GiB).
//   - Zero mutation of `k_fp8` (const pointer -> 0.00% ReLU sign flips).
//   - ReLU-safe sink-exempt cold-brick-start masking: global BOS `[0..sink_exempt_tokens)`
//     and local tail `[n_tokens - local_exempt_tokens..n_tokens)` are preserved, while cold
//     brick starts (`brick_tokens > 0 && pos >= brick_tokens && (pos % brick_tokens) < sink_exempt_tokens`)
//     are masked to `-INFINITY`.
//   - Emits per-block `(block_max_out, block_argmax_out)` for two-stage exact top-K without
//     requiring a dense 5M score buffer (`scores_out` may be nullptr).
//
// Grid  : dim3(ceil(n_tokens / blockDim.x), n_layers)
// Block : dim3(128) (or dim3(256), max 256 threads / 8 warps)
//
extern "C" __global__ void lightning_fp8_nope_stage1_scan(
    const uint8_t* __restrict__ k_fp8,
    const float* __restrict__ k_descale,
    const float* __restrict__ q_fp32,
    const float* __restrict__ q_weights,
    float* __restrict__ scores_out,
    float* __restrict__ block_max_out,
    int64_t* __restrict__ block_argmax_out,
    int32_t n_layers,
    int64_t n_tokens,
    int32_t n_q_heads,
    int32_t head_dim,
    int32_t nope_start,
    int32_t nope_end,
    int32_t page_size,
    int64_t brick_tokens,
    int32_t sink_exempt_tokens,
    int32_t local_exempt_tokens
) {
    const int32_t layer = static_cast<int32_t>(blockIdx.y);
    if (layer >= n_layers || n_tokens <= 0 || n_q_heads <= 0 || head_dim <= 0) {
        return;
    }

    const int32_t d_start = (nope_start < 0) ? 0 : nope_start;
    const int32_t d_end = (nope_end > head_dim) ? head_dim : nope_end;
    const int32_t slice_dim = d_end - d_start;
    if (slice_dim <= 0) {
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t bdim = static_cast<int32_t>(blockDim.x);
    const int64_t block_idx = static_cast<int64_t>(blockIdx.x);
    const int64_t n_blocks = (n_tokens + static_cast<int64_t>(bdim) - 1) / static_cast<int64_t>(bdim);
    if (block_idx >= n_blocks) {
        return;
    }

    // Cache query slice [n_q_heads, slice_dim] + weights in shared memory when it fits
    // (Qwen4 default: 4 heads x 64 NoPE or 128 full = 1-2 KiB, well within 4 KiB).
    __shared__ float smem_q[8 * 128];
    __shared__ float smem_w[8];
    __shared__ float smem_max[8];
    __shared__ int64_t smem_arg[8];

    const bool use_smem_q = (n_q_heads <= 8) && (slice_dim <= 128);
    const int64_t q_layer_base =
        static_cast<int64_t>(layer) * static_cast<int64_t>(n_q_heads) * static_cast<int64_t>(head_dim);
    const int64_t w_layer_base = static_cast<int64_t>(layer) * static_cast<int64_t>(n_q_heads);

    if (use_smem_q) {
        const int32_t total_q_elems = n_q_heads * slice_dim;
        for (int32_t idx = tid; idx < total_q_elems; idx += bdim) {
            const int32_t h = idx / slice_dim;
            const int32_t d_rel = idx - h * slice_dim;
            smem_q[idx] = q_fp32[q_layer_base + static_cast<int64_t>(h) * static_cast<int64_t>(head_dim)
                                 + static_cast<int64_t>(d_start + d_rel)];
        }
        if (tid < n_q_heads) {
            smem_w[tid] = (q_weights != nullptr) ? q_weights[w_layer_base + tid] : 1.0f;
        }
        __syncthreads();
    }

    const int64_t pos = block_idx * static_cast<int64_t>(bdim) + static_cast<int64_t>(tid);
    float score = -INFINITY;
    int64_t arg_pos = -1;

    if (pos < n_tokens) {
        arg_pos = pos;
        const bool is_global_bos = (sink_exempt_tokens > 0) && (pos < static_cast<int64_t>(sink_exempt_tokens));
        const bool is_local_tail =
            (local_exempt_tokens > 0) && (pos >= (n_tokens - static_cast<int64_t>(local_exempt_tokens)));
        const bool is_cold_brick_sink =
            (brick_tokens > 0) && (sink_exempt_tokens > 0) && !is_global_bos && !is_local_tail
            && ((pos % brick_tokens) < static_cast<int64_t>(sink_exempt_tokens));

        if (!is_cold_brick_sink) {
            const int64_t p_sz = (page_size > 0) ? static_cast<int64_t>(page_size) : 64;
            const int64_t n_pages = (n_tokens + p_sz - 1) / p_sz;
            const float descale = (k_descale != nullptr)
                ? k_descale[static_cast<int64_t>(layer) * n_pages + (pos / p_sz)]
                : 1.0f;

            const int64_t k_row_offset =
                (static_cast<int64_t>(layer) * n_tokens + pos) * static_cast<int64_t>(head_dim)
                + static_cast<int64_t>(d_start);
            const uint8_t* k_row = k_fp8 + k_row_offset;

            if (use_smem_q && n_q_heads == 4) {
                // Fast path for Qwen4 4-head Lightning Indexer (4 register accumulators, 0 spills).
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                float acc2 = 0.0f;
                float acc3 = 0.0f;
                const float* q0 = smem_q;
                const float* q1 = smem_q + slice_dim;
                const float* q2 = smem_q + 2 * slice_dim;
                const float* q3 = smem_q + 3 * slice_dim;
                for (int32_t d = 0; d < slice_dim; ++d) {
                    const float kv = __half2float(
                        __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(k_row[d]), __NV_E4M3)
                    );
                    acc0 = fmaf(q0[d], kv, acc0);
                    acc1 = fmaf(q1[d], kv, acc1);
                    acc2 = fmaf(q2[d], kv, acc2);
                    acc3 = fmaf(q3[d], kv, acc3);
                }
                float total = 0.0f;
                total = fmaf(smem_w[0], fmaxf(acc0 * descale, 0.0f), total);
                total = fmaf(smem_w[1], fmaxf(acc1 * descale, 0.0f), total);
                total = fmaf(smem_w[2], fmaxf(acc2 * descale, 0.0f), total);
                total = fmaf(smem_w[3], fmaxf(acc3 * descale, 0.0f), total);
                score = total;
            } else {
                float total = 0.0f;
                for (int32_t h = 0; h < n_q_heads; ++h) {
                    float acc = 0.0f;
                    const float w_h = use_smem_q
                        ? smem_w[h]
                        : ((q_weights != nullptr) ? q_weights[w_layer_base + h] : 1.0f);
                    if (use_smem_q) {
                        const float* qh = smem_q + h * slice_dim;
                        for (int32_t d = 0; d < slice_dim; ++d) {
                            const float kv = __half2float(
                                __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(k_row[d]), __NV_E4M3)
                            );
                            acc = fmaf(qh[d], kv, acc);
                        }
                    } else {
                        const float* qh = q_fp32 + q_layer_base
                            + static_cast<int64_t>(h) * static_cast<int64_t>(head_dim)
                            + static_cast<int64_t>(d_start);
                        for (int32_t d = 0; d < slice_dim; ++d) {
                            const float kv = __half2float(
                                __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(k_row[d]), __NV_E4M3)
                            );
                            acc = fmaf(qh[d], kv, acc);
                        }
                    }
                    total = fmaf(w_h, fmaxf(acc * descale, 0.0f), total);
                }
                score = total;
            }
        }

        if (scores_out != nullptr) {
            scores_out[static_cast<int64_t>(layer) * n_tokens + pos] = score;
        }
    }

    // Warp-level argmax reduction (prefer lower position on exact score ties).
    float w_max = score;
    int64_t w_arg = arg_pos;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float o_val = __shfl_down_sync(0xFFFFFFFFu, w_max, offset);
        const int64_t o_arg = __shfl_down_sync(0xFFFFFFFFu, w_arg, offset);
        if (o_val > w_max || (o_val == w_max && o_arg >= 0 && (w_arg < 0 || o_arg < w_arg))) {
            w_max = o_val;
            w_arg = o_arg;
        }
    }

    const int32_t warp_id = tid >> 5;
    const int32_t lane_id = tid & 31;
    const int32_t n_warps = (bdim + 31) >> 5;
    if (lane_id == 0 && warp_id < 8) {
        smem_max[warp_id] = w_max;
        smem_arg[warp_id] = w_arg;
    }
    __syncthreads();

    if (tid == 0) {
        float b_max = smem_max[0];
        int64_t b_arg = smem_arg[0];
        for (int32_t w = 1; w < n_warps && w < 8; ++w) {
            const float o_val = smem_max[w];
            const int64_t o_arg = smem_arg[w];
            if (o_val > b_max || (o_val == b_max && o_arg >= 0 && (b_arg < 0 || o_arg < b_arg))) {
                b_max = o_val;
                b_arg = o_arg;
            }
        }
        const int64_t out_idx = static_cast<int64_t>(layer) * n_blocks + block_idx;
        if (block_max_out != nullptr) {
            block_max_out[out_idx] = b_max;
        }
        if (block_argmax_out != nullptr) {
            block_argmax_out[out_idx] = b_arg;
        }
    }
}

// ============================================================================
// Kernel 15: lightning_virtual_mrope_scatter
// ============================================================================
//
// Fused top-K virtual MRoPE scatter (arm3 / A11b-v2):
//   Assigns clean brick-scoped virtual MRoPE positions (including `brick_gap` between
//   distinct source bricks, precomputed in `dst_virtual_pos`) to top-K selected pages
//   in VRAM WITHOUT mutating the archived cold bank (`src_plane_ptrs` is strictly const).
//
//   For each selected page `p`:
//     delta_pos = dst_virtual_pos[p] - src_orig_pos[p]
//   Warp 0 rotates rotary dims `[0..rotary_dim)` on FP8 E4M3FN (scale-commuting);
//   Warp 1 copies NoPE dims `[rotary_dim..head_dim)` verbatim via vectorized `uint4`.
//
// Grid  : dim3(n_selected_pages * page_tokens * n_kv_heads, n_planes)
// Block : dim3(64)
//
extern "C" __global__ void lightning_virtual_mrope_scatter(
    const uint64_t* __restrict__ src_plane_ptrs,
    const uint64_t* __restrict__ dst_plane_ptrs,
    const uint32_t* __restrict__ src_pages,
    const uint32_t* __restrict__ dst_pages,
    const int64_t* __restrict__ src_orig_pos,
    const int64_t* __restrict__ dst_virtual_pos,
    int32_t n_planes,
    int32_t n_selected_pages,
    uint64_t src_unit_bytes,
    uint64_t dst_unit_bytes,
    int32_t page_tokens,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    float rope_theta
) {
    const int32_t plane_idx = static_cast<int32_t>(blockIdx.y);
    if (plane_idx >= n_planes || n_selected_pages <= 0) {
        return;
    }
    const int64_t rows_per_page = static_cast<int64_t>(page_tokens) * static_cast<int64_t>(n_kv_heads);
    const int64_t total_rows = static_cast<int64_t>(n_selected_pages) * rows_per_page;
    const int64_t row_in_plane = static_cast<int64_t>(blockIdx.x);
    if (row_in_plane >= total_rows) {
        return;
    }

    const int32_t sel_idx = static_cast<int32_t>(row_in_plane / rows_per_page);
    const int32_t row_in_page = static_cast<int32_t>(row_in_plane % rows_per_page);

    const uint64_t row_offset = static_cast<uint64_t>(row_in_page) * static_cast<uint64_t>(head_dim);
    const uint64_t src_addr =
        src_plane_ptrs[plane_idx] + static_cast<uint64_t>(src_pages[sel_idx]) * src_unit_bytes + row_offset;
    const uint64_t dst_addr =
        dst_plane_ptrs[plane_idx] + static_cast<uint64_t>(dst_pages[sel_idx]) * dst_unit_bytes + row_offset;

    const int64_t dpos = dst_virtual_pos[sel_idx] - src_orig_pos[sel_idx];
    if (src_addr == dst_addr && dpos == 0) {
        return;
    }

    const uint8_t* src_row = reinterpret_cast<const uint8_t*>(src_addr);
    uint8_t* dst_row = reinterpret_cast<uint8_t*>(dst_addr);
    const int tid = static_cast<int>(threadIdx.x);

    if (dpos == 0) {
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

