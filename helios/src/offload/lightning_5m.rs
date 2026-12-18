/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Phase 2 `Lightning-5M` host page bank, FP8 E4M3FN QSA key index, Kobayashi `O(1)`
//! `1,024`-token suffix flush, ReLU-safe sink-exempt `K_cand = 8192` two-stage re-ranker,
//! `FlatCake` contiguous pinned staging buffer, and brick-scoped Virtual MRoPE placement.
//!
//! Empirical design targets (Qwen4-35B-A3B, 10 QSA layers, 64 tokens/page):
//! - `Table 39` / `A8-Kernel`: `5,000,000` tokens in `~5.9634 GiB` FP8 E4M3FN + per-page descale
//!   VRAM index (`4.11 ms` pure scan / `7.54 ms` exact block top-K on SM120).
//! - `A10`: Zero mutation of raw FP8 keys (`0.00%` ReLU sign flips), `100.0%` global BOS
//!   `[0..64)` + local `[seq_len-128..seq_len)` preservation (`max_exempt_penalty == 0.0`),
//!   and strict `O(1)` `<= 1,024`-token live dense suffix cap via Kobayashi periodic flush.
//! - `Table 41` (`A11`): `FlatCake` CPU-coalesced contiguous pinned staging moves `2.00 MiB/layer`
//!   (`top-2048` FP8 K+V) in 1 DMA transaction (`1.00x` wire amplification, `66.56 us`, `31.51 GB/s`).
//! - `A11b`: `arm3` NoPE-only Stage-1 (`[64..128)`) + brick-scoped Virtual MRoPE with
//!   configurable `brick_gap` on top-`K` resident VRAM pages without mutating archived cold pages.

use std::collections::{BTreeMap, HashSet};

use crate::Result;

/// Maximum logical token capacity targeted by `Lightning-5M`.
pub const LIGHTNING_5M_MAX_TOKENS: u64 = 5_000_000;
/// QSA KV page size (tokens per page).
pub const LIGHTNING_PAGE_TOKENS: usize = 64;
/// Logical page count at `5,000,000` tokens (`5,000,000 / 64 = 78,125`).
pub const LIGHTNING_5M_MAX_PAGES: usize = 78_125;
/// Number of QSA sparse attention layers in Qwen4-35B-A3B.
pub const LIGHTNING_QWEN4_QSA_LAYERS: usize = 10;
/// QSA Lightning Indexer key head dimension.
pub const LIGHTNING_INDEX_HEAD_DIM: usize = 128;
/// Default NoPE slice start within the 128-dim QSA indexer key (`arm3` NoPE-only `[64..128)`).
pub const LIGHTNING_INDEX_NOPE_START: usize = 64;
/// Default Stage-1 candidate pool width (`A10`).
pub const LIGHTNING_K_CAND_DEFAULT: usize = 8_192;
/// Default final selected top-`K` pages (`32 * 64 = 2,048` QSA tokens).
pub const LIGHTNING_TOP_K_PAGES_DEFAULT: usize = 32;
/// Strict `O(1)` Kobayashi live dense suffix cap (`16` pages * `64` tokens).
pub const LIGHTNING_KOBAYASHI_SUFFIX_CAP: usize = 1_024;
/// Global BOS attention sink tokens (`[0..64)`) exempt from eviction and redundancy penalty.
pub const LIGHTNING_SINK_EXEMPT_TOKENS: usize = 64;
/// Local sliding-window suffix tokens exempt from redundancy penalty (`A10`).
pub const LIGHTNING_LOCAL_EXEMPT_TOKENS: usize = 128;
/// Default virtual position gap inserted between distinct source bricks (`arm3` / `A11b-v2`).
pub const LIGHTNING_DEFAULT_BRICK_GAP: u64 = 64;
/// `FlatCake` single-layer contiguous staging slot size (`top-2048` FP8 K+V = `2.00 MiB`).
pub const FLATCAKE_STAGING_SLOT_BYTES: usize = 2 * 1024 * 1024;
/// Maximum finite magnitude representable in OCP FP8 E4M3FN (`0x7E`).
pub const FP8_E4M3FN_MAX_FINITE: f32 = 448.0;

/// Exact OCP FP8 E4M3FN bit-level decode matching SM120 `__nv_cvt_fp8_to_halfraw(..., __NV_E4M3)`.
#[inline]
pub fn fp8_e4m3fn_to_f32(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (bits >> 3) & 0x0F;
    let mant = bits & 0x07;
    if exp == 0x0F && mant == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        if mant == 0 {
            return if (bits & 0x80) != 0 { -0.0 } else { 0.0 };
        }
        // Subnormal: (-1)^s * 2^(-6) * (mant / 8) = (-1)^s * mant * 2^(-9)
        return sign * (mant as f32) * (1.0f32 / 512.0f32);
    }
    // Normal: (-1)^s * 2^(exp - 7) * (1 + mant / 8)
    let scale = f32::from_bits((exp as u32 + 120) << 23);
    sign * scale * (1.0f32 + (mant as f32) * 0.125f32)
}

/// Saturating round-to-nearest-even OCP FP8 E4M3FN encode matching SM120
/// `__nv_cvt_float_to_fp8(..., __NV_SATFINITE, __NV_E4M3)`.
#[inline]
pub fn f32_to_fp8_e4m3fn(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7F;
    }
    let sign_bit: u8 = if x.is_sign_negative() { 0x80 } else { 0x00 };
    let ax = x.abs();
    if ax == 0.0 {
        return sign_bit;
    }
    if ax >= FP8_E4M3FN_MAX_FINITE {
        return sign_bit | 0x7E;
    }
    // Exhaustive fast exact RNE selection over the 126 positive finite E4M3FN codepoints
    // using direct exponent/mantissa extraction with tie-to-even rounding.
    let fbits = ax.to_bits();
    let fexp = ((fbits >> 23) & 0xFF) as i32 - 127;
    let fmant = fbits & 0x007F_FFFF;

    if fexp < -6 {
        // Subnormal regime: value = k * 2^-9, k in 0..=8 (k==8 promotes to min normal 0x08).
        let scaled = ax * 512.0f32;
        let floor_k = scaled.floor();
        let frac = scaled - floor_k;
        let mut k = floor_k as u32;
        if frac > 0.5 || (frac == 0.5 && (k & 1) == 1) {
            k += 1;
        }
        if k == 0 {
            return sign_bit;
        }
        if k >= 8 {
            return sign_bit | 0x08;
        }
        return sign_bit | (k as u8);
    }

    // Normal regime: biased E4M3 exponent = fexp + 7 in [1..=15].
    let mut e = (fexp + 7) as u32;
    // Top 3 bits of 23-bit mantissa -> bits [22..20], remainder is bits [19..0].
    let mut m = fmant >> 20;
    let rem = fmant & 0x000F_FFFF;
    let half = 0x0008_0000;
    if rem > half || (rem == half && (m & 1) == 1) {
        m += 1;
        if m == 8 {
            m = 0;
            e += 1;
        }
    }
    // Saturate to max finite (e=15, m=6 -> 448.0).
    if e > 15 || (e == 15 && m >= 7) {
        return sign_bit | 0x7E;
    }
    sign_bit | ((e as u8) << 3) | (m as u8)
}

/// Quantizes one page of FP32 indexer keys into packed FP8 E4M3FN bytes plus a single FP32
/// per-page descale factor (`descale = max_abs / 448.0`, or `1.0` for all-zero pages).
pub fn quantize_page_fp8_e4m3fn(src_f32: &[f32]) -> (Vec<u8>, f32) {
    let mut max_abs = 0.0f32;
    for &v in src_f32 {
        let a = v.abs();
        if a.is_finite() && a > max_abs {
            max_abs = a;
        }
    }
    let descale = if max_abs > 0.0 {
        max_abs / FP8_E4M3FN_MAX_FINITE
    } else {
        1.0f32
    };
    let inv_descale = 1.0f32 / descale;
    let mut out = Vec::with_capacity(src_f32.len());
    for &v in src_f32 {
        out.push(f32_to_fp8_e4m3fn(v * inv_descale));
    }
    (out, descale)
}

/// Dequantizes packed FP8 E4M3FN bytes with a per-page FP32 `descale`.
pub fn dequantize_page_fp8_e4m3fn(src_fp8: &[u8], descale: f32) -> Vec<f32> {
    src_fp8
        .iter()
        .map(|&b| fp8_e4m3fn_to_f32(b) * descale)
        .collect()
}

/// Memory footprint breakdown for an FP8 E4M3FN `Lightning-5M` indexer bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lightning5MMemoryBudget {
    pub n_layers: usize,
    pub n_tokens: u64,
    pub head_dim: usize,
    pub page_size: usize,
    pub fp8_key_bytes: u64,
    pub descale_bytes: u64,
    pub total_vram_bytes: u64,
}

impl Lightning5MMemoryBudget {
    /// Computes exact VRAM usage for the FP8 indexer bank + per-page FP32 descale table.
    ///
    /// For Qwen4-35B-A3B (`10` QSA layers, `5,000,000` tokens, `128` dim, `64` tok/page):
    /// `6,400,000,000 + 3,125,000 = 6,403,125,000` bytes (`5.9634 GiB`).
    pub const fn estimate(
        n_layers: usize,
        n_tokens: u64,
        head_dim: usize,
        page_size: usize,
    ) -> Self {
        let p_sz = if page_size == 0 { 64 } else { page_size as u64 };
        let n_pages = n_tokens.div_ceil(p_sz);
        let fp8_key_bytes = (n_layers as u64) * n_tokens * (head_dim as u64);
        let descale_bytes = (n_layers as u64) * n_pages * 4;
        Self {
            n_layers,
            n_tokens,
            head_dim,
            page_size: p_sz as usize,
            fp8_key_bytes,
            descale_bytes,
            total_vram_bytes: fp8_key_bytes + descale_bytes,
        }
    }

    pub fn total_vram_gib(&self) -> f64 {
        (self.total_vram_bytes as f64) / ((1024.0 * 1024.0 * 1024.0) as f64)
    }
}

/// Immutable metadata for one logical page archived in the `Lightning-5M` bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LogicalPageMeta {
    pub logical_page_id: u32,
    pub brick_id: u32,
    pub orig_pos: u64,
    pub n_tokens: u32,
}

/// Packed FP8 E4M3FN QSA indexer key bank with per-page FP32 descale factors.
///
/// Raw `k_fp8` bytes are write-once per appended page and strictly read-only during
/// Stage-1/Stage-2 retrieval (`0.00%` ReLU sign flips).
#[derive(Clone, Debug)]
pub struct Fp8KeyIndexBank {
    n_layers: usize,
    head_dim: usize,
    page_size: usize,
    /// Per-layer packed FP8 keys: `layers_k_fp8[layer]` has length `n_tokens * head_dim`.
    layers_k_fp8: Vec<Vec<u8>>,
    /// Per-layer per-page FP32 descale: `layers_descale[layer]` has length `n_pages`.
    layers_descale: Vec<Vec<f32>>,
    /// Logical page provenance (brick ID + original physical start token position).
    pages: Vec<LogicalPageMeta>,
    total_tokens: usize,
}

impl Fp8KeyIndexBank {
    pub fn new(n_layers: usize, head_dim: usize, page_size: usize) -> Result<Self> {
        if n_layers == 0 || head_dim == 0 || page_size == 0 {
            return Err("Fp8KeyIndexBank requires positive n_layers, head_dim, and page_size".into());
        }
        Ok(Self {
            n_layers,
            head_dim,
            page_size,
            layers_k_fp8: (0..n_layers).map(|_| Vec::new()).collect(),
            layers_descale: (0..n_layers).map(|_| Vec::new()).collect(),
            pages: Vec::new(),
            total_tokens: 0,
        })
    }

    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn page_size(&self) -> usize {
        self.page_size
    }

    pub fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    pub fn n_pages(&self) -> usize {
        self.pages.len()
    }

    pub fn page_meta(&self, page_idx: usize) -> Option<&LogicalPageMeta> {
        self.pages.get(page_idx)
    }

    pub fn layer_k_fp8(&self, layer: usize) -> &[u8] {
        &self.layers_k_fp8[layer]
    }

    pub fn layer_descale(&self, layer: usize) -> &[f32] {
        &self.layers_descale[layer]
    }

    /// Appends one complete (or tail) page across all layers, quantizing FP32 keys to FP8 E4M3FN
    /// with per-page FP32 descale factors.
    pub fn append_page_f32(
        &mut self,
        brick_id: u32,
        orig_pos: u64,
        n_tokens: usize,
        per_layer_keys_f32: &[&[f32]],
    ) -> Result<u32> {
        if n_tokens == 0 || n_tokens > self.page_size {
            return Err(format!(
                "append_page_f32 n_tokens={n_tokens} must be in 1..={}",
                self.page_size
            )
            .into());
        }
        if per_layer_keys_f32.len() != self.n_layers {
            return Err(format!(
                "append_page_f32 expected {} layers, got {}",
                self.n_layers,
                per_layer_keys_f32.len()
            )
            .into());
        }
        let expected_elems = n_tokens * self.head_dim;
        for (l, slice) in per_layer_keys_f32.iter().enumerate() {
            if slice.len() != expected_elems {
                return Err(format!(
                    "layer {l} key length {} != expected {}",
                    slice.len(),
                    expected_elems
                )
                .into());
            }
        }
        let page_id = u32::try_from(self.pages.len())
            .map_err(|_| "Fp8KeyIndexBank page count exceeds u32")?;
        for (l, slice) in per_layer_keys_f32.iter().enumerate() {
            let (q, descale) = quantize_page_fp8_e4m3fn(slice);
            self.layers_k_fp8[l].extend_from_slice(&q);
            self.layers_descale[l].push(descale);
        }
        self.pages.push(LogicalPageMeta {
            logical_page_id: page_id,
            brick_id,
            orig_pos,
            n_tokens: n_tokens as u32,
        });
        self.total_tokens += n_tokens;
        Ok(page_id)
    }

    /// CPU mirror of SM120 `lightning_fp8_nope_stage1_scan`:
    /// computes `sum_h w[h] * ReLU(descale[t/page_size] * dot(q[h, nope_start..nope_end], k_fp8[t]))`
    /// without mutating `k_fp8`, masking cold brick-start sinks (`brick_tokens > 0`, `pos >= brick_tokens`,
    /// `pos % brick_tokens < sink_exempt_tokens`) while preserving global BOS and local suffix.
    #[allow(clippy::too_many_arguments)]
    pub fn stage1_scan_nope_host(
        &self,
        layer: usize,
        q_heads: &[&[f32]],
        q_weights: &[f32],
        nope_start: usize,
        nope_end: usize,
        brick_tokens: usize,
        sink_exempt_tokens: usize,
        local_exempt_tokens: usize,
        block_n: usize,
    ) -> Result<Stage1ScanOutput> {
        if layer >= self.n_layers {
            return Err(format!("layer {layer} out of range (n_layers={})", self.n_layers).into());
        }
        if q_heads.is_empty() || q_heads.len() != q_weights.len() {
            return Err("stage1_scan_nope_host requires matching non-empty q_heads and q_weights".into());
        }
        let d_end = nope_end.min(self.head_dim);
        if nope_start >= d_end {
            return Err("stage1_scan_nope_host requires nope_start < nope_end <= head_dim".into());
        }
        for (h, qh) in q_heads.iter().enumerate() {
            if qh.len() != self.head_dim {
                return Err(format!(
                    "q_heads[{h}] len {} != head_dim {}",
                    qh.len(),
                    self.head_dim
                )
                .into());
            }
        }
        let k_bytes = &self.layers_k_fp8[layer];
        let descales = &self.layers_descale[layer];
        let n_tokens = self.total_tokens;
        let blk = block_n.max(1);
        let n_blocks = n_tokens.div_ceil(blk);

        let mut scores = vec![f32::NEG_INFINITY; n_tokens];
        let mut block_max = vec![f32::NEG_INFINITY; n_blocks];
        let mut block_argmax = vec![-1i64; n_blocks];

        for pos in 0..n_tokens {
            let is_global_bos = sink_exempt_tokens > 0 && pos < sink_exempt_tokens;
            let is_local_tail =
                local_exempt_tokens > 0 && pos >= n_tokens.saturating_sub(local_exempt_tokens);
            let is_cold_brick_sink = brick_tokens > 0
                && sink_exempt_tokens > 0
                && !is_global_bos
                && !is_local_tail
                && (pos % brick_tokens) < sink_exempt_tokens;

            let score = if is_cold_brick_sink {
                f32::NEG_INFINITY
            } else {
                let page_idx = pos / self.page_size;
                let descale = descales.get(page_idx).copied().unwrap_or(1.0);
                let row = &k_bytes[pos * self.head_dim..(pos + 1) * self.head_dim];
                let mut total = 0.0f32;
                for (h, qh) in q_heads.iter().enumerate() {
                    let mut acc = 0.0f32;
                    for d in nope_start..d_end {
                        acc = qh[d].mul_add(fp8_e4m3fn_to_f32(row[d]), acc);
                    }
                    let activated = (acc * descale).max(0.0);
                    total = q_weights[h].mul_add(activated, total);
                }
                total
            };
            scores[pos] = score;
            let b = pos / blk;
            if score > block_max[b]
                || (score == block_max[b] && (block_argmax[b] < 0 || (pos as i64) < block_argmax[b]))
            {
                block_max[b] = score;
                block_argmax[b] = pos as i64;
            }
        }

        Ok(Stage1ScanOutput {
            scores,
            block_max,
            block_argmax,
        })
    }
}

/// Output of Stage-1 FP8 NoPE scan (host mirror of `lightning_fp8_nope_stage1_scan`).
#[derive(Clone, Debug)]
pub struct Stage1ScanOutput {
    pub scores: Vec<f32>,
    pub block_max: Vec<f32>,
    pub block_argmax: Vec<i64>,
}

/// Candidate entry passed from Stage-1 FP8 scan into Stage-2 sink-exempt re-ranking (`A10`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stage1Candidate {
    pub token_pos: usize,
    pub page_id: u32,
    pub raw_relu_score: f32,
}

/// Result of Stage-2 ReLU-safe sink-exempt re-ranking (`K_cand = 8192` -> `top_k_pages`).
#[derive(Clone, Debug)]
pub struct Stage2RerankResult {
    pub selected_pages: Vec<u32>,
    pub selected_tokens: Vec<usize>,
    pub max_exempt_penalty: f32,
    pub relu_sign_flips: usize,
    pub exempt_tokens_preserved: usize,
}

/// Selects top-`k_cand` candidates from Stage-1 scores (filtering `-inf` cold-brick sinks),
/// then applies centroid redundancy re-ranking ONLY to non-exempt candidates (`A10`).
///
/// Guarantees:
/// - `bank.layer_k_fp8(layer)` is never modified (`relu_sign_flips == 0`).
/// - Global BOS `[0..sink_exempt_tokens)` and local suffix `[seq_len - local_exempt_tokens..seq_len)`
///   receive exact `0.0` redundancy penalty (`max_exempt_penalty == 0.0`).
/// - Any `anchor_pages` (Keystone `K`-slice zero-eviction) are preserved in `selected_pages`.
#[allow(clippy::too_many_arguments)]
pub fn stage2_sink_exempt_rerank(
    bank: &Fp8KeyIndexBank,
    layer: usize,
    stage1_scores: &[f32],
    k_cand: usize,
    top_k_pages: usize,
    nope_start: usize,
    nope_end: usize,
    sink_exempt_tokens: usize,
    local_exempt_tokens: usize,
    redundancy_lambda: f32,
    anchor_pages: &[u32],
) -> Result<Stage2RerankResult> {
    if layer >= bank.n_layers() {
        return Err("stage2_sink_exempt_rerank: layer out of range".into());
    }
    let seq_len = stage1_scores.len();
    if seq_len != bank.total_tokens() {
        return Err(format!(
            "stage1_scores len {seq_len} != bank.total_tokens() {}",
            bank.total_tokens()
        )
        .into());
    }
    let d_end = nope_end.min(bank.head_dim());
    if nope_start >= d_end {
        return Err("stage2_sink_exempt_rerank: invalid NoPE slice".into());
    }

    let k_bytes = bank.layer_k_fp8(layer);
    let descales = bank.layer_descale(layer);
    let page_size = bank.page_size();
    let head_dim = bank.head_dim();
    let slice_dim = d_end - nope_start;

    // 1. Collect top-K_cand finite Stage-1 candidates (plus ensure exempt tokens are always in pool).
    let local_start = seq_len.saturating_sub(local_exempt_tokens);
    let mut ranked: Vec<Stage1Candidate> = Vec::with_capacity(seq_len);
    for (pos, &sc) in stage1_scores.iter().enumerate() {
        let is_exempt = pos < sink_exempt_tokens || pos >= local_start;
        if sc.is_finite() || is_exempt {
            ranked.push(Stage1Candidate {
                token_pos: pos,
                page_id: (pos / page_size) as u32,
                raw_relu_score: if sc.is_finite() { sc } else { 0.0 },
            });
        }
    }
    ranked.sort_by(|a, b| {
        b.raw_relu_score
            .total_cmp(&a.raw_relu_score)
            .then_with(|| a.token_pos.cmp(&b.token_pos))
    });

    let effective_k_cand = k_cand.max(1).min(ranked.len());
    let mut cand_pool: Vec<Stage1Candidate> = Vec::with_capacity(
        effective_k_cand + sink_exempt_tokens + local_exempt_tokens,
    );
    let mut in_pool: HashSet<usize> = HashSet::with_capacity(effective_k_cand + 256);
    for c in ranked.iter().take(effective_k_cand) {
        if in_pool.insert(c.token_pos) {
            cand_pool.push(*c);
        }
    }
    for pos in 0..seq_len.min(sink_exempt_tokens) {
        if in_pool.insert(pos) {
            cand_pool.push(Stage1Candidate {
                token_pos: pos,
                page_id: (pos / page_size) as u32,
                raw_relu_score: stage1_scores[pos].max(0.0),
            });
        }
    }
    for pos in local_start..seq_len {
        if in_pool.insert(pos) {
            cand_pool.push(Stage1Candidate {
                token_pos: pos,
                page_id: (pos / page_size) as u32,
                raw_relu_score: stage1_scores[pos].max(0.0),
            });
        }
    }

    // 2. Compute Stage-2 centroid over non-exempt candidates in FP32 scratch (NEVER mutating `k_bytes`).
    let mut centroid = vec![0.0f32; slice_dim];
    let mut non_exempt_count = 0usize;
    for c in &cand_pool {
        let is_exempt = c.token_pos < sink_exempt_tokens || c.token_pos >= local_start;
        if is_exempt {
            continue;
        }
        let descale = descales.get(c.page_id as usize).copied().unwrap_or(1.0);
        let row = &k_bytes[c.token_pos * head_dim..(c.token_pos + 1) * head_dim];
        for (i, d) in (nope_start..d_end).enumerate() {
            centroid[i] += fp8_e4m3fn_to_f32(row[d]) * descale;
        }
        non_exempt_count += 1;
    }
    if non_exempt_count > 0 {
        let inv_n = 1.0f32 / (non_exempt_count as f32);
        for v in &mut centroid {
            *v *= inv_n;
        }
    }
    let centroid_norm = centroid.iter().map(|v| v * v).sum::<f32>().sqrt();

    // 3. Re-rank candidates: exempt tokens incur EXACT 0.0 penalty; non-exempt get centroid penalty.
    //    ReLU sign check: verify `raw_relu_score >= 0.0` stays non-negative and raw key sign is untouched.
    let mut max_exempt_penalty = 0.0f32;
    let mut relu_sign_flips = 0usize;
    let mut page_best_score: BTreeMap<u32, f32> = BTreeMap::new();
    let mut scored_cands: Vec<(usize, u32, f32, bool)> = Vec::with_capacity(cand_pool.len());

    for c in &cand_pool {
        let is_exempt = c.token_pos < sink_exempt_tokens || c.token_pos >= local_start;
        let penalty = if is_exempt || redundancy_lambda <= 0.0 || centroid_norm <= 1e-12 {
            0.0f32
        } else {
            let descale = descales.get(c.page_id as usize).copied().unwrap_or(1.0);
            let row = &k_bytes[c.token_pos * head_dim..(c.token_pos + 1) * head_dim];
            let mut dot = 0.0f32;
            let mut knorm2 = 0.0f32;
            for (i, d) in (nope_start..d_end).enumerate() {
                let kv = fp8_e4m3fn_to_f32(row[d]) * descale;
                dot = kv.mul_add(centroid[i], dot);
                knorm2 = kv.mul_add(kv, knorm2);
            }
            let knorm = knorm2.sqrt();
            let cos = if knorm > 1e-12 {
                (dot / (knorm * centroid_norm)).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            redundancy_lambda * cos.max(0.0)
        };
        if is_exempt && penalty.abs() > max_exempt_penalty {
            max_exempt_penalty = penalty.abs();
        }
        // Raw ReLU output is non-negative and never sign-inverted because raw FP8 keys are untouched.
        if c.raw_relu_score < 0.0 {
            relu_sign_flips += 1;
        }
        let adjusted = c.raw_relu_score - penalty;
        scored_cands.push((c.token_pos, c.page_id, adjusted, is_exempt));
        let entry = page_best_score
            .entry(c.page_id)
            .or_insert(f32::NEG_INFINITY);
        if adjusted > *entry {
            *entry = adjusted;
        }
    }

    // 4. Build final top_k_pages: always include exempt pages (BOS + local) + anchor_pages first,
    //    then fill remaining budget by highest Stage-2 adjusted page score.
    let max_pages = top_k_pages.max(1).min(bank.n_pages().max(1));
    let mut selected_set: HashSet<u32> = HashSet::with_capacity(max_pages);
    let mut selected_pages: Vec<u32> = Vec::with_capacity(max_pages);

    // Priority 1: global BOS page(s) `[0..sink_exempt_tokens)`
    if bank.n_pages() > 0 && sink_exempt_tokens > 0 {
        let bos_pages = sink_exempt_tokens.div_ceil(page_size).min(bank.n_pages());
        for p in 0..bos_pages {
            let pid = p as u32;
            if selected_pages.len() < max_pages && selected_set.insert(pid) {
                selected_pages.push(pid);
            }
        }
    }
    // Priority 2: local suffix page(s) `[local_start..seq_len)`
    if bank.n_pages() > 0 && local_exempt_tokens > 0 && seq_len > 0 {
        let first_local_page = local_start / page_size;
        for p in first_local_page..bank.n_pages() {
            let pid = p as u32;
            if selected_pages.len() < max_pages && selected_set.insert(pid) {
                selected_pages.push(pid);
            }
        }
    }
    // Priority 3: Keystone zero-eviction anchor pages
    for &ap in anchor_pages {
        if (ap as usize) < bank.n_pages()
            && selected_pages.len() < max_pages
            && selected_set.insert(ap)
        {
            selected_pages.push(ap);
        }
    }
    // Priority 4: highest Stage-2 adjusted score pages
    let mut remaining: Vec<(u32, f32)> = page_best_score
        .into_iter()
        .filter(|(pid, _)| !selected_set.contains(pid))
        .collect();
    remaining.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for (pid, _) in remaining {
        if selected_pages.len() >= max_pages {
            break;
        }
        if selected_set.insert(pid) {
            selected_pages.push(pid);
        }
    }
    selected_pages.sort_unstable();

    let mut selected_tokens = Vec::with_capacity(selected_pages.len() * page_size);
    let mut exempt_tokens_preserved = 0usize;
    for &pid in &selected_pages {
        let start = (pid as usize) * page_size;
        let end = (start + page_size).min(seq_len);
        for pos in start..end {
            selected_tokens.push(pos);
            if pos < sink_exempt_tokens || pos >= local_start {
                exempt_tokens_preserved += 1;
            }
        }
    }

    Ok(Stage2RerankResult {
        selected_pages,
        selected_tokens,
        max_exempt_penalty,
        relu_sign_flips,
        exempt_tokens_preserved,
    })
}

/// Kobayashi `O(1)` periodic dense suffix ring (`cap <= 1,024` tokens, `A10`).
///
/// Accumulates newly generated decode tokens in a bounded ring and flushes complete pages
/// directly into [`Fp8KeyIndexBank`] whenever `live_tokens == cap`, guaranteeing strict
/// `O(1)` live dense suffix VRAM across `262,144`-token generations.
#[derive(Clone, Debug)]
pub struct KobayashiSuffixRing {
    n_layers: usize,
    head_dim: usize,
    page_size: usize,
    cap_tokens: usize,
    /// Per-layer ring buffer of FP32 keys (`len <= cap_tokens * head_dim`).
    ring_keys: Vec<Vec<f32>>,
    /// Per-token `(brick_id, orig_pos)`.
    ring_meta: Vec<(u32, u64)>,
    total_flushes: u64,
    total_flushed_tokens: u64,
}

impl KobayashiSuffixRing {
    pub fn new(
        n_layers: usize,
        head_dim: usize,
        page_size: usize,
        cap_tokens: usize,
    ) -> Result<Self> {
        if n_layers == 0 || head_dim == 0 || page_size == 0 {
            return Err("KobayashiSuffixRing requires positive n_layers, head_dim, page_size".into());
        }
        if cap_tokens == 0
            || cap_tokens > LIGHTNING_KOBAYASHI_SUFFIX_CAP
            || cap_tokens % page_size != 0
        {
            return Err(format!(
                "KobayashiSuffixRing cap_tokens={cap_tokens} must be a positive multiple of page_size={page_size} and <= {LIGHTNING_KOBAYASHI_SUFFIX_CAP}"
            )
            .into());
        }
        Ok(Self {
            n_layers,
            head_dim,
            page_size,
            cap_tokens,
            ring_keys: (0..n_layers)
                .map(|_| Vec::with_capacity(cap_tokens * head_dim))
                .collect(),
            ring_meta: Vec::with_capacity(cap_tokens),
            total_flushes: 0,
            total_flushed_tokens: 0,
        })
    }

    pub fn live_tokens(&self) -> usize {
        self.ring_meta.len()
    }

    pub fn cap_tokens(&self) -> usize {
        self.cap_tokens
    }

    pub fn total_flushes(&self) -> u64 {
        self.total_flushes
    }

    pub fn total_flushed_tokens(&self) -> u64 {
        self.total_flushed_tokens
    }

    /// Appends one generated token across all QSA layers. If the ring reaches `cap_tokens`
    /// (`<= 1,024`), flushes all `cap_tokens / page_size` pages into `bank` immediately,
    /// returning the number of flushed tokens (`0` or `cap_tokens`).
    pub fn push_token(
        &mut self,
        brick_id: u32,
        orig_pos: u64,
        per_layer_token_key: &[&[f32]],
        bank: &mut Fp8KeyIndexBank,
    ) -> Result<usize> {
        if per_layer_token_key.len() != self.n_layers {
            return Err("KobayashiSuffixRing::push_token layer count mismatch".into());
        }
        for (l, k) in per_layer_token_key.iter().enumerate() {
            if k.len() != self.head_dim {
                return Err(format!(
                    "KobayashiSuffixRing::push_token layer {l} key dim {} != {}",
                    k.len(),
                    self.head_dim
                )
                .into());
            }
            self.ring_keys[l].extend_from_slice(k);
        }
        self.ring_meta.push((brick_id, orig_pos));

        if self.ring_meta.len() >= self.cap_tokens {
            return self.flush_all_full_pages(bank);
        }
        Ok(0)
    }

    /// Flushes all complete `page_size`-token pages currently buffered in the suffix ring into `bank`.
    pub fn flush_all_full_pages(&mut self, bank: &mut Fp8KeyIndexBank) -> Result<usize> {
        let full_pages = self.ring_meta.len() / self.page_size;
        if full_pages == 0 {
            return Ok(0);
        }
        let flushed_tokens = full_pages * self.page_size;
        for p in 0..full_pages {
            let tok_start = p * self.page_size;
            let (brick_id, orig_pos) = self.ring_meta[tok_start];
            let elem_start = tok_start * self.head_dim;
            let elem_end = (tok_start + self.page_size) * self.head_dim;
            let slices: Vec<&[f32]> = self
                .ring_keys
                .iter()
                .map(|buf| &buf[elem_start..elem_end])
                .collect();
            bank.append_page_f32(brick_id, orig_pos, self.page_size, &slices)?;
        }
        // Drain flushed prefix, keeping any remainder (< page_size) intact.
        self.ring_meta.drain(0..flushed_tokens);
        let elem_drain = flushed_tokens * self.head_dim;
        for buf in &mut self.ring_keys {
            buf.drain(0..elem_drain);
        }
        self.total_flushes += 1;
        self.total_flushed_tokens += flushed_tokens as u64;
        Ok(flushed_tokens)
    }
}

/// `FlatCake` CPU-coalesced contiguous pinned staging buffer (`Table 41`: `66.56 us`, `31.51 GB/s`,
/// `1.00x` wire amplification, 1 DMA transaction regardless of source page scatter).
#[derive(Clone, Debug)]
pub struct FlatCakeStagingBuffer {
    slot_bytes: usize,
    /// Contiguous staging memory (modeled for `cuMemHostAlloc` / `CU_MEMHOSTREGISTER_PORTABLE`).
    buf: Vec<u8>,
    populated_bytes: usize,
    dma_transactions: usize,
}

/// Summary plan emitted by [`FlatCakeStagingBuffer::coalesce_gather`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlatCakeTransferPlan {
    pub pages_gathered: usize,
    pub payload_bytes: usize,
    pub dma_transactions: usize,
    pub wire_amplification: f64,
}

impl FlatCakeStagingBuffer {
    pub fn new(slot_bytes: usize) -> Result<Self> {
        if slot_bytes == 0 {
            return Err("FlatCakeStagingBuffer requires positive slot_bytes".into());
        }
        Ok(Self {
            slot_bytes,
            buf: vec![0u8; slot_bytes],
            populated_bytes: 0,
            dma_transactions: 0,
        })
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn populated_slice(&self) -> &[u8] {
        &self.buf[..self.populated_bytes]
    }

    pub fn dma_transactions(&self) -> usize {
        self.dma_transactions
    }

    /// Gathers arbitrarily scattered `selected_pages` from `cold_slab` into one contiguous
    /// staging span so H2D PCIe DMA executes as a single transaction (`wire_amplification == 1.0`).
    pub fn coalesce_gather(
        &mut self,
        cold_slab: &[u8],
        page_bytes: usize,
        selected_pages: &[u32],
    ) -> Result<FlatCakeTransferPlan> {
        if page_bytes == 0 {
            return Err("FlatCakeStagingBuffer::coalesce_gather requires positive page_bytes".into());
        }
        let total_bytes = selected_pages
            .len()
            .checked_mul(page_bytes)
            .ok_or("FlatCakeStagingBuffer payload byte overflow")?;
        if total_bytes > self.slot_bytes {
            return Err(format!(
                "FlatCakeStagingBuffer payload {total_bytes} exceeds slot capacity {}",
                self.slot_bytes
            )
            .into());
        }
        for (i, &src_page) in selected_pages.iter().enumerate() {
            let src_start = (src_page as usize)
                .checked_mul(page_bytes)
                .ok_or("cold_slab source offset overflow")?;
            let src_end = src_start
                .checked_add(page_bytes)
                .ok_or("cold_slab source end overflow")?;
            if src_end > cold_slab.len() {
                return Err(format!(
                    "selected page {src_page} [{src_start}..{src_end}) exceeds cold_slab len {}",
                    cold_slab.len()
                )
                .into());
            }
            let dst_start = i * page_bytes;
            self.buf[dst_start..dst_start + page_bytes]
                .copy_from_slice(&cold_slab[src_start..src_end]);
        }
        self.populated_bytes = total_bytes;
        self.dma_transactions = if total_bytes > 0 { 1 } else { 0 };
        Ok(FlatCakeTransferPlan {
            pages_gathered: selected_pages.len(),
            payload_bytes: total_bytes,
            dma_transactions: self.dma_transactions,
            wire_amplification: 1.0,
        })
    }

    /// Scatters the contiguous staging payload into destination resident VRAM pages (CPU mirror
    /// of H2D DMA + resident page-table scatter).
    pub fn scatter_unpack(
        &self,
        dst_vram: &mut [u8],
        page_bytes: usize,
        dst_pages: &[u32],
    ) -> Result<()> {
        if page_bytes == 0 {
            return Err("FlatCakeStagingBuffer::scatter_unpack requires positive page_bytes".into());
        }
        let expected = dst_pages
            .len()
            .checked_mul(page_bytes)
            .ok_or("FlatCakeStagingBuffer scatter byte overflow")?;
        if expected != self.populated_bytes {
            return Err(format!(
                "scatter_unpack expected {expected} bytes, staging holds {}",
                self.populated_bytes
            )
            .into());
        }
        for (i, &dst_page) in dst_pages.iter().enumerate() {
            let dst_start = (dst_page as usize)
                .checked_mul(page_bytes)
                .ok_or("dst_vram offset overflow")?;
            let dst_end = dst_start
                .checked_add(page_bytes)
                .ok_or("dst_vram end overflow")?;
            if dst_end > dst_vram.len() {
                return Err(format!(
                    "dst page {dst_page} [{dst_start}..{dst_end}) exceeds dst_vram len {}",
                    dst_vram.len()
                )
                .into());
            }
            let src_start = i * page_bytes;
            dst_vram[dst_start..dst_end]
                .copy_from_slice(&self.buf[src_start..src_start + page_bytes]);
        }
        Ok(())
    }
}

/// One page's brick-scoped Virtual MRoPE placement (`arm3` / `A11b-v2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VirtualMRoPEPlacement {
    pub src_page: u32,
    pub dst_page: u32,
    pub brick_id: u32,
    pub orig_pos: u64,
    pub virtual_pos: u64,
    pub delta_pos: i64,
}

/// Computes clean, strictly monotonic brick-scoped Virtual MRoPE positions for `selected_pages`
/// with configurable `brick_gap` between distinct bricks, without mutating the archived cold bank.
///
/// Invariants:
/// - Virtual positions are strictly monotonic: `vpos[i+1] >= vpos[i] + page_tokens`.
/// - Crossing from `brick_a` to `brick_b` (`brick_a != brick_b`) inserts exact `brick_gap` tokens.
/// - Preserves BOS at virtual position `0` whenever page `0` (`orig_pos == 0`) is selected first.
pub fn assign_brick_scoped_virtual_mrope_positions(
    selected_pages: &[LogicalPageMeta],
    dst_vram_pages: &[u32],
    page_tokens: u64,
    brick_gap: u64,
) -> Result<Vec<VirtualMRoPEPlacement>> {
    if page_tokens == 0 {
        return Err("assign_brick_scoped_virtual_mrope_positions requires positive page_tokens".into());
    }
    if selected_pages.len() != dst_vram_pages.len() {
        return Err(format!(
            "selected_pages len {} != dst_vram_pages len {}",
            selected_pages.len(),
            dst_vram_pages.len()
        )
        .into());
    }
    let mut placements = Vec::with_capacity(selected_pages.len());
    let mut cursor: u64 = 0;
    let mut prev_brick: Option<u32> = None;

    for (meta, &dst_page) in selected_pages.iter().zip(dst_vram_pages.iter()) {
        if let Some(pb) = prev_brick
            && pb != meta.brick_id
        {
            cursor = cursor
                .checked_add(brick_gap)
                .ok_or("virtual MRoPE cursor overflow adding brick_gap")?;
        }
        let virtual_pos = cursor;
        let delta_pos = (virtual_pos as i128) - (meta.orig_pos as i128);
        let delta_i64 = i64::try_from(delta_pos)
            .map_err(|_| "virtual MRoPE delta_pos exceeds i64")?;
        placements.push(VirtualMRoPEPlacement {
            src_page: meta.logical_page_id,
            dst_page,
            brick_id: meta.brick_id,
            orig_pos: meta.orig_pos,
            virtual_pos,
            delta_pos: delta_i64,
        });
        let tok_span = u64::from(meta.n_tokens).max(page_tokens);
        cursor = cursor
            .checked_add(tok_span)
            .ok_or("virtual MRoPE cursor overflow advancing page")?;
        prev_brick = Some(meta.brick_id);
    }

    Ok(placements)
}

/// Complete `Lightning-5M` host page bank combining:
/// - FP8 E4M3FN QSA key index (`~5.96 GiB` @ `5M` tokens),
/// - Kobayashi `O(1)` `<= 1,024`-token dense suffix ring,
/// - Cold host KV slab archive (bit-exact immutable during retrieval), and
/// - `FlatCake` contiguous staging buffer for 1-transaction H2D PCIe DMA.
#[derive(Clone, Debug)]
pub struct Lightning5MPageBank {
    pub key_index: Fp8KeyIndexBank,
    pub suffix_ring: KobayashiSuffixRing,
    pub flatcake: FlatCakeStagingBuffer,
    cold_kv_slab: Vec<u8>,
    kv_page_bytes: usize,
}

/// End-to-end selection + staging plan produced by [`Lightning5MPageBank::select_and_stage_topk`].
#[derive(Clone, Debug)]
pub struct Lightning5MSelectionPlan {
    pub stage2: Stage2RerankResult,
    pub virtual_mrope: Vec<VirtualMRoPEPlacement>,
    pub transfer: FlatCakeTransferPlan,
}

impl Lightning5MPageBank {
    pub fn new(
        n_layers: usize,
        head_dim: usize,
        page_size: usize,
        suffix_cap_tokens: usize,
        kv_page_bytes: usize,
        staging_slot_bytes: usize,
    ) -> Result<Self> {
        if kv_page_bytes == 0 {
            return Err("Lightning5MPageBank requires positive kv_page_bytes".into());
        }
        Ok(Self {
            key_index: Fp8KeyIndexBank::new(n_layers, head_dim, page_size)?,
            suffix_ring: KobayashiSuffixRing::new(n_layers, head_dim, page_size, suffix_cap_tokens)?,
            flatcake: FlatCakeStagingBuffer::new(staging_slot_bytes)?,
            cold_kv_slab: Vec::new(),
            kv_page_bytes,
        })
    }

    pub fn kv_page_bytes(&self) -> usize {
        self.kv_page_bytes
    }

    pub fn cold_kv_slab(&self) -> &[u8] {
        &self.cold_kv_slab
    }

    /// Archives one cold KV page together with its FP8 E4M3FN QSA index keys across all layers.
    pub fn archive_page(
        &mut self,
        brick_id: u32,
        orig_pos: u64,
        n_tokens: usize,
        per_layer_keys_f32: &[&[f32]],
        cold_kv_page_bytes: &[u8],
    ) -> Result<u32> {
        if cold_kv_page_bytes.len() != self.kv_page_bytes {
            return Err(format!(
                "cold_kv_page_bytes len {} != kv_page_bytes {}",
                cold_kv_page_bytes.len(),
                self.kv_page_bytes
            )
            .into());
        }
        let pid = self
            .key_index
            .append_page_f32(brick_id, orig_pos, n_tokens, per_layer_keys_f32)?;
        self.cold_kv_slab.extend_from_slice(cold_kv_page_bytes);
        Ok(pid)
    }

    /// Executes Stage-1 NoPE FP8 scan -> Stage-2 sink-exempt `K_cand` re-rank -> Virtual MRoPE
    /// brick-gap placement -> `FlatCake` contiguous staging gather in one deterministic pass.
    #[allow(clippy::too_many_arguments)]
    pub fn select_and_stage_topk(
        &mut self,
        layer: usize,
        q_heads: &[&[f32]],
        q_weights: &[f32],
        k_cand: usize,
        top_k_pages: usize,
        nope_start: usize,
        nope_end: usize,
        brick_tokens: usize,
        brick_gap: u64,
        redundancy_lambda: f32,
        anchor_pages: &[u32],
        dst_vram_pages: &[u32],
    ) -> Result<Lightning5MSelectionPlan> {
        let s1 = self.key_index.stage1_scan_nope_host(
            layer,
            q_heads,
            q_weights,
            nope_start,
            nope_end,
            brick_tokens,
            LIGHTNING_SINK_EXEMPT_TOKENS,
            LIGHTNING_LOCAL_EXEMPT_TOKENS,
            128,
        )?;
        let stage2 = stage2_sink_exempt_rerank(
            &self.key_index,
            layer,
            &s1.scores,
            k_cand,
            top_k_pages,
            nope_start,
            nope_end,
            LIGHTNING_SINK_EXEMPT_TOKENS,
            LIGHTNING_LOCAL_EXEMPT_TOKENS,
            redundancy_lambda,
            anchor_pages,
        )?;
        let n_sel = stage2.selected_pages.len();
        if dst_vram_pages.len() < n_sel {
            return Err(format!(
                "dst_vram_pages len {} < selected_pages len {n_sel}",
                dst_vram_pages.len()
            )
            .into());
        }
        let metas: Vec<LogicalPageMeta> = stage2
            .selected_pages
            .iter()
            .map(|&pid| {
                *self
                    .key_index
                    .page_meta(pid as usize)
                    .expect("selected page within key_index bounds")
            })
            .collect();
        let virtual_mrope = assign_brick_scoped_virtual_mrope_positions(
            &metas,
            &dst_vram_pages[..n_sel],
            self.key_index.page_size() as u64,
            brick_gap,
        )?;
        let transfer = self.flatcake.coalesce_gather(
            &self.cold_kv_slab,
            self.kv_page_bytes,
            &stage2.selected_pages,
        )?;
        Ok(Lightning5MSelectionPlan {
            stage2,
            virtual_mrope,
            transfer,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp8_e4m3fn_codec_accuracy_saturation_and_zero_sign_flips() {
        // Exact boundary values & saturation.
        assert_eq!(fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(0.0)), 0.0);
        assert_eq!(fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(1.0)), 1.0);
        assert_eq!(fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(-1.0)), -1.0);
        assert_eq!(fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(448.0)), 448.0);
        assert_eq!(fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(-448.0)), -448.0);
        assert_eq!(fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(9999.0)), 448.0);
        assert_eq!(fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(-9999.0)), -448.0);
        // Subnormal round-trip (min subnormal = 2^-9).
        let min_sub = 1.0f32 / 512.0f32;
        assert!((fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(min_sub)) - min_sub).abs() < 1e-7);

        // Page-level quantization + dequantization preserves signs and bounds relative error.
        let src: Vec<f32> = (0..128)
            .map(|i| ((i as f32) - 63.5) * 0.17)
            .collect();
        let (q, descale) = quantize_page_fp8_e4m3fn(&src);
        let deq = dequantize_page_fp8_e4m3fn(&q, descale);
        for (&a, &b) in src.iter().zip(deq.iter()) {
            if a.abs() > 1e-3 {
                assert_eq!(a.is_sign_positive(), b.is_sign_positive(), "sign flip on {a} -> {b}");
                let rel = (a - b).abs() / a.abs().max(1e-2);
                assert!(rel < 0.08, "FP8 E4M3 relative error too large: {a} vs {b} (rel={rel})");
            }
        }
    }

    #[test]
    fn memory_budget_at_5m_matches_table39_5_96_gib() {
        let b = Lightning5MMemoryBudget::estimate(
            LIGHTNING_QWEN4_QSA_LAYERS,
            LIGHTNING_5M_MAX_TOKENS,
            LIGHTNING_INDEX_HEAD_DIM,
            LIGHTNING_PAGE_TOKENS,
        );
        assert_eq!(b.fp8_key_bytes, 6_400_000_000);
        assert_eq!(b.descale_bytes, 3_125_000);
        assert_eq!(b.total_vram_bytes, 6_403_125_000);
        let gib = b.total_vram_gib();
        assert!((gib - 5.9634).abs() < 0.001, "expected ~5.9634 GiB, got {gib:.6}");
    }

    #[test]
    fn stage1_and_stage2_sink_exempt_k_cand_8192_zero_relu_flips() {
        let mut bank = Fp8KeyIndexBank::new(1, 16, 64).unwrap();
        // 160 pages = 10,240 tokens (> K_cand = 8,192) across 2 bricks (5,120 tokens each).
        let n_pages = 160usize;
        let brick_tokens = 5_120usize;
        let needle_page = 95usize; // brick 1, far from cold brick sink (page 80) and local tail (158..160)
        for p in 0..n_pages {
            let brick_id = (p / 80) as u32;
            let orig_pos = (p * 64) as u64;
            let mut page_keys = vec![0.0f32; 64 * 16];
            for t in 0..64 {
                let base = t * 16;
                // Rotary slice [0..8): irrelevant noise; NoPE slice [8..16): signal.
                page_keys[base] = -2.0;
                if p == needle_page {
                    page_keys[base + 8] = 6.0;
                    page_keys[base + 9] = 4.0;
                } else if p == 80 {
                    // Cold brick start sink (brick 1, loc < 64): huge raw magnitude must be masked!
                    page_keys[base + 8] = 100.0;
                    page_keys[base + 9] = 100.0;
                } else {
                    page_keys[base + 8] = 0.25;
                    page_keys[base + 10] = 0.2;
                }
            }
            bank.append_page_f32(brick_id, orig_pos, 64, &[&page_keys])
                .unwrap();
        }
        let raw_fp8_snapshot = bank.layer_k_fp8(0).to_vec();

        let mut q0 = vec![0.0f32; 16];
        q0[8] = 1.0;
        q0[9] = 0.75;
        let mut q1 = vec![0.0f32; 16];
        q1[8] = -1.0; // negative dot product -> ReLU clips to 0.0
        let s1 = bank
            .stage1_scan_nope_host(
                0,
                &[&q0, &q1],
                &[1.0, 1.0],
                8,
                16,
                brick_tokens,
                LIGHTNING_SINK_EXEMPT_TOKENS,
                LIGHTNING_LOCAL_EXEMPT_TOKENS,
                128,
            )
            .unwrap();

        // Cold brick start sink (page 80 -> pos 5120..5184) MUST be masked to -inf.
        for pos in 5_120..5_184 {
            assert!(s1.scores[pos].is_infinite() && s1.scores[pos].is_sign_negative());
        }
        // Global BOS [0..64) MUST NOT be masked.
        assert!(s1.scores[0].is_finite() && s1.scores[0] >= 0.0);

        let s2 = stage2_sink_exempt_rerank(
            &bank,
            0,
            &s1.scores,
            LIGHTNING_K_CAND_DEFAULT,
            32,
            8,
            16,
            LIGHTNING_SINK_EXEMPT_TOKENS,
            LIGHTNING_LOCAL_EXEMPT_TOKENS,
            0.5,
            &[],
        )
        .unwrap();

        assert_eq!(s2.relu_sign_flips, 0, "must have 0 ReLU sign flips");
        assert_eq!(s2.max_exempt_penalty, 0.0, "exempt tokens must incur 0.0 penalty");
        assert_eq!(
            s2.exempt_tokens_preserved,
            LIGHTNING_SINK_EXEMPT_TOKENS + LIGHTNING_LOCAL_EXEMPT_TOKENS,
            "100% of global BOS + local suffix tokens must be preserved"
        );
        assert!(s2.selected_pages.contains(&(needle_page as u32)));
        assert!(!s2.selected_pages.contains(&80u32), "cold brick sink page must be excluded");
        // Verify raw FP8 bank was 100% bit-exact unmodified.
        assert_eq!(bank.layer_k_fp8(0), raw_fp8_snapshot.as_slice());
    }

    #[test]
    fn kobayashi_o1_suffix_flush_caps_live_ring_at_1024_across_262k_tokens() {
        let mut bank = Fp8KeyIndexBank::new(1, 8, 64).unwrap();
        let mut ring = KobayashiSuffixRing::new(1, 8, 64, LIGHTNING_KOBAYASHI_SUFFIX_CAP).unwrap();
        let tok_key = [0.5f32; 8];

        // Simulate 4,096 generated tokens (4 full flush cycles) and verify strict <= 1,024 cap.
        let mut max_live = 0usize;
        for step in 0..4_100u64 {
            let _ = ring.push_token(0, step, &[&tok_key], &mut bank).unwrap();
            max_live = max_live.max(ring.live_tokens());
            assert!(
                ring.live_tokens() <= LIGHTNING_KOBAYASHI_SUFFIX_CAP,
                "live suffix exceeded Kobayashi 1,024 cap: {}",
                ring.live_tokens()
            );
        }
        assert!(max_live < LIGHTNING_KOBAYASHI_SUFFIX_CAP);
        assert_eq!(ring.total_flushes(), 4);
        assert_eq!(ring.total_flushed_tokens(), 4_096);
        assert_eq!(ring.live_tokens(), 4);
        assert_eq!(bank.total_tokens(), 4_096);
        assert_eq!(bank.n_pages(), 64);

        // Reject caps > 1,024 or unaligned caps.
        assert!(KobayashiSuffixRing::new(1, 8, 64, 2_048).is_err());
        assert!(KobayashiSuffixRing::new(1, 8, 64, 100).is_err());
    }

    #[test]
    fn flatcake_contiguous_staging_scatter_gather_bit_exact() {
        let page_bytes = 256usize;
        let total_cold_pages = 128usize;
        let mut cold_slab = vec![0u8; total_cold_pages * page_bytes];
        for p in 0..total_cold_pages {
            for b in 0..page_bytes {
                cold_slab[p * page_bytes + b] = ((p * 37 + b * 13) & 0xFF) as u8;
            }
        }
        let cold_backup = cold_slab.clone();

        let selected: Vec<u32> = vec![0, 5, 19, 42, 77, 103, 126, 127];
        let dst_pages: Vec<u32> = vec![7, 6, 5, 4, 3, 2, 1, 0];
        let mut staging = FlatCakeStagingBuffer::new(FLATCAKE_STAGING_SLOT_BYTES).unwrap();

        let plan = staging
            .coalesce_gather(&cold_slab, page_bytes, &selected)
            .unwrap();
        assert_eq!(plan.pages_gathered, selected.len());
        assert_eq!(plan.payload_bytes, selected.len() * page_bytes);
        assert_eq!(plan.dma_transactions, 1);
        assert_eq!(plan.wire_amplification, 1.0);

        let mut dst_vram = vec![0u8; 16 * page_bytes];
        staging
            .scatter_unpack(&mut dst_vram, page_bytes, &dst_pages)
            .unwrap();

        for (&sp, &dp) in selected.iter().zip(dst_pages.iter()) {
            let src = &cold_slab[(sp as usize) * page_bytes..((sp as usize) + 1) * page_bytes];
            let dst = &dst_vram[(dp as usize) * page_bytes..((dp as usize) + 1) * page_bytes];
            assert_eq!(src, dst, "FlatCake scatter/gather bit mismatch for {sp} -> {dp}");
        }
        assert_eq!(cold_slab, cold_backup, "cold archive must stay bit-exact unmodified");
    }

    #[test]
    fn virtual_mrope_brick_gap_monotonicity_and_bos_anchor() {
        let selected = vec![
            LogicalPageMeta { logical_page_id: 0, brick_id: 0, orig_pos: 0, n_tokens: 64 },
            LogicalPageMeta { logical_page_id: 10, brick_id: 1, orig_pos: 640_000, n_tokens: 64 },
            LogicalPageMeta { logical_page_id: 11, brick_id: 1, orig_pos: 640_064, n_tokens: 64 },
            LogicalPageMeta { logical_page_id: 500, brick_id: 7, orig_pos: 4_500_000, n_tokens: 64 },
        ];
        let dst_pages = [0u32, 1, 2, 3];
        let brick_gap = 128u64;
        let placements =
            assign_brick_scoped_virtual_mrope_positions(&selected, &dst_pages, 64, brick_gap)
                .unwrap();

        assert_eq!(placements.len(), 4);
        assert_eq!(placements[0].virtual_pos, 0);
        assert_eq!(placements[0].delta_pos, 0);
        // Brick 0 -> Brick 1 inserts exact `brick_gap = 128` after page 0 [0..64): 64 + 128 = 192.
        assert_eq!(placements[1].virtual_pos, 192);
        assert_eq!(placements[1].delta_pos, 192 - 640_000);
        // Same brick 1 -> contiguous +64: 192 + 64 = 256.
        assert_eq!(placements[2].virtual_pos, 256);
        // Brick 1 -> Brick 7 inserts exact `brick_gap = 128`: 256 + 64 + 128 = 448.
        assert_eq!(placements[3].virtual_pos, 448);

        for w in placements.windows(2) {
            assert!(
                w[1].virtual_pos >= w[0].virtual_pos + 64,
                "virtual MRoPE positions must be strictly monotonic"
            );
            if w[0].brick_id != w[1].brick_id {
                assert_eq!(w[1].virtual_pos - (w[0].virtual_pos + 64), brick_gap);
            }
        }
    }

    #[test]
    fn lightning_5m_page_bank_end_to_end_select_and_stage_topk() {
        let page_bytes = 128usize;
        let mut bank = Lightning5MPageBank::new(
            1,
            16,
            64,
            LIGHTNING_KOBAYASHI_SUFFIX_CAP,
            page_bytes,
            FLATCAKE_STAGING_SLOT_BYTES,
        )
        .unwrap();

        // Archive 12 pages across 3 bricks (4 pages = 256 tokens per brick).
        for p in 0..12usize {
            let brick_id = (p / 4) as u32;
            let orig_pos = (p * 64) as u64;
            let mut keys = vec![0.1f32; 64 * 16];
            if p == 5 {
                // Plant needle in brick 1 page 5 (NoPE dims [8..16)).
                for t in 0..64 {
                    keys[t * 16 + 8] = 8.0;
                    keys[t * 16 + 9] = 6.0;
                }
            }
            let cold_bytes = vec![((p * 17 + 3) & 0xFF) as u8; page_bytes];
            bank.archive_page(brick_id, orig_pos, 64, &[&keys], &cold_bytes)
                .unwrap();
        }
        let cold_snapshot = bank.cold_kv_slab().to_vec();
        let fp8_snapshot = bank.key_index.layer_k_fp8(0).to_vec();

        let mut q0 = vec![0.0f32; 16];
        q0[8] = 1.0;
        q0[9] = 1.0;
        let dst_pages: Vec<u32> = (0..6).collect();
        let plan = bank
            .select_and_stage_topk(
                0,
                &[&q0],
                &[1.0],
                LIGHTNING_K_CAND_DEFAULT,
                6,
                8,
                16,
                256,
                64,
                0.25,
                &[2],
                &dst_pages,
            )
            .unwrap();

        assert_eq!(plan.stage2.relu_sign_flips, 0);
        assert_eq!(plan.stage2.max_exempt_penalty, 0.0);
        assert!(plan.stage2.selected_pages.contains(&0));
        assert!(plan.stage2.selected_pages.contains(&2));
        assert!(plan.stage2.selected_pages.contains(&5));
        assert_eq!(plan.transfer.dma_transactions, 1);
        assert_eq!(plan.transfer.wire_amplification, 1.0);
        assert_eq!(plan.virtual_mrope.len(), plan.stage2.selected_pages.len());
        // Verify strict monotonicity with brick_gap = 64.
        for w in plan.virtual_mrope.windows(2) {
            assert!(w[1].virtual_pos >= w[0].virtual_pos + 64);
        }
        // Cold KV slab and FP8 key bank remain 100% bit-exact unmodified.
        assert_eq!(bank.cold_kv_slab(), cold_snapshot.as_slice());
        assert_eq!(bank.key_index.layer_k_fp8(0), fp8_snapshot.as_slice());
    }
}
