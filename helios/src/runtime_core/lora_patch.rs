/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Post-load in-place VRAM PEFT LoRA patcher with zero re-export, zero signature breakage,
//! zero extra VRAM cost, and 0.0% steady-state CUDA-graph / DFlash2 runtime overhead.
//!
//! Resolves every PEFT `(lora_A, lora_B)` pair directly against the core's signed
//! [`crate::core::schema::wire::PreparedWeightCatalog`], snapshots pristine VRAM base bytes
//! once via `cuMemcpyDtoH_v2`, verifies the MXFP8 `scale_rows <-> scale_mma` swizzle
//! invariant before writing a single byte, and maintains a fast 2-buffer host cache
//! (`base_host_bytes` for `scale == 0.0` + `(cached_scale, cached_host_bytes)`) for ~35 ms
//! idle toggling and bounded-thread (`<= 8` threads for EPYC 9554 stability) arbitrary scale ramps.

use std::{
    collections::{BTreeMap, HashMap},
    ffi::c_void,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

use serde::Deserialize;

use crate::{
    AdmissionError, Error, Result,
    core::schema::wire::{PreparedWeightCatalog, PreparedWeightView},
};

pub use crate::kvlink::{LoraScaleRequest, LoraScaleResponse, LoraStatus};

use super::driver::{Driver, Handle};

/// Maximum CPU worker threads used during LoRA `W_base + eff_scale * (B @ A)` recomputation
/// (strictly capped at 8 for EPYC 9554 thermal/stability safety).
pub const LORA_MAX_COMPUTE_THREADS: usize = 8;

/// Maximum header bytes accepted when parsing a PEFT `adapter_model.safetensors` file (64 MiB).
const MAX_SAFETENSORS_HEADER_BYTES: usize = 64 * 1024 * 1024;

/// Maximum E4M3FN finite magnitude (`(1 + 6/8) * 2^8 = 448.0`).
pub const E4M3FN_MAX: f32 = 448.0;

// ============================================================================
// Exact Bit-Level Conversions: BF16, FP16, OCP FP8 E4M3FN, UE8M0, MXFP8 Block
// ============================================================================

/// Converts IEEE-754 bfloat16 bits to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Converts `f32` to IEEE-754 bfloat16 bits using round-to-nearest-even.
#[inline]
pub fn f32_to_bf16_rne(val: f32) -> u16 {
    if val.is_nan() {
        return 0x7FC0;
    }
    let bits = val.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Converts IEEE-754 binary16 (FP16) bits to `f32` (for loading FP16 PEFT adapters).
#[inline]
pub fn fp16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let val = (mant as f32) * (1.0 / ((1u32 << 24) as f32));
            if sign != 0 { -val } else { val }
        }
    } else if exp == 31 {
        if mant == 0 {
            f32::from_bits(sign | 0x7F80_0000)
        } else {
            f32::from_bits(sign | 0x7FC0_0000 | (mant << 13))
        }
    } else {
        let f32_exp = (exp + (127 - 15)) << 23;
        f32::from_bits(sign | f32_exp | (mant << 13))
    }
}

/// Converts OCP UE8M0 scale byte to `f32`:
/// - `0` -> `0.0`
/// - `1..=254` -> `2^(e8m0 - 127)` (`f32::from_bits((e8m0 as u32) << 23)`)
/// - `255` -> `0.0` (NaN sentinel in E8M0FNU)
#[inline]
pub fn e8m0_to_f32(scale: u8) -> f32 {
    if scale == 0 || scale == 255 {
        0.0
    } else {
        f32::from_bits(u32::from(scale) << 23)
    }
}

/// Decodes an OCP FP8 E4M3FN byte (`0x7f`/`0xff` = NaN, no Inf, bias 7, max normal `448.0`) to `f32`.
#[inline]
pub fn e4m3fn_to_f32(code: u8) -> f32 {
    let neg = (code & 0x80) != 0;
    let mag = code & 0x7F;
    if mag == 0x7F {
        return f32::NAN;
    }
    let exp = (mag >> 3) & 0x0F;
    let mant = mag & 0x07;
    let val = if exp == 0 {
        // Subnormal: mant * 2^-9 (mant == 0 -> 0.0)
        (mant as f32) * (1.0 / 512.0)
    } else {
        // Normal: (1 + mant/8) * 2^(exp - 7) = (8 + mant) * 2^(exp - 10)
        let f32_exp = ((exp as i32) - 7 + 127) as u32;
        f32::from_bits((f32_exp << 23) | (u32::from(mant) << 20))
    };
    if neg { -val } else { val }
}

/// Precomputed 256-entry lookup table for fast E4M3FN -> f32 decoding in hot loops.
#[inline]
fn build_e4m3fn_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        lut[i] = e4m3fn_to_f32(i as u8);
        i += 1;
    }
    lut
}

/// Encodes an `f32` to OCP FP8 E4M3FN using exact IEEE-754 round-to-nearest-even,
/// clamping finite magnitudes >= `448.0` to `±448.0` (`0x7e`/`0xfe`) and mapping NaN to `0x7f`.
#[inline]
pub fn f32_to_e4m3fn_rne(val: f32) -> u8 {
    if val.is_nan() {
        return 0x7F;
    }
    let sign = if val.is_sign_negative() { 0x80u8 } else { 0u8 };
    let a = val.abs();
    if a >= E4M3FN_MAX {
        return sign | 0x7E;
    }
    if a == 0.0 {
        return sign;
    }
    // Smallest positive normal in E4M3FN is 2^-6 = 0.015625.
    if a < (1.0 / 64.0) {
        let scaled = a * 512.0; // in (0.0, 8.0)
        let floor_u = scaled.floor() as u8;
        let frac = scaled - f32::from(floor_u);
        let q = if frac > 0.5 || (frac == 0.5 && (floor_u & 1) == 1) {
            floor_u + 1
        } else {
            floor_u
        };
        // Carry from subnormal `8 * 2^-9 = 2^-6` lands cleanly on smallest normal `0x08`.
        return sign | q;
    }
    let bits = a.to_bits();
    let exp_f32 = ((bits >> 23) & 0xFF) as i32;
    let mant_f32 = bits & 0x007F_FFFF;
    let exp_fp8 = (exp_f32 - 127 + 7) as u32; // >= 1
    let m3 = mant_f32 >> 20;
    let rem = mant_f32 & 0x000F_FFFF;
    let round_up = rem > 0x0008_0000 || (rem == 0x0008_0000 && (m3 & 1) == 1);
    let code = ((exp_fp8 << 3) | m3) + u32::from(round_up);
    if code >= 0x7F {
        sign | 0x7E
    } else {
        sign | (code as u8)
    }
}

/// Quantizes a 32-element `f32` block into OCP MXFP8 `(e8m0_scale, [e4m3fn; 32])`.
///
/// Exact zero blocks return neutral scale `127` (`2^0 = 1.0`) and all-zero E4M3FN codes.
#[inline]
pub fn quantize_mxfp8_block_32(vals: &[f32; 32]) -> (u8, [u8; 32]) {
    let mut amax = 0.0f32;
    for &v in vals {
        let av = v.abs();
        if av > amax {
            amax = av;
        }
    }
    if !(amax > 0.0 && amax.is_finite()) {
        return (127u8, [0u8; 32]);
    }
    let raw_exp = (amax / E4M3FN_MAX).log2().ceil() as i32;
    let e8m0 = (raw_exp + 127).clamp(1, 254) as u8;
    let scale = e8m0_to_f32(e8m0);
    let mut codes = [0u8; 32];
    for (dst, &v) in codes.iter_mut().zip(vals.iter()) {
        *dst = f32_to_e4m3fn_rne(v / scale);
    }
    (e8m0, codes)
}

/// Computes the byte index into `scale_mma` for logical `(m, kb)` given its 5 active strides
/// (`[st_m_inner, st_m_outer, st_m_tile, st_k_in, st_k_tile]`).
#[inline]
pub fn scale_mma_index(m: usize, kb: usize, st: &[u64; 5]) -> usize {
    let m_inner = m & 31;
    let m_outer = (m >> 5) & 3;
    let m_tile = m >> 7;
    let k_in = kb & 3;
    let k_tile = kb >> 2;
    m_inner * (st[0] as usize)
        + m_outer * (st[1] as usize)
        + m_tile * (st[2] as usize)
        + k_in * (st[3] as usize)
        + k_tile * (st[4] as usize)
}

/// Verifies that `scale_rows` (`[rows, k_blocks]`) and `scale_mma` match identically under
/// `scale_mma_index` for every `(m, kb)`. Returns `Ok(())` on `0` mismatches, or `Err` detailing
/// the exact mismatch count and first diverging coordinate.
pub fn verify_mxfp8_scale_swizzle(
    view_name: &str,
    rows: usize,
    k_blocks: usize,
    scale_rows: &[u8],
    scale_mma: &[u8],
    mma_strides: &[u64; 5],
) -> Result<()> {
    let expected_rows_len = rows
        .checked_mul(k_blocks)
        .ok_or("MXFP8 scale_rows dimension overflow")?;
    if scale_rows.len() != expected_rows_len {
        return Err(format!(
            "MXFP8 view {view_name:?} scale_rows len {} != rows*k_blocks ({expected_rows_len})",
            scale_rows.len()
        )
        .into());
    }
    let mut mismatches = 0usize;
    let mut first_mismatch: Option<(usize, usize, u8, u8)> = None;
    for m in 0..rows {
        let row_base = m * k_blocks;
        for kb in 0..k_blocks {
            let mma_idx = scale_mma_index(m, kb, mma_strides);
            if mma_idx >= scale_mma.len() {
                return Err(format!(
                    "MXFP8 view {view_name:?} scale_mma index {mma_idx} out of bounds (len={}) at (m={m}, kb={kb})",
                    scale_mma.len()
                )
                .into());
            }
            let r_val = scale_rows[row_base + kb];
            let m_val = scale_mma[mma_idx];
            if r_val != m_val {
                mismatches += 1;
                if first_mismatch.is_none() {
                    first_mismatch = Some((m, kb, r_val, m_val));
                }
            }
        }
    }
    if mismatches > 0 {
        let (m, kb, r_val, m_val) = first_mismatch.unwrap();
        return Err(format!(
            "MXFP8 scale_rows <-> scale_mma swizzle invariant failed on {view_name:?}: {mismatches} mismatches (first at m={m}, kb={kb}: scale_rows={r_val}, scale_mma={m_val})"
        )
        .into());
    }
    Ok(())
}

// ============================================================================
// Pure-Rust PEFT Adapter Loader (`adapter_config.json` + `adapter_model.safetensors`)
// ============================================================================

#[derive(Clone, Debug, Deserialize)]
pub struct PeftAdapterConfig {
    pub r: u32,
    pub lora_alpha: f32,
    #[serde(default)]
    pub use_rslora: bool,
}

impl PeftAdapterConfig {
    pub fn validate(&self) -> Result<()> {
        if self.r == 0 {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "PEFT adapter_config.json has r == 0",
            ));
        }
        if !self.lora_alpha.is_finite() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "PEFT adapter_config.json has non-finite lora_alpha",
            ));
        }
        Ok(())
    }

    pub fn effective_scale(&self, user_scale: f32) -> f32 {
        let denom = if self.use_rslora {
            (self.r as f32).sqrt()
        } else {
            self.r as f32
        };
        user_scale * (self.lora_alpha / denom)
    }
}

/// One validated `(lora_A, lora_B)` pair for a single logical linear projection.
#[derive(Clone, Debug)]
pub struct LoraPair {
    /// Canonical module name with optional `base_model.model.` prefix stripped.
    pub module: String,
    pub rank: usize,
    pub out_features: usize,
    pub in_features: usize,
    /// Row-major `[rank, in_features]`.
    pub a: Vec<f32>,
    /// Row-major `[out_features, rank]`.
    pub b: Vec<f32>,
}

/// Loaded PEFT adapter ready to match against a core's `PreparedWeightCatalog`.
#[derive(Clone, Debug)]
pub struct PeftAdapter {
    pub adapter_path: PathBuf,
    pub config: PeftAdapterConfig,
    pub pairs: Vec<LoraPair>,
}

#[derive(Deserialize)]
struct SafetensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

fn decode_safetensor_to_f32(
    name: &str,
    entry: &SafetensorEntry,
    data_section: &[u8],
) -> Result<Vec<f32>> {
    let [start, end] = entry.data_offsets;
    if start > end || end > data_section.len() {
        return Err(format!(
            "safetensors tensor {name:?} offsets [{start}, {end}) exceed file payload ({})",
            data_section.len()
        )
        .into());
    }
    let slice = &data_section[start..end];
    let elems = entry
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| format!("safetensors tensor {name:?} shape overflow"))?;
    match entry.dtype.as_str() {
        "F32" => {
            if slice.len() != elems * 4 {
                return Err(format!(
                    "safetensors F32 tensor {name:?} byte len {} != {}",
                    slice.len(),
                    elems * 4
                )
                .into());
            }
            let mut out = Vec::with_capacity(elems);
            for chunk in slice.chunks_exact(4) {
                out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
            }
            Ok(out)
        }
        "BF16" => {
            if slice.len() != elems * 2 {
                return Err(format!(
                    "safetensors BF16 tensor {name:?} byte len {} != {}",
                    slice.len(),
                    elems * 2
                )
                .into());
            }
            let mut out = Vec::with_capacity(elems);
            for chunk in slice.chunks_exact(2) {
                out.push(bf16_to_f32(u16::from_le_bytes(chunk.try_into().unwrap())));
            }
            Ok(out)
        }
        "F16" => {
            if slice.len() != elems * 2 {
                return Err(format!(
                    "safetensors F16 tensor {name:?} byte len {} != {}",
                    slice.len(),
                    elems * 2
                )
                .into());
            }
            let mut out = Vec::with_capacity(elems);
            for chunk in slice.chunks_exact(2) {
                out.push(fp16_to_f32(u16::from_le_bytes(chunk.try_into().unwrap())));
            }
            Ok(out)
        }
        other => Err(format!(
            "unsupported PEFT safetensors dtype {other:?} for tensor {name:?} (expected F32, BF16, or F16)"
        )
        .into()),
    }
}

fn strip_peft_prefix(key: &str) -> &str {
    key.strip_prefix("base_model.model.")
        .or_else(|| key.strip_prefix("base_model."))
        .unwrap_or(key)
}

/// Loads `adapter_config.json` and `adapter_model.safetensors` from `adapter_dir`.
pub fn load_peft_adapter(adapter_dir: &Path) -> Result<PeftAdapter> {
    let cfg_path = adapter_dir.join("adapter_config.json");
    let st_path = adapter_dir.join("adapter_model.safetensors");
    let cfg_bytes = std::fs::read(&cfg_path).map_err(|e| {
        format!(
            "failed to read PEFT adapter config {}: {e}",
            cfg_path.display()
        )
    })?;
    let config: PeftAdapterConfig = serde_json::from_slice(&cfg_bytes).map_err(|e| {
        format!(
            "failed to parse PEFT adapter config {}: {e}",
            cfg_path.display()
        )
    })?;
    config.validate()?;

    let raw = std::fs::read(&st_path).map_err(|e| {
        format!(
            "failed to read PEFT safetensors {}: {e}",
            st_path.display()
        )
    })?;
    if raw.len() < 8 {
        return Err(format!("truncated safetensors file {}", st_path.display()).into());
    }
    let header_len = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
    if header_len == 0
        || header_len > MAX_SAFETENSORS_HEADER_BYTES
        || 8usize.checked_add(header_len).is_none_or(|end| end > raw.len())
    {
        return Err(format!(
            "invalid safetensors header length {header_len} in {}",
            st_path.display()
        )
        .into());
    }
    let header_map: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&raw[8..8 + header_len]).map_err(|e| {
            format!(
                "invalid safetensors JSON header in {}: {e}",
                st_path.display()
            )
        })?;
    let data_section = &raw[8 + header_len..];

    let mut a_map: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
    let mut b_map: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();

    for (key, value) in header_map {
        if key == "__metadata__" {
            continue;
        }
        let entry: SafetensorEntry = serde_json::from_value(value).map_err(|e| {
            format!("invalid safetensors metadata entry for {key:?}: {e}")
        })?;
        let trimmed = strip_peft_prefix(&key);
        if let Some(module) = trimmed
            .strip_suffix(".lora_A.weight")
            .or_else(|| trimmed.strip_suffix(".lora_A.default.weight"))
        {
            if entry.shape.len() != 2 {
                return Err(format!(
                    "LoRA A tensor {key:?} must be rank-2, got {:?}",
                    entry.shape
                )
                .into());
            }
            let tensor = decode_safetensor_to_f32(&key, &entry, data_section)?;
            if a_map.insert(module.to_owned(), (entry.shape, tensor)).is_some() {
                return Err(format!("duplicate lora_A entry for module {module:?}").into());
            }
        } else if let Some(module) = trimmed
            .strip_suffix(".lora_B.weight")
            .or_else(|| trimmed.strip_suffix(".lora_B.default.weight"))
        {
            if entry.shape.len() != 2 {
                return Err(format!(
                    "LoRA B tensor {key:?} must be rank-2, got {:?}",
                    entry.shape
                )
                .into());
            }
            let tensor = decode_safetensor_to_f32(&key, &entry, data_section)?;
            if b_map.insert(module.to_owned(), (entry.shape, tensor)).is_some() {
                return Err(format!("duplicate lora_B entry for module {module:?}").into());
            }
        } else {
            return Err(format!(
                "unsupported non-LoRA tensor {key:?} in PEFT adapter {}",
                st_path.display()
            )
            .into());
        }
    }

    if a_map.is_empty() {
        return Err(format!(
            "PEFT adapter {} contains no LoRA pairs",
            st_path.display()
        )
        .into());
    }
    let mut pairs = Vec::with_capacity(a_map.len());
    for (module, (a_shape, a)) in a_map {
        let Some((b_shape, b)) = b_map.remove(&module) else {
            return Err(format!("PEFT adapter missing matching lora_B for {module:?}").into());
        };
        let rank = a_shape[0];
        let in_features = a_shape[1];
        let out_features = b_shape[0];
        if b_shape[1] != rank {
            return Err(format!(
                "LoRA rank mismatch for {module:?}: lora_A={a_shape:?}, lora_B={b_shape:?}"
            )
            .into());
        }
        if rank == 0 || in_features == 0 || out_features == 0 {
            return Err(format!(
                "LoRA zero dimension for {module:?}: lora_A={a_shape:?}, lora_B={b_shape:?}"
            )
            .into());
        }
        pairs.push(LoraPair {
            module,
            rank,
            out_features,
            in_features,
            a,
            b,
        });
    }
    if let Some(orphan) = b_map.keys().next() {
        return Err(format!("PEFT adapter missing matching lora_A for {orphan:?}").into());
    }

    Ok(PeftAdapter {
        adapter_path: adapter_dir.to_path_buf(),
        config,
        pairs,
    })
}

// ============================================================================
// PreparedWeightCatalog Resolution (1-to-1 Fail-Closed Mapping)
// ============================================================================

/// One contiguous byte region inside a rank's device allocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViewSpan {
    pub view_name: String,
    pub allocation: u64,
    pub offset: u64,
    pub nbytes: usize,
}

/// Target representation for one physical weight view (or fused MXFP8 triple).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TargetKind {
    Bf16 {
        view: ViewSpan,
        rows: usize,
        cols: usize,
    },
    Mxfp8 {
        values: ViewSpan,
        scale_rows: ViewSpan,
        scale_mma: ViewSpan,
        rows: usize,
        cols: usize,
        k_blocks: usize,
        mma_strides: [u64; 5],
    },
}

impl TargetKind {
    pub fn primary_name(&self) -> &str {
        match self {
            Self::Bf16 { view, .. } => &view.view_name,
            Self::Mxfp8 { values, .. } => &values.view_name,
        }
    }

    pub fn total_bytes(&self) -> u64 {
        match self {
            Self::Bf16 { view, .. } => view.nbytes as u64,
            Self::Mxfp8 {
                values,
                scale_rows,
                scale_mma,
                ..
            } => (values.nbytes + scale_rows.nbytes + scale_mma.nbytes) as u64,
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            Self::Bf16 { rows, .. } | Self::Mxfp8 { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::Bf16 { cols, .. } | Self::Mxfp8 { cols, .. } => *cols,
        }
    }
}

/// One LoRA pair bound to a row slice `[row_offset..row_offset + pair.out_features)` of a target.
#[derive(Clone, Debug)]
pub struct BoundLoraSlice {
    pub row_offset: usize,
    pub pair: LoraPair,
}

/// All LoRA slices targeting the same physical weight view (e.g. `q/k/v -> qkv_proj`).
#[derive(Clone, Debug)]
pub struct ResolvedTargetGroup {
    pub kind: TargetKind,
    pub slices: Vec<BoundLoraSlice>,
}

/// Complete resolved plan across all PEFT pairs and `PreparedWeightCatalog` views.
#[derive(Clone, Debug)]
pub struct ResolvedLoraPlan {
    pub groups: Vec<ResolvedTargetGroup>,
    pub matched_pairs: usize,
    pub total_target_bytes: u64,
}

fn parse_layer_module(module: &str) -> Option<(usize, &str)> {
    let rest = module
        .strip_prefix("model.language_model.layers.")
        .or_else(|| module.strip_prefix("model.layers."))?;
    let dot = rest.find('.')?;
    let layer = rest[..dot].parse::<usize>().ok()?;
    Some((layer, &rest[dot + 1..]))
}

fn source_row_offset(view: &PreparedWeightView, module: &str) -> Option<usize> {
    let weight_name = format!("{module}.weight");
    let mut running_rows = 0usize;
    for src in &view.sources {
        let src_rows = src
            .ranges
            .first()
            .map(|r| r.end.saturating_sub(r.begin) as usize)
            .unwrap_or(0);
        if src.tensor == weight_name || src.tensor == module {
            return Some(running_rows);
        }
        if src.concatenation_axis == 0 {
            running_rows += src_rows;
        }
    }
    None
}

enum ResolvedViewLookup {
    Bf16 {
        view_name: String,
        row_offset: usize,
    },
    Mxfp8 {
        prefix: String,
        row_offset: usize,
    },
}

fn resolve_module_view(
    module: &str,
    by_name: &HashMap<&str, &PreparedWeightView>,
    by_source_tensor: &HashMap<&str, (&PreparedWeightView, usize)>,
) -> Option<ResolvedViewLookup> {
    // 1. Final hyper-connection mixer (BF16)
    if let Some(suffix) = module.strip_prefix("model.language_model.hyper_connection_mixer.") {
        let candidate =
            format!("weights.tree.model.language_model.hyper_connection_mixer.{suffix}.weight");
        if by_name.contains_key(candidate.as_str()) {
            return Some(ResolvedViewLookup::Bf16 {
                view_name: candidate,
                row_offset: 0,
            });
        }
    }

    // 2. Per-layer Qwen4 / WARMIND projections
    if let Some((layer, sub)) = parse_layer_module(module) {
        if let Some(hc_suffix) = sub.strip_prefix("attn_hyper_connection.") {
            let candidate = format!(
                "weights.tree.model.language_model.layers[{layer}].attn_hyper_connection.{hc_suffix}.weight"
            );
            if by_name.contains_key(candidate.as_str()) {
                return Some(ResolvedViewLookup::Bf16 {
                    view_name: candidate,
                    row_offset: 0,
                });
            }
        }
        match sub {
            "linear_attn.in_proj_b" => {
                let candidate = format!("weights.layers[{layer}].attention['in_proj_ba']");
                if let Some(view) = by_name.get(candidate.as_str()) {
                    let row_offset = source_row_offset(view, module).unwrap_or(0);
                    return Some(ResolvedViewLookup::Bf16 {
                        view_name: candidate,
                        row_offset,
                    });
                }
            }
            "linear_attn.in_proj_a" => {
                let candidate = format!("weights.layers[{layer}].attention['in_proj_ba']");
                if let Some(view) = by_name.get(candidate.as_str()) {
                    let row_offset = source_row_offset(view, module).unwrap_or(32);
                    return Some(ResolvedViewLookup::Bf16 {
                        view_name: candidate,
                        row_offset,
                    });
                }
            }
            "linear_attn.in_proj_qkv" => {
                let prefix = format!("weights.layers[{layer}].attention['in_proj_qkvz'].weight");
                if by_name.contains_key(format!("{prefix}.values").as_str()) {
                    return Some(ResolvedViewLookup::Mxfp8 {
                        prefix,
                        row_offset: 0,
                    });
                }
            }
            "linear_attn.in_proj_z" => {
                let prefix = format!("weights.layers[{layer}].attention['in_proj_qkvz'].weight");
                if by_name.contains_key(format!("{prefix}.values").as_str()) {
                    return Some(ResolvedViewLookup::Mxfp8 {
                        prefix,
                        row_offset: 8192,
                    });
                }
            }
            "linear_attn.out_proj" => {
                let prefix = format!("weights.layers[{layer}].attention['out_proj'].weight");
                if by_name.contains_key(format!("{prefix}.values").as_str()) {
                    return Some(ResolvedViewLookup::Mxfp8 {
                        prefix,
                        row_offset: 0,
                    });
                }
            }
            "self_attn.q_proj" => {
                let prefix = format!("weights.layers[{layer}].attention['qkv_proj'].weight");
                if by_name.contains_key(format!("{prefix}.values").as_str()) {
                    return Some(ResolvedViewLookup::Mxfp8 {
                        prefix,
                        row_offset: 0,
                    });
                }
            }
            "self_attn.k_proj" => {
                let prefix = format!("weights.layers[{layer}].attention['qkv_proj'].weight");
                if by_name.contains_key(format!("{prefix}.values").as_str()) {
                    return Some(ResolvedViewLookup::Mxfp8 {
                        prefix,
                        row_offset: 8192,
                    });
                }
            }
            "self_attn.v_proj" => {
                let prefix = format!("weights.layers[{layer}].attention['qkv_proj'].weight");
                if by_name.contains_key(format!("{prefix}.values").as_str()) {
                    return Some(ResolvedViewLookup::Mxfp8 {
                        prefix,
                        row_offset: 8704,
                    });
                }
            }
            "self_attn.o_proj" => {
                let prefix = format!("weights.layers[{layer}].attention['o_proj'].weight");
                if by_name.contains_key(format!("{prefix}.values").as_str()) {
                    return Some(ResolvedViewLookup::Mxfp8 {
                        prefix,
                        row_offset: 0,
                    });
                }
            }
            _ => {}
        }
    }

    // 3. Direct `weights.tree.<module>.weight` BF16 lookup
    let direct = format!("weights.tree.{module}.weight");
    if let Some(view) = by_name.get(direct.as_str())
        && view.dtype == "bfloat16"
    {
        return Some(ResolvedViewLookup::Bf16 {
            view_name: direct,
            row_offset: 0,
        });
    }

    // 4. General `view.sources` lookup (covers any non-WARMIND BF16/MXFP8 views declaring sources)
    let weight_key = format!("{module}.weight");
    if let Some(&(view, row_offset)) = by_source_tensor.get(weight_key.as_str()) {
        if view.dtype == "bfloat16" {
            return Some(ResolvedViewLookup::Bf16 {
                view_name: view.name.clone(),
                row_offset,
            });
        } else if view.dtype == "float8_e4m3fn"
            && let Some(prefix) = view.name.strip_suffix(".values")
        {
            return Some(ResolvedViewLookup::Mxfp8 {
                prefix: prefix.to_owned(),
                row_offset,
            });
        }
    }
    None
}

fn validate_bf16_view(view: &PreparedWeightView) -> Result<TargetKind> {
    if view.dtype != "bfloat16" || view.element_bytes != 2 {
        return Err(format!(
            "expected bfloat16 view for {:?}, got dtype={:?} element_bytes={}",
            view.name, view.dtype, view.element_bytes
        )
        .into());
    }
    if view.shape.len() != 2 || view.stride.len() != 2 {
        return Err(format!(
            "expected rank-2 BF16 view for {:?}, got shape={:?} stride={:?}",
            view.name, view.shape, view.stride
        )
        .into());
    }
    let rows = view.shape[0] as usize;
    let cols = view.shape[1] as usize;
    if view.stride != [cols as u64, 1] {
        return Err(format!(
            "BF16 view {:?} must be row-major contiguous, got shape={:?} stride={:?}",
            view.name, view.shape, view.stride
        )
        .into());
    }
    let expected_bytes = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| format!("BF16 view {:?} byte size overflow", view.name))?;
    if view.nbytes as usize != expected_bytes {
        return Err(format!(
            "BF16 view {:?} nbytes {} != expected {expected_bytes}",
            view.name, view.nbytes
        )
        .into());
    }
    Ok(TargetKind::Bf16 {
        view: ViewSpan {
            view_name: view.name.clone(),
            allocation: view.allocation,
            offset: view.offset,
            nbytes: expected_bytes,
        },
        rows,
        cols,
    })
}

fn validate_mxfp8_views(
    prefix: &str,
    by_name: &HashMap<&str, &PreparedWeightView>,
) -> Result<TargetKind> {
    let val_name = format!("{prefix}.values");
    let sr_name = format!("{prefix}.scale_rows");
    let sm_name = format!("{prefix}.scale_mma");
    let values = *by_name
        .get(val_name.as_str())
        .ok_or_else(|| format!("missing MXFP8 values view {val_name:?}"))?;
    let scale_rows = *by_name
        .get(sr_name.as_str())
        .ok_or_else(|| format!("missing MXFP8 scale_rows view {sr_name:?}"))?;
    let scale_mma = *by_name
        .get(sm_name.as_str())
        .ok_or_else(|| format!("missing MXFP8 scale_mma view {sm_name:?}"))?;

    if values.dtype != "float8_e4m3fn" || values.element_bytes != 1 {
        return Err(format!(
            "MXFP8 values view {val_name:?} expected float8_e4m3fn, got {:?}",
            values.dtype
        )
        .into());
    }
    if scale_rows.dtype != "float8_e8m0fnu" || scale_mma.dtype != "float8_e8m0fnu" {
        return Err(format!(
            "MXFP8 scale views for {prefix:?} expected float8_e8m0fnu, got ({:?}, {:?})",
            scale_rows.dtype, scale_mma.dtype
        )
        .into());
    }
    if values.shape.len() != 2 || values.stride.len() != 2 {
        return Err(format!(
            "MXFP8 values view {val_name:?} must be rank-2, got shape={:?}",
            values.shape
        )
        .into());
    }
    let rows = values.shape[0] as usize;
    let cols = values.shape[1] as usize;
    if values.stride != [cols as u64, 1] {
        return Err(format!(
            "MXFP8 values view {val_name:?} must be row-major contiguous, got stride={:?}",
            values.stride
        )
        .into());
    }
    if cols == 0 || !cols.is_multiple_of(32) {
        return Err(format!(
            "MXFP8 values view {val_name:?} cols={cols} must be a positive multiple of 32"
        )
        .into());
    }
    let k_blocks = cols / 32;
    let expected_val_bytes = rows * cols;
    let expected_scale_bytes = rows * k_blocks;
    if values.nbytes as usize != expected_val_bytes {
        return Err(format!(
            "MXFP8 values view {val_name:?} nbytes {} != {expected_val_bytes}",
            values.nbytes
        )
        .into());
    }
    // `scale_rows` is `[1, rows, k_blocks]` (or `[rows, k_blocks]`) contiguous.
    let valid_sr_shape = (scale_rows.shape == [1, rows as u64, k_blocks as u64]
        && scale_rows.stride == [(rows * k_blocks) as u64, k_blocks as u64, 1])
        || (scale_rows.shape == [rows as u64, k_blocks as u64]
            && scale_rows.stride == [k_blocks as u64, 1]);
    if !valid_sr_shape || scale_rows.nbytes as usize != expected_scale_bytes {
        return Err(format!(
            "MXFP8 scale_rows view {sr_name:?} layout mismatch: shape={:?} stride={:?} nbytes={}",
            scale_rows.shape, scale_rows.stride, scale_rows.nbytes
        )
        .into());
    }
    if scale_mma.shape.len() < 5 || scale_mma.stride.len() < 5 {
        return Err(format!(
            "MXFP8 scale_mma view {sm_name:?} must have >=5 dims, got shape={:?} stride={:?}",
            scale_mma.shape, scale_mma.stride
        )
        .into());
    }
    if scale_mma.shape[0] != 32 || scale_mma.shape[1] != 4 || scale_mma.shape[3] != 4 {
        return Err(format!(
            "MXFP8 scale_mma view {sm_name:?} unexpected tile shape {:?}",
            scale_mma.shape
        )
        .into());
    }
    let mma_strides = [
        scale_mma.stride[0],
        scale_mma.stride[1],
        scale_mma.stride[2],
        scale_mma.stride[3],
        scale_mma.stride[4],
    ];
    let min_mma_bytes = rows.div_ceil(128) * 128 * k_blocks.div_ceil(4) * 4;
    if (scale_mma.nbytes as usize) < min_mma_bytes {
        return Err(format!(
            "MXFP8 scale_mma view {sm_name:?} nbytes {} < minimum {min_mma_bytes}",
            scale_mma.nbytes
        )
        .into());
    }
    Ok(TargetKind::Mxfp8 {
        values: ViewSpan {
            view_name: val_name,
            allocation: values.allocation,
            offset: values.offset,
            nbytes: values.nbytes as usize,
        },
        scale_rows: ViewSpan {
            view_name: sr_name,
            allocation: scale_rows.allocation,
            offset: scale_rows.offset,
            nbytes: scale_rows.nbytes as usize,
        },
        scale_mma: ViewSpan {
            view_name: sm_name,
            allocation: scale_mma.allocation,
            offset: scale_mma.offset,
            nbytes: scale_mma.nbytes as usize,
        },
        rows,
        cols,
        k_blocks,
        mma_strides,
    })
}

/// Resolves 100% of `adapter.pairs` against `catalog`.
///
/// Fails closed if ANY LoRA pair fails to match a prepared weight view, has a shape/dtype/stride
/// mismatch, exceeds view bounds, or overlaps another pair on the same target rows.
pub fn resolve_lora_plan(
    adapter: &PeftAdapter,
    catalog: &PreparedWeightCatalog,
) -> Result<ResolvedLoraPlan> {
    let mut by_name: HashMap<&str, &PreparedWeightView> = HashMap::with_capacity(catalog.views.len());
    let mut by_source_tensor: HashMap<&str, (&PreparedWeightView, usize)> = HashMap::new();
    for view in &catalog.views {
        by_name.insert(view.name.as_str(), view);
        let mut running_rows = 0usize;
        for src in &view.sources {
            by_source_tensor
                .entry(src.tensor.as_str())
                .or_insert((view, running_rows));
            if src.concatenation_axis == 0 {
                let src_rows = src
                    .ranges
                    .first()
                    .map(|r| r.end.saturating_sub(r.begin) as usize)
                    .unwrap_or(0);
                running_rows += src_rows;
            }
        }
    }

    let mut groups_by_key: BTreeMap<String, ResolvedTargetGroup> = BTreeMap::new();
    let mut unmatched: Vec<String> = Vec::new();

    for pair in &adapter.pairs {
        let Some(found) = resolve_module_view(&pair.module, &by_name, &by_source_tensor) else {
            unmatched.push(pair.module.clone());
            continue;
        };
        let (group_key, row_offset, kind) = match found {
            ResolvedViewLookup::Bf16 {
                view_name,
                row_offset,
            } => {
                let view = *by_name.get(view_name.as_str()).unwrap();
                let kind = validate_bf16_view(view)?;
                (view_name, row_offset, kind)
            }
            ResolvedViewLookup::Mxfp8 { prefix, row_offset } => {
                let kind = validate_mxfp8_views(&prefix, &by_name)?;
                (format!("{prefix}.values"), row_offset, kind)
            }
        };

        if pair.in_features != kind.cols() {
            return Err(format!(
                "LoRA pair {:?} in_features={} != target view {:?} cols={}",
                pair.module,
                pair.in_features,
                kind.primary_name(),
                kind.cols()
            )
            .into());
        }
        let row_end = row_offset
            .checked_add(pair.out_features)
            .ok_or_else(|| format!("row range overflow for {:?}", pair.module))?;
        if row_end > kind.rows() {
            return Err(format!(
                "LoRA pair {:?} rows [{row_offset}..{row_end}) exceed target view {:?} rows={}",
                pair.module,
                kind.primary_name(),
                kind.rows()
            )
            .into());
        }

        let entry = groups_by_key
            .entry(group_key)
            .or_insert_with(|| ResolvedTargetGroup {
                kind,
                slices: Vec::new(),
            });
        entry.slices.push(BoundLoraSlice {
            row_offset,
            pair: pair.clone(),
        });
    }

    if !unmatched.is_empty() {
        let preview: Vec<&str> = unmatched.iter().take(5).map(String::as_str).collect();
        return Err(format!(
            "LoRA adapter has {} unmatched module(s) against PreparedWeightCatalog (first: {:?})",
            unmatched.len(),
            preview
        )
        .into());
    }

    let mut groups = Vec::with_capacity(groups_by_key.len());
    let mut matched_pairs = 0usize;
    let mut total_target_bytes = 0u64;
    for (_, mut group) in groups_by_key {
        group.slices.sort_by_key(|s| s.row_offset);
        for pair_win in group.slices.windows(2) {
            let prev_end = pair_win[0].row_offset + pair_win[0].pair.out_features;
            if prev_end > pair_win[1].row_offset {
                return Err(format!(
                    "overlapping LoRA row slices on {:?}: {:?} [{}..{prev_end}) vs {:?} [{}..)",
                    group.kind.primary_name(),
                    pair_win[0].pair.module,
                    pair_win[0].row_offset,
                    pair_win[1].pair.module,
                    pair_win[1].row_offset
                )
                .into());
            }
        }
        matched_pairs += group.slices.len();
        total_target_bytes = total_target_bytes.saturating_add(group.kind.total_bytes());
        groups.push(group);
    }

    Ok(ResolvedLoraPlan {
        groups,
        matched_pairs,
        total_target_bytes,
    })
}

// ============================================================================
// Pure CPU Patch Kernels (BF16 & MXFP8) — Used by Both Production & Unit Tests
// ============================================================================

/// Host-side raw bytes for one `ResolvedTargetGroup`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TargetBytes {
    Bf16(Vec<u8>),
    Mxfp8 {
        values: Vec<u8>,
        scale_rows: Vec<u8>,
        scale_mma: Vec<u8>,
    },
}

/// Computes `dst = base + eff_scale * (B @ A)` for a single BF16 target group.
pub fn patch_bf16_group(
    rows: usize,
    cols: usize,
    slices: &[BoundLoraSlice],
    base: &[u8],
    dst: &mut [u8],
    eff_scale: f32,
) {
    debug_assert_eq!(base.len(), rows * cols * 2);
    debug_assert_eq!(dst.len(), base.len());
    if dst.as_ptr() != base.as_ptr() {
        dst.copy_from_slice(base);
    }
    for slice in slices {
        let r = slice.pair.rank;
        let out_f = slice.pair.out_features;
        let in_f = slice.pair.in_features;
        debug_assert_eq!(in_f, cols);
        let a = &slice.pair.a;
        let b = &slice.pair.b;
        for local_row in 0..out_f {
            let global_row = slice.row_offset + local_row;
            let b_row = &b[local_row * r..(local_row + 1) * r];
            let byte_row = global_row * cols * 2;
            let base_row = &base[byte_row..byte_row + cols * 2];
            let dst_row = &mut dst[byte_row..byte_row + cols * 2];
            // Pre-scale b_row by eff_scale so inner loop is a tight rank-r dot product.
            let mut sb = [0.0f32; 64];
            let use_stack = r <= sb.len();
            if use_stack {
                for k in 0..r {
                    sb[k] = b_row[k] * eff_scale;
                }
            }
            for col in 0..cols {
                let mut delta = 0.0f32;
                if use_stack {
                    for k in 0..r {
                        delta += sb[k] * a[k * cols + col];
                    }
                } else {
                    for k in 0..r {
                        delta += (b_row[k] * eff_scale) * a[k * cols + col];
                    }
                }
                let off = col * 2;
                let orig = bf16_to_f32(u16::from_le_bytes([base_row[off], base_row[off + 1]]));
                let patched = f32_to_bf16_rne(orig + delta).to_le_bytes();
                dst_row[off] = patched[0];
                dst_row[off + 1] = patched[1];
            }
        }
    }
}

/// Computes `dst = quantize_mxfp8(dequant_mxfp8(base) + eff_scale * (B @ A))` for a single
/// MXFP8 target group, updating `values`, `scale_rows`, AND swizzled `scale_mma` identically.
#[allow(clippy::too_many_arguments)]
pub fn patch_mxfp8_group(
    rows: usize,
    cols: usize,
    k_blocks: usize,
    mma_strides: &[u64; 5],
    slices: &[BoundLoraSlice],
    base_values: &[u8],
    base_scale_rows: &[u8],
    base_scale_mma: &[u8],
    dst_values: &mut [u8],
    dst_scale_rows: &mut [u8],
    dst_scale_mma: &mut [u8],
    eff_scale: f32,
) {
    debug_assert_eq!(base_values.len(), rows * cols);
    debug_assert_eq!(base_scale_rows.len(), rows * k_blocks);
    debug_assert_eq!(dst_values.len(), base_values.len());
    debug_assert_eq!(dst_scale_rows.len(), base_scale_rows.len());
    debug_assert_eq!(dst_scale_mma.len(), base_scale_mma.len());
    dst_values.copy_from_slice(base_values);
    dst_scale_rows.copy_from_slice(base_scale_rows);
    dst_scale_mma.copy_from_slice(base_scale_mma);

    let fp8_lut = build_e4m3fn_lut();

    for slice in slices {
        let r = slice.pair.rank;
        let out_f = slice.pair.out_features;
        debug_assert_eq!(slice.pair.in_features, cols);
        let a = &slice.pair.a;
        let b = &slice.pair.b;
        let mut sb = [0.0f32; 64];
        let use_stack = r <= sb.len();
        let mut block_f32 = [0.0f32; 32];

        for local_row in 0..out_f {
            let m = slice.row_offset + local_row;
            let b_row = &b[local_row * r..(local_row + 1) * r];
            if use_stack {
                for k in 0..r {
                    sb[k] = b_row[k] * eff_scale;
                }
            }
            let val_row_off = m * cols;
            let sr_row_off = m * k_blocks;
            for kb in 0..k_blocks {
                let col_start = kb * 32;
                let base_scale = e8m0_to_f32(base_scale_rows[sr_row_off + kb]);
                let base_blk = &base_values[val_row_off + col_start..val_row_off + col_start + 32];
                for j in 0..32 {
                    let col = col_start + j;
                    let mut delta = 0.0f32;
                    if use_stack {
                        for k in 0..r {
                            delta += sb[k] * a[k * cols + col];
                        }
                    } else {
                        for k in 0..r {
                            delta += (b_row[k] * eff_scale) * a[k * cols + col];
                        }
                    }
                    let base_w = fp8_lut[usize::from(base_blk[j])] * base_scale;
                    block_f32[j] = base_w + delta;
                }
                let (new_e8m0, new_codes) = quantize_mxfp8_block_32(&block_f32);
                dst_values[val_row_off + col_start..val_row_off + col_start + 32]
                    .copy_from_slice(&new_codes);
                dst_scale_rows[sr_row_off + kb] = new_e8m0;
                let mma_idx = scale_mma_index(m, kb, mma_strides);
                dst_scale_mma[mma_idx] = new_e8m0;
            }
        }
    }
}

fn patch_group_into(
    group: &ResolvedTargetGroup,
    base: &TargetBytes,
    dst: &mut TargetBytes,
    eff_scale: f32,
) {
    match (&group.kind, base, dst) {
        (TargetKind::Bf16 { rows, cols, .. }, TargetBytes::Bf16(b), TargetBytes::Bf16(d)) => {
            patch_bf16_group(*rows, *cols, &group.slices, b, d, eff_scale);
        }
        (
            TargetKind::Mxfp8 {
                rows,
                cols,
                k_blocks,
                mma_strides,
                ..
            },
            TargetBytes::Mxfp8 {
                values: bv,
                scale_rows: bsr,
                scale_mma: bsm,
            },
            TargetBytes::Mxfp8 {
                values: dv,
                scale_rows: dsr,
                scale_mma: dsm,
            },
        ) => {
            patch_mxfp8_group(
                *rows,
                *cols,
                *k_blocks,
                mma_strides,
                &group.slices,
                bv,
                bsr,
                bsm,
                dv,
                dsr,
                dsm,
                eff_scale,
            );
        }
        _ => unreachable!("mismatched TargetKind / TargetBytes variant"),
    }
}

// ============================================================================
// Device Memory Backend (Real CUDA Driver + CPU Mock for Offline Unit Tests)
// ============================================================================

#[derive(Clone, Debug)]
enum DeviceTargetAddrs {
    Bf16 {
        addr: u64,
        nbytes: usize,
    },
    Mxfp8 {
        values_addr: u64,
        values_nbytes: usize,
        scale_rows_addr: u64,
        scale_rows_nbytes: usize,
        scale_mma_addr: u64,
        scale_mma_nbytes: usize,
    },
}

enum DeviceBackend {
    Cuda {
        driver: Arc<Driver>,
        context: Handle,
    },
    HostMock {
        /// Maps virtual base address -> mutable byte buffer.
        regions: Mutex<HashMap<u64, Vec<u8>>>,
    },
}

// SAFETY: CUDA contexts are bound explicitly via `cuCtxSetCurrent` before any driver call and
// `LoraPatcher` is always serialized behind a `Mutex` while the GPU worker is idle.
unsafe impl Send for DeviceBackend {}
unsafe impl Sync for DeviceBackend {}

impl DeviceBackend {
    fn download_into(&self, device_addr: u64, dst: &mut [u8]) -> Result<()> {
        match self {
            Self::Cuda { driver, context } => unsafe {
                driver.check("cuCtxSetCurrent", (driver.context_set)(*context))?;
                driver.check(
                    "cuMemcpyDtoH_v2",
                    (driver.download)(dst.as_mut_ptr() as *mut c_void, device_addr, dst.len()),
                )
            },
            Self::HostMock { regions } => {
                let guard = regions.lock().unwrap();
                let src = guard
                    .get(&device_addr)
                    .ok_or_else(|| format!("mock device addr 0x{device_addr:x} not found"))?;
                if src.len() != dst.len() {
                    return Err(format!(
                        "mock download len mismatch: {} != {}",
                        src.len(),
                        dst.len()
                    )
                    .into());
                }
                dst.copy_from_slice(src);
                Ok(())
            }
        }
    }

    fn upload_from(&self, device_addr: u64, src: &[u8]) -> Result<()> {
        match self {
            Self::Cuda { driver, context } => unsafe {
                driver.check("cuCtxSetCurrent", (driver.context_set)(*context))?;
                driver.check(
                    "cuMemcpyHtoD_v2",
                    (driver.upload)(device_addr, src.as_ptr() as *const c_void, src.len()),
                )
            },
            Self::HostMock { regions } => {
                let mut guard = regions.lock().unwrap();
                let dst = guard
                    .get_mut(&device_addr)
                    .ok_or_else(|| format!("mock device addr 0x{device_addr:x} not found"))?;
                if dst.len() != src.len() {
                    return Err(format!(
                        "mock upload len mismatch: {} != {}",
                        dst.len(),
                        src.len()
                    )
                    .into());
                }
                dst.copy_from_slice(src);
                Ok(())
            }
        }
    }

    fn sync(&self) -> Result<()> {
        match self {
            Self::Cuda { driver, context } => unsafe {
                driver.check("cuCtxSetCurrent", (driver.context_set)(*context))?;
                driver.check("cuCtxSynchronize", (driver.context_sync)())
            },
            Self::HostMock { .. } => Ok(()),
        }
    }
}

// ============================================================================
// Live In-Place VRAM LoRA Patcher (2-Buffer Host Cache + Bounded <= 8 Threads)
// ============================================================================

/// Owns the pristine base VRAM snapshot (`~1.596 GiB` in host RAM, `0` extra VRAM),
/// resolved PEFT pairs, and 1 cached non-zero scale buffer for fast idle toggle/ramp.
pub struct LoraPatcher {
    adapter_path: PathBuf,
    config: PeftAdapterConfig,
    groups: Vec<ResolvedTargetGroup>,
    device_addrs: Vec<DeviceTargetAddrs>,
    backend: DeviceBackend,
    base_buffers: Vec<TargetBytes>,
    cached: Option<(f32, Vec<TargetBytes>)>,
    current_scale: f32,
    matched_pairs: usize,
    target_bytes: u64,
    last_apply_ms: f64,
}

impl LoraPatcher {
    /// Loads the PEFT adapter from `adapter_dir`, resolves all pairs against `catalog`,
    /// resolves device addresses via `resolve_alloc(alloc_index) -> (device_base_addr, nbytes)`,
    /// snapshots pristine VRAM base bytes once via `cuMemcpyDtoH_v2`, verifies the MXFP8
    /// `scale_rows <-> scale_mma` swizzle invariant (`0` mismatches), and applies `initial_scale`
    /// if non-zero.
    pub(super) fn load_on_cuda(
        adapter_dir: &Path,
        initial_scale: f32,
        catalog: &PreparedWeightCatalog,
        driver: Arc<Driver>,
        context: Handle,
        resolve_alloc: impl Fn(u64) -> Result<(u64, usize)>,
    ) -> Result<Self> {
        let backend = DeviceBackend::Cuda { driver, context };
        Self::load_with_backend(adapter_dir, initial_scale, catalog, backend, resolve_alloc)
    }

    #[doc(hidden)]
    pub fn load_on_mock(
        adapter_dir: &Path,
        initial_scale: f32,
        catalog: &PreparedWeightCatalog,
        regions: HashMap<u64, Vec<u8>>,
        resolve_alloc: impl Fn(u64) -> Result<(u64, usize)>,
    ) -> Result<Self> {
        let backend = DeviceBackend::HostMock {
            regions: Mutex::new(regions),
        };
        Self::load_with_backend(adapter_dir, initial_scale, catalog, backend, resolve_alloc)
    }

    fn load_with_backend(
        adapter_dir: &Path,
        initial_scale: f32,
        catalog: &PreparedWeightCatalog,
        backend: DeviceBackend,
        resolve_alloc: impl Fn(u64) -> Result<(u64, usize)>,
    ) -> Result<Self> {
        if !initial_scale.is_finite() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "lora_scale must be a finite float",
            ));
        }
        let adapter = load_peft_adapter(adapter_dir)?;
        let plan = resolve_lora_plan(&adapter, catalog)?;

        let resolve_span = |span: &ViewSpan| -> Result<u64> {
            let (base_addr, alloc_nbytes) = resolve_alloc(span.allocation)?;
            let end = span
                .offset
                .checked_add(span.nbytes as u64)
                .ok_or_else(|| format!("view {:?} offset overflow", span.view_name))?;
            if end > alloc_nbytes as u64 {
                return Err(format!(
                    "view {:?} [{:#x}..{:#x}) exceeds allocation {} size {:#x}",
                    span.view_name, span.offset, end, span.allocation, alloc_nbytes
                )
                .into());
            }
            base_addr
                .checked_add(span.offset)
                .ok_or_else(|| format!("view {:?} device address overflow", span.view_name).into())
        };

        let mut device_addrs = Vec::with_capacity(plan.groups.len());
        let mut base_buffers = Vec::with_capacity(plan.groups.len());

        backend.sync()?;
        for group in &plan.groups {
            match &group.kind {
                TargetKind::Bf16 { view, .. } => {
                    let addr = resolve_span(view)?;
                    let mut buf = vec![0u8; view.nbytes];
                    backend.download_into(addr, &mut buf)?;
                    device_addrs.push(DeviceTargetAddrs::Bf16 {
                        addr,
                        nbytes: view.nbytes,
                    });
                    base_buffers.push(TargetBytes::Bf16(buf));
                }
                TargetKind::Mxfp8 {
                    values,
                    scale_rows,
                    scale_mma,
                    rows,
                    k_blocks,
                    mma_strides,
                    ..
                } => {
                    let values_addr = resolve_span(values)?;
                    let scale_rows_addr = resolve_span(scale_rows)?;
                    let scale_mma_addr = resolve_span(scale_mma)?;
                    let mut v_buf = vec![0u8; values.nbytes];
                    let mut sr_buf = vec![0u8; scale_rows.nbytes];
                    let mut sm_buf = vec![0u8; scale_mma.nbytes];
                    backend.download_into(values_addr, &mut v_buf)?;
                    backend.download_into(scale_rows_addr, &mut sr_buf)?;
                    backend.download_into(scale_mma_addr, &mut sm_buf)?;
                    // Verify MXFP8 `scale_rows <-> scale_mma` swizzle invariant BEFORE writing a single byte!
                    verify_mxfp8_scale_swizzle(
                        &values.view_name,
                        *rows,
                        *k_blocks,
                        &sr_buf,
                        &sm_buf,
                        mma_strides,
                    )?;
                    device_addrs.push(DeviceTargetAddrs::Mxfp8 {
                        values_addr,
                        values_nbytes: values.nbytes,
                        scale_rows_addr,
                        scale_rows_nbytes: scale_rows.nbytes,
                        scale_mma_addr,
                        scale_mma_nbytes: scale_mma.nbytes,
                    });
                    base_buffers.push(TargetBytes::Mxfp8 {
                        values: v_buf,
                        scale_rows: sr_buf,
                        scale_mma: sm_buf,
                    });
                }
            }
        }

        let mut patcher = Self {
            adapter_path: adapter.adapter_path,
            config: adapter.config,
            groups: plan.groups,
            device_addrs,
            backend,
            base_buffers,
            cached: None,
            current_scale: 0.0,
            matched_pairs: plan.matched_pairs,
            target_bytes: plan.total_target_bytes,
            last_apply_ms: 0.0,
        };

        let norm_initial = if initial_scale == 0.0 { 0.0 } else { initial_scale };
        if norm_initial != 0.0 {
            let _ = patcher.apply_scale(norm_initial)?;
        }
        Ok(patcher)
    }

    pub fn status(&self) -> LoraStatus {
        LoraStatus {
            enabled: true,
            adapter_path: Some(self.adapter_path.display().to_string()),
            scale: self.current_scale,
            effective_scale: self.config.effective_scale(self.current_scale),
            rank: self.config.r,
            lora_alpha: self.config.lora_alpha,
            matched_pairs: self.matched_pairs,
            target_bytes: self.target_bytes,
            last_apply_ms: self.last_apply_ms,
            cached_scale: self.cached.as_ref().map(|(s, _)| *s),
        }
    }

    fn upload_buffers(&self, buffers: &[TargetBytes]) -> Result<()> {
        for (addrs, buf) in self.device_addrs.iter().zip(buffers.iter()) {
            match (addrs, buf) {
                (DeviceTargetAddrs::Bf16 { addr, nbytes }, TargetBytes::Bf16(bytes)) => {
                    debug_assert_eq!(bytes.len(), *nbytes);
                    self.backend.upload_from(*addr, bytes)?;
                }
                (
                    DeviceTargetAddrs::Mxfp8 {
                        values_addr,
                        values_nbytes,
                        scale_rows_addr,
                        scale_rows_nbytes,
                        scale_mma_addr,
                        scale_mma_nbytes,
                    },
                    TargetBytes::Mxfp8 {
                        values,
                        scale_rows,
                        scale_mma,
                    },
                ) => {
                    debug_assert_eq!(values.len(), *values_nbytes);
                    debug_assert_eq!(scale_rows.len(), *scale_rows_nbytes);
                    debug_assert_eq!(scale_mma.len(), *scale_mma_nbytes);
                    self.backend.upload_from(*values_addr, values)?;
                    self.backend.upload_from(*scale_rows_addr, scale_rows)?;
                    self.backend.upload_from(*scale_mma_addr, scale_mma)?;
                }
                _ => unreachable!("mismatched DeviceTargetAddrs / TargetBytes"),
            }
        }
        self.backend.sync()
    }

    /// Applies `new_scale` in place to VRAM (caller MUST ensure GPU quiescence first!):
    /// - `new_scale == 0.0`: pure HtoD restore of pristine `base_buffers` (`cache_hit = true`).
    /// - `new_scale == cached_scale`: pure HtoD upload of `cached` (`cache_hit = true`).
    /// - Otherwise: computes `W_base + eff_scale * (B @ A)` across bounded `<= 8` CPU threads,
    ///   updates `cached`, and uploads via HtoD (`cache_hit = false`).
    pub fn apply_scale(&mut self, new_scale: f32) -> Result<LoraScaleResponse> {
        if !new_scale.is_finite() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "scale must be a finite float",
            ));
        }
        let scale = if new_scale == 0.0 { 0.0 } else { new_scale };
        let started = Instant::now();
        let cache_hit;

        if scale == 0.0 {
            self.upload_buffers(&self.base_buffers)?;
            cache_hit = true;
        } else if let Some((cached_s, cached_bufs)) = self.cached.as_ref()
            && cached_s.to_bits() == scale.to_bits()
        {
            self.upload_buffers(cached_bufs)?;
            cache_hit = true;
        } else {
            let eff_scale = self.config.effective_scale(scale);
            // Allocate once lazily, then reuse in-place so host RAM never exceeds 2x footprint.
            let mut dst_bufs = match self.cached.take() {
                Some((_, bufs)) => bufs,
                None => self.base_buffers.clone(),
            };
            let groups = &self.groups;
            let base_bufs = &self.base_buffers;
            let n_groups = groups.len();
            let n_threads = n_groups.min(LORA_MAX_COMPUTE_THREADS).max(1);
            let next_idx = AtomicUsize::new(0);
            let dst_slots: Vec<Mutex<&mut TargetBytes>> =
                dst_bufs.iter_mut().map(Mutex::new).collect();

            std::thread::scope(|s| {
                for _ in 0..n_threads {
                    let next_idx = &next_idx;
                    let dst_slots = &dst_slots;
                    s.spawn(move || loop {
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= n_groups {
                            break;
                        }
                        let mut guard = dst_slots[idx].lock().unwrap();
                        patch_group_into(&groups[idx], &base_bufs[idx], &mut guard, eff_scale);
                    });
                }
            });
            drop(dst_slots);

            self.upload_buffers(&dst_bufs)?;
            self.cached = Some((scale, dst_bufs));
            cache_hit = false;
        }

        let apply_ms = started.elapsed().as_secs_f64() * 1000.0;
        self.current_scale = scale;
        self.last_apply_ms = apply_ms;
        Ok(LoraScaleResponse {
            status: self.status(),
            apply_ms,
            cache_hit,
        })
    }

    #[doc(hidden)]
    pub fn mock_read_region(&self, addr: u64) -> Vec<u8> {
        match &self.backend {
            DeviceBackend::HostMock { regions } => regions.lock().unwrap()[&addr].clone(),
            DeviceBackend::Cuda { .. } => unreachable!(),
        }
    }
}

/// Reads an unverified `PreparedWeightCatalog` directly from a local core directory's
/// `model.safetensors` (`flare.manifest`) for offline validation and testing (zero GPU needed).
pub fn read_unverified_prepared_weight_catalog(
    core_dir: &Path,
    rank: u32,
) -> Result<PreparedWeightCatalog> {
    use prost::Message as _;
    let primary = if core_dir.is_dir() {
        core_dir.join("model.safetensors")
    } else {
        core_dir.to_path_buf()
    };
    let metadata = crate::core::reader::Metadata::open(&primary)?;
    let envelope = crate::core::protection::envelope(&metadata.envelope)?;
    let body_store = metadata.body_store();
    for signed in &envelope.ranks {
        let raw = crate::core::protection::read_rank_body(signed, Some(body_store.as_ref()))?;
        let body = crate::core::schema::wire::RankBody::decode(raw.as_ref())
            .map_err(|e| format!("invalid rank body: {e}"))?;
        if body.rank == rank {
            let catalog = crate::core::prepared_weights::catalog(&body)?
                .ok_or_else(|| format!("rank {rank} lacks a PreparedWeightCatalog"))?;
            return Ok(catalog.into_owned());
        }
    }
    Err(format!("manifest missing rank {rank}").into())
}

// ============================================================================
// Comprehensive Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn write_test_safetensors(
        dir: &Path,
        r: u32,
        lora_alpha: f32,
        tensors: &[(&str, &str, &[usize], &[u8])],
    ) {
        let cfg = serde_json::json!({
            "r": r,
            "lora_alpha": lora_alpha,
            "use_rslora": false
        });
        std::fs::write(
            dir.join("adapter_config.json"),
            serde_json::to_vec(&cfg).unwrap(),
        )
        .unwrap();

        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for &(name, dtype, shape, bytes) in tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            let end = data.len();
            header.insert(
                name.to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + data.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&data);
        std::fs::write(dir.join("adapter_model.safetensors"), file_bytes).unwrap();
    }

    fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn fp8_e4m3fn_and_mxfp8_block_and_swizzle_round_trip() {
        // 1. Exhaustive check of all 256 E4M3FN codes.
        assert!(e4m3fn_to_f32(0x7F).is_nan());
        assert!(e4m3fn_to_f32(0xFF).is_nan());
        assert_eq!(e4m3fn_to_f32(0x00), 0.0);
        assert_eq!(e4m3fn_to_f32(0x80), -0.0);
        assert_eq!(e4m3fn_to_f32(0x01), 1.0 / 512.0); // min pos subnormal
        assert_eq!(e4m3fn_to_f32(0x07), 7.0 / 512.0); // max subnormal
        assert_eq!(e4m3fn_to_f32(0x08), 1.0 / 64.0); // min pos normal
        assert_eq!(e4m3fn_to_f32(0x7E), 448.0); // max normal
        assert_eq!(e4m3fn_to_f32(0xFE), -448.0);

        for code in 0u8..=255 {
            if (code & 0x7F) == 0x7F {
                assert_eq!(f32_to_e4m3fn_rne(f32::NAN), 0x7F);
                continue;
            }
            let v = e4m3fn_to_f32(code);
            let back = f32_to_e4m3fn_rne(v);
            assert_eq!(back, code, "E4M3FN round-trip mismatch for code 0x{code:02x} (v={v})");
        }
        // Saturation at +-448.0 (no Inf in E4M3FN)
        assert_eq!(f32_to_e4m3fn_rne(500.0), 0x7E);
        assert_eq!(f32_to_e4m3fn_rne(f32::INFINITY), 0x7E);
        assert_eq!(f32_to_e4m3fn_rne(-500.0), 0xFE);
        assert_eq!(f32_to_e4m3fn_rne(f32::NEG_INFINITY), 0xFE);
        // Subnormal-to-normal RNE tie carry: midpoint between 7/512 and 8/512 is 7.5/512 -> ties to even 8/512 (0x08).
        assert_eq!(f32_to_e4m3fn_rne(7.5 / 512.0), 0x08);
        // Zero-to-subnormal RNE tie: 0.5/512 -> ties to even 0 (0x00); 1.5/512 -> ties to even 2/512 (0x02).
        assert_eq!(f32_to_e4m3fn_rne(0.5 / 512.0), 0x00);
        assert_eq!(f32_to_e4m3fn_rne(1.5 / 512.0), 0x02);

        // 2. E8M0 + MXFP8 block quantize/dequantize (including exact zero block).
        assert_eq!(e8m0_to_f32(0), 0.0);
        assert_eq!(e8m0_to_f32(127), 1.0);
        assert_eq!(e8m0_to_f32(128), 2.0);
        assert_eq!(e8m0_to_f32(126), 0.5);

        let (z_scale, z_codes) = quantize_mxfp8_block_32(&[0.0; 32]);
        assert_eq!(z_scale, 127);
        assert_eq!(z_codes, [0u8; 32]);

        let mut blk = [0.0f32; 32];
        for (i, slot) in blk.iter_mut().enumerate() {
            *slot = ((i as f32) - 15.5) * 0.125;
        }
        let (sc, codes) = quantize_mxfp8_block_32(&blk);
        let sc_f = e8m0_to_f32(sc);
        for (i, &c) in codes.iter().enumerate() {
            let rec = e4m3fn_to_f32(c) * sc_f;
            assert!(
                (rec - blk[i]).abs() <= 0.15,
                "MXFP8 block[{i}] err too large: orig={} rec={rec}",
                blk[i]
            );
        }

        // 3. `scale_rows <-> scale_mma` swizzle round-trip (`rows=256, k_blocks=8`).
        let rows = 256usize;
        let k_blocks = 8usize;
        let mma_strides = [16u64, 4, (k_blocks / 4 * 512) as u64, 1, 512];
        let mut scale_rows = vec![0u8; rows * k_blocks];
        let mut scale_mma = vec![0u8; rows * k_blocks];
        for m in 0..rows {
            for kb in 0..k_blocks {
                let v = (((m * 13 + kb * 7) % 200) + 20) as u8;
                scale_rows[m * k_blocks + kb] = v;
                scale_mma[scale_mma_index(m, kb, &mma_strides)] = v;
            }
        }
        verify_mxfp8_scale_swizzle("test_swizzle", rows, k_blocks, &scale_rows, &scale_mma, &mma_strides)
            .unwrap();
        // Corrupting 1 byte in scale_mma must fail closed!
        scale_mma[17] ^= 1;
        assert!(
            verify_mxfp8_scale_swizzle("test_swizzle", rows, k_blocks, &scale_rows, &scale_mma, &mma_strides)
                .is_err()
        );
    }

    #[test]
    fn bf16_patch_mxfp8_patch_and_zero_scale_identity_restore() {
        let dir = tempfile::tempdir().unwrap();
        // Adapter with 1 BF16 pair (input_mix_weight_down [4, 8]) + 1 MXFP8 pair (o_proj [128, 128])
        let r = 2usize;
        let bf16_a: Vec<f32> = (0..(r * 8)).map(|i| (i as f32 + 1.0) * 0.05).collect();
        let bf16_b: Vec<f32> = (0..(4 * r)).map(|i| (i as f32 - 3.5) * 0.1).collect();
        let mx_a: Vec<f32> = (0..(r * 128)).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();
        let mx_b: Vec<f32> = (0..(128 * r)).map(|i| ((i % 13) as f32 - 6.0) * 0.01).collect();

        write_test_safetensors(
            dir.path(),
            r as u32,
            4.0, // alpha=4, r=2 -> eff_scale = user_scale * 2.0
            &[
                (
                    "base_model.model.model.language_model.hyper_connection_mixer.input_mix_weight_down.lora_A.weight",
                    "F32",
                    &[r, 8],
                    &f32s_to_bytes(&bf16_a),
                ),
                (
                    "base_model.model.model.language_model.hyper_connection_mixer.input_mix_weight_down.lora_B.weight",
                    "F32",
                    &[4, r],
                    &f32s_to_bytes(&bf16_b),
                ),
                (
                    "base_model.model.model.language_model.layers.3.self_attn.o_proj.lora_A.weight",
                    "F32",
                    &[r, 128],
                    &f32s_to_bytes(&mx_a),
                ),
                (
                    "base_model.model.model.language_model.layers.3.self_attn.o_proj.lora_B.weight",
                    "F32",
                    &[128, r],
                    &f32s_to_bytes(&mx_b),
                ),
            ],
        );

        let mma_strides = [16u64, 4, 512, 1, 512];
        let catalog = PreparedWeightCatalog {
            version: 1,
            views: vec![
                PreparedWeightView {
                    name: "weights.tree.model.language_model.hyper_connection_mixer.input_mix_weight_down.weight".into(),
                    dtype: "bfloat16".into(),
                    element_bytes: 2,
                    shape: vec![4, 8],
                    stride: vec![8, 1],
                    allocation: 0,
                    offset: 0,
                    nbytes: 64,
                    ..Default::default()
                },
                PreparedWeightView {
                    name: "weights.layers[3].attention['o_proj'].weight.values".into(),
                    dtype: "float8_e4m3fn".into(),
                    element_bytes: 1,
                    shape: vec![128, 128],
                    stride: vec![128, 1],
                    allocation: 1,
                    offset: 0,
                    nbytes: 128 * 128,
                    ..Default::default()
                },
                PreparedWeightView {
                    name: "weights.layers[3].attention['o_proj'].weight.scale_rows".into(),
                    dtype: "float8_e8m0fnu".into(),
                    element_bytes: 1,
                    shape: vec![1, 128, 4],
                    stride: vec![512, 4, 1],
                    allocation: 2,
                    offset: 0,
                    nbytes: 512,
                    ..Default::default()
                },
                PreparedWeightView {
                    name: "weights.layers[3].attention['o_proj'].weight.scale_mma".into(),
                    dtype: "float8_e8m0fnu".into(),
                    element_bytes: 1,
                    shape: vec![32, 4, 1, 4, 1, 1],
                    stride: vec![16, 4, 512, 1, 512, 512],
                    allocation: 3,
                    offset: 0,
                    nbytes: 512,
                    ..Default::default()
                },
            ],
            unavailable: vec![],
        };

        // Pristine BF16 + MXFP8 VRAM bytes
        let mut bf16_orig = Vec::with_capacity(64);
        for i in 0..32 {
            bf16_orig.extend_from_slice(&f32_to_bf16_rne((i as f32) * 0.25 - 4.0).to_le_bytes());
        }
        let mut mx_vals_orig = vec![0u8; 128 * 128];
        let mut mx_sr_orig = vec![0u8; 512];
        let mut mx_sm_orig = vec![0u8; 512];
        for m in 0..128 {
            for kb in 0..4 {
                let mut blk = [0.0f32; 32];
                for j in 0..32 {
                    blk[j] = (((m + kb * 32 + j) % 29) as f32 - 14.0) * 0.05;
                }
                let (sc, codes) = quantize_mxfp8_block_32(&blk);
                mx_vals_orig[m * 128 + kb * 32..m * 128 + kb * 32 + 32].copy_from_slice(&codes);
                mx_sr_orig[m * 4 + kb] = sc;
                mx_sm_orig[scale_mma_index(m, kb, &mma_strides)] = sc;
            }
        }

        let mut regions = HashMap::new();
        regions.insert(0x1000, bf16_orig.clone());
        regions.insert(0x2000, mx_vals_orig.clone());
        regions.insert(0x3000, mx_sr_orig.clone());
        regions.insert(0x4000, mx_sm_orig.clone());

        let mut patcher = LoraPatcher::load_on_mock(dir.path(), 0.5, &catalog, regions, |alloc| {
            match alloc {
                0 => Ok((0x1000, 64)),
                1 => Ok((0x2000, 128 * 128)),
                2 => Ok((0x3000, 512)),
                3 => Ok((0x4000, 512)),
                _ => Err("bad alloc".into()),
            }
        })
        .unwrap();

        let st = patcher.status();
        assert!(st.enabled);
        assert_eq!(st.scale, 0.5);
        assert_eq!(st.effective_scale, 1.0); // 0.5 * (4.0 / 2.0)
        assert_eq!(st.matched_pairs, 2);
        assert_eq!(st.cached_scale, Some(0.5));

        // Verify exact BF16 patched values (eff_scale = 1.0).
        let patched_bf16 = patcher.mock_read_region(0x1000);
        assert_ne!(patched_bf16, bf16_orig);
        for row in 0..4 {
            for col in 0..8 {
                let off = (row * 8 + col) * 2;
                let orig = bf16_to_f32(u16::from_le_bytes([bf16_orig[off], bf16_orig[off + 1]]));
                let delta = bf16_b[row * 2] * bf16_a[col] + bf16_b[row * 2 + 1] * bf16_a[8 + col];
                let expected = f32_to_bf16_rne(orig + delta);
                let got = u16::from_le_bytes([patched_bf16[off], patched_bf16[off + 1]]);
                assert_eq!(got, expected, "BF16 mismatch at ({row}, {col})");
            }
        }

        // Verify MXFP8 swizzle invariant STILL holds after patching!
        let patched_sr = patcher.mock_read_region(0x3000);
        let patched_sm = patcher.mock_read_region(0x4000);
        verify_mxfp8_scale_swizzle("patched_o_proj", 128, 4, &patched_sr, &patched_sm, &mma_strides)
            .unwrap();

        // Toggle to 0.0 -> cache_hit == true, BIT-EXACT restore of pristine bytes!
        let r0 = patcher.apply_scale(0.0).unwrap();
        assert!(r0.cache_hit);
        assert_eq!(r0.status.scale, 0.0);
        assert_eq!(r0.status.effective_scale, 0.0);
        assert_eq!(patcher.mock_read_region(0x1000), bf16_orig);
        assert_eq!(patcher.mock_read_region(0x2000), mx_vals_orig);
        assert_eq!(patcher.mock_read_region(0x3000), mx_sr_orig);
        assert_eq!(patcher.mock_read_region(0x4000), mx_sm_orig);

        // Toggle back to 0.5 -> cache_hit == true (2-buffer cache!), exact patched bytes restored!
        let r1 = patcher.apply_scale(0.5).unwrap();
        assert!(r1.cache_hit);
        assert_eq!(patcher.mock_read_region(0x1000), patched_bf16);

        // New scale 0.25 -> cache_hit == false, updates cached_scale to 0.25.
        let r2 = patcher.apply_scale(0.25).unwrap();
        assert!(!r2.cache_hit);
        assert_eq!(r2.status.cached_scale, Some(0.25));
        assert_eq!(r2.status.effective_scale, 0.5);
    }

    #[test]
    fn safetensors_loader_strips_prefix_and_fails_closed_on_unmatched_key() {
        let dir = tempfile::tempdir().unwrap();
        let a = f32s_to_bytes(&[1.0; 16]);
        let b = f32s_to_bytes(&[2.0; 8]);
        write_test_safetensors(
            dir.path(),
            2,
            16.0,
            &[
                (
                    "base_model.model.model.language_model.layers.0.mlp.nonexistent_proj.lora_A.weight",
                    "F32",
                    &[2, 8],
                    &a,
                ),
                (
                    "base_model.model.model.language_model.layers.0.mlp.nonexistent_proj.lora_B.weight",
                    "F32",
                    &[4, 2],
                    &b,
                ),
            ],
        );
        let adapter = load_peft_adapter(dir.path()).unwrap();
        assert_eq!(adapter.pairs.len(), 1);
        assert_eq!(
            adapter.pairs[0].module,
            "model.language_model.layers.0.mlp.nonexistent_proj"
        );
        let empty_catalog = PreparedWeightCatalog::default();
        let err = resolve_lora_plan(&adapter, &empty_catalog).unwrap_err();
        assert!(
            err.to_string().contains("unmatched"),
            "expected fail-closed unmatched error, got: {err}"
        );
    }

    #[test]
    fn warmind_catalog_matches_peft_v4_nomoe_312_of_312_exact_bytes() {
        let adapter_dir =
            Path::new("/mnt/weights/ai/kvlink/hf_kvlink_glue_dpo_qwen4_35b_a3b/peft_v4_nomoe");
        let warmind_dir =
            Path::new("/mnt/weights/ai/flare/models/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202");
        if !adapter_dir.exists() || !warmind_dir.exists() {
            return;
        }
        let adapter = load_peft_adapter(adapter_dir).unwrap();
        assert_eq!(adapter.config.r, 8);
        assert_eq!(adapter.config.lora_alpha, 16.0);
        assert_eq!(adapter.pairs.len(), 312);

        let catalog = read_unverified_prepared_weight_catalog(warmind_dir, 0).unwrap();
        let plan = resolve_lora_plan(&adapter, &catalog).unwrap();
        assert_eq!(plan.matched_pairs, 312);
        assert_eq!(plan.total_target_bytes, 1_713_635_328);
    }
}
