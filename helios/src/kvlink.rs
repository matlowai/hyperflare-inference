/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! KVLink Phase 2: VRAM-resident SM120 `KVB2-FP8` GPU-to-GPU brick compose engine,
//! `BrickRegistry` with `core_parameters` manifold isolation, and `/v1/kv/*` DTOs.

use std::{
    collections::{HashMap, VecDeque},
    ffi::{CStr, c_void},
    path::{Component, Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

use blake2::{
    Blake2b, Digest,
    digest::consts::{U16, U32},
};
use flare_selene::{CacheGeometry, CheckpointId, PageId, StateSlotId};

use crate::{
    AdmissionError, Error, ExecutionError, Result,
    cuda::{DeviceBuffer, Event, LoadedModule, Stream},
    model::{CoreParameters, contract::PreparedContract},
};

pub mod kvb3;
pub use kvb3::*;

/// Pre-compiled 0-spill SM120 (`sm_120a`) CUDA cubin implementing:
/// - `kvb2_mount_k_mrope_fp8`
/// - `kvb2_shift_compressed_k_mrope`
/// - `kvb2_compose_gdn_state`
/// - `kvb2_shift_main_k_fp8_inplace`
/// - `kvb2_batch_copy_shift_main_k_fp8`
/// - `kvb2_batch_copy_pages_u128`
/// - `kvb2_batch_copy_shift_selector_bf16`
/// - `kvb2_batch_compose_gdn_state`
/// - `kvb2_batch_stitch_local_rings`
pub const KVB2_FP8_MROPE_SHIFT_CUBIN: &[u8] = include_bytes!("kvlink/kvb2_fp8_mrope_shift.cubin");

/// Default reusable GPU descriptor staging buffer size (1 MiB, allocated lazily once).
pub const KVLINK_STAGING_MIN_BYTES: usize = 1 << 20;

/// Default page alignment (`64` tokens = `16 × kpool(4)` records).
pub const KVLINK_PAGE_TOKENS: usize = 64;
/// Default normalized `DECAY_BLEND` weight `gamma` for GDN `S` composition.
pub const DEFAULT_DECAY_BLEND_GAMMA: f32 = 0.65;
/// Default Qwen4 `main_k_cache` head dimension (`256` = `64` rotary + `192` NoPE).
pub const QWEN4_HEAD_DIM: i32 = 256;
/// Default Qwen4 partial RoPE rotary dim (`25%` of `head_dim = 256`).
pub const QWEN4_ROTARY_DIM: i32 = 64;
/// Default Qwen4 RoPE theta (`1e7`).
pub const QWEN4_ROPE_THETA: f32 = 1e7;
/// Default Qwen4 interleaved 3-axis MRoPE sections `(11, 11, 10)`.
pub const QWEN4_MROPE_SECTIONS: [i32; 3] = [11, 11, 10];
/// Default Qwen4 QSA `compressed_k_cache` records per 64-token page (`64 / 4 = 16`).
pub const QWEN4_COMPRESSED_RECORDS_PER_PAGE: i32 = 16;
/// Selene `CodecField.encoding` wire ID for raw opaque byte scalars (`consumed_tokens`, etc.).
pub const CODEC_ENCODING_BYTES: u32 = 0;
/// Selene `CodecField.encoding` wire ID for FP32 `(H, 128, 128)` GDN recurrent matrices (`Float32Matrix128`).
pub const CODEC_ENCODING_FLOAT32_MATRIX_128: u32 = 1;
/// Selene `CodecField.encoding` wire ID for BF16 tensors (`qsa.{L}.raw_keys`, `last_hidden`, etc.).
pub const CODEC_ENCODING_BFLOAT16: u32 = 2;

/// ELF machine ID for NVIDIA CUDA cubins (`EM_CUDA`).
const EM_CUDA: u16 = 190;
/// Magic header for atomic self-describing `.kvb2` offloaded brick files on NVMe.
pub const KVB2_OFFLOAD_MAGIC: &[u8; 8] = b"KVB2OFFL";
/// Binary container format version for `.kvb2` offloaded brick files.
pub const KVB2_OFFLOAD_VERSION: u32 = 1;
/// Default NVMe directory for immutable offloaded `.kvb2` bricks (strictly under `/mnt/weights`).
pub const DEFAULT_NVME_OFFLOAD_DIR: &str = "/mnt/weights/ai/kvlink/offload_bricks";
/// Default rolling 24h SSD write cap (`20 GiB`) when Selene disk cache cap is not configured.
pub const DEFAULT_NVME_TBW_24H_CAP_BYTES: u64 = 20 * 1024 * 1024 * 1024;
/// Minimum host `MemAvailable` floor (`14 GiB`) enforced before accepting RAM brick offloads.
pub const MIN_RAM_AVAILABLE_BYTES: u64 = 14 * 1024 * 1024 * 1024;
const TBW_WINDOW: Duration = Duration::from_secs(24 * 60 * 60);
static OFFLOAD_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Parsed summary of an embedded NVIDIA CUDA ELF cubin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CubinInfo {
    pub size_bytes: usize,
    pub elf_class: u8,
    pub elf_data: u8,
    pub machine: u16,
    pub section_count: u16,
}

/// Validates that `bytes` is a 64-bit little-endian NVIDIA CUDA ELF cubin (`EM_CUDA = 190`).
pub fn validate_cubin_elf(bytes: &[u8]) -> Result<CubinInfo> {
    if bytes.len() < 64 {
        return Err("cubin image is truncated (< 64-byte ELF64 header)".into());
    }
    if &bytes[0..4] != b"\x7fELF" {
        return Err("cubin image does not begin with ELF magic".into());
    }
    let elf_class = bytes[4];
    let elf_data = bytes[5];
    if elf_class != 2 || elf_data != 1 {
        return Err(format!(
            "cubin ELF must be 64-bit little-endian (got class={elf_class}, data={elf_data})"
        )
        .into());
    }
    let machine = u16::from_le_bytes([bytes[18], bytes[19]]);
    if machine != EM_CUDA {
        return Err(format!(
            "cubin ELF machine must be EM_CUDA ({EM_CUDA}), got {machine}"
        )
        .into());
    }
    let section_count = u16::from_le_bytes([bytes[60], bytes[61]]);
    if section_count == 0 {
        return Err("cubin ELF contains zero sections".into());
    }
    Ok(CubinInfo {
        size_bytes: bytes.len(),
        elf_class,
        elf_data,
        machine,
        section_count,
    })
}

/// Composition mode for `gdn.{L}.recurrent` matrices inside `STATE_ROWS`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ComposeMode {
    /// Zero out recurrent state (`mode = 0`, H1 multi-file modular default with Back Binder).
    NaiveZero,
    /// Copy the last brick's recurrent state verbatim (`mode = 1`, Law #7 single-file).
    NaiveLast,
    /// Normalized convex blend (`mode = 2`, default `gamma = 0.65`):
    /// `dst = renorm_scale * (g * src_a + (1 - g) * src_b)`.
    DecayBlend { gamma: f32 },
}

impl Default for ComposeMode {
    fn default() -> Self {
        Self::DecayBlend {
            gamma: DEFAULT_DECAY_BLEND_GAMMA,
        }
    }
}

impl ComposeMode {
    pub fn parse(mode: &str, gamma: Option<f32>) -> Result<Self> {
        match mode {
            "naive_zero" => Ok(Self::NaiveZero),
            "naive_last" => Ok(Self::NaiveLast),
            "decay_blend" => {
                let g = gamma.unwrap_or(DEFAULT_DECAY_BLEND_GAMMA);
                if !g.is_finite() || !(0.0..=1.0).contains(&g) {
                    return Err(format!(
                        "decay_blend gamma must be finite and within [0.0, 1.0], got {g}"
                    )
                    .into());
                }
                Ok(Self::DecayBlend { gamma: g })
            }
            _ => Err(format!(
                "compose_mode must be \"decay_blend\", \"naive_zero\", or \"naive_last\" (got {mode:?})"
            )
            .into()),
        }
    }

    pub fn mode_id(self) -> i32 {
        match self {
            Self::NaiveZero => 0,
            Self::NaiveLast => 1,
            Self::DecayBlend { .. } => 2,
        }
    }

    pub fn gamma(self) -> f32 {
        match self {
            Self::DecayBlend { gamma } => gamma,
            Self::NaiveZero | Self::NaiveLast => 0.0,
        }
    }
}

/// Computes the exact normalized convex blend weights `(w_a, w_b)` used by
/// `kvb2_compose_gdn_state` (`mode == 2`): `g = clamp(gamma, 0, 1)`,
/// `w_a = scale * g`, `w_b = scale * (1 - g)`.
pub fn decay_blend_weights(gamma: f32, renorm_scale: f32) -> (f32, f32) {
    let g = gamma.clamp(0.0, 1.0);
    let one_minus_g = 1.0 - g;
    let scale = if renorm_scale.is_finite() && renorm_scale > 0.0 {
        renorm_scale
    } else {
        1.0
    };
    (scale * g, scale * one_minus_g)
}

/// Reference host implementation of `kvb2_compose_gdn_state` for verification and fallback.
pub fn compose_gdn_state_host(
    dst: &mut [f32],
    src_a: Option<&[f32]>,
    src_b: Option<&[f32]>,
    mode: ComposeMode,
    renorm_scale: f32,
) {
    match mode {
        ComposeMode::NaiveZero => {
            dst.fill(0.0);
        }
        ComposeMode::NaiveLast => {
            if let Some(b) = src_b {
                for (d, &v) in dst.iter_mut().zip(b.iter()) {
                    *d = v;
                }
            } else {
                dst.fill(0.0);
            }
        }
        ComposeMode::DecayBlend { gamma } => {
            let (w_a, w_b) = decay_blend_weights(gamma, renorm_scale);
            for (i, d) in dst.iter_mut().enumerate() {
                let a = src_a.and_then(|s| s.get(i).copied()).unwrap_or(0.0);
                let b = src_b.and_then(|s| s.get(i).copied()).unwrap_or(0.0);
                *d = w_a.mul_add(a, w_b * b);
            }
        }
    }
}

/// Canonical BLAKE2b-128 digest over sorted `(name, canonical_f32_bits)` of `core_parameters`.
/// Normalizes `-0.0` to `+0.0` so `steering_scale=0.0` vs `steering_scale=1.0` never collide.
pub fn core_parameters_digest(params: &CoreParameters) -> [u8; 16] {
    let mut hash = Blake2b::<U16>::new();
    hash.update(b"kvlink-core-params-v1");
    hash.update((params.len() as u64).to_le_bytes());
    for (name, &value) in params {
        let canonical = if value == 0.0 { 0.0f32 } else { value };
        hash.update((name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        hash.update(canonical.to_bits().to_le_bytes());
    }
    hash.finalize().into()
}

/// Pads `tokens` with `pad_token` so its length is a positive multiple of `page_tokens`
/// (default `64`, satisfying both `page_tokens = 64` and `kpool = 4`).
pub fn pad_to_page_alignment(tokens: &[u32], pad_token: u32, page_tokens: usize) -> Vec<u32> {
    let align = page_tokens.max(1);
    let target = if tokens.is_empty() {
        align
    } else {
        tokens.len().div_ceil(align) * align
    };
    let mut out = Vec::with_capacity(target);
    out.extend_from_slice(tokens);
    out.resize(target, pad_token);
    out
}

/// BPE-valid page alignment padder that pads token sequences to a multiple of `page_tokens`
/// (default `64`) using in-distribution code-comment separator tokens that:
/// 1. NEVER emit consecutive single-newline token IDs (`[nl, nl]`, e.g. `[198, 198]`, which is
///    out-of-distribution in BPE tokenizers that merge `"\n\n"` and causes 47x KL blowup).
/// 2. Satisfy exact BPE round-trip validity (`encode_ordinary(decode(pad)) == pad`).
/// 3. Preserve exact BPE non-merging across the `(last_body_token, first_pad_token)` seam!
#[cfg(feature = "frontend")]
pub struct BpeValidPagePadder;

#[cfg(feature = "frontend")]
impl BpeValidPagePadder {
    /// Returns the single-token ID for `"\n"` if `"\n"` encodes to a single ordinary token.
    pub fn single_newline_token(frontend: &crate::frontend::Frontend) -> Option<u32> {
        frontend
            .encode_ordinary("\n")
            .ok()
            .filter(|toks| toks.len() == 1)
            .map(|toks| toks[0])
    }

    /// Picks a clean 1-token sentinel to append after `endpoint_len` in `/v1/kv/extract`
    /// without ever creating a `[nl, nl]` pair with the preceding token.
    pub fn sentinel_token(
        frontend: &crate::frontend::Frontend,
        prev_token: Option<u32>,
    ) -> u32 {
        let nl = Self::single_newline_token(frontend);
        if prev_token != nl
            && let Some(nl_id) = nl
        {
            return nl_id;
        }
        for cand in ["#", "-", ".", ";", " "] {
            if let Ok(toks) = frontend.encode_ordinary(cand)
                && toks.len() == 1
                && Some(toks[0]) != nl
            {
                return toks[0];
            }
        }
        frontend.bos_token_id().unwrap_or(0)
    }

    /// Pads `tokens` to a positive multiple of `page_tokens` with BPE-valid code-comment tokens.
    pub fn pad(
        frontend: &crate::frontend::Frontend,
        tokens: &[u32],
        page_tokens: usize,
    ) -> Result<Vec<u32>> {
        let align = page_tokens.max(1);
        let rem = if tokens.is_empty() {
            align
        } else {
            let r = tokens.len() % align;
            if r == 0 {
                return Ok(tokens.to_vec());
            }
            align - r
        };

        let pad_tokens = Self::build_pad_tokens_with_next(frontend, tokens, rem, None)?;
        let mut out = Vec::with_capacity(tokens.len() + pad_tokens.len());
        out.extend_from_slice(tokens);
        out.extend_from_slice(&pad_tokens);
        Ok(out)
    }

    /// Pads `tokens` to an exact multiple of `page_tokens` while also guarding the right seam
    /// against an OOD `[nl, nl]` pair when `next_tok` is the model's single-newline token.
    pub fn pad_with_next_token(
        frontend: &crate::frontend::Frontend,
        tokens: &[u32],
        page_tokens: usize,
        next_tok: Option<u32>,
    ) -> Result<Vec<u32>> {
        let align = page_tokens.max(1);
        let rem = if tokens.is_empty() {
            align
        } else {
            let r = tokens.len() % align;
            if r == 0 {
                return Ok(tokens.to_vec());
            }
            align - r
        };

        let pad_tokens = Self::build_pad_tokens_with_next(frontend, tokens, rem, next_tok)?;
        let mut out = Vec::with_capacity(tokens.len() + pad_tokens.len());
        out.extend_from_slice(tokens);
        out.extend_from_slice(&pad_tokens);
        Ok(out)
    }

    /// Pads `tokens` to an exact `target_tokens` length (used for fixed-capacity padded buckets
    /// so `v1 -> v2` live hot-swaps keep `delta_L == 0` with BPE-valid non-repetitive comment slack).
    ///
    /// For wide slacks (`rem > 24`), emits uniquely numbered Python comment lines (`# kvlink_pad_0001`…)
    /// instead of repeating `# - - -`, preventing autoregressive dash-loop attractors on hybrid-GDN models
    /// like Qwen4 while maintaining exact BPE round-trip validity across the left seam.
    pub fn pad_to_exact_tokens(
        frontend: &crate::frontend::Frontend,
        tokens: &[u32],
        target_tokens: usize,
        next_tok: Option<u32>,
    ) -> Result<Vec<u32>> {
        if target_tokens < tokens.len() {
            return Err(format!(
                "padded bucket overflow: brick has {} tokens, exceeds target bucket of {} tokens",
                tokens.len(),
                target_tokens
            )
            .into());
        }
        let rem = target_tokens - tokens.len();
        if rem == 0 {
            return Ok(tokens.to_vec());
        }
        let mut out = Vec::with_capacity(target_tokens);
        out.extend_from_slice(tokens);

        // Build non-repetitive numbered comment lines when slack is wider than 24 tokens,
        // leaving a small exact alignment remainder (<= 24 tokens) for `build_pad_tokens_with_next`.
        let mut remaining = rem;
        if remaining > 24 {
            let seam_ctx = &out[out.len().saturating_sub(4)..];
            let seam_text = frontend.decode(seam_ctx, false).ok();
            let needs_leading_nl = seam_text
                .as_deref()
                .map(|t| !t.ends_with('\n'))
                .unwrap_or(true);
            let mut body_slack = String::new();
            if needs_leading_nl {
                body_slack.push('\n');
            }
            let mut accepted_ids: Vec<u32> = Vec::new();
            let mut slot_no = 1usize;
            while remaining > 24 && slot_no <= 2048 {
                let line = format!("# kvlink_reserved_bucket_slot_{slot_no:04}\n");
                let mut cand = body_slack.clone();
                cand.push_str(&line);
                let Ok(cand_ids) = frontend.encode_ordinary(&cand) else {
                    break;
                };
                if cand_ids.len() + 12 > rem {
                    break;
                }
                // Verify standalone + left-seam BPE non-merging on first accepted chunk.
                let seam_ok = if let Some(ctx_t) = seam_text.as_deref() {
                    let mut joined = String::with_capacity(ctx_t.len() + cand.len());
                    joined.push_str(ctx_t);
                    joined.push_str(&cand);
                    frontend.encode_ordinary(&joined).is_ok_and(|j| {
                        j.len() == seam_ctx.len() + cand_ids.len()
                            && &j[..seam_ctx.len()] == seam_ctx
                            && &j[seam_ctx.len()..] == cand_ids.as_slice()
                    })
                } else {
                    true
                };
                if !seam_ok {
                    break;
                }
                body_slack = cand;
                accepted_ids = cand_ids;
                remaining = rem - accepted_ids.len();
                slot_no += 1;
            }
            if !accepted_ids.is_empty() {
                out.extend_from_slice(&accepted_ids);
            }
        }

        if remaining > 0 {
            let pad_tokens = Self::build_pad_tokens_with_next(frontend, &out, remaining, next_tok)?;
            out.extend_from_slice(&pad_tokens);
        }
        Ok(out)
    }

    /// Computes an exact `rem`-token BPE-valid pad suffix for `tokens`.
    pub fn build_pad_tokens(
        frontend: &crate::frontend::Frontend,
        tokens: &[u32],
        rem: usize,
    ) -> Result<Vec<u32>> {
        Self::build_pad_tokens_with_next(frontend, tokens, rem, None)
    }

    /// Computes an exact `rem`-token BPE-valid pad suffix for `tokens`, avoiding an OOD
    /// trailing-newline collision with `next_tok` (e.g. primer -> body seam inside `sconv W=4`).
    pub fn build_pad_tokens_with_next(
        frontend: &crate::frontend::Frontend,
        tokens: &[u32],
        rem: usize,
        next_tok: Option<u32>,
    ) -> Result<Vec<u32>> {
        if rem == 0 {
            return Ok(Vec::new());
        }
        let nl_tok = Self::single_newline_token(frontend);
        let prev_tok = tokens.last().copied();

        // Capture a small trailing context (up to 4 tokens) to verify cross-seam BPE
        // non-merging (`encode_ordinary(seam_text + pad_text) == seam_ctx + pad_tokens`).
        let seam_ctx = &tokens[tokens.len().saturating_sub(4)..];
        let seam_info = if !seam_ctx.is_empty() {
            frontend.decode(seam_ctx, false).ok().and_then(|text| {
                let rt = frontend.encode_ordinary(&text).ok()?;
                (rt == seam_ctx).then_some((seam_ctx, text))
            })
        } else {
            None
        };
        let ends_with_nl = seam_info
            .as_ref()
            .map(|(_, text)| text.ends_with('\n'))
            .unwrap_or(prev_tok.is_some() && prev_tok == nl_tok);

        let verify_candidate = |cand: &str, enforce_seam: bool| -> Option<Vec<u32>> {
            let pad = frontend.encode_ordinary(cand).ok()?;
            if pad.len() != rem {
                return None;
            }
            // Invariant 1: ZERO consecutive single-newline tokens inside pad or across left/right seams.
            if let Some(nl) = nl_tok {
                if prev_tok == Some(nl) && pad.first().copied() == Some(nl) {
                    return None;
                }
                if enforce_seam && next_tok == Some(nl) && pad.last().copied() == Some(nl) {
                    return None;
                }
                if pad.windows(2).any(|w| w[0] == nl && w[1] == nl) {
                    return None;
                }
            }
            // Invariant 2: Exact standalone BPE round-trip validity.
            let decoded = frontend.decode(&pad, false).ok()?;
            let roundtrip = frontend.encode_ordinary(&decoded).ok()?;
            if roundtrip != pad {
                return None;
            }
            // Invariant 3: Exact cross-seam BPE round-trip validity (prevents last_body + first_pad merge!).
            if enforce_seam
                && let Some((ctx_ids, ctx_text)) = seam_info.as_ref()
            {
                let mut combined_text = String::with_capacity(ctx_text.len() + decoded.len());
                combined_text.push_str(ctx_text);
                combined_text.push_str(&decoded);
                let combined_ids = frontend.encode_ordinary(&combined_text).ok()?;
                if combined_ids.len() != ctx_ids.len() + pad.len()
                    || &combined_ids[..ctx_ids.len()] != *ctx_ids
                    || &combined_ids[ctx_ids.len()..] != pad.as_slice()
                {
                    return None;
                }
            }
            Some(pad)
        };

        // Ordered natural code-comment templates `(prefix, repeat_unit, suffix)`.
        // Prefer ending with `\n` for `rem >= 2` so the next mounted brick (`### FILE: ...`)
        // starts cleanly at column 0 and is never swallowed by a trailing `#` comment line.
        let families_after_nl: &[(&str, &str, &str)] = &[
            ("#", " -", "\n"),
            ("#", " .", "\n"),
            ("# ", " -", "\n"),
            ("#", " =", "\n"),
            (" #", " -", "\n"),
            (" #", " .", "\n"),
            ("; ", " -", "\n"),
            ("--", " -", "\n"),
            ("#", " -", ""),
            ("#", " .", ""),
            (" #", " -", ""),
            ("", " -", "\n"),
            ("", " .", "\n"),
            ("", " -", ""),
            ("", " .", ""),
        ];
        let families_no_nl: &[(&str, &str, &str)] = &[
            ("\n#", " -", "\n"),
            ("\n#", " .", "\n"),
            ("\n# ", " -", "\n"),
            ("\n#", " =", "\n"),
            ("\n #", " -", "\n"),
            ("\n; ", " -", "\n"),
            ("\n--", " -", "\n"),
            ("\n#", " -", ""),
            ("\n#", " .", ""),
            (" #", " -", "\n"),
            (" #", " .", "\n"),
            (" #", " -", ""),
            (" #", " .", ""),
            ("", " -", "\n"),
            ("", " .", "\n"),
            ("", " -", ""),
            ("", " .", ""),
        ];

        // Single-token fast-path for `rem == 1`.
        let single_after_nl: &[&str] = &["#", " #", ";", ".", "-", " ", "//", "# "];
        let single_no_nl: &[&str] = &["\n", " #", "#", ";", ".", "-", " "];

        for enforce_seam in [true, false] {
            if rem == 1 {
                let singles = if ends_with_nl {
                    single_after_nl
                } else {
                    single_no_nl
                };
                for &s in singles {
                    if let Some(pad) = verify_candidate(s, enforce_seam) {
                        return Ok(pad);
                    }
                }
            }

            let families = if ends_with_nl {
                families_after_nl
            } else {
                families_no_nl
            };
            for &(prefix, unit, suffix) in families {
                // Probe k=0 and k=1 to jump directly to the exact estimated repeat count.
                let build = |k: usize| -> String {
                    let mut s = String::with_capacity(prefix.len() + unit.len() * k + suffix.len());
                    s.push_str(prefix);
                    for _ in 0..k {
                        s.push_str(unit);
                    }
                    s.push_str(suffix);
                    s
                };
                let len0 = frontend
                    .encode_ordinary(&build(0))
                    .map(|v| v.len())
                    .unwrap_or(usize::MAX);
                if len0 == rem
                    && let Some(pad) = verify_candidate(&build(0), enforce_seam)
                {
                    return Ok(pad);
                }
                if len0 > rem {
                    continue;
                }
                let len1 = frontend
                    .encode_ordinary(&build(1))
                    .map(|v| v.len())
                    .unwrap_or(usize::MAX);
                let step = len1.saturating_sub(len0).max(1);
                let k_est = (rem - len0) / step;
                // Check tight neighborhood around `k_est` first (2-3 encode calls in common case).
                let lo = k_est.saturating_sub(2);
                let hi = (k_est + 2).min(rem);
                for k in lo..=hi {
                    if let Some(pad) = verify_candidate(&build(k), enforce_seam) {
                        return Ok(pad);
                    }
                }
                // Bounded linear fallback for unusual multi-token merges.
                for k in 0..=rem {
                    if (lo..=hi).contains(&k) {
                        continue;
                    }
                    let cand = build(k);
                    let cand_len = frontend
                        .encode_ordinary(&cand)
                        .map(|v| v.len())
                        .unwrap_or(usize::MAX);
                    if cand_len == rem
                        && let Some(pad) = verify_candidate(&cand, enforce_seam)
                    {
                        return Ok(pad);
                    }
                    if cand_len > rem + 4 {
                        break;
                    }
                }
            }
        }

        // Last-resort fallback for minimal toy/test tokenizers whose vocabulary lacks `#`/`-`/`.`
        // (e.g. small WordLevel test fixtures): pick any single non-`\n` vocab token.
        let fallback_tok = Self::sentinel_token(frontend, nl_tok);
        Ok(vec![fallback_tok; rem])
    }
}

/// Convenience wrapper for [`BpeValidPagePadder::pad`].
#[cfg(feature = "frontend")]
pub fn pad_to_page_alignment_bpe_valid(
    frontend: &crate::frontend::Frontend,
    tokens: &[u32],
    page_tokens: usize,
) -> Result<Vec<u32>> {
    BpeValidPagePadder::pad(frontend, tokens, page_tokens)
}

/// Residency tier of a registered `.kvb` brick.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BrickTier {
    #[default]
    Vram,
    Ram,
    Nvme,
}

impl BrickTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Vram => "vram",
            Self::Ram => "ram",
            Self::Nvme => "nvme",
        }
    }

    pub fn parse_offload_target(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "ram" => Ok(Self::Ram),
            "nvme" => Ok(Self::Nvme),
            _ => Err(Error::admission(
                AdmissionError::Invalid,
                format!("unsupported offload target {value:?}: expected \"ram\" or \"nvme\""),
            )),
        }
    }
}

/// Typed state-row residency for a `.kvb` brick: either a live GPU `STATE_ROWS` slot or
/// explicitly `Stripped` (e.g. offloaded with `strip_state=true` to save ~62 MiB/brick).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BrickState {
    Present(StateSlotId),
    Stripped,
}

impl BrickState {
    pub fn slot(self) -> Option<StateSlotId> {
        match self {
            Self::Present(slot) => Some(slot),
            Self::Stripped => None,
        }
    }

    pub fn is_stripped(self) -> bool {
        matches!(self, Self::Stripped)
    }
}

/// Raw GPU KV page + optional `STATE_ROWS` bytes captured during `/v1/kv/offload` and restored
/// bit-for-bit during `/v1/kv/reload`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OffloadedBrickPayload {
    /// Concatenated page bytes ordered plane-major: `[plane_0 page_0..n][plane_1 page_0..n]...`.
    pub pages_blob: Vec<u8>,
    /// Raw `STATE_ROWS` row bytes for the brick's `state_slot_id` (empty when `state_stripped`).
    pub state_row_blob: Vec<u8>,
    /// Per-plane `unit_bytes` snapshot for strict reload geometry verification.
    pub plane_unit_bytes: Vec<u64>,
    /// `STATE_ROWS` `unit_bytes` snapshot (`0` when `state_stripped == true`).
    pub row_unit_bytes: u64,
    /// True when `STATE_ROWS` was intentionally stripped on offload (`strip_state = true`).
    pub state_stripped: bool,
}

impl OffloadedBrickPayload {
    pub fn byte_len(&self) -> u64 {
        (self.pages_blob.len() + self.state_row_blob.len()) as u64
    }
}

/// Self-describing header embedded at the front of atomic `.kvb2` offloaded NVMe files.
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub struct Kvb2OffloadHeader {
    pub brick_id: String,
    pub n_tokens: u64,
    pub n_pages: usize,
    pub orig_pos_offset: u64,
    pub core_parameters_digest: String,
    pub plane_unit_bytes: Vec<u64>,
    pub row_unit_bytes: u64,
    pub immutable: bool,
    #[serde(default)]
    pub state_stripped: bool,
}

/// Computes Greedy-Dual-Size-Frequency (GDSF) priority for a RAM-resident brick:
/// `H = clock + freq * miss_penalty_ms / bytes`.
pub fn gdsf_priority(clock: f64, freq: u64, build_ms: f64, bytes: u64) -> f64 {
    let f = freq.max(1) as f64;
    let penalty = if build_ms.is_finite() && build_ms > 0.0 {
        build_ms
    } else {
        1.0
    };
    let size = bytes.max(1) as f64;
    clock + (f * penalty) / size
}

/// Tier-aware GDSF Host RAM eviction policy: selects lowest stamped-`H` RAM bricks until
/// at least `bytes_needed` are freed, returning `(victim_ids, new_clock)`.
///
/// Each brick's `gdsf_h` is stamped at insert/access/hit time (`clock + freq * build_ms / bytes`)
/// so the aging `clock` persists across evictions rather than canceling out of the sort.
/// Unstamped bricks (`gdsf_h <= 0.0`) fall back to `gdsf_priority(0.0, freq, build_ms, ram_bytes)`.
pub fn select_gdsf_victims(
    ram_bricks: &[&BrickRecord],
    clock: f64,
    bytes_needed: u64,
) -> (Vec<String>, f64) {
    if bytes_needed == 0 || ram_bricks.is_empty() {
        return (Vec::new(), clock);
    }
    let mut ranked: Vec<(&BrickRecord, f64)> = ram_bricks
        .iter()
        .filter(|b| b.tier == BrickTier::Ram && b.ram_bytes > 0)
        .map(|&b| {
            let h = if b.gdsf_h.is_finite() && b.gdsf_h > 0.0 {
                b.gdsf_h
            } else {
                gdsf_priority(0.0, b.freq, b.build_ms, b.ram_bytes)
            };
            (b, h)
        })
        .collect();
    ranked.sort_by(|(ba, ha), (bb, hb)| {
        ha.total_cmp(hb)
            .then_with(|| ba.last_used_ms.cmp(&bb.last_used_ms))
            .then_with(|| ba.brick_id.cmp(&bb.brick_id))
    });
    let mut victims = Vec::new();
    let mut freed = 0u64;
    let mut next_clock = clock;
    for (brick, h) in ranked {
        victims.push(brick.brick_id.clone());
        freed = freed.saturating_add(brick.ram_bytes);
        if h > next_clock {
            next_clock = h;
        }
        if freed >= bytes_needed {
            break;
        }
    }
    (victims, next_clock)
}

/// Refcounted lifecycle tracker for ephemeral inline-mounted KVLink `View` checkpoints
/// (`/v1/chat/completions` with `kvlink_brick_ids`), guaranteeing automatic unpin & VRAM
/// reclamation the instant `refcount` drops to `0`.
#[derive(Clone, Debug, Default)]
pub struct EphemeralViewTracker {
    views: HashMap<String, (CheckpointId, usize)>,
}

impl EphemeralViewTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers an ephemeral view checkpoint reference.
    ///
    /// Returns `true` **only** when inserting a new handle (`refcount: 0 -> 1`) so the caller
    /// calls `pin_checkpoint(cp_id)` exactly once per live handle, symmetric with the single
    /// `unpin_checkpoint(cp_id)` when `release()` drops `refcount` back to `0`.
    pub fn register(&mut self, handle: String, cp_id: CheckpointId) -> bool {
        if let Some((_, refs)) = self.views.get_mut(&handle) {
            *refs += 1;
            false
        } else {
            self.views.insert(handle, (cp_id, 1));
            true
        }
    }

    /// Increments the refcount of an existing ephemeral view (returns `false` if unknown).
    pub fn acquire(&mut self, handle: &str) -> bool {
        if let Some((_, refs)) = self.views.get_mut(handle) {
            *refs += 1;
            true
        } else {
            false
        }
    }

    /// Decrements the refcount of `handle`, returning `Some(cp_id)` when `refcount` reaches `0`
    /// so the caller immediately unpins & reclaims the ephemeral view checkpoint.
    pub fn release(&mut self, handle: &str) -> Option<CheckpointId> {
        let remove = match self.views.get_mut(handle) {
            Some((_, refs)) => {
                *refs = refs.saturating_sub(1);
                *refs == 0
            }
            None => return None,
        };
        if remove {
            self.views.remove(handle).map(|(cp_id, _)| cp_id)
        } else {
            None
        }
    }

    pub fn len(&self) -> usize {
        self.views.len()
    }

    pub fn is_empty(&self) -> bool {
        self.views.is_empty()
    }
}

/// Default bounded LRU capacity for cached inline `H_bus` manifest root views backing
/// `(H_bus, tail_token_ids)` linear prefix caching behind `kvlink_brick_ids`.
pub const DEFAULT_MAX_CACHED_MANIFEST_VIEWS: usize = 16;

/// Computes the deterministic, collision-free 256-bit manifest fingerprint `H_bus` over:
/// - `core_parameters_digest(core_parameters)`
/// - `mode` discriminant and canonical `gamma.to_bits()`
/// - primer-aware GDN composition weights (`decay_blend_batch_weights_for_bricks`)
/// - ordered constituent bricks: `brick_id`, monotonic `revision`, `orig_pos_offset`,
///   `n_tokens`, `state_stripped()`, and exact `tokens` content.
///
/// Any brick swap, re-extraction of the same `brick_id`, compose-mode/gamma change,
/// core-parameter change, or primer-offset change produces a distinct `H_bus`.
pub fn compute_manifest_bus_hash(
    bricks: &[BrickRecord],
    mode: ComposeMode,
    core_parameters: &CoreParameters,
) -> [u8; 32] {
    let mut hash = Blake2b::<U32>::new();
    hash.update(b"kvlink-hbus-manifest-v1\0");
    hash.update(core_parameters_digest(core_parameters));
    match mode {
        ComposeMode::NaiveZero => {
            hash.update([0u8]);
        }
        ComposeMode::NaiveLast => {
            hash.update([1u8]);
        }
        ComposeMode::DecayBlend { gamma } => {
            hash.update([2u8]);
            let canonical_gamma = if gamma == 0.0 { 0.0f32 } else { gamma };
            hash.update(canonical_gamma.to_bits().to_le_bytes());
        }
    }
    let weights = decay_blend_batch_weights_for_bricks(bricks, mode);
    hash.update((weights.len() as u64).to_le_bytes());
    for &w in &weights {
        let canonical = if w == 0.0 { 0.0f32 } else { w };
        hash.update(canonical.to_bits().to_le_bytes());
    }
    hash.update((bricks.len() as u64).to_le_bytes());
    for brick in bricks {
        hash.update((brick.brick_id.len() as u64).to_le_bytes());
        hash.update(brick.brick_id.as_bytes());
        hash.update(brick.revision.to_le_bytes());
        hash.update(brick.orig_pos_offset.to_le_bytes());
        hash.update(brick.n_tokens.to_le_bytes());
        hash.update([u8::from(brick.state_stripped())]);
        hash.update((brick.tokens.len() as u64).to_le_bytes());
        for &tok in &brick.tokens {
            hash.update(tok.to_le_bytes());
        }
    }
    hash.finalize().into()
}

/// Cached composed root view entry for one `H_bus` manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManifestViewEntry {
    pub h_bus: [u8; 32],
    pub checkpoint_id: CheckpointId,
    pub checkpoint_handle: String,
    pub brick_ids: Vec<String>,
    pub brick_revisions: Vec<u64>,
    pub total_tokens: u64,
    pub n_pages: usize,
    pub last_used_seq: u64,
    pub active_borrows: usize,
}

/// Bounded LRU cache of composed `H_bus` root view checkpoints enabling `(H_bus, tail_token_ids)`
/// linear prefix caching across multi-round `kvlink_brick_ids + kvlink_tail_only` agent turns.
///
/// Pin ownership invariant:
/// - Each live entry in `active` or `draining` holds **exactly 1 direct pin** on `checkpoint_id`.
/// - When an entry is evicted (LRU) or invalidated (constituent brick evicted/overwritten/offloaded):
///   - If `active_borrows == 0`, it is returned immediately so the caller calls `unpin_checkpoint`
///     + `try_reclaim_unpinned_checkpoint` (reclaiming the root and all unpinned tail descendants).
///   - If `active_borrows > 0`, it moves into `draining` (unreachable by future requests) and is
///     returned for unpin + subtree reclamation the instant the final live borrow calls `release`.
#[derive(Clone, Debug)]
pub struct ManifestViewCache {
    max_entries: usize,
    clock: u64,
    active: HashMap<[u8; 32], ManifestViewEntry>,
    by_handle: HashMap<String, [u8; 32]>,
    draining: HashMap<String, ManifestViewEntry>,
}

impl Default for ManifestViewCache {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_MAX_CACHED_MANIFEST_VIEWS)
    }
}

impl ManifestViewCache {
    pub fn with_capacity(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            clock: 0,
            active: HashMap::new(),
            by_handle: HashMap::new(),
            draining: HashMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.active.len()
    }

    pub fn is_empty(&self) -> bool {
        self.active.is_empty()
    }

    pub fn draining_len(&self) -> usize {
        self.draining.len()
    }

    /// Borrows an existing cached `H_bus` root view if present AND every constituent brick
    /// matches both `brick_id` and `revision`.
    pub fn borrow_hit(
        &mut self,
        h_bus: &[u8; 32],
        bricks: &[BrickRecord],
    ) -> Option<ManifestViewEntry> {
        let entry = self.active.get_mut(h_bus)?;
        if entry.brick_ids.len() != bricks.len()
            || entry.brick_revisions.len() != bricks.len()
            || !entry
                .brick_ids
                .iter()
                .zip(entry.brick_revisions.iter())
                .zip(bricks.iter())
                .all(|((id, &rev), b)| id == &b.brick_id && rev == b.revision)
        {
            return None;
        }
        self.clock = self.clock.saturating_add(1);
        entry.last_used_seq = self.clock;
        entry.active_borrows = entry.active_borrows.saturating_add(1);
        Some(entry.clone())
    }

    /// Inserts a newly composed `H_bus` root view with `active_borrows = 1` and returns any
    /// idle LRU-evicted entries whose pins & checkpoint subtrees must be reclaimed immediately.
    pub fn insert_and_borrow(
        &mut self,
        h_bus: [u8; 32],
        checkpoint_id: CheckpointId,
        checkpoint_handle: String,
        bricks: &[BrickRecord],
        total_tokens: u64,
        n_pages: usize,
    ) -> Vec<ManifestViewEntry> {
        let mut reclaim_now = Vec::new();
        if let Some(prev) = self.active.remove(&h_bus) {
            self.by_handle.remove(&prev.checkpoint_handle);
            if prev.active_borrows == 0 {
                reclaim_now.push(prev);
            } else {
                self.draining.insert(prev.checkpoint_handle.clone(), prev);
            }
        }
        self.clock = self.clock.saturating_add(1);
        let entry = ManifestViewEntry {
            h_bus,
            checkpoint_id,
            checkpoint_handle: checkpoint_handle.clone(),
            brick_ids: bricks.iter().map(|b| b.brick_id.clone()).collect(),
            brick_revisions: bricks.iter().map(|b| b.revision).collect(),
            total_tokens,
            n_pages,
            last_used_seq: self.clock,
            active_borrows: 1,
        };
        self.by_handle.insert(checkpoint_handle, h_bus);
        self.active.insert(h_bus, entry);

        while self.active.len() > self.max_entries {
            // Prefer evicting the oldest idle entry; if all entries are borrowed, evict the
            // oldest non-current entry into `draining` so `active.len()` stays strictly bounded.
            let victim_key = self
                .active
                .iter()
                .filter(|(k, _)| **k != h_bus)
                .min_by_key(|(_, e)| (e.active_borrows > 0, e.last_used_seq))
                .map(|(k, _)| *k);
            let Some(victim_key) = victim_key else {
                break;
            };
            if let Some(victim) = self.active.remove(&victim_key) {
                self.by_handle.remove(&victim.checkpoint_handle);
                if victim.active_borrows == 0 {
                    reclaim_now.push(victim);
                } else {
                    self.draining.insert(victim.checkpoint_handle.clone(), victim);
                }
            }
        }
        reclaim_now
    }

    /// Releases one live HTTP request borrow on `checkpoint_handle`.
    ///
    /// Returns `Some(entry)` ONLY when `checkpoint_handle` was in `draining` (invalidated or
    /// LRU-evicted while in use) and its `active_borrows` just reached `0`, signaling the caller
    /// to unpin & reclaim the checkpoint subtree immediately.
    pub fn release(&mut self, checkpoint_handle: &str) -> Option<ManifestViewEntry> {
        if let Some(entry) = self.draining.get_mut(checkpoint_handle) {
            entry.active_borrows = entry.active_borrows.saturating_sub(1);
            if entry.active_borrows == 0 {
                return self.draining.remove(checkpoint_handle);
            }
            return None;
        }
        if let Some(&h_bus) = self.by_handle.get(checkpoint_handle)
            && let Some(entry) = self.active.get_mut(&h_bus)
        {
            entry.active_borrows = entry.active_borrows.saturating_sub(1);
        }
        None
    }

    /// Invalidates every cached `H_bus` manifest referencing any brick in `brick_ids`.
    /// Idle entries are returned immediately for unpin + subtree reclamation; borrowed entries
    /// move into `draining` until their last active request drops its guard.
    pub fn invalidate_for_bricks(&mut self, brick_ids: &[String]) -> Vec<ManifestViewEntry> {
        if brick_ids.is_empty() || self.active.is_empty() {
            return Vec::new();
        }
        let victims: Vec<[u8; 32]> = self
            .active
            .iter()
            .filter(|(_, e)| e.brick_ids.iter().any(|id| brick_ids.contains(id)))
            .map(|(k, _)| *k)
            .collect();
        let mut reclaim_now = Vec::new();
        for key in victims {
            if let Some(entry) = self.active.remove(&key) {
                self.by_handle.remove(&entry.checkpoint_handle);
                if entry.active_borrows == 0 {
                    reclaim_now.push(entry);
                } else {
                    self.draining.insert(entry.checkpoint_handle.clone(), entry);
                }
            }
        }
        reclaim_now
    }

    /// Removes an active entry by handle (e.g., if its backing checkpoint is no longer ready).
    pub fn remove_active_by_handle(&mut self, checkpoint_handle: &str) -> Option<ManifestViewEntry> {
        let h_bus = self.by_handle.remove(checkpoint_handle)?;
        self.active.remove(&h_bus)
    }
}

/// Validates that `bricks` carry sufficient `STATE_ROWS` for `mode`, failing closed with
/// HTTP `409 Conflict` if a `Stripped` brick is mounted as the tail under `naive_last` or
/// if all mounted bricks are `Stripped` under `decay_blend`.
pub fn validate_mount_states(bricks: &[BrickRecord], mode: ComposeMode) -> Result<()> {
    if bricks.is_empty() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "brick_ids must be nonempty",
        ));
    }
    match mode {
        ComposeMode::NaiveLast => {
            let tail = bricks.last().unwrap();
            if tail.state_stripped() {
                return Err(Error::admission(
                    AdmissionError::Conflict,
                    format!(
                        "brick {} has stripped STATE_ROWS and cannot be mounted as the tail under naive_last; re-extract or provide a state-bearing tail brick",
                        tail.brick_id
                    ),
                ));
            }
        }
        ComposeMode::DecayBlend { .. } => {
            if bricks.iter().all(|b| b.state_stripped()) {
                return Err(Error::admission(
                    AdmissionError::Conflict,
                    "cannot mount all-stripped bricks under decay_blend; at least one brick must retain STATE_ROWS",
                ));
            }
        }
        ComposeMode::NaiveZero => {
            if bricks.iter().all(|b| b.state_stripped()) {
                return Err(Error::admission(
                    AdmissionError::Conflict,
                    "cannot mount all-stripped bricks under naive_zero; at least one brick must retain STATE_ROWS metadata",
                ));
            }
        }
    }
    Ok(())
}

/// Rolling 24-hour SSD write budget tracker for direct KVLink `.kvb2` NVMe offloads.
#[derive(Clone, Debug, Default)]
pub struct RollingTbwTracker {
    writes: VecDeque<(Instant, u64)>,
    total_24h: u64,
}

impl RollingTbwTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn prune(&mut self, now: Instant) {
        while let Some(&(ts, bytes)) = self.writes.front() {
            if now.saturating_duration_since(ts) >= TBW_WINDOW {
                self.writes.pop_front();
                self.total_24h = self.total_24h.saturating_sub(bytes);
            } else {
                break;
            }
        }
    }

    pub fn bytes_24h(&mut self) -> u64 {
        self.prune(Instant::now());
        self.total_24h
    }

    pub fn record(&mut self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let now = Instant::now();
        self.prune(now);
        self.writes.push_back((now, bytes));
        self.total_24h = self.total_24h.saturating_add(bytes);
    }

    pub fn check_budget(
        &mut self,
        selene_written_24h: u64,
        additional_bytes: u64,
        cap_bytes: u64,
    ) -> Result<()> {
        let used = selene_written_24h.saturating_add(self.bytes_24h());
        let projected = used.saturating_add(additional_bytes);
        if cap_bytes == 0 || used >= cap_bytes || projected > cap_bytes {
            return Err(Error::admission(
                AdmissionError::TooManyRequests,
                format!(
                    "nvme offload rejected: 24h SSD TBW cap would be exceeded (used={} B, additional={} B, cap={} B)",
                    used, additional_bytes, cap_bytes
                ),
            ));
        }
        Ok(())
    }
}

/// Formats a 16-byte blake2b digest as 32 lowercase hex characters.
pub fn hex_digest16(digest: &[u8; 16]) -> String {
    let mut out = String::with_capacity(32);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Computes `(pages_bytes, state_row_bytes)` for `n_pages` under `geometry`.
pub fn brick_geometry_bytes(geometry: &CacheGeometry, n_pages: usize) -> (u64, u64) {
    let per_page: u64 = geometry.planes.iter().map(|p| p.unit_bytes).sum();
    let pages_bytes = per_page.saturating_mul(n_pages as u64);
    let row_bytes = geometry.row.unit_bytes;
    (pages_bytes, row_bytes)
}

/// Parses `MemAvailable:` (in bytes) from Linux `/proc/meminfo` text.
pub fn parse_proc_mem_available_bytes(meminfo: &str) -> Option<u64> {
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return kb.checked_mul(1024);
        }
    }
    None
}

/// Reads live `MemAvailable` in bytes from `/proc/meminfo`.
pub fn read_proc_mem_available_bytes() -> Result<u64> {
    let text = std::fs::read_to_string("/proc/meminfo")
        .map_err(|e| format!("failed to read /proc/meminfo: {e}"))?;
    parse_proc_mem_available_bytes(&text)
        .ok_or_else(|| "MemAvailable not found in /proc/meminfo".into())
}

/// Enforces the `MemAvailable >= 14 GiB` safety floor before allocating host RAM for offloaded bricks.
pub fn check_ram_offload_headroom(
    mem_available_bytes: u64,
    offload_bytes: u64,
    min_floor_bytes: u64,
) -> Result<()> {
    let remaining = mem_available_bytes.saturating_sub(offload_bytes);
    if remaining < min_floor_bytes {
        return Err(Error::admission(
            AdmissionError::InsufficientStorage,
            format!(
                "ram offload rejected: MemAvailable ({} MiB) minus offload ({} MiB) would drop below {} MiB safety floor",
                mem_available_bytes / (1024 * 1024),
                offload_bytes / (1024 * 1024),
                min_floor_bytes / (1024 * 1024),
            ),
        ));
    }
    Ok(())
}

/// Validates that an NVMe offload directory is an absolute path strictly under `/mnt/weights`
/// (rejecting `/mnt/work`, `/mnt/vault`, relative paths, or `..` traversal).
pub fn validate_nvme_offload_dir(dir: &str) -> Result<PathBuf> {
    let trimmed = dir.trim();
    if trimmed.is_empty() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "nvme_dir must be nonempty",
        ));
    }
    let path = Path::new(trimmed);
    if !path.is_absolute() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("nvme_dir {trimmed:?} must be an absolute path under /mnt/weights"),
        ));
    }
    let mut normalized = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::ParentDir => {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!("nvme_dir {trimmed:?} must not contain '..' path traversal"),
                ));
            }
            Component::CurDir => {}
            other => normalized.push(other.as_os_str()),
        }
    }
    if !normalized.starts_with("/mnt/weights") || normalized == Path::new("/mnt/weights") {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "nvme_dir {trimmed:?} must reside strictly inside a subdirectory of /mnt/weights (never /mnt/work or /mnt/vault)"
            ),
        ));
    }
    Ok(normalized)
}

/// Generates a collision-free, path-safe filename `<sanitized>_<hash8>.kvb2` for `brick_id`.
pub fn sanitize_brick_filename(brick_id: &str) -> String {
    let mut safe: String = brick_id
        .chars()
        .take(64)
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if safe.is_empty() || safe == "." || safe == ".." {
        safe = "brick".to_owned();
    }
    let mut hasher = Blake2b::<U16>::new();
    hasher.update(brick_id.as_bytes());
    let digest: [u8; 16] = hasher.finalize().into();
    format!("{safe}_{}.kvb2", &hex_digest16(&digest)[..8])
}

/// Serializes `(record, payload)` into the self-describing `KVB2OFFL` binary container format.
pub fn encode_kvb2_offload_file(
    record: &BrickRecord,
    payload: &OffloadedBrickPayload,
) -> Result<Vec<u8>> {
    let header = Kvb2OffloadHeader {
        brick_id: record.brick_id.clone(),
        n_tokens: record.n_tokens,
        n_pages: record.n_pages,
        orig_pos_offset: record.orig_pos_offset,
        core_parameters_digest: hex_digest16(&record.core_parameters_digest),
        plane_unit_bytes: payload.plane_unit_bytes.clone(),
        row_unit_bytes: payload.row_unit_bytes,
        immutable: record.immutable,
        state_stripped: payload.state_stripped,
    };
    let header_bytes = serde_json::to_vec(&header)
        .map_err(|e| format!("failed to serialize kvb2 offload header: {e}"))?;
    let header_len = u32::try_from(header_bytes.len())
        .map_err(|_| "kvb2 offload header exceeds u32::MAX")?;
    let total_len = 8 + 4 + 4 + header_bytes.len() + 8 + payload.pages_blob.len() + 8 + payload.state_row_blob.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(KVB2_OFFLOAD_MAGIC);
    out.extend_from_slice(&KVB2_OFFLOAD_VERSION.to_le_bytes());
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&(payload.pages_blob.len() as u64).to_le_bytes());
    out.extend_from_slice(&payload.pages_blob);
    out.extend_from_slice(&(payload.state_row_blob.len() as u64).to_le_bytes());
    out.extend_from_slice(&payload.state_row_blob);
    Ok(out)
}

/// Atomically writes a `.kvb2` offloaded brick file (`tmp -> rename`) inside `dir`.
pub fn write_kvb2_offload_atomic(
    dir: &Path,
    record: &BrickRecord,
    payload: &OffloadedBrickPayload,
) -> Result<(PathBuf, u64)> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("failed to create nvme offload directory {}: {e}", dir.display()))?;
    let encoded = encode_kvb2_offload_file(record, payload)?;
    let bytes_written = encoded.len() as u64;
    let filename = sanitize_brick_filename(&record.brick_id);
    let final_path = dir.join(&filename);
    let seq = OFFLOAD_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dir.join(format!("{filename}.tmp.{}.{seq}", std::process::id()));
    {
        use std::io::Write as _;
        let mut file = std::fs::File::create(&tmp_path)
            .map_err(|e| format!("failed to create tmp offload file {}: {e}", tmp_path.display()))?;
        file.write_all(&encoded)
            .map_err(|e| format!("failed to write tmp offload file {}: {e}", tmp_path.display()))?;
        file.sync_data()
            .map_err(|e| format!("failed to sync tmp offload file {}: {e}", tmp_path.display()))?;
    }
    std::fs::rename(&tmp_path, &final_path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        format!(
            "failed to atomically rename {} -> {}: {e}",
            tmp_path.display(),
            final_path.display()
        )
    })?;
    Ok((final_path, bytes_written))
}

/// Reads and validates a `KVB2OFFL` binary container from disk.
pub fn read_kvb2_offload_file(path: &Path) -> Result<(Kvb2OffloadHeader, OffloadedBrickPayload)> {
    let data = std::fs::read(path)
        .map_err(|e| format!("failed to read offloaded brick {}: {e}", path.display()))?;
    if data.len() < 16 || &data[..8] != KVB2_OFFLOAD_MAGIC {
        return Err(format!("invalid KVB2OFFL magic in {}", path.display()).into());
    }
    let version = u32::from_le_bytes(data[8..12].try_into().unwrap());
    if version != KVB2_OFFLOAD_VERSION {
        return Err(format!("unsupported KVB2OFFL version {version} in {}", path.display()).into());
    }
    let header_len = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    let mut cur = 16usize;
    if cur.checked_add(header_len).is_none_or(|end| end > data.len()) {
        return Err(format!("truncated KVB2OFFL header in {}", path.display()).into());
    }
    let header: Kvb2OffloadHeader = serde_json::from_slice(&data[cur..cur + header_len])
        .map_err(|e| format!("corrupt KVB2OFFL header JSON in {}: {e}", path.display()))?;
    cur += header_len;
    if cur + 8 > data.len() {
        return Err(format!("truncated KVB2OFFL pages length in {}", path.display()).into());
    }
    let pages_len = u64::from_le_bytes(data[cur..cur + 8].try_into().unwrap()) as usize;
    cur += 8;
    if cur.checked_add(pages_len).is_none_or(|end| end > data.len()) {
        return Err(format!("truncated KVB2OFFL pages blob in {}", path.display()).into());
    }
    let pages_blob = data[cur..cur + pages_len].to_vec();
    cur += pages_len;
    if cur + 8 > data.len() {
        return Err(format!("truncated KVB2OFFL state_row length in {}", path.display()).into());
    }
    let row_len = u64::from_le_bytes(data[cur..cur + 8].try_into().unwrap()) as usize;
    cur += 8;
    if cur.checked_add(row_len).is_none_or(|end| end != data.len()) {
        return Err(format!("truncated or trailing bytes in KVB2OFFL {}", path.display()).into());
    }
    let state_row_blob = data[cur..cur + row_len].to_vec();
    let payload = OffloadedBrickPayload {
        pages_blob,
        state_row_blob,
        plane_unit_bytes: header.plane_unit_bytes.clone(),
        row_unit_bytes: header.row_unit_bytes,
        state_stripped: header.state_stripped,
    };
    Ok((header, payload))
}

/// Loads an offloaded brick payload from disk, dispatching cleanly between:
/// - External read-only KVB3 v3.0 files (`KVB3\0\0\0\0` magic), verifying the brick's saved
///   `Kvb3Identity` and extracting the Flare offload payload (`0` snapshot slots when stripped).
/// - Helios-owned `KVB2OFFL` offload files, verifying `brick_id` and `core_parameters_digest`.
pub fn load_offloaded_brick_from_disk(snapshot: &BrickRecord) -> Result<OffloadedBrickPayload> {
    use std::io::Read as _;
    let path = snapshot.nvme_path.as_ref().ok_or_else(|| {
        Error::execution(
            ExecutionError::State,
            format!("missing NVMe file path for offloaded brick {:?}", snapshot.brick_id),
        )
    })?;
    let mut magic = [0u8; 8];
    let mut file = std::fs::File::open(path).map_err(|e| {
        Error::execution(
            ExecutionError::State,
            format!(
                "failed to open offloaded brick {:?} at {}: {e}",
                snapshot.brick_id,
                path.display()
            ),
        )
    })?;
    file.read_exact(&mut magic).map_err(|e| {
        Error::execution(
            ExecutionError::State,
            format!(
                "failed to read magic header for brick {:?} at {}: {e}",
                snapshot.brick_id,
                path.display()
            ),
        )
    })?;
    drop(file);

    if magic == KVB3_MAGIC {
        let (kvb3, _read_ms) =
            read_kvb3_file(path, snapshot.kvb3_identity.as_ref(), true, false)?;
        let (_tokens, n_pages, payload) =
            extract_flare_offload_payload(&kvb3, snapshot.state_stripped())?;
        if n_pages != snapshot.n_pages || u64::from(kvb3.superblock.n_tokens) != snapshot.n_tokens {
            return Err(Error::execution(
                ExecutionError::State,
                format!(
                    "KVB3 reload geometry mismatch for brick {:?}: file=({} tokens, {} pages), expected=({} tokens, {} pages)",
                    snapshot.brick_id,
                    kvb3.superblock.n_tokens,
                    n_pages,
                    snapshot.n_tokens,
                    snapshot.n_pages
                ),
            ));
        }
        return Ok(payload);
    }

    let (header, payload) = read_kvb2_offload_file(path)?;
    if header.brick_id != snapshot.brick_id
        || header.core_parameters_digest != hex_digest16(&snapshot.core_parameters_digest)
    {
        return Err(Error::execution(
            ExecutionError::State,
            format!("NVMe offload header mismatch for brick {:?}", snapshot.brick_id),
        ));
    }
    Ok(payload)
}

/// Evicts matching bricks from `registry` and unlinks on-disk files ONLY when
/// `delete_files == true` AND `brick.nvme_owned == true`.
///
/// External `.kvb3` files registered via `POST /v1/kv/register_kvb3` have `nvme_owned == false`
/// and are NEVER unlinked even when `delete_files == true`.
pub fn evict_bricks_with_disk_policy(
    registry: &mut BrickRegistry,
    brick_ids: &[String],
    prefix: Option<&str>,
    all: bool,
    delete_files: bool,
) -> Vec<BrickRecord> {
    let removed = registry.evict(brick_ids, prefix, all);
    if delete_files {
        for brick in &removed {
            if brick.nvme_owned
                && let Some(path) = brick.nvme_path.as_ref()
            {
                let _ = std::fs::remove_file(path);
            }
        }
    }
    removed
}

/// Registers (or clears) a brick's synthetic `cp-<N>` checkpoint handle inside `scheduler`
/// after `/v1/kv/extract` finishes:
/// - When `primer_len == 0 && lookup_consumed_tokens == endpoint_len as u64`, registers the
///   handle in `PrefixCheckpointCache` and populates `synthetic_tokens`/`synthetic_params` so
///   `GET /v1/kv/bricks` exposes a resolvable handle and single-brick `orig_pos_offset == 0`
///   mounts take the zero-copy fast path.
/// - When `primer_len > 0` (or `lookup_consumed_tokens != endpoint_len as u64`), clears
///   `record.checkpoint_handle = None` because `cp_id` spans `primer + body`, never `body` alone.
pub fn bind_extracted_brick_synthetic_handle(
    scheduler: &mut crate::scheduler::RequestScheduler,
    synthetic_tokens: &mut HashMap<String, Vec<u32>>,
    synthetic_params: &mut HashMap<String, [u8; 16]>,
    record: &mut BrickRecord,
    cp_id: CheckpointId,
    primer_len: usize,
    lookup_consumed_tokens: u64,
    endpoint_len: usize,
) -> Result<()> {
    if primer_len == 0 && lookup_consumed_tokens == endpoint_len as u64 {
        let desired = format!("cp-{}", cp_id.value());
        let handle = scheduler.register_synthetic_handle(cp_id, Some(desired))?;
        record.checkpoint_handle = Some(handle.clone());
        synthetic_tokens.insert(handle.clone(), record.tokens.clone());
        synthetic_params.insert(handle, record.core_parameters_digest);
    } else {
        record.checkpoint_handle = None;
    }
    Ok(())
}

/// Extracted `.kvb` brick metadata stored inside [`BrickRegistry`] across VRAM, RAM, and NVMe tiers.
#[derive(Clone, Debug, PartialEq)]
pub struct BrickRecord {
    pub brick_id: String,
    pub tier: BrickTier,
    pub page_ids: Vec<PageId>,
    pub n_pages: usize,
    pub state_slot_id: StateSlotId,
    pub state: BrickState,
    pub checkpoint_id: Option<CheckpointId>,
    pub checkpoint_handle: Option<String>,
    /// Starting token position at which this brick was originally prefilled (e.g. primer length).
    pub orig_pos_offset: u64,
    pub n_tokens: u64,
    pub vram_bytes: u64,
    pub ram_bytes: u64,
    pub disk_bytes: u64,
    pub nvme_path: Option<PathBuf>,
    /// True ONLY for Helios-owned `.kvb2` offload files written under `--kvlink-nvme-offload-dir`.
    /// External `.kvb3` files registered via `/v1/kv/register_kvb3` MUST keep `nvme_owned = false`
    /// so `POST /v1/kv/evict` (`delete_files: true`) never unlinks user-owned `.kvb3` libraries.
    pub nvme_owned: bool,
    /// Saved KVB3 fail-closed identity for external `.kvb3` bricks so GDSF-evicted bricks reload
    /// cleanly with identical identity verification.
    pub kvb3_identity: Option<Kvb3Identity>,
    pub immutable: bool,
    pub freq: u64,
    pub build_ms: f64,
    /// Stamped Greedy-Dual-Size-Frequency priority `H = clock + freq * build_ms / bytes`,
    /// updated on every insert/access/hit so the GDSF aging clock persists across evictions.
    pub gdsf_h: f64,
    pub created_at_ms: u64,
    pub last_used_ms: u64,
    pub tokens: Vec<u32>,
    pub core_parameters: CoreParameters,
    pub core_parameters_digest: [u8; 16],
    pub aligned_64: bool,
    /// Page alignment of the model core that produced this brick (e.g. `64` on Qwen4, `128` on Inkling 2).
    pub page_tokens: usize,
    /// Monotonic per-registry revision stamped by [`BrickRegistry::register`] so re-extracting
    /// or replacing the same `brick_id` ALWAYS yields a distinct `H_bus` manifest fingerprint.
    pub revision: u64,
}

/// Current Unix epoch timestamp in milliseconds.
pub fn unix_now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

impl BrickRecord {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        brick_id: impl Into<String>,
        page_ids: Vec<PageId>,
        state_slot_id: StateSlotId,
        checkpoint_id: Option<CheckpointId>,
        orig_pos_offset: u64,
        n_tokens: u64,
        tokens: Vec<u32>,
        core_parameters: CoreParameters,
    ) -> Self {
        let digest = core_parameters_digest(&core_parameters);
        let page_tokens = KVLINK_PAGE_TOKENS;
        let aligned_64 = n_tokens > 0 && n_tokens.is_multiple_of(page_tokens as u64);
        let n_pages = page_ids.len();
        let checkpoint_handle = checkpoint_id.map(|cp| format!("cp-{}", cp.value()));
        let now_ms = unix_now_ms();
        Self {
            brick_id: brick_id.into(),
            tier: BrickTier::Vram,
            page_ids,
            n_pages,
            state_slot_id,
            state: BrickState::Present(state_slot_id),
            checkpoint_id,
            checkpoint_handle,
            orig_pos_offset,
            n_tokens,
            vram_bytes: 0,
            ram_bytes: 0,
            disk_bytes: 0,
            nvme_path: None,
            nvme_owned: false,
            kvb3_identity: None,
            immutable: false,
            freq: 1,
            build_ms: 1.0,
            gdsf_h: 0.0,
            created_at_ms: now_ms,
            last_used_ms: now_ms,
            tokens,
            core_parameters,
            core_parameters_digest: digest,
            aligned_64,
            page_tokens,
            revision: 0,
        }
    }

    pub fn with_page_tokens(mut self, page_tokens: usize) -> Self {
        let align = page_tokens.max(1);
        self.page_tokens = align;
        self.aligned_64 = self.n_tokens > 0 && self.n_tokens.is_multiple_of(align as u64);
        self
    }

    pub fn state_stripped(&self) -> bool {
        self.state.is_stripped()
    }

    pub fn with_vram_bytes(mut self, vram_bytes: u64) -> Self {
        self.vram_bytes = vram_bytes;
        self
    }

    pub fn with_immutable(mut self, immutable: bool) -> Self {
        self.immutable = immutable;
        self
    }

    pub fn with_build_ms(mut self, build_ms: f64) -> Self {
        self.build_ms = if build_ms.is_finite() && build_ms > 0.0 {
            build_ms
        } else {
            1.0
        };
        self
    }

    /// Stamps GDSF priority `H = clock + freq * build_ms / bytes` onto this brick at
    /// insert/access/hit time so aging persists across subsequent evictions.
    pub fn stamp_gdsf_h(&mut self, clock: f64) {
        let size = self.ram_bytes.max(self.vram_bytes).max(1);
        self.gdsf_h = gdsf_priority(clock, self.freq, self.build_ms, size);
    }

    pub fn with_gdsf_h(mut self, gdsf_h: f64) -> Self {
        self.gdsf_h = gdsf_h;
        self
    }

    pub fn with_state(mut self, state: BrickState) -> Self {
        self.state = state;
        if let BrickState::Present(slot) = state {
            self.state_slot_id = slot;
        }
        self
    }
}

/// Multi-tier registry of extracted `.kvb` bricks with strict `core_parameters` isolation
/// and RAM offload payload ownership.
#[derive(Clone, Debug)]
pub struct BrickRegistry {
    bricks: HashMap<String, BrickRecord>,
    ram_payloads: HashMap<String, OffloadedBrickPayload>,
    next_revision: u64,
    page_tokens: usize,
}

impl Default for BrickRegistry {
    fn default() -> Self {
        Self {
            bricks: HashMap::new(),
            next_revision: 0,
            ram_payloads: HashMap::new(),
            page_tokens: KVLINK_PAGE_TOKENS,
        }
    }
}

impl BrickRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_page_tokens(&mut self, page_tokens: usize) {
        self.page_tokens = page_tokens.max(1);
    }

    pub fn page_tokens(&self) -> usize {
        self.page_tokens.max(1)
    }

    pub fn register(&mut self, mut record: BrickRecord) -> Result<()> {
        if record.brick_id.trim().is_empty() {
            return Err("brick_id must be nonempty".into());
        }
        if record.n_tokens == 0 {
            return Err("extracted brick must contain at least one token".into());
        }
        let align = self.page_tokens.max(1) as u64;
        if record.page_tokens == 0 {
            record.page_tokens = align as usize;
        }
        if record.page_tokens as u64 != align {
            return Err(format!(
                "brick {:?} page_tokens {} does not match registry page_tokens {align}",
                record.brick_id, record.page_tokens
            )
            .into());
        }
        if !record.aligned_64 || !record.n_tokens.is_multiple_of(align) {
            return Err(format!(
                "brick {:?} length {} must be {align}-token page aligned",
                record.brick_id, record.n_tokens
            )
            .into());
        }
        let expected_pages = (record.n_tokens / align) as usize;
        if record.n_pages != expected_pages
            || (record.tier == BrickTier::Vram && record.page_ids.len() != expected_pages)
        {
            return Err(format!(
                "brick {:?} holds {} pages for {} tokens (expected {expected_pages})",
                record.brick_id,
                record.page_ids.len(),
                record.n_tokens
            )
            .into());
        }
        let expected_digest = core_parameters_digest(&record.core_parameters);
        if record.core_parameters_digest != expected_digest {
            return Err("brick core_parameters_digest does not match core_parameters".into());
        }
        if record.tier == BrickTier::Vram {
            self.ram_payloads.remove(&record.brick_id);
        }
        self.next_revision = self.next_revision.saturating_add(1);
        record.revision = self.next_revision;
        self.bricks.insert(record.brick_id.clone(), record);
        Ok(())
    }

    pub fn get(&self, brick_id: &str) -> Option<&BrickRecord> {
        self.bricks.get(brick_id)
    }

    pub fn get_mut(&mut self, brick_id: &str) -> Option<&mut BrickRecord> {
        self.bricks.get_mut(brick_id)
    }

    pub fn iter(&self) -> impl Iterator<Item = &BrickRecord> {
        self.bricks.values()
    }

    pub fn set_ram_payload(&mut self, brick_id: String, payload: OffloadedBrickPayload) {
        self.ram_payloads.insert(brick_id, payload);
    }

    pub fn get_ram_payload(&self, brick_id: &str) -> Option<&OffloadedBrickPayload> {
        self.ram_payloads.get(brick_id)
    }

    pub fn take_ram_payload(&mut self, brick_id: &str) -> Option<OffloadedBrickPayload> {
        self.ram_payloads.remove(brick_id)
    }

    pub fn remove(&mut self, brick_id: &str) -> Option<BrickRecord> {
        self.ram_payloads.remove(brick_id);
        self.bricks.remove(brick_id)
    }

    /// Removes bricks matching `brick_ids`, `prefix`, or `all = true`, returning the
    /// removed records so callers can unpin their backing checkpoints cleanly.
    pub fn evict(
        &mut self,
        brick_ids: &[String],
        prefix: Option<&str>,
        all: bool,
    ) -> Vec<BrickRecord> {
        if all {
            self.ram_payloads.clear();
            return self.bricks.drain().map(|(_, record)| record).collect();
        }
        let mut keys_to_remove: Vec<String> = Vec::new();
        for id in brick_ids {
            if self.bricks.contains_key(id) && !keys_to_remove.contains(id) {
                keys_to_remove.push(id.clone());
            }
        }
        if let Some(pfx) = prefix
            && !pfx.is_empty()
        {
            for key in self.bricks.keys() {
                if key.starts_with(pfx) && !keys_to_remove.contains(key) {
                    keys_to_remove.push(key.clone());
                }
            }
        }
        keys_to_remove
            .into_iter()
            .filter_map(|k| {
                self.ram_payloads.remove(&k);
                self.bricks.remove(&k)
            })
            .collect()
    }

    pub fn len(&self) -> usize {
        self.bricks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bricks.is_empty()
    }

    /// Resolves `brick_ids` for a mount operation, strictly rejecting missing bricks,
    /// offloaded (non-VRAM) bricks with HTTP 409 Conflict, or any brick whose
    /// `core_parameters` (e.g. `steering_scale`) differs from `expected_params`.
    pub fn resolve_for_mount(
        &self,
        brick_ids: &[String],
        expected_params: &CoreParameters,
    ) -> Result<Vec<BrickRecord>> {
        if brick_ids.is_empty() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "brick_ids must be nonempty",
            ));
        }
        let expected_digest = core_parameters_digest(expected_params);
        let mut resolved = Vec::with_capacity(brick_ids.len());
        for id in brick_ids {
            let brick = self.bricks.get(id).ok_or_else(|| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("unknown brick_id {id:?} in BrickRegistry"),
                )
            })?;
            if brick.tier != BrickTier::Vram {
                return Err(Error::admission(
                    AdmissionError::Conflict,
                    format!(
                        "brick {id} is offloaded to {}; call /v1/kv/reload first",
                        brick.tier.as_str()
                    ),
                ));
            }
            if brick.core_parameters_digest != expected_digest {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "core_parameters mismatch for brick {:?}: cross-manifold mount rejected (expected {:?}, brick has {:?})",
                        id, expected_params, brick.core_parameters
                    ),
                ));
            }
            resolved.push(brick.clone());
        }
        Ok(resolved)
    }
}

/// Detected architecture profile controlling KV page positional relocation,
/// QSA raw-ring invalidation, and local sliding-window ring stitching.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvArchProfile {
    /// Qwen4 / Qwen3.8-Flash / Qwen3.8-27B Dense: FP8 partial MRoPE keys +
    /// optional BF16 QSA selector + FP32 GDN recurrent state.
    #[default]
    QwenMrRope,
    /// Inkling 2 Mini / Small: learned relative-position bias (0 K-rotation),
    /// global FP8 paged K/V + `STATE_ROWS` local sliding-window circular rings
    /// (`pos mod ring_tokens`), 0 GDN recurrent state.
    Inkling2RelPos {
        local_ring_pages: u32,
        local_ring_page_bytes: u64,
    },
    /// Position-invariant / NoPE architecture (0 K-rotation, no QSA invalidation).
    PositionInvariant,
}

/// Parses `"layer{L}.key"` or `"cache.layer{L}.key"` into `Some(L)`.
fn parse_layer_dot_key_index(plane_name: &str) -> Option<usize> {
    let base = plane_name
        .strip_prefix("cache.")
        .unwrap_or(plane_name);
    let rest = base.strip_prefix("layer")?;
    let digits = rest.strip_suffix(".key")?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<usize>().ok()
}

/// Exact byte-layout map of a model's `STATE_ROWS` allocation for safe KVLink composition.
///
/// In hybrid GDN+QSA models (e.g. `qwen38` / `WARMIND v2`), each continuation row packs
/// FP32 `gdn.{L}.recurrent` matrices interleaved with BF16 `gdn.{L}.convolution`,
/// `ple_convolution`, `last_hidden`, `consumed_tokens` (`i64`, validated by Helios's
/// `RESTORE` graph!), `ple_history`, `rope_delta`, QSA boundary buffers, and DFlash2 context.
/// In bounded-local relative-position models (e.g. `Inkling 2 Mini`), each continuation row
/// begins with `2 * n_local_layers` circular FP8 local K/V rings (`pos mod ring_tokens`)
/// followed by short-conv histories, partial global pages, optional draft rings, `last_hidden`,
/// and `consumed_tokens`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StateRowKvLinkLayout {
    /// Detected KVLink architecture profile for plane classification and state composition.
    pub arch_profile: KvArchProfile,
    /// Sorted `(byte_offset, byte_length)` spans inside `STATE_ROWS` belonging exclusively
    /// to FP32 `gdn.{L}.recurrent` matrices (`CodecField.encoding == 1`).
    pub recurrent_spans: Vec<(u64, u64)>,
    /// Exact byte offset of `consumed_tokens: i64` inside `STATE_ROWS` (validated by `RESTORE`).
    pub consumed_tokens_offset: Option<u64>,
    /// Sorted `(byte_offset, byte_length)` spans of `qsa.{L}.raw_positions` and `qsa.{L}.raw_rope`
    /// that must be invalidated to `-1i64` (`0xFF` bytes) on 64-token-aligned synthetic checkpoints
    /// so `RESTORE` never copies stale brick extraction positions into the QSA selector ring.
    pub qsa_raw_invalidate_spans: Vec<(u64, u64)>,
    /// Exact byte offsets of `qsa.{L}.raw_anchor` (`[1] i64`) across all QSA layers, stamped to
    /// `(total_tokens - 1).max(0)` on synthetic checkpoints.
    pub qsa_raw_anchor_offsets: Vec<u64>,
    /// Byte offsets inside `STATE_ROWS` of every local sliding-window K/V ring
    /// (e.g. Inkling 2 Mini: 80 rings = 40 local visits × `{key, value}`, starting at offset `0`).
    pub local_ring_offsets: Vec<u64>,
    /// Number of `page_tokens`-sized pages in each local ring (e.g. `9` for `window=1024, page_tokens=128`).
    pub local_ring_pages: u32,
    /// Byte size of one page inside each local ring (e.g. `131_072 B` = `128 * 8 * 128 * FP8`).
    pub local_ring_page_bytes: u64,
}

impl StateRowKvLinkLayout {
    /// Derives the exact `STATE_ROWS` architecture profile, recurrent spans, local ring offsets,
    /// `consumed_tokens` offset, and QSA raw selector ring invalidation/anchor offsets from a
    /// rank's [`CacheGeometry`] and optional [`PreparedContract`] (`draft_cursor.state.offset`).
    pub fn from_geometry_and_contract(
        geometry: &CacheGeometry,
        contract: Option<&PreparedContract>,
    ) -> Self {
        let row_name = geometry.row.name.as_str();
        let row_bytes = geometry.row.unit_bytes;

        let mut row_fields: Vec<_> = geometry
            .codec_fields
            .iter()
            .filter(|f| {
                f.buffer == row_name
                    && f.length > 0
                    && f.offset
                        .checked_add(f.length)
                        .is_some_and(|end| end <= row_bytes)
            })
            .collect();
        row_fields.sort_unstable_by_key(|f| f.offset);

        let recurrent_spans: Vec<(u64, u64)> = row_fields
            .iter()
            .filter(|f| {
                f.encoding == CODEC_ENCODING_FLOAT32_MATRIX_128 && f.length.is_multiple_of(4)
            })
            .map(|f| (f.offset, f.length))
            .collect();

        // 1. Authoritative source: `PreparedContract` `draft_cursor.state` (`consumed_tokens: i64`).
        let mut consumed_tokens_offset = contract.and_then(|mc| {
            mc.graphs.iter().find_map(|g| {
                let cursor = g.draft_cursor.as_ref()?;
                let offset = u64::try_from(cursor.state.offset).ok()?;
                let nbytes = u64::try_from(cursor.state.nbytes).ok()?;
                (nbytes == 8 && offset.checked_add(8).is_some_and(|end| end <= row_bytes))
                    .then_some(offset)
            })
        });

        // 2. Fallback for cores without `draft_cursor`: in `qwen38/state.py`, `consumed_tokens`
        //    is the first 8-byte `Bytes` (`encoding == 0`) field immediately following the
        //    GDN recurrent/conv + PLE block.
        if consumed_tokens_offset.is_none() {
            let after_gdn = recurrent_spans
                .iter()
                .map(|&(off, len)| off + len)
                .max()
                .unwrap_or(0);
            consumed_tokens_offset = row_fields
                .iter()
                .filter(|f| {
                    f.encoding == CODEC_ENCODING_BYTES
                        && f.length == 8
                        && f.offset >= after_gdn
                        && f.offset
                            .checked_add(8)
                            .is_some_and(|end| end <= row_bytes)
                })
                .map(|f| f.offset)
                .min();
        }

        // 3. Detect Inkling 2 bounded-local relative-position architecture (`Arch #3`):
        //    - Global planes named `[cache.]layer{L}.key` / `.value`, zero selector planes,
        //      zero FP32 GDN recurrent spans, TMLv0 assistant marker or 128-tok non-MRoPE layout.
        //    - First `2 * n_local_layers` regions in `STATE_ROWS` starting at offset `0` are
        //      contiguous FP8 local K/V rings of `ring_pages = (1024 / page_tokens) + 1` pages
        //      (Inkling 2 Mini: 8 global visits {5,11,17,23,29,35,41,47} => 40 local visits =>
        //      80 rings × 9 × 131,072 B = 94,371,840 B <= consumed_tokens_offset).
        let mut global_layer_keys: Vec<(usize, u64)> = Vec::new();
        let mut has_selector_plane = false;
        for plane in &geometry.planes {
            let lower = plane.name.to_ascii_lowercase();
            if lower.contains("selector") || lower.contains("compressed_k") {
                has_selector_plane = true;
            }
            if !lower.contains("draft")
                && let Some(layer_idx) = parse_layer_dot_key_index(&plane.name)
            {
                global_layer_keys.push((layer_idx, plane.unit_bytes));
            }
        }
        let has_tml_marker = contract
            .is_some_and(|c| c.frontend.assistant_marker.contains("message_model"));
        let zero_pos_dims = contract.is_none_or(|c| c.frontend.position_dimensions == 0);

        let mut arch_profile = KvArchProfile::QwenMrRope;
        let mut local_ring_offsets = Vec::new();
        let mut local_ring_pages = 0u32;
        let mut local_ring_page_bytes = 0u64;

        if !global_layer_keys.is_empty()
            && !has_selector_plane
            && recurrent_spans.is_empty()
            && zero_pos_dims
            && (has_tml_marker || geometry.page_tokens == 128)
        {
            let max_layer = global_layer_keys.iter().map(|&(l, _)| l).max().unwrap_or(0);
            let total_visits = max_layer + 1;
            let n_local_layers = total_visits.saturating_sub(global_layer_keys.len());
            let page_bytes = global_layer_keys[0].1;
            let uniform_global = global_layer_keys.iter().all(|&(_, ub)| ub == page_bytes);
            let pt = geometry.page_tokens.max(1);
            let ring_pages = ((1024u64 / pt).saturating_add(1)) as u32;
            let ring_bytes = u64::from(ring_pages).saturating_mul(page_bytes);
            let n_rings = n_local_layers.saturating_mul(2);
            let total_rings_bytes = (n_rings as u64).saturating_mul(ring_bytes);
            let upper_bound = consumed_tokens_offset.unwrap_or(row_bytes).min(row_bytes);

            if uniform_global
                && n_rings > 0
                && page_bytes > 0
                && page_bytes.is_multiple_of(16)
                && total_rings_bytes > 0
                && total_rings_bytes <= upper_bound
            {
                arch_profile = KvArchProfile::Inkling2RelPos {
                    local_ring_pages: ring_pages,
                    local_ring_page_bytes: page_bytes,
                };
                local_ring_pages = ring_pages;
                local_ring_page_bytes = page_bytes;
                local_ring_offsets = (0..n_rings as u64).map(|i| i * ring_bytes).collect();
                // Fallback when `--mtp-draft-tokens 0` strips draft graphs (removing `draft_cursor`)
                // on cores without `codec_fields`: verify exact `inkling2/pool.py:76-107` byte sum
                // against `row_bytes` (fail-closed!).
                if consumed_tokens_offset.is_none() {
                    let kv_row_bytes = page_bytes / pt;
                    let has_dspark_draft = geometry
                        .planes
                        .iter()
                        .any(|p| p.name.to_ascii_lowercase().contains("draft"));
                    let partials_bytes: u64 = geometry.planes.iter().map(|p| p.unit_bytes).sum();
                    let align = page_bytes.max(256);
                    for hidden_elems in [2304u64, 4608u64] {
                        let hidden_bytes = hidden_elems * 2;
                        let conv_bytes = (total_visits as u64)
                            .saturating_mul(6 * kv_row_bytes * 2 + 6 * hidden_bytes);
                        let draft_extra = if has_dspark_draft {
                            (2u64 * 2048 * kv_row_bytes * 2).saturating_add(hidden_bytes)
                        } else {
                            0
                        };
                        let cand = total_rings_bytes
                            .saturating_add(conv_bytes)
                            .saturating_add(partials_bytes)
                            .saturating_add(draft_extra)
                            .saturating_add(hidden_bytes);
                        let expected_row = cand.saturating_add(8).div_ceil(align) * align;
                        if expected_row == row_bytes && cand + 8 <= row_bytes {
                            consumed_tokens_offset = Some(cand);
                            break;
                        }
                    }
                }
            } else if has_tml_marker {
                arch_profile = KvArchProfile::PositionInvariant;
            }
        }

        // 4. Auto-detect all QSA layers' `(raw_keys, raw_positions, raw_rope, raw_anchor)`
        //    quadruples emitted after `consumed_tokens` ONLY for Qwen4/QSA profiles:
        //      - f[i]   = raw_keys      : BF16 (`encoding == 2`) or Bytes (`0`), len == 32 * raw_pos_len
        //      - f[i+1] = raw_positions : Bytes (`0`), len = raw_pos_len (>= 8, multiple of 8)
        //      - f[i+2] = raw_rope      : Bytes (`0`), len == 3 * raw_pos_len
        //      - f[i+3] = raw_anchor    : Bytes (`0`), len == 8
        let mut qsa_raw_invalidate_spans = Vec::new();
        let mut qsa_raw_anchor_offsets = Vec::new();
        if matches!(arch_profile, KvArchProfile::QwenMrRope) {
            let min_qsa_offset = consumed_tokens_offset.unwrap_or(0);
            let mut idx = 0usize;
            while idx + 3 < row_fields.len() {
                let f_keys = row_fields[idx];
                let f_pos = row_fields[idx + 1];
                let f_rope = row_fields[idx + 2];
                let f_anchor = row_fields[idx + 3];
                let raw_pos_len = f_pos.length;
                let keys_ok =
                    matches!(f_keys.encoding, CODEC_ENCODING_BFLOAT16 | CODEC_ENCODING_BYTES)
                        && f_keys.length == raw_pos_len.saturating_mul(32);
                let pos_ok = f_pos.encoding == CODEC_ENCODING_BYTES
                    && raw_pos_len >= 8
                    && raw_pos_len.is_multiple_of(8);
                let rope_ok = f_rope.encoding == CODEC_ENCODING_BYTES
                    && f_rope.length == raw_pos_len.saturating_mul(3);
                let anchor_ok = f_anchor.encoding == CODEC_ENCODING_BYTES && f_anchor.length == 8;
                if f_keys.offset >= min_qsa_offset && keys_ok && pos_ok && rope_ok && anchor_ok {
                    qsa_raw_invalidate_spans.push((f_pos.offset, f_pos.length));
                    qsa_raw_invalidate_spans.push((f_rope.offset, f_rope.length));
                    qsa_raw_anchor_offsets.push(f_anchor.offset);
                    idx += 4;
                } else {
                    idx += 1;
                }
            }
        }

        Self {
            arch_profile,
            recurrent_spans,
            consumed_tokens_offset,
            qsa_raw_invalidate_spans,
            qsa_raw_anchor_offsets,
            local_ring_offsets,
            local_ring_pages,
            local_ring_page_bytes,
        }
    }
}

/// Classification of a `KV_PAGES` plane for positional relocation during brick composition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvPlaneKind {
    /// Main FP8 E4M3FN K cache (`kv-{L}-key`, `main_k_cache`) — shifted in-place on rotary dims `[0..63]`.
    MainKeyFp8,
    /// Compressed BF16 selector K cache (`kv-{L}-selector`, `compressed_k_cache`) — shifted in-place on `[0..63]`.
    SelectorKeyBf16,
    /// Position-invariant plane (`kv-{L}-value`, `draft-*`, Inkling 2 RelPos keys, NoPE keys) — verbatim GPU DtoD copy only.
    PositionInvariant,
}

/// Architecture-aware plane classification: routes all planes on RelPos / NoPE architectures
/// (`Inkling2RelPos`, `PositionInvariant`) straight to zero-rotation `PositionInvariant` copy!
pub fn classify_kv_plane_for_arch(name: &str, arch: KvArchProfile) -> KvPlaneKind {
    match arch {
        KvArchProfile::Inkling2RelPos { .. } | KvArchProfile::PositionInvariant => {
            KvPlaneKind::PositionInvariant
        }
        KvArchProfile::QwenMrRope => classify_kv_plane(name),
    }
}

/// Plans per-page local sliding-window ring copies `(brick_idx, src_ring_slot, dst_ring_slot)`
/// covering the trailing `min(total_pages, ring_pages)` destination pages of a composed bus.
///
/// Each brick `b` retains its trailing `<= ring_pages` pages in its `STATE_ROWS` local rings at
/// slot `src_page % ring_pages`. Any earlier brick that has `strip_state = true` (or whose page
/// was overwritten during a `> ring_pages` extraction) is safely skipped.
pub fn plan_local_ring_page_copies(
    bricks: &[BrickRecord],
    page_tokens: usize,
    ring_pages: usize,
) -> Vec<(usize, u32, u32)> {
    if bricks.is_empty() || page_tokens == 0 || ring_pages == 0 {
        return Vec::new();
    }
    let total_pages: usize = bricks.iter().map(|b| b.page_ids.len()).sum();
    if total_pages == 0 {
        return Vec::new();
    }
    let window_start = total_pages.saturating_sub(ring_pages);
    let mut plan = Vec::with_capacity(total_pages - window_start);
    let mut dst_brick_start = 0usize;
    for (brick_idx, brick) in bricks.iter().enumerate() {
        let brick_pages = brick.page_ids.len();
        let dst_brick_end = dst_brick_start + brick_pages;
        let overlap_start = dst_brick_start.max(window_start);
        let overlap_end = dst_brick_end.min(total_pages);
        if overlap_start < overlap_end && !brick.state_stripped() {
            let orig_start_page = (brick.orig_pos_offset as usize) / page_tokens;
            let orig_end_page = orig_start_page + brick_pages;
            for dst_p in overlap_start..overlap_end {
                let offset_in_brick = dst_p - dst_brick_start;
                let src_p = orig_start_page + offset_in_brick;
                // Confirm `src_p` was not overwritten by later pages within `brick`'s own extraction ring.
                if src_p + ring_pages > orig_end_page {
                    plan.push((
                        brick_idx,
                        (src_p % ring_pages) as u32,
                        (dst_p % ring_pages) as u32,
                    ));
                }
            }
        }
        dst_brick_start = dst_brick_end;
    }
    plan
}

/// Pure host reference implementation of local sliding-window ring stitching across all
/// `layout.local_ring_offsets` (matching SM120 kernel `kvb2_batch_stitch_local_rings`).
pub fn stitch_local_rings_host(
    dst_row: &mut [u8],
    brick_rows: &[&[u8]],
    layout: &StateRowKvLinkLayout,
    copies: &[(usize, u32, u32)],
) -> Result<()> {
    if layout.local_ring_offsets.is_empty() || copies.is_empty() {
        return Ok(());
    }
    let page_bytes = usize::try_from(layout.local_ring_page_bytes)
        .map_err(|_| "local_ring_page_bytes exceeds usize")?;
    let ring_pages = layout.local_ring_pages;
    for &(brick_idx, src_slot, dst_slot) in copies {
        let src_row = brick_rows
            .get(brick_idx)
            .ok_or("local ring copy brick_idx out of range")?;
        if src_slot >= ring_pages || dst_slot >= ring_pages {
            return Err("local ring copy slot out of range".into());
        }
        for &ring_off in &layout.local_ring_offsets {
            let src_start = (ring_off + u64::from(src_slot) * layout.local_ring_page_bytes) as usize;
            let dst_start = (ring_off + u64::from(dst_slot) * layout.local_ring_page_bytes) as usize;
            if src_start + page_bytes > src_row.len() || dst_start + page_bytes > dst_row.len() {
                return Err("local ring span exceeds STATE_ROWS length".into());
            }
            dst_row[dst_start..dst_start + page_bytes]
                .copy_from_slice(&src_row[src_start..src_start + page_bytes]);
        }
    }
    Ok(())
}

/// Classifies a `CacheGeometry` KV plane name (`WARMIND v2`: `kv-{L}-key`, `kv-{L}-value`,
/// `kv-{L}-selector`; plus generic `main_k` / `compressed_k` names).
pub fn classify_kv_plane(name: &str) -> KvPlaneKind {
    let lower = name.to_ascii_lowercase();
    if lower.contains("draft") {
        return KvPlaneKind::PositionInvariant;
    }
    if lower.contains("selector") || lower.contains("compressed_k") {
        return KvPlaneKind::SelectorKeyBf16;
    }
    if lower.contains("value")
        || lower.contains("main_v")
        || lower.ends_with("-v")
        || lower.ends_with("_v")
    {
        return KvPlaneKind::PositionInvariant;
    }
    if lower.contains("main_k")
        || lower == "key"
        || lower.ends_with("-key")
        || lower.ends_with("_key")
        || lower.ends_with(".key")
    {
        return KvPlaneKind::MainKeyFp8;
    }
    KvPlaneKind::PositionInvariant
}

/// Pure host reference implementation of `STATE_ROWS` composition using [`StateRowKvLinkLayout`].
/// Copies `brick_rows.last()` metadata verbatim into `dst_row`, composes ONLY `layout.recurrent_spans`
/// using `mode`, and stamps `total_tokens as i64` at `layout.consumed_tokens_offset`.
pub fn compose_state_row_bytes_host(
    dst_row: &mut [u8],
    brick_rows: &[&[u8]],
    layout: &StateRowKvLinkLayout,
    mode: ComposeMode,
    total_tokens: u64,
) -> Result<()> {
    if brick_rows.is_empty() {
        return Err("compose_state_row_bytes_host requires at least one brick row".into());
    }
    let row_len = dst_row.len();
    if brick_rows.iter().any(|r| r.len() != row_len) {
        return Err("all brick state rows must match dst_row byte length".into());
    }
    // 1. Copy full last-brick row metadata first (`conv1d`, `ple_*`, `rope_delta`, QSA, DFlash2).
    dst_row.copy_from_slice(brick_rows.last().unwrap());

    // 2. Compose strictly over `layout.recurrent_spans` (FP32 GDN recurrent matrices only!).
    for &(offset, length) in &layout.recurrent_spans {
        let start = offset as usize;
        let end = start + length as usize;
        if end > row_len || !length.is_multiple_of(4) {
            return Err("recurrent span exceeds state row bounds or is not 4-byte aligned".into());
        }
        let n_elems = (end - start) / 4;
        let read_f32s = |bytes: &[u8]| -> Vec<f32> {
            bytes[start..end]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let mut acc = vec![0.0f32; n_elems];
        match mode {
            ComposeMode::NaiveZero => {
                compose_gdn_state_host(&mut acc, None, None, ComposeMode::NaiveZero, 1.0);
            }
            ComposeMode::NaiveLast => {
                let last = read_f32s(brick_rows.last().unwrap());
                compose_gdn_state_host(&mut acc, None, Some(&last), ComposeMode::NaiveLast, 1.0);
            }
            ComposeMode::DecayBlend { gamma } => {
                acc = read_f32s(brick_rows[0]);
                for &brick in &brick_rows[1..] {
                    let b = read_f32s(brick);
                    let a_prev = acc.clone();
                    compose_gdn_state_host(
                        &mut acc,
                        Some(&a_prev),
                        Some(&b),
                        ComposeMode::DecayBlend { gamma },
                        1.0,
                    );
                }
            }
        }
        for (dst_chunk, &val) in dst_row[start..end].chunks_exact_mut(4).zip(&acc) {
            dst_chunk.copy_from_slice(&val.to_le_bytes());
        }
    }

    // 3. Stamp `consumed_tokens` (`i64`) so Helios's `RESTORE` graph validates exact token count.
    if let Some(offset) = layout.consumed_tokens_offset {
        let start = offset as usize;
        let end = start + 8;
        if end > row_len {
            return Err("consumed_tokens_offset exceeds state row bounds".into());
        }
        dst_row[start..end].copy_from_slice(&(total_tokens as i64).to_le_bytes());
    }

    // 4. Invalidate QSA raw selector ring positions/rope to `-1i64` (`0xFF`) and stamp
    //    `raw_anchor = (total_tokens - 1).max(0)` so `RESTORE` never loads stale brick positions.
    for &(offset, length) in &layout.qsa_raw_invalidate_spans {
        let start = offset as usize;
        let end = start + length as usize;
        if end > row_len {
            return Err("qsa raw invalidate span exceeds state row bounds".into());
        }
        dst_row[start..end].fill(0xFF);
    }
    let anchor_val = (total_tokens as i64).saturating_sub(1).max(0);
    for &anchor_offset in &layout.qsa_raw_anchor_offsets {
        let start = anchor_offset as usize;
        let end = start + 8;
        if end > row_len {
            return Err("qsa raw anchor offset exceeds state row bounds".into());
        }
        dst_row[start..end].copy_from_slice(&anchor_val.to_le_bytes());
    }
    Ok(())
}

/// Computes the exact single-pass brick weights matching sequential GDN composition across
/// `n_bricks` bricks (`acc_0 = B_0`, `acc_k = g * acc_{k-1} + (1 - g) * B_k`):
/// - `NaiveZero` -> empty vec (`n_bricks = 0` in kernel zeroes all recurrent spans).
/// - `NaiveLast` -> `[0.0, ..., 0.0, 1.0]` (or empty when `n_bricks == 0`).
/// - `DecayBlend { gamma }` -> `w[0] = g^(N-1)`, `w[k] = (1 - g) * g^(N-1-k)` for `k >= 1`,
///   strictly summing to `1.0` for all `N >= 1`.
pub fn decay_blend_batch_weights(n_bricks: usize, mode: ComposeMode) -> Vec<f32> {
    if n_bricks == 0 {
        return Vec::new();
    }
    match mode {
        ComposeMode::NaiveZero => Vec::new(),
        ComposeMode::NaiveLast => {
            let mut weights = vec![0.0f32; n_bricks];
            weights[n_bricks - 1] = 1.0;
            weights
        }
        ComposeMode::DecayBlend { gamma } => {
            if n_bricks == 1 {
                return vec![1.0];
            }
            let g = gamma.clamp(0.0, 1.0) as f64;
            let one_minus_g = 1.0 - g;
            let mut weights = vec![0.0f32; n_bricks];
            let mut pow = 1.0f64;
            for k in (1..n_bricks).rev() {
                weights[k] = (one_minus_g * pow) as f32;
                pow *= g;
            }
            weights[0] = pow as f32;
            weights
        }
    }
}

/// Primer-aware GDN composition weights for a concrete brick sequence `bricks`.
///
/// When `mode` is [`ComposeMode::DecayBlend`] and at least one file brick beyond Slot-0
/// (`bricks[1..]`) is primer-conditioned (`orig_pos_offset > 0`), Slot-0 (`bricks[0]`, the
/// standalone system/user primer `b0`) is ALREADY folded into every primer-conditioned file
/// brick's `STATE_ROWS`. Blending `b0`'s standalone GDN state back on top double-counts the
/// primer and washes out `bricks[1..]` (e.g., `N = 2` `[b0, f1]` would get `[0.6, 0.4]`
/// instead of `[0.0, 1.0]`). In that case, Slot-0 receives weight `0.0` and normalized
/// `decay_blend(gamma)` weights are computed strictly over `bricks[1..]`.
///
/// For legacy unprimed brick lists (`bricks[1..].iter().all(|b| b.orig_pos_offset == 0)`),
/// single-brick mounts (`bricks.len() <= 1`), and non-`DecayBlend` modes, this returns the
/// exact same weights as [`decay_blend_batch_weights`].
pub fn decay_blend_batch_weights_for_bricks(
    bricks: &[BrickRecord],
    mode: ComposeMode,
) -> Vec<f32> {
    if bricks.is_empty() {
        return Vec::new();
    }
    if matches!(mode, ComposeMode::DecayBlend { .. })
        && bricks.len() >= 2
        && bricks[1..].iter().any(|b| b.orig_pos_offset > 0)
    {
        let tail = decay_blend_batch_weights(bricks.len() - 1, mode);
        let mut weights = Vec::with_capacity(bricks.len());
        weights.push(0.0);
        weights.extend(tail);
        return weights;
    }
    decay_blend_batch_weights(bricks.len(), mode)
}

/// Kernel arguments for `kvb2_mount_k_mrope_fp8`.
#[derive(Clone, Copy, Debug)]
pub struct MountKMropeArgs {
    pub k_rotary_bf16: u64,
    pub k_nope_fp8: u64,
    pub main_k_cache: u64,
    pub page_table: u64,
    pub pos_ids_3d: u64,
    pub pos_target: i64,
    pub n_tokens: i32,
    pub n_kv_heads: i32,
    pub page_tokens: i32,
    pub head_dim: i32,
    pub rotary_dim: i32,
    pub k_descale: f32,
    pub rope_theta: f32,
    pub mrope_s0: i32,
    pub mrope_s1: i32,
    pub mrope_s2: i32,
}

/// Kernel arguments for `kvb2_shift_compressed_k_mrope`.
#[derive(Clone, Copy, Debug)]
pub struct ShiftCompressedKMropeArgs {
    pub src_compressed_k: u64,
    pub dst_compressed_k: u64,
    pub dst_page_table: u64,
    pub delta_pos_3d: u64,
    pub pos_target: i64,
    pub orig_pos_offset: i64,
    pub n_records: i32,
    pub records_per_page: i32,
    pub n_heads: i32,
    pub compressed_head_dim: i32,
    pub rotary_dim: i32,
    pub rope_theta: f32,
    pub mrope_s0: i32,
    pub mrope_s1: i32,
    pub mrope_s2: i32,
}

/// Kernel arguments for `kvb2_compose_gdn_state`.
#[derive(Clone, Copy, Debug)]
pub struct ComposeGdnStateArgs {
    pub dst_recurrent: u64,
    pub src_a_recurrent: u64,
    pub src_b_recurrent: u64,
    pub n_elements: i64,
    pub mode: ComposeMode,
    pub renorm_scale: f32,
}

/// Kernel arguments for `kvb2_shift_main_k_fp8_inplace`.
#[derive(Clone, Copy, Debug)]
pub struct ShiftMainKFp8Args {
    pub main_k_page: u64,
    pub delta_pos: i64,
    pub n_tokens: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub rotary_dim: i32,
    pub rope_theta: f32,
    pub mrope_s0: i32,
    pub mrope_s1: i32,
    pub mrope_s2: i32,
}

struct LoadedKvLinkKernels {
    _module: LoadedModule,
    fn_mount_k_mrope_fp8: usize,
    fn_shift_compressed_k_mrope: usize,
    fn_compose_gdn_state: usize,
    fn_shift_main_k_fp8_inplace: usize,
    fn_batch_copy_shift_main_k_fp8: usize,
    fn_batch_copy_pages_u128: usize,
    fn_batch_copy_shift_selector_bf16: usize,
    fn_batch_compose_gdn_state: usize,
    fn_batch_stitch_local_rings: usize,
    stream: Stream,
    sync_event: Event,
    d_page_table: Option<DeviceBuffer>,
    d_page_table_cap: usize,
    d_staging: Option<DeviceBuffer>,
    d_staging_cap: usize,
    staging_host: Vec<u8>,
}

fn pack_staged_bytes<T: Copy>(staging: &mut Vec<u8>, slice: &[T]) -> u64 {
    let rem = staging.len() % 8;
    if rem != 0 {
        staging.resize(staging.len() + (8 - rem), 0);
    }
    let offset = staging.len() as u64;
    let byte_len = std::mem::size_of_val(slice);
    if byte_len > 0 {
        let bytes = unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), byte_len) };
        staging.extend_from_slice(bytes);
    }
    offset
}

/// Lazily-initialized SM120 GPU-to-GPU composer executing `kvb2_fp8_mrope_shift.cubin`
/// on a **normal-priority** CUDA stream (never the lowest-priority offload stream).
pub struct KvLinkGpuComposer {
    context: usize,
    device: i32,
    cubin: &'static [u8],
    loaded: Option<LoadedKvLinkKernels>,
}

impl KvLinkGpuComposer {
    pub fn new(context: usize, device: i32) -> Self {
        Self {
            context,
            device,
            cubin: KVB2_FP8_MROPE_SHIFT_CUBIN,
            loaded: None,
        }
    }

    pub fn is_loaded(&self) -> bool {
        self.loaded.is_some()
    }

    fn ensure_loaded(&mut self) -> Result<&mut LoadedKvLinkKernels> {
        if self.loaded.is_none() {
            validate_cubin_elf(self.cubin)?;
            // Normal-priority non-blocking stream (explicitly NOT lowest-priority offload stream).
            let stream = Stream::open(self.context, self.device)?;
            let sync_event = stream.blocking_event()?;
            let module = stream.load_module(self.cubin)?;
            let fn_mount_k_mrope_fp8 =
                module.function(CStr::from_bytes_with_nul(b"kvb2_mount_k_mrope_fp8\0").unwrap())?;
            let fn_shift_compressed_k_mrope = module.function(
                CStr::from_bytes_with_nul(b"kvb2_shift_compressed_k_mrope\0").unwrap(),
            )?;
            let fn_compose_gdn_state =
                module.function(CStr::from_bytes_with_nul(b"kvb2_compose_gdn_state\0").unwrap())?;
            let fn_shift_main_k_fp8_inplace = module.function(
                CStr::from_bytes_with_nul(b"kvb2_shift_main_k_fp8_inplace\0").unwrap(),
            )?;
            let fn_batch_copy_shift_main_k_fp8 = module.function(
                CStr::from_bytes_with_nul(b"kvb2_batch_copy_shift_main_k_fp8\0").unwrap(),
            )?;
            let fn_batch_copy_pages_u128 = module.function(
                CStr::from_bytes_with_nul(b"kvb2_batch_copy_pages_u128\0").unwrap(),
            )?;
            let fn_batch_copy_shift_selector_bf16 = module.function(
                CStr::from_bytes_with_nul(b"kvb2_batch_copy_shift_selector_bf16\0").unwrap(),
            )?;
            let fn_batch_compose_gdn_state = module.function(
                CStr::from_bytes_with_nul(b"kvb2_batch_compose_gdn_state\0").unwrap(),
            )?;
            let fn_batch_stitch_local_rings = module.function(
                CStr::from_bytes_with_nul(b"kvb2_batch_stitch_local_rings\0").unwrap(),
            )?;
            self.loaded = Some(LoadedKvLinkKernels {
                _module: module,
                fn_mount_k_mrope_fp8,
                fn_shift_compressed_k_mrope,
                fn_compose_gdn_state,
                fn_shift_main_k_fp8_inplace,
                fn_batch_copy_shift_main_k_fp8,
                fn_batch_copy_pages_u128,
                fn_batch_copy_shift_selector_bf16,
                fn_batch_compose_gdn_state,
                fn_batch_stitch_local_rings,
                stream,
                sync_event,
                d_page_table: None,
                d_page_table_cap: 0,
                d_staging: None,
                d_staging_cap: 0,
                staging_host: Vec::with_capacity(64 * 1024),
            });
        }
        Ok(self.loaded.as_mut().unwrap())
    }

    /// Dispatches `kvb2_mount_k_mrope_fp8` on the composer's normal-priority CUDA stream.
    ///
    /// # Safety
    /// All non-zero device pointers in `args` must be valid device allocations in this
    /// composer's CUDA context and large enough for the specified dimensions.
    pub unsafe fn launch_mount_k_mrope_fp8(&mut self, args: &MountKMropeArgs) -> Result<()> {
        if args.n_tokens <= 0 || args.n_kv_heads <= 0 || args.page_tokens <= 0 {
            return Err("kvb2_mount_k_mrope_fp8 requires positive token/head/page counts".into());
        }
        let loaded = self.ensure_loaded()?;
        let total_rows = u32::try_from(i64::from(args.n_tokens) * i64::from(args.n_kv_heads))
            .map_err(|_| "kvb2_mount_k_mrope_fp8 grid exceeds u32")?;
        let mut k_rot = args.k_rotary_bf16;
        let mut k_nope = args.k_nope_fp8;
        let mut main_k = args.main_k_cache;
        let mut page_table = args.page_table;
        let mut pos_ids = args.pos_ids_3d;
        let mut pos_target = args.pos_target;
        let mut n_tokens = args.n_tokens;
        let mut n_kv_heads = args.n_kv_heads;
        let mut page_tokens = args.page_tokens;
        let mut head_dim = args.head_dim;
        let mut rotary_dim = args.rotary_dim;
        let mut k_descale = args.k_descale;
        let mut rope_theta = args.rope_theta;
        let mut mrope_s0 = args.mrope_s0;
        let mut mrope_s1 = args.mrope_s1;
        let mut mrope_s2 = args.mrope_s2;
        let mut params: [*mut c_void; 16] = [
            (&mut k_rot as *mut u64).cast(),
            (&mut k_nope as *mut u64).cast(),
            (&mut main_k as *mut u64).cast(),
            (&mut page_table as *mut u64).cast(),
            (&mut pos_ids as *mut u64).cast(),
            (&mut pos_target as *mut i64).cast(),
            (&mut n_tokens as *mut i32).cast(),
            (&mut n_kv_heads as *mut i32).cast(),
            (&mut page_tokens as *mut i32).cast(),
            (&mut head_dim as *mut i32).cast(),
            (&mut rotary_dim as *mut i32).cast(),
            (&mut k_descale as *mut f32).cast(),
            (&mut rope_theta as *mut f32).cast(),
            (&mut mrope_s0 as *mut i32).cast(),
            (&mut mrope_s1 as *mut i32).cast(),
            (&mut mrope_s2 as *mut i32).cast(),
        ];
        unsafe {
            loaded.stream.launch_1d(
                loaded.fn_mount_k_mrope_fp8,
                total_rows,
                256,
                0,
                &mut params,
                "kvb2_mount_k_mrope_fp8",
            )
        }
    }

    /// Dispatches `kvb2_shift_compressed_k_mrope` on the composer's normal-priority stream.
    ///
    /// # Safety
    /// Device pointers in `args` must be valid allocations in this composer's CUDA context.
    pub unsafe fn launch_shift_compressed_k_mrope(
        &mut self,
        args: &ShiftCompressedKMropeArgs,
    ) -> Result<()> {
        if args.n_records <= 0 || args.n_heads <= 0 || args.records_per_page <= 0 {
            return Err(
                "kvb2_shift_compressed_k_mrope requires positive record/head/page counts".into(),
            );
        }
        let loaded = self.ensure_loaded()?;
        let total_rows = u32::try_from(i64::from(args.n_records) * i64::from(args.n_heads))
            .map_err(|_| "kvb2_shift_compressed_k_mrope grid exceeds u32")?;
        let mut src = args.src_compressed_k;
        let mut dst = args.dst_compressed_k;
        let mut dst_pt = args.dst_page_table;
        let mut delta_3d = args.delta_pos_3d;
        let mut pos_target = args.pos_target;
        let mut orig_pos = args.orig_pos_offset;
        let mut n_records = args.n_records;
        let mut recs_per_page = args.records_per_page;
        let mut n_heads = args.n_heads;
        let mut head_dim = args.compressed_head_dim;
        let mut rotary_dim = args.rotary_dim;
        let mut rope_theta = args.rope_theta;
        let mut mrope_s0 = args.mrope_s0;
        let mut mrope_s1 = args.mrope_s1;
        let mut mrope_s2 = args.mrope_s2;
        let mut params: [*mut c_void; 15] = [
            (&mut src as *mut u64).cast(),
            (&mut dst as *mut u64).cast(),
            (&mut dst_pt as *mut u64).cast(),
            (&mut delta_3d as *mut u64).cast(),
            (&mut pos_target as *mut i64).cast(),
            (&mut orig_pos as *mut i64).cast(),
            (&mut n_records as *mut i32).cast(),
            (&mut recs_per_page as *mut i32).cast(),
            (&mut n_heads as *mut i32).cast(),
            (&mut head_dim as *mut i32).cast(),
            (&mut rotary_dim as *mut i32).cast(),
            (&mut rope_theta as *mut f32).cast(),
            (&mut mrope_s0 as *mut i32).cast(),
            (&mut mrope_s1 as *mut i32).cast(),
            (&mut mrope_s2 as *mut i32).cast(),
        ];
        unsafe {
            loaded.stream.launch_1d(
                loaded.fn_shift_compressed_k_mrope,
                total_rows,
                128,
                0,
                &mut params,
                "kvb2_shift_compressed_k_mrope",
            )
        }
    }

    /// Dispatches `kvb2_compose_gdn_state` on the composer's normal-priority CUDA stream.
    ///
    /// # Safety
    /// Non-zero device pointers in `args` must be valid FP32 allocations of at least
    /// `args.n_elements` floats in this composer's CUDA context.
    pub unsafe fn launch_compose_gdn_state(&mut self, args: &ComposeGdnStateArgs) -> Result<()> {
        if args.n_elements <= 0 {
            return Err("kvb2_compose_gdn_state requires n_elements > 0".into());
        }
        let loaded = self.ensure_loaded()?;
        let grid = u32::try_from((args.n_elements + 255) / 256)
            .unwrap_or(65_535)
            .min(65_535)
            .max(1);
        let mut dst = args.dst_recurrent;
        let mut src_a = args.src_a_recurrent;
        let mut src_b = args.src_b_recurrent;
        let mut n_elements = args.n_elements;
        let mut mode = args.mode.mode_id();
        let mut gamma = args.mode.gamma();
        let mut renorm = args.renorm_scale;
        let mut params: [*mut c_void; 7] = [
            (&mut dst as *mut u64).cast(),
            (&mut src_a as *mut u64).cast(),
            (&mut src_b as *mut u64).cast(),
            (&mut n_elements as *mut i64).cast(),
            (&mut mode as *mut i32).cast(),
            (&mut gamma as *mut f32).cast(),
            (&mut renorm as *mut f32).cast(),
        ];
        unsafe {
            loaded.stream.launch_1d(
                loaded.fn_compose_gdn_state,
                grid,
                256,
                0,
                &mut params,
                "kvb2_compose_gdn_state",
            )
        }
    }

    /// Records and synchronizes the composer's stream event so every preceding GPU-to-GPU
    /// copy and kernel write is retired before publishing the synthetic checkpoint.
    pub fn synchronize(&mut self) -> Result<()> {
        let loaded = self.ensure_loaded()?;
        loaded.stream.record(&loaded.sync_event)?;
        loaded.sync_event.synchronize()
    }

    /// GPU-to-GPU copy of `src_pages` into `dst_pages` across every plane in `geometry`.
    ///
    /// # Safety
    /// All page indices must be in bounds of `geometry.page_capacity` and the plane
    /// addresses in `geometry` must belong to this composer's CUDA context.
    pub unsafe fn copy_pages_dtod(
        &mut self,
        geometry: &CacheGeometry,
        src_pages: &[PageId],
        dst_pages: &[PageId],
    ) -> Result<()> {
        if src_pages.len() != dst_pages.len() {
            return Err("source and destination page lists must have equal length".into());
        }
        let loaded = self.ensure_loaded()?;
        for plane in &geometry.planes {
            let unit = usize::try_from(plane.unit_bytes)
                .map_err(|_| "plane unit_bytes exceeds host address space")?;
            for (&src_page, &dst_page) in src_pages.iter().zip(dst_pages.iter()) {
                let src_addr = plane
                    .address
                    .checked_add(u64::from(src_page.0) * plane.unit_bytes)
                    .ok_or("source page address overflow")?;
                let dst_addr = plane
                    .address
                    .checked_add(u64::from(dst_page.0) * plane.unit_bytes)
                    .ok_or("destination page address overflow")?;
                unsafe {
                    loaded.stream.copy_dtod_async(dst_addr, src_addr, unit)?;
                }
            }
        }
        Ok(())
    }

    /// Dispatches `kvb2_shift_main_k_fp8_inplace` on the composer's normal-priority stream.
    ///
    /// # Safety
    /// `args.main_k_page` must be a valid FP8 E4M3FN allocation of at least
    /// `n_tokens * n_kv_heads * head_dim` bytes in this composer's CUDA context.
    pub unsafe fn launch_shift_main_k_fp8_inplace(
        &mut self,
        args: &ShiftMainKFp8Args,
    ) -> Result<()> {
        if args.delta_pos == 0 {
            return Ok(());
        }
        if args.n_tokens <= 0 || args.n_kv_heads <= 0 || args.head_dim < args.rotary_dim {
            return Err("kvb2_shift_main_k_fp8_inplace requires valid token/head dimensions".into());
        }
        let loaded = self.ensure_loaded()?;
        let total_rows = u32::try_from(i64::from(args.n_tokens) * i64::from(args.n_kv_heads))
            .map_err(|_| "kvb2_shift_main_k_fp8_inplace grid exceeds u32")?;
        let mut page_ptr = args.main_k_page;
        let mut delta_pos = args.delta_pos;
        let mut n_tokens = args.n_tokens;
        let mut n_kv_heads = args.n_kv_heads;
        let mut head_dim = args.head_dim;
        let mut rotary_dim = args.rotary_dim;
        let mut rope_theta = args.rope_theta;
        let mut mrope_s0 = args.mrope_s0;
        let mut mrope_s1 = args.mrope_s1;
        let mut mrope_s2 = args.mrope_s2;
        let mut params: [*mut c_void; 10] = [
            (&mut page_ptr as *mut u64).cast(),
            (&mut delta_pos as *mut i64).cast(),
            (&mut n_tokens as *mut i32).cast(),
            (&mut n_kv_heads as *mut i32).cast(),
            (&mut head_dim as *mut i32).cast(),
            (&mut rotary_dim as *mut i32).cast(),
            (&mut rope_theta as *mut f32).cast(),
            (&mut mrope_s0 as *mut i32).cast(),
            (&mut mrope_s1 as *mut i32).cast(),
            (&mut mrope_s2 as *mut i32).cast(),
        ];
        unsafe {
            loaded.stream.launch_1d(
                loaded.fn_shift_main_k_fp8_inplace,
                total_rows,
                32,
                0,
                &mut params,
                "kvb2_shift_main_k_fp8_inplace",
            )
        }
    }

    /// Batched GPU-to-GPU KV page copy + MRoPE shift + `STATE_ROWS` composition +
    /// `consumed_tokens` stamp using ONE descriptor upload and at most 4 SM120 kernel launches.
    ///
    /// # Safety
    /// All plane/row addresses and page/slot indices must be valid live GPU allocations.
    #[allow(clippy::too_many_arguments)]
    unsafe fn dispatch_batched_compose(
        &mut self,
        geometry: &CacheGeometry,
        state_layout: &StateRowKvLinkLayout,
        src_pages: &[u32],
        dst_pages: &[u32],
        delta_pos: &[i64],
        base_or_last_row_addr: u64,
        dst_row_addr: u64,
        gdn_src_row_ptrs: &[u64],
        gdn_weights: &[f32],
        run_gdn_kernel: bool,
        local_ring_copies: &[(u64, u32, u32)],
        consumed_tokens: i64,
        preserve_live_state: bool,
    ) -> Result<()> {
        let n_pages = src_pages.len();
        if n_pages != dst_pages.len() || n_pages != delta_pos.len() {
            return Err("batched page descriptor arrays must have equal length".into());
        }
        let page_tokens = i32::try_from(geometry.page_tokens)
            .map_err(|_| "page_tokens exceeds i32")?;
        let row_bytes = geometry.row.unit_bytes;
        let row_bytes_usize =
            usize::try_from(row_bytes).map_err(|_| "STATE_ROWS unit_bytes exceeds usize")?;

        // Group planes by (KvPlaneKind, unit_bytes) using architecture-aware classification:
        // - WARMIND v2 / Qwen4: 10 MainKeyFp8 + 10 PositionInvariant + 10 SelectorKeyBf16
        // - Inkling 2 Mini (RelPos): ALL 18 planes -> PositionInvariant (0 RoPE launches!)
        let mut main_k_groups: Vec<(u64, Vec<u64>)> = Vec::new();
        let mut selector_groups: Vec<(u64, Vec<u64>)> = Vec::new();
        let mut copy_groups: Vec<(u64, Vec<u64>)> = Vec::new();
        for plane in &geometry.planes {
            let target = match classify_kv_plane_for_arch(&plane.name, state_layout.arch_profile) {
                KvPlaneKind::MainKeyFp8 => &mut main_k_groups,
                KvPlaneKind::SelectorKeyBf16 => &mut selector_groups,
                KvPlaneKind::PositionInvariant => &mut copy_groups,
            };
            if let Some((_, ptrs)) = target.iter_mut().find(|(ub, _)| *ub == plane.unit_bytes) {
                ptrs.push(plane.address);
            } else {
                target.push((plane.unit_bytes, vec![plane.address]));
            }
        }

        let span_offsets: Vec<u64> = state_layout
            .recurrent_spans
            .iter()
            .filter(|&&(_, len)| len > 0 && len.is_multiple_of(4))
            .map(|&(off, _)| off)
            .collect();
        let span_n_fp32: Vec<i64> = state_layout
            .recurrent_spans
            .iter()
            .filter(|&&(_, len)| len > 0 && len.is_multiple_of(4))
            .map(|&(_, len)| (len / 4) as i64)
            .collect();
        let max_span_n_fp32 = span_n_fp32.iter().copied().max().unwrap_or(0);

        let ring_src_rows: Vec<u64> = local_ring_copies.iter().map(|&(r, _, _)| r).collect();
        let ring_src_slots: Vec<u32> = local_ring_copies.iter().map(|&(_, s, _)| s).collect();
        let ring_dst_slots: Vec<u32> = local_ring_copies.iter().map(|&(_, _, d)| d).collect();

        let loaded = self.ensure_loaded()?;
        loaded.staging_host.clear();

        let src_pages_off = pack_staged_bytes(&mut loaded.staging_host, src_pages);
        let dst_pages_off = pack_staged_bytes(&mut loaded.staging_host, dst_pages);
        let delta_pos_off = pack_staged_bytes(&mut loaded.staging_host, delta_pos);

        let main_k_staged: Vec<(u64, u64, usize)> = main_k_groups
            .iter()
            .map(|(ub, ptrs)| (*ub, pack_staged_bytes(&mut loaded.staging_host, ptrs), ptrs.len()))
            .collect();
        let copy_staged: Vec<(u64, u64, usize)> = copy_groups
            .iter()
            .map(|(ub, ptrs)| (*ub, pack_staged_bytes(&mut loaded.staging_host, ptrs), ptrs.len()))
            .collect();
        let selector_staged: Vec<(u64, u64, usize)> = selector_groups
            .iter()
            .map(|(ub, ptrs)| (*ub, pack_staged_bytes(&mut loaded.staging_host, ptrs), ptrs.len()))
            .collect();

        let gdn_src_off = pack_staged_bytes(&mut loaded.staging_host, gdn_src_row_ptrs);
        let gdn_w_off = pack_staged_bytes(&mut loaded.staging_host, gdn_weights);
        let span_off_off = pack_staged_bytes(&mut loaded.staging_host, &span_offsets);
        let span_n_off = pack_staged_bytes(&mut loaded.staging_host, &span_n_fp32);
        let ring_offs_off =
            pack_staged_bytes(&mut loaded.staging_host, &state_layout.local_ring_offsets);
        let ring_src_rows_off = pack_staged_bytes(&mut loaded.staging_host, &ring_src_rows);
        let ring_src_slots_off = pack_staged_bytes(&mut loaded.staging_host, &ring_src_slots);
        let ring_dst_slots_off = pack_staged_bytes(&mut loaded.staging_host, &ring_dst_slots);
        let consumed_stage_off =
            pack_staged_bytes(&mut loaded.staging_host, std::slice::from_ref(&consumed_tokens));
        let anchor_val = consumed_tokens.saturating_sub(1).max(0);
        let anchor_stage_off =
            pack_staged_bytes(&mut loaded.staging_host, std::slice::from_ref(&anchor_val));

        // Lazily allocate (or grow) the reusable 1 MiB device staging buffer.
        let required_bytes = loaded.staging_host.len().max(KVLINK_STAGING_MIN_BYTES);
        if loaded.d_staging.is_none() || loaded.d_staging_cap < loaded.staging_host.len() {
            loaded.d_staging = Some(loaded.stream.alloc_device(required_bytes)?);
            loaded.d_staging_cap = required_bytes;
        }
        let d_base = loaded.d_staging.as_ref().unwrap().ptr();

        // Single HtoD upload of all page, plane, GDN span, and consumed_tokens descriptors!
        unsafe {
            loaded.stream.copy_htod_async(
                d_base,
                loaded.staging_host.as_ptr().cast::<c_void>(),
                loaded.staging_host.len(),
            )?;
        }

        let d_src_pages = d_base + src_pages_off;
        let d_dst_pages = d_base + dst_pages_off;
        let d_delta_pos = d_base + delta_pos_off;
        let n_pages_i32 = i32::try_from(n_pages).map_err(|_| "n_pages exceeds i32")?;

        // Launch 1: Batched copy + FP8 MRoPE shift across all `kv-*-key` planes x all pages.
        if n_pages > 0 {
            for (unit_bytes, ptrs_off, n_planes) in main_k_staged {
                let bytes_per_head_page =
                    geometry.page_tokens.saturating_mul(QWEN4_HEAD_DIM as u64);
                if bytes_per_head_page == 0 || !unit_bytes.is_multiple_of(bytes_per_head_page) {
                    continue;
                }
                let n_kv_heads = (unit_bytes / bytes_per_head_page) as i32;
                if n_kv_heads <= 0 {
                    continue;
                }
                let grid_x = u32::try_from(
                    (n_pages as u64) * geometry.page_tokens * (n_kv_heads as u64),
                )
                .map_err(|_| "kvb2_batch_copy_shift_main_k_fp8 grid_x exceeds u32")?;
                let grid_y = u32::try_from(n_planes)
                    .map_err(|_| "kvb2_batch_copy_shift_main_k_fp8 grid_y exceeds u32")?;
                let mut d_planes = d_base + ptrs_off;
                let mut d_src = d_src_pages;
                let mut d_dst = d_dst_pages;
                let mut d_delta = d_delta_pos;
                let mut n_planes_i32 = n_planes as i32;
                let mut n_pages_arg = n_pages_i32;
                let mut ub = unit_bytes;
                let mut pt = page_tokens;
                let mut nkh = n_kv_heads;
                let mut hd = QWEN4_HEAD_DIM;
                let mut rd = QWEN4_ROTARY_DIM;
                let mut theta = QWEN4_ROPE_THETA;
                let mut params: [*mut c_void; 12] = [
                    (&mut d_planes as *mut u64).cast(),
                    (&mut d_src as *mut u64).cast(),
                    (&mut d_dst as *mut u64).cast(),
                    (&mut d_delta as *mut u64).cast(),
                    (&mut n_planes_i32 as *mut i32).cast(),
                    (&mut n_pages_arg as *mut i32).cast(),
                    (&mut ub as *mut u64).cast(),
                    (&mut pt as *mut i32).cast(),
                    (&mut nkh as *mut i32).cast(),
                    (&mut hd as *mut i32).cast(),
                    (&mut rd as *mut i32).cast(),
                    (&mut theta as *mut f32).cast(),
                ];
                unsafe {
                    loaded.stream.launch_2d(
                        loaded.fn_batch_copy_shift_main_k_fp8,
                        grid_x,
                        grid_y,
                        64,
                        0,
                        &mut params,
                        "kvb2_batch_copy_shift_main_k_fp8",
                    )?;
                }
            }

            // Launch 2: Batched uint4 page copy across all `kv-*-value` / invariant planes.
            for (unit_bytes, ptrs_off, n_planes) in copy_staged {
                let grid_x = u32::try_from(n_pages)
                    .map_err(|_| "kvb2_batch_copy_pages_u128 grid_x exceeds u32")?;
                let grid_y = u32::try_from(n_planes)
                    .map_err(|_| "kvb2_batch_copy_pages_u128 grid_y exceeds u32")?;
                let mut d_planes = d_base + ptrs_off;
                let mut d_src = d_src_pages;
                let mut d_dst = d_dst_pages;
                let mut n_planes_i32 = n_planes as i32;
                let mut n_pages_arg = n_pages_i32;
                let mut ub = unit_bytes;
                let mut params: [*mut c_void; 6] = [
                    (&mut d_planes as *mut u64).cast(),
                    (&mut d_src as *mut u64).cast(),
                    (&mut d_dst as *mut u64).cast(),
                    (&mut n_planes_i32 as *mut i32).cast(),
                    (&mut n_pages_arg as *mut i32).cast(),
                    (&mut ub as *mut u64).cast(),
                ];
                unsafe {
                    loaded.stream.launch_2d(
                        loaded.fn_batch_copy_pages_u128,
                        grid_x,
                        grid_y,
                        256,
                        0,
                        &mut params,
                        "kvb2_batch_copy_pages_u128",
                    )?;
                }
            }

            // Launch 3: Batched copy + BF16 MRoPE shift across all `kv-*-selector` planes.
            for (unit_bytes, ptrs_off, n_planes) in selector_staged {
                let recs_per_page = QWEN4_COMPRESSED_RECORDS_PER_PAGE;
                let bytes_per_record_slot = (recs_per_page as u64).saturating_mul(2);
                if bytes_per_record_slot == 0 || !unit_bytes.is_multiple_of(bytes_per_record_slot) {
                    continue;
                }
                let compressed_head_dim = (unit_bytes / bytes_per_record_slot) as i32;
                if compressed_head_dim < QWEN4_ROTARY_DIM {
                    continue;
                }
                let grid_x = u32::try_from((n_pages as u64) * (recs_per_page as u64))
                    .map_err(|_| "kvb2_batch_copy_shift_selector_bf16 grid_x exceeds u32")?;
                let grid_y = u32::try_from(n_planes)
                    .map_err(|_| "kvb2_batch_copy_shift_selector_bf16 grid_y exceeds u32")?;
                let mut d_planes = d_base + ptrs_off;
                let mut d_src = d_src_pages;
                let mut d_dst = d_dst_pages;
                let mut d_delta = d_delta_pos;
                let mut n_planes_i32 = n_planes as i32;
                let mut n_pages_arg = n_pages_i32;
                let mut ub = unit_bytes;
                let mut rpp = recs_per_page;
                let mut chd = compressed_head_dim;
                let mut rd = QWEN4_ROTARY_DIM;
                let mut theta = QWEN4_ROPE_THETA;
                let mut params: [*mut c_void; 11] = [
                    (&mut d_planes as *mut u64).cast(),
                    (&mut d_src as *mut u64).cast(),
                    (&mut d_dst as *mut u64).cast(),
                    (&mut d_delta as *mut u64).cast(),
                    (&mut n_planes_i32 as *mut i32).cast(),
                    (&mut n_pages_arg as *mut i32).cast(),
                    (&mut ub as *mut u64).cast(),
                    (&mut rpp as *mut i32).cast(),
                    (&mut chd as *mut i32).cast(),
                    (&mut rd as *mut i32).cast(),
                    (&mut theta as *mut f32).cast(),
                ];
                unsafe {
                    loaded.stream.launch_2d(
                        loaded.fn_batch_copy_shift_selector_bf16,
                        grid_x,
                        grid_y,
                        64,
                        0,
                        &mut params,
                        "kvb2_batch_copy_shift_selector_bf16",
                    )?;
                }
            }
        }

        // Copy full `last_row` / `base_row` metadata once into `dst_row` (preserving
        // `conv1d`, `ple_*`, `rope_delta`, QSA boundary buffers, short-convs, and draft context).
        if dst_row_addr != base_or_last_row_addr {
            unsafe {
                loaded
                    .stream
                    .copy_dtod_async(dst_row_addr, base_or_last_row_addr, row_bytes_usize)?;
            }
        }

        // Launch 3b (Inkling 2): Batched 1-launch stitch/roll of all local sliding-window rings
        // (`pos mod ring_pages`) inside `STATE_ROWS` from each brick's original state slot.
        if !state_layout.local_ring_offsets.is_empty()
            && !local_ring_copies.is_empty()
            && state_layout.local_ring_page_bytes > 0
        {
            let grid_x = u32::try_from(local_ring_copies.len())
                .map_err(|_| "kvb2_batch_stitch_local_rings grid_x exceeds u32")?;
            let grid_y = u32::try_from(state_layout.local_ring_offsets.len())
                .map_err(|_| "kvb2_batch_stitch_local_rings grid_y exceeds u32")?;
            let mut dst_ptr = dst_row_addr;
            let mut d_ring_offs = d_base + ring_offs_off;
            let mut d_src_rows = d_base + ring_src_rows_off;
            let mut d_src_slots = d_base + ring_src_slots_off;
            let mut d_dst_slots = d_base + ring_dst_slots_off;
            let mut n_rings_i32 = state_layout.local_ring_offsets.len() as i32;
            let mut n_copies_i32 = local_ring_copies.len() as i32;
            let mut ring_pb = state_layout.local_ring_page_bytes;
            let mut params: [*mut c_void; 8] = [
                (&mut dst_ptr as *mut u64).cast(),
                (&mut d_ring_offs as *mut u64).cast(),
                (&mut d_src_rows as *mut u64).cast(),
                (&mut d_src_slots as *mut u64).cast(),
                (&mut d_dst_slots as *mut u64).cast(),
                (&mut n_rings_i32 as *mut i32).cast(),
                (&mut n_copies_i32 as *mut i32).cast(),
                (&mut ring_pb as *mut u64).cast(),
            ];
            unsafe {
                loaded.stream.launch_2d(
                    loaded.fn_batch_stitch_local_rings,
                    grid_x,
                    grid_y,
                    256,
                    0,
                    &mut params,
                    "kvb2_batch_stitch_local_rings",
                )?;
            }
        }

        // Launch 4: Single-pass batched GDN recurrent state compose across ALL 30 spans x ALL bricks.
        if run_gdn_kernel && !span_offsets.is_empty() && max_span_n_fp32 > 0 {
            let blocks_per_span = u32::try_from((max_span_n_fp32 + 255) / 256)
                .unwrap_or(2048)
                .min(2048)
                .max(1);
            let grid_y = u32::try_from(span_offsets.len())
                .map_err(|_| "kvb2_batch_compose_gdn_state grid_y exceeds u32")?;
            let mut dst_ptr = dst_row_addr;
            let mut d_src_rows = d_base + gdn_src_off;
            let mut d_weights = d_base + gdn_w_off;
            let mut n_bricks_i32 = gdn_weights.len() as i32;
            let mut d_span_offs = d_base + span_off_off;
            let mut d_span_ns = d_base + span_n_off;
            let mut n_spans_i32 = span_offsets.len() as i32;
            let mut params: [*mut c_void; 7] = [
                (&mut dst_ptr as *mut u64).cast(),
                (&mut d_src_rows as *mut u64).cast(),
                (&mut d_weights as *mut u64).cast(),
                (&mut n_bricks_i32 as *mut i32).cast(),
                (&mut d_span_offs as *mut u64).cast(),
                (&mut d_span_ns as *mut u64).cast(),
                (&mut n_spans_i32 as *mut i32).cast(),
            ];
            unsafe {
                loaded.stream.launch_2d(
                    loaded.fn_batch_compose_gdn_state,
                    blocks_per_span,
                    grid_y,
                    256,
                    0,
                    &mut params,
                    "kvb2_batch_compose_gdn_state",
                )?;
            }
        }

        if !preserve_live_state {
            // Stamp `consumed_tokens` (`i64`) via DtoD from the already-uploaded staging buffer.
            if let Some(consumed_offset) = state_layout.consumed_tokens_offset {
                let consumed_addr = dst_row_addr
                    .checked_add(consumed_offset)
                    .ok_or("consumed_tokens address overflow")?;
                unsafe {
                    loaded.stream.copy_dtod_async(
                        consumed_addr,
                        d_base + consumed_stage_off,
                        size_of::<i64>(),
                    )?;
                }
            }

            // Invalidate QSA raw selector ring positions & rope (`-1i64` == `0xFF` bytes) and stamp
            // `raw_anchor = (consumed_tokens - 1).max(0)` across all QSA layers so `RESTORE` never
            // carries stale brick-extraction positions into the resumed sequence.
            for &(inv_off, inv_len) in &state_layout.qsa_raw_invalidate_spans {
                let inv_addr = dst_row_addr
                    .checked_add(inv_off)
                    .ok_or("qsa raw invalidate span address overflow")?;
                let inv_usize =
                    usize::try_from(inv_len).map_err(|_| "qsa raw invalidate span exceeds usize")?;
                unsafe {
                    loaded.stream.memset_d8_async(inv_addr, 0xFF, inv_usize)?;
                }
            }
            for &anchor_off in &state_layout.qsa_raw_anchor_offsets {
                let anchor_addr = dst_row_addr
                    .checked_add(anchor_off)
                    .ok_or("qsa raw anchor address overflow")?;
                unsafe {
                    loaded.stream.copy_dtod_async(
                        anchor_addr,
                        d_base + anchor_stage_off,
                        size_of::<i64>(),
                    )?;
                }
            }
        }

        // Explicit stream event sync before returning (retires all GPU copies & kernels
        // and keeps `loaded.staging_host` live until the HtoD upload is retired).
        loaded.stream.record(&loaded.sync_event)?;
        loaded.sync_event.synchronize()?;
        Ok(())
    }

    /// Composes `bricks` GPU-to-GPU directly into `dst_pages` and `dst_slot` using
    /// `geometry` and `state_layout` in **<= 4 batched SM120 kernel launches**:
    /// - 1 launch across all `kv-*-key` planes x all pages (copy + FP8 MRoPE shift)
    /// - 1 launch across all `kv-*-value` planes x all pages (vectorized uint4 copy)
    /// - 1 launch across all `kv-*-selector` planes x all pages (copy + BF16 MRoPE shift)
    /// - 1 `copy_dtod_async` of `last_row` metadata + 1 launch across all GDN `recurrent` spans
    /// - 8-byte `consumed_tokens` stamp + explicit stream event sync before returning.
    ///
    /// # Safety
    /// `geometry` plane/row addresses and all page/state slot IDs must be valid live
    /// GPU allocations in this composer's CUDA context.
    pub unsafe fn compose_bricks_gpu(
        &mut self,
        geometry: &CacheGeometry,
        state_layout: &StateRowKvLinkLayout,
        bricks: &[BrickRecord],
        dst_pages: &[PageId],
        dst_slot: StateSlotId,
        mode: ComposeMode,
    ) -> Result<()> {
        let total_pages: usize = bricks.iter().map(|b| b.page_ids.len()).sum();
        if total_pages != dst_pages.len() {
            return Err(format!(
                "compose destination has {} pages, but bricks require {total_pages}",
                dst_pages.len()
            )
            .into());
        }
        if bricks.is_empty() {
            return Err("compose_bricks_gpu requires at least one brick".into());
        }
        validate_mount_states(bricks, mode)?;

        let mut src_pages_flat = Vec::with_capacity(total_pages);
        let mut dst_pages_flat = Vec::with_capacity(total_pages);
        let mut delta_pos_flat = Vec::with_capacity(total_pages);
        let mut dst_cursor = 0usize;
        let mut pos_target = 0i64;
        for brick in bricks {
            let delta = pos_target - brick.orig_pos_offset as i64;
            for (idx, &src_page) in brick.page_ids.iter().enumerate() {
                src_pages_flat.push(src_page.0);
                dst_pages_flat.push(dst_pages[dst_cursor + idx].0);
                delta_pos_flat.push(delta);
            }
            pos_target += brick.n_tokens as i64;
            dst_cursor += brick.page_ids.len();
        }

        let row_bytes = geometry.row.unit_bytes;
        let dst_row_addr = geometry
            .row
            .address
            .checked_add(u64::from(dst_slot.0) * row_bytes)
            .ok_or("destination state row address overflow")?;
        let last_present_slot = bricks
            .iter()
            .rev()
            .find_map(|b| b.state.slot())
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Conflict,
                    "no brick retains STATE_ROWS for mount",
                )
            })?;
        let mut copy_row_addr = geometry
            .row
            .address
            .checked_add(u64::from(last_present_slot.0) * row_bytes)
            .ok_or("last brick state row address overflow")?;

        let (gdn_src_ptrs, gdn_weights, run_gdn_kernel) = match mode {
            ComposeMode::NaiveZero => (Vec::new(), Vec::new(), true),
            ComposeMode::NaiveLast => (Vec::new(), Vec::new(), false),
            ComposeMode::DecayBlend { .. } => {
                let raw_weights = decay_blend_batch_weights_for_bricks(bricks, mode);
                let mut ptrs = Vec::with_capacity(bricks.len());
                let mut weights = Vec::with_capacity(bricks.len());
                let mut stripped_positive = false;
                for (brick, &w) in bricks.iter().zip(raw_weights.iter()) {
                    if w <= 0.0 {
                        continue;
                    }
                    if let BrickState::Present(slot) = brick.state {
                        let addr = geometry
                            .row
                            .address
                            .checked_add(u64::from(slot.0) * row_bytes)
                            .ok_or("brick state row address overflow")?;
                        ptrs.push(addr);
                        weights.push(w);
                    } else {
                        stripped_positive = true;
                    }
                }
                if ptrs.is_empty() {
                    (Vec::new(), Vec::new(), false)
                } else if ptrs.len() == 1 {
                    copy_row_addr = ptrs[0];
                    (Vec::new(), Vec::new(), false)
                } else {
                    // Only renormalize if any positive-weight brick was stripped; otherwise
                    // weights remain bit-identical to `decay_blend_batch_weights_for_bricks`.
                    if stripped_positive {
                        let sum: f32 = weights.iter().sum();
                        if sum > 0.0 {
                            for w in &mut weights {
                                *w /= sum;
                            }
                        }
                    }
                    (ptrs, weights, true)
                }
            }
        };

        let mut local_ring_copies: Vec<(u64, u32, u32)> = Vec::new();
        if !state_layout.local_ring_offsets.is_empty() && state_layout.local_ring_pages > 0 {
            let plan = plan_local_ring_page_copies(
                bricks,
                geometry.page_tokens.max(1) as usize,
                state_layout.local_ring_pages as usize,
            );
            local_ring_copies.reserve(plan.len());
            for (brick_idx, src_slot, dst_slot) in plan {
                if let BrickState::Present(slot) = bricks[brick_idx].state {
                    let src_row_addr = geometry
                        .row
                        .address
                        .checked_add(u64::from(slot.0) * row_bytes)
                        .ok_or("brick local ring source state row address overflow")?;
                    local_ring_copies.push((src_row_addr, src_slot, dst_slot));
                }
            }
        }

        unsafe {
            self.dispatch_batched_compose(
                geometry,
                state_layout,
                &src_pages_flat,
                &dst_pages_flat,
                &delta_pos_flat,
                copy_row_addr,
                dst_row_addr,
                &gdn_src_ptrs,
                &gdn_weights,
                run_gdn_kernel,
                &local_ring_copies,
                pos_target,
                false,
            )
        }
    }

    /// Selective zero-copy variant of [`Self::compose_bricks_gpu`]: copies/MRoPE-shifts ONLY
    /// the explicit `(src_page, dst_page, delta_pos)` entries that require fresh pages while
    /// leaving zero-copy shared pages untouched, then composes `STATE_ROWS` into `dst_slot`.
    ///
    /// # Safety
    /// All pages and state slot IDs must be valid live GPU allocations in `geometry`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn compose_bricks_gpu_selective(
        &mut self,
        geometry: &CacheGeometry,
        state_layout: &StateRowKvLinkLayout,
        bricks: &[BrickRecord],
        copy_ops: &[(PageId, PageId, i64)],
        dst_slot: StateSlotId,
        mode: ComposeMode,
    ) -> Result<()> {
        if bricks.is_empty() {
            return Err("compose_bricks_gpu_selective requires at least one brick".into());
        }
        validate_mount_states(bricks, mode)?;

        let mut src_pages_flat = Vec::with_capacity(copy_ops.len());
        let mut dst_pages_flat = Vec::with_capacity(copy_ops.len());
        let mut delta_pos_flat = Vec::with_capacity(copy_ops.len());
        for &(src_p, dst_p, delta) in copy_ops {
            src_pages_flat.push(src_p.0);
            dst_pages_flat.push(dst_p.0);
            delta_pos_flat.push(delta);
        }
        let pos_target: i64 = bricks.iter().map(|b| b.n_tokens as i64).sum();

        let row_bytes = geometry.row.unit_bytes;
        let dst_row_addr = geometry
            .row
            .address
            .checked_add(u64::from(dst_slot.0) * row_bytes)
            .ok_or("destination state row address overflow")?;
        let last_present_slot = bricks
            .iter()
            .rev()
            .find_map(|b| b.state.slot())
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Conflict,
                    "no brick retains STATE_ROWS for mount",
                )
            })?;
        let last_row_addr = geometry
            .row
            .address
            .checked_add(u64::from(last_present_slot.0) * row_bytes)
            .ok_or("last brick state row address overflow")?;

        let (gdn_src_ptrs, gdn_weights, run_gdn_kernel) = match mode {
            ComposeMode::NaiveZero => (Vec::new(), Vec::new(), true),
            ComposeMode::NaiveLast => (Vec::new(), Vec::new(), false),
            ComposeMode::DecayBlend { .. } => {
                let raw_weights = decay_blend_batch_weights(bricks.len(), mode);
                let mut ptrs = Vec::with_capacity(bricks.len());
                let mut weights = Vec::with_capacity(bricks.len());
                for (brick, &w) in bricks.iter().zip(raw_weights.iter()) {
                    if let BrickState::Present(slot) = brick.state {
                        let addr = geometry
                            .row
                            .address
                            .checked_add(u64::from(slot.0) * row_bytes)
                            .ok_or("brick state row address overflow")?;
                        ptrs.push(addr);
                        weights.push(w);
                    }
                }
                if ptrs.len() <= 1 {
                    (Vec::new(), Vec::new(), false)
                } else {
                    if ptrs.len() < bricks.len() {
                        let sum: f32 = weights.iter().sum();
                        if sum > 0.0 {
                            for w in &mut weights {
                                *w /= sum;
                            }
                        }
                    }
                    (ptrs, weights, true)
                }
            }
        };

        let mut local_ring_copies: Vec<(u64, u32, u32)> = Vec::new();
        if !state_layout.local_ring_offsets.is_empty() && state_layout.local_ring_pages > 0 {
            let plan = plan_local_ring_page_copies(
                bricks,
                geometry.page_tokens.max(1) as usize,
                state_layout.local_ring_pages as usize,
            );
            local_ring_copies.reserve(plan.len());
            for (brick_idx, src_slot, dst_slot_ring) in plan {
                if let BrickState::Present(slot) = bricks[brick_idx].state {
                    let src_row_addr = geometry
                        .row
                        .address
                        .checked_add(u64::from(slot.0) * row_bytes)
                        .ok_or("brick local ring source state row address overflow")?;
                    local_ring_copies.push((src_row_addr, src_slot, dst_slot_ring));
                }
            }
        }

        unsafe {
            self.dispatch_batched_compose(
                geometry,
                state_layout,
                &src_pages_flat,
                &dst_pages_flat,
                &delta_pos_flat,
                last_row_addr,
                dst_row_addr,
                &gdn_src_ptrs,
                &gdn_weights,
                run_gdn_kernel,
                &local_ring_copies,
                pos_target,
                false,
            )
        }
    }

    /// Executes batched page copies/MRoPE shifts for live mid-decode hot-swap (`ΔL == 0`) or
    /// middle-span `<think>` excision (`splice_pages`), optionally preserving the exact live
    /// `STATE_ROWS` at arbitrary non-page-aligned `t` (`preserve_live_state == true`).
    ///
    /// # Safety
    /// All pages and state slot IDs must be valid live GPU allocations in `geometry`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hotswap_pages_gpu(
        &mut self,
        geometry: &CacheGeometry,
        state_layout: &StateRowKvLinkLayout,
        base_slot: StateSlotId,
        dst_slot: StateSlotId,
        copy_ops: &[(PageId, PageId, i64)],
        local_ring_copies: &[(u64, u32, u32)],
        new_consumed_tokens: u64,
        preserve_live_state: bool,
    ) -> Result<()> {
        if copy_ops.is_empty()
            && local_ring_copies.is_empty()
            && base_slot == dst_slot
            && preserve_live_state
        {
            return Ok(());
        }
        let mut src_pages_flat = Vec::with_capacity(copy_ops.len());
        let mut dst_pages_flat = Vec::with_capacity(copy_ops.len());
        let mut delta_pos_flat = Vec::with_capacity(copy_ops.len());
        for &(src_p, dst_p, delta) in copy_ops {
            src_pages_flat.push(src_p.0);
            dst_pages_flat.push(dst_p.0);
            delta_pos_flat.push(delta);
        }
        let row_bytes = geometry.row.unit_bytes;
        let base_row_addr = geometry
            .row
            .address
            .checked_add(u64::from(base_slot.0) * row_bytes)
            .ok_or("hotswap base state row address overflow")?;
        let dst_row_addr = geometry
            .row
            .address
            .checked_add(u64::from(dst_slot.0) * row_bytes)
            .ok_or("hotswap dst state row address overflow")?;
        unsafe {
            self.dispatch_batched_compose(
                geometry,
                state_layout,
                &src_pages_flat,
                &dst_pages_flat,
                &delta_pos_flat,
                base_row_addr,
                dst_row_addr,
                &[],
                &[],
                false,
                local_ring_copies,
                new_consumed_tokens as i64,
                preserve_live_state,
            )
        }
    }

    /// Batched GPU-to-GPU CoW page patch helper for `/v1/kv/patch` (`< 0.5 ms`): copies
    /// `repl_brick` pages into `cow_pages` with fused MRoPE shifts to `target_pos_offset`,
    /// clones `base_slot`'s `STATE_ROWS` into `cow_slot`, stamps `new_total_tokens` at
    /// `consumed_tokens_offset`, and synchronizes before publication.
    ///
    /// # Safety
    /// All pages and state slot IDs must be valid live GPU allocations in `geometry`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn patch_pages_gpu(
        &mut self,
        geometry: &CacheGeometry,
        state_layout: &StateRowKvLinkLayout,
        base_slot: StateSlotId,
        cow_slot: StateSlotId,
        repl_brick: Option<&BrickRecord>,
        cow_pages: &[PageId],
        target_pos_offset: i64,
        new_total_tokens: u64,
    ) -> Result<()> {
        let mut src_pages_flat = Vec::new();
        let mut dst_pages_flat = Vec::new();
        let mut delta_pos_flat = Vec::new();
        if let Some(brick) = repl_brick {
            if brick.page_ids.len() != cow_pages.len() {
                return Err(format!(
                    "patch destination has {} pages, but replacement brick has {}",
                    cow_pages.len(),
                    brick.page_ids.len()
                )
                .into());
            }
            let delta = target_pos_offset - brick.orig_pos_offset as i64;
            src_pages_flat.reserve(cow_pages.len());
            dst_pages_flat.reserve(cow_pages.len());
            delta_pos_flat.reserve(cow_pages.len());
            for (&src_p, &dst_p) in brick.page_ids.iter().zip(cow_pages.iter()) {
                src_pages_flat.push(src_p.0);
                dst_pages_flat.push(dst_p.0);
                delta_pos_flat.push(delta);
            }
        }

        let row_bytes = geometry.row.unit_bytes;
        let base_row_addr = geometry
            .row
            .address
            .checked_add(u64::from(base_slot.0) * row_bytes)
            .ok_or("base state row address overflow")?;
        let cow_row_addr = geometry
            .row
            .address
            .checked_add(u64::from(cow_slot.0) * row_bytes)
            .ok_or("cow state row address overflow")?;

        let mut local_ring_copies: Vec<(u64, u32, u32)> = Vec::new();
        if let Some(brick) = repl_brick
            && !state_layout.local_ring_offsets.is_empty()
            && state_layout.local_ring_pages > 0
            && let BrickState::Present(repl_slot) = brick.state
        {
            let pt = geometry.page_tokens.max(1) as usize;
            let ring_pages = state_layout.local_ring_pages as usize;
            let total_pages = (new_total_tokens as usize) / pt;
            let window_start = total_pages.saturating_sub(ring_pages);
            let dst_start_page = (target_pos_offset.max(0) as usize) / pt;
            let orig_start_page = (brick.orig_pos_offset as usize) / pt;
            let orig_end_page = orig_start_page + brick.page_ids.len();
            let repl_row_addr = geometry
                .row
                .address
                .checked_add(u64::from(repl_slot.0) * row_bytes)
                .ok_or("replacement brick state row address overflow")?;
            for i in 0..brick.page_ids.len() {
                let dst_p = dst_start_page + i;
                let src_p = orig_start_page + i;
                if dst_p >= window_start
                    && dst_p < total_pages
                    && src_p + ring_pages > orig_end_page
                {
                    local_ring_copies.push((
                        repl_row_addr,
                        (src_p % ring_pages) as u32,
                        (dst_p % ring_pages) as u32,
                    ));
                }
            }
        }

        unsafe {
            self.dispatch_batched_compose(
                geometry,
                state_layout,
                &src_pages_flat,
                &dst_pages_flat,
                &delta_pos_flat,
                base_row_addr,
                cow_row_addr,
                &[],
                &[],
                false,
                &local_ring_copies,
                new_total_tokens as i64,
                false,
            )
        }
    }

    /// Uploads a temporary page table onto the device buffer if needed (for external callers).
    ///
    /// # Safety
    /// Caller must ensure `self` is bound to a live CUDA context.
    pub unsafe fn upload_page_table(&mut self, pages: &[i32]) -> Result<u64> {
        let bytes = pages
            .len()
            .checked_mul(size_of::<i32>())
            .ok_or("page table byte length overflow")?;
        let loaded = self.ensure_loaded()?;
        if loaded.d_page_table_cap < pages.len() || loaded.d_page_table.is_none() {
            loaded.d_page_table = Some(loaded.stream.alloc_device(bytes.max(64))?);
            loaded.d_page_table_cap = pages.len();
        }
        let ptr = loaded.d_page_table.as_ref().unwrap().ptr();
        if !pages.is_empty() {
            unsafe {
                loaded
                    .stream
                    .copy_htod_async(ptr, pages.as_ptr().cast(), bytes)?;
            }
        }
        Ok(ptr)
    }

    /// Copies a brick's raw GPU KV pages across all planes + optionally its `STATE_ROWS` slot
    /// off GPU into host memory via `cuMemcpyDtoHAsync` and synchronizes before returning.
    /// When `strip_state == true` (or `state_slot.is_none()`), skips copying `STATE_ROWS`
    /// (`state_stripped = true`, saving ~62 MiB/brick in Host RAM/NVMe).
    ///
    /// # Safety
    /// All plane/row addresses in `geometry`, `page_ids`, and `state_slot` must be live GPU memory.
    pub unsafe fn offload_brick_gpu(
        &mut self,
        geometry: &CacheGeometry,
        page_ids: &[PageId],
        state_slot: Option<StateSlotId>,
        strip_state: bool,
    ) -> Result<OffloadedBrickPayload> {
        let loaded = self.ensure_loaded()?;
        let (pages_bytes, row_bytes) = brick_geometry_bytes(geometry, page_ids.len());
        let pages_len = usize::try_from(pages_bytes).map_err(|_| "offload pages_bytes exceeds usize")?;
        let mut pages_blob = vec![0u8; pages_len];
        let plane_unit_bytes: Vec<u64> = geometry.planes.iter().map(|p| p.unit_bytes).collect();

        let mut cursor = 0usize;
        for plane in &geometry.planes {
            let unit_usize =
                usize::try_from(plane.unit_bytes).map_err(|_| "plane unit_bytes exceeds usize")?;
            for &page in page_ids {
                let src_addr = plane
                    .address
                    .checked_add((page.0 as u64).saturating_mul(plane.unit_bytes))
                    .ok_or("offload page GPU address overflow")?;
                unsafe {
                    loaded.stream.copy_dtoh_async(
                        pages_blob[cursor..cursor + unit_usize].as_mut_ptr().cast::<c_void>(),
                        src_addr,
                        unit_usize,
                    )?;
                }
                cursor += unit_usize;
            }
        }
        let effective_strip = strip_state || state_slot.is_none();
        let (state_row_blob, stored_row_bytes) = if effective_strip {
            (Vec::new(), 0u64)
        } else {
            let slot = state_slot.unwrap();
            let row_len =
                usize::try_from(row_bytes).map_err(|_| "offload row_bytes exceeds usize")?;
            let mut blob = vec![0u8; row_len];
            let row_src_addr = geometry
                .row
                .address
                .checked_add((slot.0 as u64).saturating_mul(row_bytes))
                .ok_or("offload STATE_ROWS GPU address overflow")?;
            unsafe {
                loaded.stream.copy_dtoh_async(
                    blob.as_mut_ptr().cast::<c_void>(),
                    row_src_addr,
                    row_len,
                )?;
            }
            (blob, row_bytes)
        };
        loaded.stream.record(&loaded.sync_event)?;
        loaded.sync_event.synchronize()?;
        Ok(OffloadedBrickPayload {
            pages_blob,
            state_row_blob,
            plane_unit_bytes,
            row_unit_bytes: stored_row_bytes,
            state_stripped: effective_strip,
        })
    }

    /// Restores an offloaded brick's raw KV pages + optional `STATE_ROWS` slot back onto freshly
    /// allocated GPU pages and state slot via `cuMemcpyHtoDAsync` and synchronizes before returning.
    ///
    /// # Safety
    /// All plane/row addresses in `geometry`, `dst_page_ids`, and `dst_state_slot` must be live GPU memory.
    pub unsafe fn reload_brick_gpu(
        &mut self,
        geometry: &CacheGeometry,
        payload: &OffloadedBrickPayload,
        dst_page_ids: &[PageId],
        dst_state_slot: Option<StateSlotId>,
    ) -> Result<()> {
        let expected_planes: Vec<u64> = geometry.planes.iter().map(|p| p.unit_bytes).collect();
        if payload.plane_unit_bytes != expected_planes {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "offloaded brick plane geometry does not match active model CacheGeometry",
            ));
        }
        let (expected_pages_bytes, expected_row_bytes) =
            brick_geometry_bytes(geometry, dst_page_ids.len());
        if payload.pages_blob.len() as u64 != expected_pages_bytes {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "offloaded brick page payload byte size does not match target page count",
            ));
        }
        if !payload.state_stripped {
            if payload.row_unit_bytes != expected_row_bytes
                || payload.state_row_blob.len() as u64 != expected_row_bytes
            {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "offloaded brick STATE_ROWS payload size does not match active model CacheGeometry",
                ));
            }
            if dst_state_slot.is_none() {
                return Err(Error::execution(
                    ExecutionError::State,
                    "reload of state-bearing brick requires a destination STATE_ROWS slot",
                ));
            }
        }
        let loaded = self.ensure_loaded()?;
        let mut cursor = 0usize;
        for plane in &geometry.planes {
            let unit_usize =
                usize::try_from(plane.unit_bytes).map_err(|_| "plane unit_bytes exceeds usize")?;
            for &page in dst_page_ids {
                let dst_addr = plane
                    .address
                    .checked_add((page.0 as u64).saturating_mul(plane.unit_bytes))
                    .ok_or("reload page GPU address overflow")?;
                unsafe {
                    loaded.stream.copy_htod_async(
                        dst_addr,
                        payload.pages_blob[cursor..cursor + unit_usize].as_ptr().cast::<c_void>(),
                        unit_usize,
                    )?;
                }
                cursor += unit_usize;
            }
        }
        if !payload.state_stripped
            && let Some(slot) = dst_state_slot
        {
            let row_len =
                usize::try_from(expected_row_bytes).map_err(|_| "reload row_bytes exceeds usize")?;
            let row_dst_addr = geometry
                .row
                .address
                .checked_add((slot.0 as u64).saturating_mul(expected_row_bytes))
                .ok_or("reload STATE_ROWS GPU address overflow")?;
            unsafe {
                loaded.stream.copy_htod_async(
                    row_dst_addr,
                    payload.state_row_blob.as_ptr().cast::<c_void>(),
                    row_len,
                )?;
            }
        }
        loaded.stream.record(&loaded.sync_event)?;
        loaded.sync_event.synchronize()?;
        Ok(())
    }

    pub fn require_context(&self) -> Result<(usize, i32)> {
        if self.context == 0 {
            return Err(Error::execution(
                ExecutionError::State,
                "KvLinkGpuComposer has no CUDA context",
            ));
        }
        Ok((self.context, self.device))
    }
}

/// Request payload for `POST /v1/kv/extract`.
#[cfg(any(feature = "server", feature = "runtime-core"))]
#[derive(Clone, Debug, Default, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct KvExtractRequest {
    pub brick_id: String,
    #[serde(default)]
    pub primer_tokens: Option<Vec<u32>>,
    #[serde(default)]
    pub primer_text: Option<String>,
    #[serde(default)]
    pub body_tokens: Option<Vec<u32>>,
    #[serde(default)]
    pub body_text: Option<String>,
    /// Optional ChatML system message rendered via the model's own `Frontend` chat template
    /// (`<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n`) and prepended at `pos = 0`
    /// to `primer` (if non-empty) or `body` (if `primer` is empty), keeping `parse_special = false`
    /// strictly enforced on `primer_text` and `body_text`.
    #[serde(default)]
    pub chat_prefix_system: Option<String>,
    #[serde(default)]
    pub immutable: bool,
    /// Optional fixed bucket size in pages (`target_tokens = pad_to_pages * page_tokens`),
    /// padded with BPE-valid comment slack so `v1 -> v2` hot-swaps keep `delta_L == 0`.
    #[serde(default)]
    pub pad_to_pages: Option<usize>,
    #[serde(default)]
    pub core_parameters: CoreParameters,
}

/// Response payload for `POST /v1/kv/extract`.
#[cfg(any(feature = "server", feature = "runtime-core"))]
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct KvExtractResponse {
    pub brick_id: String,
    pub orig_pos_offset: u64,
    pub n_tokens: u64,
    pub n_pages: usize,
    pub extract_ms: f64,
}

/// Request payload for `POST /v1/kv/mount`.
#[cfg(any(feature = "server", feature = "runtime-core"))]
#[derive(Clone, Debug, Default, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct KvMountRequest {
    pub brick_ids: Vec<String>,
    #[serde(default = "default_compose_mode_str")]
    pub compose_mode: String,
    #[serde(default)]
    pub gamma: Option<f32>,
    #[serde(default)]
    pub core_parameters: CoreParameters,
}

#[cfg(any(feature = "server", feature = "runtime-core"))]
fn default_compose_mode_str() -> String {
    "decay_blend".to_owned()
}

/// Response payload for `POST /v1/kv/mount`.
#[cfg(any(feature = "server", feature = "runtime-core"))]
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct KvMountResponse {
    pub checkpoint_id: String,
    pub total_tokens: u64,
    pub n_pages: usize,
    pub compose_ms: f64,
    #[serde(default)]
    pub shared_pages_reused: usize,
    #[serde(default)]
    pub allocated_pages: usize,
    #[serde(default)]
    pub view_cache_hit: bool,
}

/// Active decoding/prefilling request entry returned by `GET /v1/kv/active`.
#[cfg(any(feature = "server", feature = "runtime-core"))]
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub struct KvActiveRequestInfo {
    pub agent_id: String,
    pub slot: usize,
    pub phase: String,
    pub prompt_tokens: usize,
    pub consumed_tokens: u64,
    pub generated_tokens: u32,
    pub thinking_open: bool,
    pub checkpoint_id: Option<String>,
    pub shared_pages_count: usize,
    pub private_pages_count: usize,
    pub hotswap_count: u32,
}

/// Response payload for `GET /v1/kv/active`.
#[cfg(any(feature = "server", feature = "runtime-core"))]
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub struct KvActiveResponse {
    pub active: Vec<KvActiveRequestInfo>,
}

/// Request payload for `POST /v1/kv/hotswap`: live mid-decode shared-brick hot-swap,
/// `<kv_update>` interrupt injection, and optional `<think>` history excision.
#[cfg(any(feature = "server", feature = "runtime-core"))]
#[derive(Clone, Debug, Default, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct KvHotSwapRequest {
    /// Target active `kvlink_agent_id`s to hot-swap (ignored when `all == true`).
    #[serde(default)]
    pub agent_ids: Vec<String>,
    /// Target every active decoding request currently running in the worker.
    #[serde(default)]
    pub all: bool,
    /// Optional brick replacement range `[page_start..page_end)` (must satisfy `ΔL == 0`
    /// against `replacement_brick_id.n_pages` when `replacement_brick_id` is provided).
    #[serde(default)]
    pub page_start: usize,
    #[serde(default)]
    pub page_end: usize,
    #[serde(default)]
    pub replacement_brick_id: Option<String>,
    /// Short interrupt text (e.g. `<kv_update ...>...</kv_update>`) prefilled right at
    /// each target agent's decode cursor immediately after swapping pages.
    #[serde(default)]
    pub inject_text: Option<String>,
    /// Optional `<think>` excision mode:
    /// - `None` / `"none"`: preserve all `<think>` KV in place at token `t` (zero `<think>` re-prefill).
    /// - `"rewind_to_prompt"`: drop wasted `<think>` pages back to the initial checkpoint, apply the
    ///   patched brick, and resume cleanly with `inject_text` capsule.
    /// - `"splice_pages"`: physically excise `[excise_page_start..excise_page_end)` from the live
    ///   snapshot and backward-MRoPE-shift trailing pages `[excise_page_end..t_aligned)`.
    #[serde(default)]
    pub excise_think_mode: Option<String>,
    #[serde(default)]
    pub excise_page_start: Option<usize>,
    #[serde(default)]
    pub excise_page_end: Option<usize>,
    #[serde(default)]
    pub core_parameters: CoreParameters,
}

/// Per-agent receipt returned by `POST /v1/kv/hotswap`.
#[cfg(any(feature = "server", feature = "runtime-core"))]
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct KvHotSwapAgentResult {
    pub agent_id: String,
    pub status: String,
    pub paused_at_consumed_tokens: u64,
    pub paused_at_generated_tokens: u32,
    pub new_checkpoint_id: Option<String>,
    pub new_consumed_tokens: u64,
    pub injected_tokens: usize,
    pub excised_pages: usize,
    pub shared_pages_reused: usize,
    pub allocated_pages: usize,
    pub hotswap_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Response payload for `POST /v1/kv/hotswap`.
#[cfg(any(feature = "server", feature = "runtime-core"))]
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct KvHotSwapResponse {
    pub results: Vec<KvHotSwapAgentResult>,
    pub total_ms: f64,
}

/// Request payload for `POST /v1/kv/patch`.
#[cfg(any(feature = "server", feature = "runtime-core"))]
#[derive(Clone, Debug, Default, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct KvPatchRequest {
    pub base_checkpoint_id: String,
    pub page_start: usize,
    pub page_end: usize,
    #[serde(default)]
    pub replacement_brick_id: Option<String>,
    #[serde(default)]
    pub replacement_text: Option<String>,
    #[serde(default)]
    pub replacement_tokens: Option<Vec<u32>>,
    #[serde(default)]
    pub core_parameters: CoreParameters,
}

/// Response payload for `POST /v1/kv/patch`.
#[cfg(any(feature = "server", feature = "runtime-core"))]
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct KvPatchResponse {
    pub checkpoint_id: String,
    pub patch_ms: f64,
    pub total_tokens: u64,
}

/// Request payload for `POST /v1/kv/evict`.
#[cfg(any(feature = "server", feature = "runtime-core"))]
#[derive(Clone, Debug, Default, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct KvEvictRequest {
    #[serde(default)]
    pub brick_ids: Vec<String>,
    #[serde(default)]
    pub prefix: Option<String>,
    #[serde(default)]
    pub all: bool,
    #[serde(default)]
    pub delete_files: bool,
}

/// Response payload for `POST /v1/kv/evict`.
#[cfg(any(feature = "server", feature = "runtime-core"))]
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct KvEvictResponse {
    pub evicted: usize,
    pub remaining: usize,
}

/// Single brick entry returned by `GET /v1/kv/bricks`.
#[cfg(any(feature = "server", feature = "runtime-core"))]
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub struct KvBrickInfo {
    pub brick_id: String,
    pub tier: BrickTier,
    pub n_tokens: u64,
    pub n_pages: usize,
    pub orig_pos_offset: u64,
    pub vram_bytes: u64,
    pub ram_bytes: u64,
    pub disk_bytes: u64,
    pub state_slot_id: Option<u32>,
    pub checkpoint_id: Option<String>,
    pub aligned_64: bool,
    pub core_parameters_digest: String,
    pub immutable: bool,
    #[serde(default)]
    pub state_stripped: bool,
    #[serde(default)]
    pub freq: u64,
    pub created_at_ms: u64,
    pub last_used_ms: u64,
}

/// Unified arena + host cache telemetry returned by `GET /v1/kv/bricks`.
#[cfg(any(feature = "server", feature = "runtime-core"))]
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub struct KvArenaStats {
    pub total_pages: usize,
    pub free_pages: usize,
    pub prefix_cached_pages: usize,
    pub snapshot_backing_pages: usize,
    pub kvlink_brick_pages: usize,
    pub kvlink_brick_count: usize,
    pub host_cache_bytes: u64,
    pub host_cache_cap_bytes: u64,
}

/// Response payload for `GET /v1/kv/bricks`.
#[cfg(any(feature = "server", feature = "runtime-core"))]
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub struct KvBricksInventoryResponse {
    pub bricks: Vec<KvBrickInfo>,
    pub arena: KvArenaStats,
    pub tbw_24h_bytes: u64,
    pub tbw_24h_cap_bytes: u64,
    #[serde(default)]
    pub nvme_enabled: bool,
    #[serde(default)]
    pub nvme_dir: Option<String>,
}

/// Request payload for `POST /v1/kv/offload`.
#[cfg(any(feature = "server", feature = "runtime-core"))]
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub struct KvOffloadRequest {
    pub brick_ids: Vec<String>,
    pub target: String,
    #[serde(default)]
    pub immutable: bool,
    #[serde(default)]
    pub nvme_dir: Option<String>,
    /// When true, omits `STATE_ROWS` from the offloaded payload (`BrickState::Stripped`),
    /// saving ~62 MiB/brick in Host RAM / NVMe.
    #[serde(default)]
    pub strip_state: bool,
}

/// Per-brick status entry inside [`KvOffloadResponse`].
#[cfg(any(feature = "server", feature = "runtime-core"))]
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub struct KvOffloadBrickResult {
    pub brick_id: String,
    pub status: String,
    pub tier: BrickTier,
    pub reason: Option<String>,
}

/// Response payload for `POST /v1/kv/offload`.
#[cfg(any(feature = "server", feature = "runtime-core"))]
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct KvOffloadResponse {
    pub offloaded: Vec<String>,
    pub target: String,
    pub reclaimed_vram_bytes: u64,
    pub reclaimed_pages: usize,
    pub elapsed_ms: f64,
    pub results: Vec<KvOffloadBrickResult>,
    pub tbw_24h_bytes: u64,
    pub tbw_24h_cap_bytes: u64,
}

/// Request payload for `POST /v1/kv/reload`.
#[cfg(any(feature = "server", feature = "runtime-core"))]
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub struct KvReloadRequest {
    pub brick_ids: Vec<String>,
}

/// Response payload for `POST /v1/kv/reload`.
#[cfg(any(feature = "server", feature = "runtime-core"))]
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct KvReloadResponse {
    pub reloaded: Vec<String>,
    pub restored_vram_bytes: u64,
    pub restored_pages: usize,
    pub elapsed_ms: f64,
}

/// Live status payload returned by `GET /v1/lora/status`.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct LoraStatus {
    pub enabled: bool,
    pub adapter_path: Option<String>,
    pub scale: f32,
    pub effective_scale: f32,
    pub rank: u32,
    pub lora_alpha: f32,
    pub matched_pairs: usize,
    pub target_bytes: u64,
    pub last_apply_ms: f64,
    pub cached_scale: Option<f32>,
}

impl LoraStatus {
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            adapter_path: None,
            scale: 0.0,
            effective_scale: 0.0,
            rank: 0,
            lora_alpha: 0.0,
            matched_pairs: 0,
            target_bytes: 0,
            last_apply_ms: 0.0,
            cached_scale: None,
        }
    }
}

/// Request payload accepted by `POST /v1/lora/scale`.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct LoraScaleRequest {
    pub scale: f32,
}

/// Response payload returned by `POST /v1/lora/scale`.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct LoraScaleResponse {
    #[serde(flatten)]
    pub status: LoraStatus,
    pub apply_ms: f64,
    pub cache_hit: bool,
}

#[cfg(test)]
mod tests {
    use flare_selene::{CacheGeometry, Plane, geometry::CodecField};

    use super::*;

    #[test]
    fn embedded_sm120_cubin_contains_all_8_kernels() {
        let info = validate_cubin_elf(KVB2_FP8_MROPE_SHIFT_CUBIN).unwrap();
        assert_eq!(info.elf_class, 2);
        assert_eq!(info.elf_data, 1);
        assert_eq!(info.machine, EM_CUDA);
        assert!(info.section_count > 0);
        for symbol in [
            b"kvb2_mount_k_mrope_fp8".as_slice(),
            b"kvb2_shift_compressed_k_mrope".as_slice(),
            b"kvb2_compose_gdn_state".as_slice(),
            b"kvb2_shift_main_k_fp8_inplace".as_slice(),
            b"kvb2_batch_copy_shift_main_k_fp8".as_slice(),
            b"kvb2_batch_copy_pages_u128".as_slice(),
            b"kvb2_batch_copy_shift_selector_bf16".as_slice(),
            b"kvb2_batch_compose_gdn_state".as_slice(),
        ] {
            assert!(
                KVB2_FP8_MROPE_SHIFT_CUBIN
                    .windows(symbol.len())
                    .any(|w| w == symbol),
                "embedded cubin missing kernel symbol {}",
                String::from_utf8_lossy(symbol)
            );
        }
    }

    #[test]
    fn decay_blend_batch_weights_match_sequential_fold() {
        let bricks: Vec<[f32; 4]> = vec![
            [1.0, -2.0, 4.0, 0.5],
            [3.0, 5.0, -1.0, 2.0],
            [-4.0, 2.0, 6.0, 1.5],
            [2.5, -1.5, 3.5, -3.0],
            [0.25, 8.0, -2.5, 4.0],
        ];
        for gamma in [0.0f32, 0.35, DEFAULT_DECAY_BLEND_GAMMA, 1.0] {
            let mode = ComposeMode::DecayBlend { gamma };
            for n in 1..=bricks.len() {
                let weights = decay_blend_batch_weights(n, mode);
                assert_eq!(weights.len(), n);
                let weight_sum: f32 = weights.iter().sum();
                assert!(
                    (weight_sum - 1.0).abs() < 1e-5,
                    "gamma={gamma}, n={n}: weights sum={weight_sum}"
                );

                // Sequential reference fold: acc_0 = B_0, acc_k = g*acc_{k-1} + (1-g)*B_k.
                let mut seq = bricks[0];
                for brick in &bricks[1..n] {
                    let prev = seq;
                    compose_gdn_state_host(&mut seq, Some(&prev), Some(brick), mode, 1.0);
                }

                // Single-pass batched linear combination.
                let mut batched = [0.0f32; 4];
                for (w, brick) in weights.iter().zip(&bricks[..n]) {
                    for i in 0..4 {
                        batched[i] += w * brick[i];
                    }
                }
                for i in 0..4 {
                    assert!(
                        (batched[i] - seq[i]).abs() < 1e-4,
                        "gamma={gamma}, n={n}, elem={i}: batched={} vs seq={}",
                        batched[i],
                        seq[i]
                    );
                }
            }
        }
        assert!(decay_blend_batch_weights(4, ComposeMode::NaiveZero).is_empty());
        assert_eq!(
            decay_blend_batch_weights(3, ComposeMode::NaiveLast),
            vec![0.0, 0.0, 1.0]
        );
    }

    #[test]
    fn state_row_layout_detects_all_10_qsa_layers_and_invalidates_raw_ring() {
        // Construct a synthetic qwen38 / WARMIND v2 STATE_ROWS CodecField map with:
        // - 2 GDN layers (recurrent + conv1d)
        // - ple_convolution, last_hidden, consumed_tokens (8B), ple_history (16B), rope_delta (8B)
        // - ALL 10 QSA layers (raw_keys 4096B BF16, raw_positions 128B, raw_rope 384B,
        //   raw_anchor 8B, boundary_key 256B, boundary_value 256B, boundary_selector 128B)
        let mut fields = Vec::new();
        let mut offset = 0u64;
        let mut push_field = |len: u64, encoding: u32| -> u64 {
            offset = offset.div_ceil(256) * 256;
            let start = offset;
            fields.push(CodecField {
                buffer: "continuations".into(),
                offset: start,
                length: len,
                encoding,
            });
            offset += len;
            start
        };

        let gdn0_rec = push_field(64, CODEC_ENCODING_FLOAT32_MATRIX_128);
        let gdn0_conv = push_field(64, 20);
        let gdn1_rec = push_field(64, CODEC_ENCODING_FLOAT32_MATRIX_128);
        let _gdn1_conv = push_field(64, 20);
        let _ple_conv = push_field(128, 32);
        let _last_hidden = push_field(64, CODEC_ENCODING_BFLOAT16);
        let consumed_off = push_field(8, CODEC_ENCODING_BYTES);
        let _ple_hist = push_field(16, CODEC_ENCODING_BYTES);
        let rope_delta_off = push_field(8, CODEC_ENCODING_BYTES);

        let mut expected_inv = Vec::new();
        let mut expected_anchors = Vec::new();
        for _layer in 0..10 {
            let _raw_keys = push_field(4096, CODEC_ENCODING_BFLOAT16);
            let raw_pos = push_field(128, CODEC_ENCODING_BYTES);
            let raw_rope = push_field(384, CODEC_ENCODING_BYTES);
            let raw_anchor = push_field(8, CODEC_ENCODING_BYTES);
            let _b_key = push_field(256, CODEC_ENCODING_BYTES);
            let _b_val = push_field(256, CODEC_ENCODING_BYTES);
            let _b_sel = push_field(128, CODEC_ENCODING_BFLOAT16);
            expected_inv.push((raw_pos, 128));
            expected_inv.push((raw_rope, 384));
            expected_anchors.push(raw_anchor);
        }
        let row_bytes = offset.div_ceil(256) * 256;

        let geometry = CacheGeometry {
            page_tokens: 64,
            page_capacity: 64,
            row_capacity: 8,
            row: Plane {
                name: "continuations".into(),
                address: 0x1000_0000,
                unit_bytes: row_bytes,
            },
            planes: vec![Plane {
                name: "kv-3-key".into(),
                address: 0x2000_0000,
                unit_bytes: 32768,
            }],
            placement: Default::default(),
            codec_fields: fields,
            snapshot_pages: Vec::new(),
        };

        let layout = StateRowKvLinkLayout::from_geometry_and_contract(&geometry, None);
        assert_eq!(layout.recurrent_spans, vec![(gdn0_rec, 64), (gdn1_rec, 64)]);
        assert_eq!(layout.consumed_tokens_offset, Some(consumed_off));
        assert_eq!(layout.qsa_raw_invalidate_spans.len(), 20);
        assert_eq!(layout.qsa_raw_invalidate_spans, expected_inv);
        assert_eq!(layout.qsa_raw_anchor_offsets.len(), 10);
        assert_eq!(layout.qsa_raw_anchor_offsets, expected_anchors);

        // Verify host composition zeroes/blends recurrent spans, preserves conv1d/rope_delta,
        // stamps consumed_tokens = 33_856, invalidates all 10 QSA raw_positions/raw_rope to -1,
        // and stamps all 10 QSA raw_anchor fields to 33_855!
        let mut brick = vec![0x33u8; row_bytes as usize];
        brick[gdn0_conv as usize..gdn0_conv as usize + 64].fill(0x7A);
        brick[rope_delta_off as usize..rope_delta_off as usize + 8]
            .copy_from_slice(&17i64.to_le_bytes());
        for &anc in &expected_anchors {
            brick[anc as usize..anc as usize + 8].copy_from_slice(&4095i64.to_le_bytes());
        }

        let mut dst = vec![0u8; row_bytes as usize];
        compose_state_row_bytes_host(
            &mut dst,
            &[&brick],
            &layout,
            ComposeMode::NaiveZero,
            33_856,
        )
        .unwrap();
        assert!(dst[gdn0_rec as usize..gdn0_rec as usize + 64].iter().all(|&b| b == 0));
        assert_eq!(
            &dst[gdn0_conv as usize..gdn0_conv as usize + 64],
            &[0x7Au8; 64]
        );
        assert_eq!(
            i64::from_le_bytes(
                dst[consumed_off as usize..consumed_off as usize + 8]
                    .try_into()
                    .unwrap()
            ),
            33_856
        );
        assert_eq!(
            i64::from_le_bytes(
                dst[rope_delta_off as usize..rope_delta_off as usize + 8]
                    .try_into()
                    .unwrap()
            ),
            17
        );
        for &(inv_off, inv_len) in &expected_inv {
            assert!(
                dst[inv_off as usize..(inv_off + inv_len) as usize]
                    .iter()
                    .all(|&b| b == 0xFF),
                "expected QSA raw span at {inv_off} to be invalidated to -1 (0xFF)"
            );
        }
        for &anc in &expected_anchors {
            assert_eq!(
                i64::from_le_bytes(dst[anc as usize..anc as usize + 8].try_into().unwrap()),
                33_855
            );
        }
    }

    #[test]
    fn inkling2_mini_arch_profile_and_zero_rotation_classification() {
        let mut planes = Vec::new();
        for layer in [5usize, 11, 17, 23, 29, 35, 41, 47] {
            for kind in ["key", "value"] {
                planes.push(Plane {
                    name: format!("layer{layer}.{kind}"),
                    address: 0x2000_0000 + (planes.len() as u64) * 0x100_0000,
                    unit_bytes: 131_072,
                });
            }
        }
        planes.push(Plane {
            name: "draft1.key".into(),
            address: 0x3000_0000,
            unit_bytes: 262_144,
        });
        planes.push(Plane {
            name: "draft1.value".into(),
            address: 0x3100_0000,
            unit_bytes: 262_144,
        });

        let geometry = CacheGeometry {
            page_tokens: 128,
            page_capacity: 256,
            row_capacity: 32,
            row: Plane {
                name: "continuations".into(),
                address: 0x1000_0000,
                unit_bytes: 107_347_968,
            },
            planes,
            placement: Default::default(),
            codec_fields: Vec::new(),
            snapshot_pages: Vec::new(),
        };

        let layout = StateRowKvLinkLayout::from_geometry_and_contract(&geometry, None);
        assert_eq!(
            layout.arch_profile,
            KvArchProfile::Inkling2RelPos {
                local_ring_pages: 9,
                local_ring_page_bytes: 131_072,
            }
        );
        assert_eq!(layout.local_ring_offsets.len(), 80);
        assert_eq!(layout.local_ring_offsets[0], 0);
        assert_eq!(layout.local_ring_offsets[79], 79 * 9 * 131_072);
        assert_eq!(layout.consumed_tokens_offset, Some(107_308_032));
        assert!(layout.recurrent_spans.is_empty());
        assert!(layout.qsa_raw_invalidate_spans.is_empty());
        assert!(layout.qsa_raw_anchor_offsets.is_empty());

        for plane in &geometry.planes {
            assert_eq!(
                classify_kv_plane_for_arch(&plane.name, layout.arch_profile),
                KvPlaneKind::PositionInvariant,
                "Inkling 2 plane {} must never be routed to MRoPE K-rotation",
                plane.name
            );
        }
    }

    #[test]
    fn inkling2_local_ring_multi_brick_stitch_and_page_tokens_128_registry() {
        let mut reg = BrickRegistry::new();
        reg.set_page_tokens(128);
        assert_eq!(reg.page_tokens(), 128);

        let make_brick = |id: &str, orig_pos: u64, n_pages: usize, slot: u32, stripped: bool| {
            let pages: Vec<PageId> = (0..n_pages as u32).map(PageId).collect();
            let mut rec = BrickRecord::new(
                id,
                pages,
                StateSlotId(slot),
                None,
                orig_pos,
                (n_pages * 128) as u64,
                vec![42u32; n_pages * 128],
                CoreParameters::default(),
            )
            .with_page_tokens(128);
            if stripped {
                rec = rec.with_state(BrickState::Stripped);
            }
            rec
        };

        // 1. Registry accepts 128-token bricks and rejects 64-token bricks.
        let bad64 = BrickRecord::new(
            "bad64",
            vec![PageId(0)],
            StateSlotId(0),
            None,
            0,
            64,
            vec![1u32; 64],
            CoreParameters::default(),
        )
        .with_page_tokens(128);
        assert!(reg.register(bad64).is_err());

        let t0 = make_brick("t0", 0, 1, 0, false);
        let a = make_brick("a", 128, 2, 1, false);
        let b = make_brick("b", 128, 2, 2, false);
        reg.register(t0.clone()).unwrap();
        reg.register(a.clone()).unwrap();
        reg.register(b.clone()).unwrap();

        // 2. Multi-brick plan `[t0 (1p @0), a (2p @128), b (2p @128)]` -> dst pages 0..5.
        let plan = plan_local_ring_page_copies(&[t0, a, b], 128, 9);
        assert_eq!(
            plan,
            vec![
                (0, 0, 0), // t0: orig p=0 -> dst p=0
                (1, 1, 1), // a:  orig p=1 -> dst p=1
                (1, 2, 2), // a:  orig p=2 -> dst p=2
                (2, 1, 3), // b:  orig p=1 -> dst p=3
                (2, 2, 4), // b:  orig p=2 -> dst p=4
            ]
        );

        // Verify host stitching moves exact ring-slot bytes across 2 synthetic rings (page_bytes=16).
        let layout = StateRowKvLinkLayout {
            arch_profile: KvArchProfile::Inkling2RelPos {
                local_ring_pages: 9,
                local_ring_page_bytes: 16,
            },
            local_ring_offsets: vec![0, 9 * 16],
            local_ring_pages: 9,
            local_ring_page_bytes: 16,
            ..Default::default()
        };
        let row_len = 2 * 9 * 16;
        let mut row_t0 = vec![0u8; row_len];
        let mut row_a = vec![0u8; row_len];
        let mut row_b = vec![0u8; row_len];
        for ring in 0..2 {
            let base = ring * 9 * 16;
            row_t0[base..base + 16].fill(0x10 + ring as u8);
            row_a[base + 16..base + 32].fill(0x21 + ring as u8);
            row_a[base + 32..base + 48].fill(0x22 + ring as u8);
            row_b[base + 16..base + 32].fill(0x31 + ring as u8);
            row_b[base + 32..base + 48].fill(0x32 + ring as u8);
        }
        let mut dst = vec![0xEEu8; row_len];
        stitch_local_rings_host(&mut dst, &[&row_t0, &row_a, &row_b], &layout, &plan).unwrap();
        for ring in 0..2 {
            let base = ring * 9 * 16;
            assert_eq!(&dst[base..base + 16], &[0x10 + ring as u8; 16]);
            assert_eq!(&dst[base + 16..base + 32], &[0x21 + ring as u8; 16]);
            assert_eq!(&dst[base + 32..base + 48], &[0x22 + ring as u8; 16]);
            assert_eq!(&dst[base + 48..base + 64], &[0x31 + ring as u8; 16]);
            assert_eq!(&dst[base + 64..base + 80], &[0x32 + ring as u8; 16]);
        }

        // 3. Wrap-around past 9 ring pages (12 pages = 1536t) with early stripped brick skipped cleanly.
        let early = make_brick("early", 0, 3, 0, true);
        let mid = make_brick("mid", 128, 5, 1, false);
        let tail = make_brick("tail", 128, 4, 2, false);
        let wrap_plan = plan_local_ring_page_copies(&[early, mid, tail], 128, 9);
        assert_eq!(wrap_plan.len(), 9);
        // dst_p = 3..8 come from mid (orig 1..6), dst_p = 8..12 come from tail (orig 1..5 -> dst slots 8, 0, 1, 2)
        assert_eq!(wrap_plan[0], (1, 1, 3));
        assert_eq!(wrap_plan[5], (2, 1, 8));
        assert_eq!(wrap_plan[6], (2, 2, 0));
        assert_eq!(wrap_plan[7], (2, 3, 1));
        assert_eq!(wrap_plan[8], (2, 4, 2));
    }
}
