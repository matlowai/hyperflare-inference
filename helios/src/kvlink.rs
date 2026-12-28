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
    mem::MaybeUninit,
    path::{Component, Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

use blake2::{
    Blake2b, Digest,
    digest::consts::{U16, U32},
};
use flare_selene::{CacheGeometry, CheckpointId, PageId, StateSlotId};
use rayon::prelude::*;

use crate::{
    AdmissionError, Error, ExecutionError, Result,
    cuda::{BATCH_ENTRIES, DeviceBuffer, Event, LoadedModule, PinnedHost, Stream},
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
/// - `kvb2_batch_gdn_ortho_gram`
/// - `kvb2_batch_gdn_ortho_solve`
/// - `kvb2_batch_gdn_ortho_apply`
/// - `keystone_flash_3way_autoboost_kernel`
/// - `keystone_flash_3way_autoboost_bf16_kernel`
pub const KVB2_FP8_MROPE_SHIFT_CUBIN: &[u8] = include_bytes!("kvlink/kvb2_fp8_mrope_shift.cubin");

/// Default mount-boundary GDN recurrent state damping factor `gamma_gdn` (`1.0` = exact
/// bit-identical bypass; production opt-in `0.50` for split-brick/coding bleed cure; `0.0` for
/// Exp X7 pure-QSA verbatim mode). Applied ONCE at mount boundary to carried `S_0`, NEVER
/// per-token pre-`RMSNormGated` (A7b Table 42).
pub const DEFAULT_GDN_DAMPING_GAMMA: f32 = 1.0;

/// Validates an optional mount-boundary GDN damping scalar `gamma_gdn` (`[0.0, 1.0]`, default `1.0`).
pub fn validate_gamma_gdn(gamma_gdn: Option<f32>) -> Result<f32> {
    let g = gamma_gdn.unwrap_or(DEFAULT_GDN_DAMPING_GAMMA);
    if !g.is_finite() || !(0.0..=1.0).contains(&g) {
        return Err(format!(
            "gamma_gdn (gdn_damping_gamma) must be a finite float in [0.0, 1.0], got {g}"
        )
        .into());
    }
    Ok(if g == 0.0 { 0.0 } else { g })
}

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
/// Selene `CodecField.encoding` wire ID for 20-byte BF16 convolution slices (`Convolution20`).
pub const CODEC_ENCODING_CONVOLUTION_20: u32 = 20;
/// Selene `CodecField.encoding` wire ID for 32-byte BF16 convolution slices (`Convolution32`).
pub const CODEC_ENCODING_CONVOLUTION_32: u32 = 32;
/// Selene `CodecField.encoding` wire ID for Mistral-5 planar FP8 DSA `index_k` pages (`64 * 132 = 8_448` B).
pub const CODEC_ENCODING_INDEX_132: u32 = 41;

/// ELF machine ID for NVIDIA CUDA cubins (`EM_CUDA`).
const EM_CUDA: u16 = 190;
/// Magic header for atomic self-describing `.kvb2` offloaded brick files on NVMe.
pub const KVB2_OFFLOAD_MAGIC: &[u8; 8] = b"KVB2OFFL";
/// Binary container format version for `.kvb2` offloaded brick files.
pub const KVB2_OFFLOAD_VERSION: u32 = 1;
/// Rolling 24h SSD write cap (`20 GiB`) for offloaded bricks when
/// `--prefix-cache-disk-max-write-gb-per-day` is not given.
pub const DEFAULT_NVME_TBW_24H_CAP_BYTES: u64 = 20 * 1024 * 1024 * 1024;
/// That option; `u64::MAX` when it was not given. A prefix store knows it too, but not every server has one.
static NVME_TBW_24H_CAP_OPTION: AtomicU64 = AtomicU64::new(u64::MAX);
/// The host memory that brick offloads leave free unless `--kvlink-ram-reserve` says otherwise: this
/// share of the total, and never more than the maximum. KVDeck reckons the same (`kvlink/host_memory.py`).
pub const RAM_RESERVE_SHARE: f64 = 0.16;
pub const MAX_RAM_RESERVE_BYTES: u64 = 14 * 1024 * 1024 * 1024;
/// `--kvlink-ram-reserve`; `u64::MAX` when it was not given. One for the process, as the memory is one.
static RAM_RESERVE_OPTION: AtomicU64 = AtomicU64::new(u64::MAX);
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
    /// `S_warm`-centered per-head sequential Modified Gram-Schmidt orthogonalization over
    /// `ΔS_i = S_i - S_warm`, followed by per-head Frobenius norm matching to
    /// `mean_i ||ΔS_i||_F` (`mode = 3`).
    JepaGdnOrthoNorm,
    /// `S_warm`-centered order-invariant per-head Löwdin symmetric orthogonalization (`C^{+/2}`)
    /// over `ΔS_i = S_i - S_warm`, followed by per-head Frobenius norm matching to
    /// `mean_i ||ΔS_i||_F` (`mode = 4`).
    JepaGdnOrthoSymNorm,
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
            "jepa_gdn_ortho_norm" => Ok(Self::JepaGdnOrthoNorm),
            "jepa_gdn_ortho_sym_norm" => Ok(Self::JepaGdnOrthoSymNorm),
            _ => Err(format!(
                "compose_mode must be \"decay_blend\", \"naive_zero\", \"naive_last\", \"jepa_gdn_ortho_norm\", or \"jepa_gdn_ortho_sym_norm\" (got {mode:?})"
            )
            .into()),
        }
    }

    pub fn mode_id(self) -> i32 {
        match self {
            Self::NaiveZero => 0,
            Self::NaiveLast => 1,
            Self::DecayBlend { .. } => 2,
            Self::JepaGdnOrthoNorm => 3,
            Self::JepaGdnOrthoSymNorm => 4,
        }
    }

    pub fn gamma(self) -> f32 {
        match self {
            Self::DecayBlend { gamma } => gamma,
            Self::NaiveZero
            | Self::NaiveLast
            | Self::JepaGdnOrthoNorm
            | Self::JepaGdnOrthoSymNorm => 0.0,
        }
    }

    pub fn is_jepa_gdn_ortho(self) -> bool {
        matches!(self, Self::JepaGdnOrthoNorm | Self::JepaGdnOrthoSymNorm)
    }

    pub fn is_jepa_gdn_ortho_sym(self) -> bool {
        matches!(self, Self::JepaGdnOrthoSymNorm)
    }
}

/// Elements per `Float32Matrix128` GDN recurrent head (`128 × 128` FP32 = `65_536` bytes).
pub const GDN_RECURRENT_HEAD_ELEMS: usize = 128 * 128;
/// Elements per Mistral-5 Gated DeltaProduct (GDP) recurrent head (`64 × 128` FP32 = `32_768` bytes).
pub const MISTRAL5_GDP_HEAD_ELEMS: usize = 64 * 128;
/// Maximum number of active bricks supported by the native SM120 GPU `kvb2_batch_gdn_ortho_*`
/// 3-kernel path (`K > 32` falls back automatically to `compose_gdn_ortho_gpu_via_host`).
pub const KVB2_GDN_ORTHO_MAX_K: usize = 32;
/// Maximum CUDA `gridDim.y` for `kvb2_batch_gdn_ortho_apply` (`total_heads` across all GDN spans).
const KVB2_GDN_ORTHO_MAX_GRID_Y: usize = 65_535;
const JEPA_GDN_ORTHO_EPS: f64 = 1e-8;
const JEPA_GDN_ORTHO_REL_TOL: f64 = 1e-6;
const JEPA_GDN_LOWDIN_EIG_TOL: f64 = 1e-6;

fn jepa_gdn_ortho_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(compute_threads())
            .thread_name(|idx| format!("kvlink-gdn-ortho-{idx}"))
            .build()
            .ok()
    })
    .as_ref()
}

fn infer_recurrent_head_elems(n_elems: usize, arch_head_elems: usize) -> usize {
    let target = if arch_head_elems > 0 {
        arch_head_elems
    } else {
        GDN_RECURRENT_HEAD_ELEMS
    };
    if n_elems >= target && n_elems.is_multiple_of(target) {
        target
    } else {
        n_elems.max(1)
    }
}

/// Pure-Rust cyclic Jacobi eigendecomposition of a real symmetric `n × n` matrix (row-major).
/// Returns `(eigvals, eigvecs)` where column `m` (`eigvecs[i * n + m]`) is the unit eigenvector
/// associated with `eigvals[m]`.
fn jacobi_symmetric_eigh(matrix: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = matrix.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    if n <= 1 {
        let vals = if n == 1 { vec![a[0]] } else { Vec::new() };
        return (vals, v);
    }

    const MAX_SWEEPS: usize = 100;
    const OFFDIAG_TOL: f64 = 1e-14;

    for _ in 0..MAX_SWEEPS {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q].abs();
                if apq > max_off {
                    max_off = apq;
                }
            }
        }
        if max_off <= OFFDIAG_TOL {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() <= 1e-15 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let hyp = tau.hypot(1.0);
                let t = if tau >= 0.0 {
                    1.0 / (tau + hyp)
                } else {
                    -1.0 / (-tau + hyp)
                };
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r * n + p];
                    let arq = a[r * n + q];
                    let nrp = c * arp - s * arq;
                    let nrq = s * arp + c * arq;
                    a[r * n + p] = nrp;
                    a[p * n + r] = nrp;
                    a[r * n + q] = nrq;
                    a[q * n + r] = nrq;
                }

                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let eigvals = (0..n).map(|i| a[i * n + i]).collect();
    (eigvals, v)
}

fn compose_gdn_ortho_single_head_mgs(
    dst: &mut [f32],
    bricks: &[&[f32]],
    warm: Option<&[f32]>,
) {
    let d = dst.len();
    let k = bricks.len();
    let mut basis: Vec<Vec<f32>> = Vec::with_capacity(k);
    let mut total = vec![0.0f64; d];
    let mut u = vec![0.0f32; d];
    let mut sum_delta_norms = 0.0f64;

    for &brick in bricks {
        let mut d_norm_sq = 0.0f64;
        if let Some(w) = warm {
            for j in 0..d {
                let delta = brick[j] - w[j];
                u[j] = delta;
                let df = f64::from(delta);
                d_norm_sq += df * df;
            }
        } else {
            for j in 0..d {
                let delta = brick[j];
                u[j] = delta;
                let df = f64::from(delta);
                d_norm_sq += df * df;
            }
        }
        let d_norm = d_norm_sq.sqrt();
        sum_delta_norms += d_norm;

        // Two-pass Modified Gram-Schmidt for high orthogonality precision across large K.
        if !basis.is_empty() {
            for _ in 0..2 {
                for q in &basis {
                    let mut proj = 0.0f64;
                    for j in 0..d {
                        proj += f64::from(u[j]) * f64::from(q[j]);
                    }
                    let proj_f32 = proj as f32;
                    for j in 0..d {
                        u[j] -= proj_f32 * q[j];
                    }
                }
            }
        }

        let mut u_norm_sq = 0.0f64;
        for &val in &u {
            let vf = f64::from(val);
            u_norm_sq += vf * vf;
        }
        let u_norm = u_norm_sq.sqrt();
        let thresh = JEPA_GDN_ORTHO_EPS.max(JEPA_GDN_ORTHO_REL_TOL * d_norm);
        if u_norm > thresh {
            for j in 0..d {
                total[j] += f64::from(u[j]);
            }
            let inv_norm = (1.0 / u_norm) as f32;
            let q: Vec<f32> = u.iter().map(|&v| v * inv_norm).collect();
            basis.push(q);
        }
    }

    let target_norm = sum_delta_norms / (k as f64);
    let cur_norm = total.iter().map(|&v| v * v).sum::<f64>().sqrt();
    let scale = if cur_norm > JEPA_GDN_ORTHO_EPS {
        target_norm / cur_norm
    } else {
        0.0
    };

    if let Some(w) = warm {
        for j in 0..d {
            dst[j] = (f64::from(w[j]) + total[j] * scale) as f32;
        }
    } else {
        for j in 0..d {
            dst[j] = (total[j] * scale) as f32;
        }
    }
}

fn compose_gdn_ortho_single_head_lowdin(
    dst: &mut [f32],
    bricks: &[&[f32]],
    warm: Option<&[f32]>,
) {
    let d = dst.len();
    let k = bricks.len();
    let mut norms = vec![0.0f64; k];
    let mut d_hats: Vec<Vec<f32>> = vec![vec![0.0f32; d]; k];

    for (i, &brick) in bricks.iter().enumerate() {
        let mut norm_sq = 0.0f64;
        let row = &mut d_hats[i];
        if let Some(w) = warm {
            for j in 0..d {
                let delta = brick[j] - w[j];
                row[j] = delta;
                let df = f64::from(delta);
                norm_sq += df * df;
            }
        } else {
            for j in 0..d {
                let delta = brick[j];
                row[j] = delta;
                let df = f64::from(delta);
                norm_sq += df * df;
            }
        }
        let norm = norm_sq.sqrt();
        norms[i] = norm;
        if norm > JEPA_GDN_ORTHO_EPS {
            let inv = (1.0 / norm) as f32;
            for val in row.iter_mut() {
                *val *= inv;
            }
        } else {
            row.fill(0.0);
        }
    }

    // Symmetric K x K pairwise cosine Gram matrix C = D_hat @ D_hat^T.
    let mut gram = vec![0.0f64; k * k];
    for i in 0..k {
        if norms[i] <= JEPA_GDN_ORTHO_EPS {
            continue;
        }
        let mut diag = 0.0f64;
        for &val in &d_hats[i] {
            let vf = f64::from(val);
            diag += vf * vf;
        }
        gram[i * k + i] = diag;
        for j in (i + 1)..k {
            if norms[j] <= JEPA_GDN_ORTHO_EPS {
                continue;
            }
            let mut dot = 0.0f64;
            let row_i = &d_hats[i];
            let row_j = &d_hats[j];
            for idx in 0..d {
                dot += f64::from(row_i[idx]) * f64::from(row_j[idx]);
            }
            gram[i * k + j] = dot;
            gram[j * k + i] = dot;
        }
    }

    let (eigvals, eigvecs) = jacobi_symmetric_eigh(&gram, k);
    let eig_tol = JEPA_GDN_ORTHO_EPS.max(JEPA_GDN_LOWDIN_EIG_TOL);
    let inv_sqrt: Vec<f64> = eigvals
        .iter()
        .map(|&ev| if ev > eig_tol { ev.sqrt().recip() } else { 0.0 })
        .collect();

    // w = C^{+/2} @ norms = V diag(inv_sqrt) (V^T @ norms).
    let mut vt_norms = vec![0.0f64; k];
    for m in 0..k {
        let mut acc = 0.0f64;
        for j in 0..k {
            acc += eigvecs[j * k + m] * norms[j];
        }
        vt_norms[m] = acc * inv_sqrt[m];
    }
    let mut weights = vec![0.0f64; k];
    for i in 0..k {
        let mut acc = 0.0f64;
        for m in 0..k {
            acc += eigvecs[i * k + m] * vt_norms[m];
        }
        weights[i] = acc;
    }

    let mut delta_raw = vec![0.0f64; d];
    for (i, &weight) in weights.iter().enumerate() {
        if weight == 0.0 {
            continue;
        }
        let row = &d_hats[i];
        for j in 0..d {
            delta_raw[j] += weight * f64::from(row[j]);
        }
    }

    let target_norm = norms.iter().sum::<f64>() / (k as f64);
    let cur_norm = delta_raw.iter().map(|&v| v * v).sum::<f64>().sqrt();
    let scale = if cur_norm > JEPA_GDN_ORTHO_EPS {
        target_norm / cur_norm
    } else {
        0.0
    };

    if let Some(w) = warm {
        for j in 0..d {
            dst[j] = (f64::from(w[j]) + delta_raw[j] * scale) as f32;
        }
    } else {
        for j in 0..d {
            dst[j] = (delta_raw[j] * scale) as f32;
        }
    }
}

/// Composes `K` per-brick FP32 GDN recurrent state tensors across `H = dst.len() / head_elems`
/// independent heads using either sequential Modified Gram-Schmidt (`symmetric == false`,
/// `jepa_gdn_ortho_norm`) or order-invariant Löwdin symmetric orthogonalization (`symmetric == true`,
/// `jepa_gdn_ortho_sym_norm`), with optional `S_warm` centering and per-head Frobenius norm
/// matching to `mean_i ||ΔS_i||_F`.
pub fn compose_gdn_ortho_heads(
    dst: &mut [f32],
    bricks: &[&[f32]],
    warm: Option<&[f32]>,
    head_elems: usize,
    symmetric: bool,
) -> Result<()> {
    let total_len = dst.len();
    if total_len == 0 {
        return Ok(());
    }
    if head_elems == 0 || !total_len.is_multiple_of(head_elems) {
        return Err(format!(
            "compose_gdn_ortho_heads requires dst.len() ({total_len}) to be a multiple of head_elems ({head_elems})"
        )
        .into());
    }
    for (i, b) in bricks.iter().enumerate() {
        if b.len() != total_len {
            return Err(format!(
                "compose_gdn_ortho_heads brick {i} length ({}) does not match dst length ({total_len})",
                b.len()
            )
            .into());
        }
    }
    if let Some(w) = warm
        && w.len() != total_len
    {
        return Err(format!(
            "compose_gdn_ortho_heads warm length ({}) does not match dst length ({total_len})",
            w.len()
        )
        .into());
    }
    if bricks.is_empty() {
        dst.fill(0.0);
        return Ok(());
    }
    if bricks.len() == 1 {
        dst.copy_from_slice(bricks[0]);
        return Ok(());
    }

    let n_heads = total_len / head_elems;
    let run_head = |h: usize, dst_head: &mut [f32]| {
        let start = h * head_elems;
        let end = start + head_elems;
        let brick_heads: Vec<&[f32]> = bricks.iter().map(|b| &b[start..end]).collect();
        let warm_head = warm.map(|w| &w[start..end]);
        if symmetric {
            compose_gdn_ortho_single_head_lowdin(dst_head, &brick_heads, warm_head);
        } else {
            compose_gdn_ortho_single_head_mgs(dst_head, &brick_heads, warm_head);
        }
    };

    if n_heads > 1
        && total_len >= MISTRAL5_GDP_HEAD_ELEMS
        && let Some(pool) = jepa_gdn_ortho_pool()
    {
        pool.install(|| {
            dst.par_chunks_exact_mut(head_elems)
                .enumerate()
                .for_each(|(h, dst_head)| run_head(h, dst_head));
        });
    } else {
        for (h, dst_head) in dst.chunks_exact_mut(head_elems).enumerate() {
            run_head(h, dst_head);
        }
    }
    Ok(())
}

/// Composes one `Float32Matrix128` GDN recurrent span using [`compose_gdn_ortho_heads`],
/// automatically partitioning into `128 × 128` (`16_384`-element) heads for full Qwen4 spans
/// and falling back to single-head mode for tiny synthetic test spans.
pub fn compose_gdn_ortho_span_host(
    dst: &mut [f32],
    bricks: &[&[f32]],
    warm: Option<&[f32]>,
    symmetric: bool,
) -> Result<()> {
    compose_gdn_ortho_span_host_with_damping(dst, bricks, warm, symmetric, DEFAULT_GDN_DAMPING_GAMMA)
}

/// Mount-boundary damped variant of [`compose_gdn_ortho_span_host`]:
/// computes `dst = gamma_gdn * S_ortho` with exact bit-identical bypass when `gamma_gdn == 1.0`
/// and exact zero-fill when `gamma_gdn == 0.0`.
pub fn compose_gdn_ortho_span_host_with_damping(
    dst: &mut [f32],
    bricks: &[&[f32]],
    warm: Option<&[f32]>,
    symmetric: bool,
    gamma_gdn: f32,
) -> Result<()> {
    compose_gdn_ortho_span_host_with_head_elems(
        dst,
        bricks,
        warm,
        GDN_RECURRENT_HEAD_ELEMS,
        symmetric,
        gamma_gdn,
    )
}

/// Architecture-aware mount-boundary damped recurrent span composer: partitions `dst` using
/// `arch_head_elems` (`8_192` for Mistral-5 GDP `64 × 128`, `16_384` for Qwen4 GDN `128 × 128`)
/// so Mistral-5's `24 × 64 × 128 = 196_608` floats per layer never collapse into 12 merged
/// `128 × 128` head pairs during Löwdin/MGS Gram orthogonalization.
pub fn compose_gdn_ortho_span_host_with_head_elems(
    dst: &mut [f32],
    bricks: &[&[f32]],
    warm: Option<&[f32]>,
    arch_head_elems: usize,
    symmetric: bool,
    gamma_gdn: f32,
) -> Result<()> {
    let g = validate_gamma_gdn(Some(gamma_gdn))?;
    if g == 0.0 {
        dst.fill(0.0);
        return Ok(());
    }
    let head_elems = infer_recurrent_head_elems(dst.len(), arch_head_elems);
    compose_gdn_ortho_heads(dst, bricks, warm, head_elems, symmetric)?;
    if g != 1.0 {
        let g64 = f64::from(g);
        for v in dst.iter_mut() {
            *v = (f64::from(*v) * g64) as f32;
        }
    }
    Ok(())
}

// ============================================================================
// Keystone-KVB (Wave 5 A9 Relevance-Gated AutoBoost + Bayram Mask + PRISM-V)
// ============================================================================

/// Logical KV slice tag for 3-way FlashDecoding (`0 = R`, `1 = K`, `2 = C`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeystoneSliceTag {
    /// Rest slice `R`: BOS + `KVD_SYSTEM_PRIMER` + recent turns + live query tokens (untouched).
    Rest = 0,
    /// Keystone / Anchor brick slice `K`: primary anchor `.kvb` brick.
    Keystone = 1,
    /// Carried bricks slice `C`: remaining mounted `.kvb` bricks.
    Carried = 2,
}

/// Reweighting mode for `keystone_flash_3way_autoboost_kernel` matching `keystone_autoboost.py`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "server", feature = "runtime-core"),
    derive(serde::Deserialize, serde::Serialize)
)]
#[cfg_attr(
    any(feature = "server", feature = "runtime-core"),
    serde(rename_all = "snake_case")
)]
pub enum KeystoneMode {
    #[default]
    Static,
    RatioClip,
    ExactTarget,
    #[cfg_attr(
        any(feature = "server", feature = "runtime-core"),
        serde(alias = "gated_boost")
    )]
    GatedAutoboost,
}

impl KeystoneMode {
    pub fn parse(mode: &str) -> Result<Self> {
        match mode {
            "static" => Ok(Self::Static),
            "ratio_clip" => Ok(Self::RatioClip),
            "exact_target" => Ok(Self::ExactTarget),
            "gated_autoboost" | "gated_boost" => Ok(Self::GatedAutoboost),
            _ => Err(format!(
                "keystone mode must be \"static\", \"ratio_clip\", \"exact_target\", or \"gated_autoboost\" (got {mode:?})"
            )
            .into()),
        }
    }

    pub const fn mode_id(self) -> i32 {
        match self {
            Self::Static => 0,
            Self::RatioClip => 1,
            Self::ExactTarget => 2,
            Self::GatedAutoboost => 3,
        }
    }
}

/// Configuration for exact O(N) 3-way FlashDecoding `Keystone-AutoBoost` + Bayram Query-Head
/// Exclusion + `PRISM-V` anchor steering (defaults are exact 0.0 bit-identical bypass).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    any(feature = "server", feature = "runtime-core"),
    derive(serde::Deserialize, serde::Serialize)
)]
pub struct KeystoneKvbConfig {
    #[cfg_attr(any(feature = "server", feature = "runtime-core"), serde(default))]
    pub mode: KeystoneMode,
    #[cfg_attr(
        any(feature = "server", feature = "runtime-core"),
        serde(default = "default_one_f32")
    )]
    pub balance: f32,
    #[cfg_attr(any(feature = "server", feature = "runtime-core"), serde(default))]
    pub psi_target: f32,
    #[cfg_attr(
        any(feature = "server", feature = "runtime-core"),
        serde(default = "default_keystone_eps_carry")
    )]
    pub eps_carry: f32,
    #[cfg_attr(
        any(feature = "server", feature = "runtime-core"),
        serde(default = "default_keystone_delta")
    )]
    pub delta: f32,
    #[cfg_attr(
        any(feature = "server", feature = "runtime-core"),
        serde(default = "default_keystone_tau_gate")
    )]
    pub tau_gate: f32,
    #[cfg_attr(
        any(feature = "server", feature = "runtime-core"),
        serde(default = "default_keystone_b_cap")
    )]
    pub b_cap: f32,
    #[cfg_attr(
        any(feature = "server", feature = "runtime-core"),
        serde(default = "default_one_f32")
    )]
    pub v_scale_k: f32,
    #[cfg_attr(any(feature = "server", feature = "runtime-core"), serde(default))]
    pub anchor_brick: Option<String>,
    /// Number of leading tokens (BOS + `KVD_SYSTEM_PRIMER`, e.g. `53` or `64` on Qwen4-35B)
    /// that MUST reside strictly in the untouched Rest slice `R`.
    #[cfg_attr(
        any(feature = "server", feature = "runtime-core"),
        serde(default = "default_keystone_primer_tokens")
    )]
    pub primer_tokens: u64,
    /// Optional Bayram per-query-head exclusion mask (`[H_q]`; `1` = exempt -> `b=1.0, v_scale_k=1.0`).
    #[cfg_attr(any(feature = "server", feature = "runtime-core"), serde(default))]
    pub head_exempt_mask: Option<Vec<u8>>,
}

fn default_one_f32() -> f32 {
    1.0
}

fn default_keystone_eps_carry() -> f32 {
    0.05
}

fn default_keystone_delta() -> f32 {
    1e-6
}

fn default_keystone_tau_gate() -> f32 {
    0.05
}

fn default_keystone_b_cap() -> f32 {
    5.0
}

fn default_keystone_primer_tokens() -> u64 {
    1
}

impl Default for KeystoneKvbConfig {
    fn default() -> Self {
        Self {
            mode: KeystoneMode::Static,
            balance: 1.0,
            psi_target: 0.0,
            eps_carry: default_keystone_eps_carry(),
            delta: default_keystone_delta(),
            tau_gate: default_keystone_tau_gate(),
            b_cap: default_keystone_b_cap(),
            v_scale_k: 1.0,
            anchor_brick: None,
            primer_tokens: default_keystone_primer_tokens(),
            head_exempt_mask: None,
        }
    }
}

impl KeystoneKvbConfig {
    /// Verified Wave 5 A9 Table 38 production policy (`gated_autoboost`).
    pub fn a9_production(anchor_brick: impl Into<String>, primer_tokens: u64) -> Self {
        Self {
            mode: KeystoneMode::GatedAutoboost,
            balance: 2.0,
            psi_target: 0.80,
            eps_carry: 0.05,
            delta: 1e-6,
            tau_gate: 0.05,
            b_cap: 5.0,
            v_scale_k: 1.0,
            anchor_brick: Some(anchor_brick.into()),
            primer_tokens: primer_tokens.max(1),
            head_exempt_mask: None,
        }
    }

    /// Verified Wave 5 A9 `PRISM-V` V-only anchor steering (`b = 1.0`, softmax untouched).
    pub fn prism_v(anchor_brick: impl Into<String>, v_scale_k: f32, primer_tokens: u64) -> Self {
        Self {
            mode: KeystoneMode::Static,
            balance: 1.0,
            psi_target: 0.0,
            v_scale_k,
            anchor_brick: Some(anchor_brick.into()),
            primer_tokens: primer_tokens.max(1),
            ..Self::default()
        }
    }

    /// Returns `true` when this config is an exact `0.0` bit-identical bypass.
    pub fn is_identity(&self) -> bool {
        if self.v_scale_k != 1.0 {
            return false;
        }
        match self.mode {
            KeystoneMode::Static => self.balance == 1.0,
            KeystoneMode::RatioClip | KeystoneMode::ExactTarget | KeystoneMode::GatedAutoboost => {
                self.psi_target <= 0.0
            }
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !self.balance.is_finite() || self.balance < 1.0 {
            return Err(format!(
                "keystone balance must be finite and >= 1.0, got {}",
                self.balance
            )
            .into());
        }
        if !self.psi_target.is_finite() || !(0.0..=1.0).contains(&self.psi_target) {
            return Err(format!(
                "keystone psi_target must be finite and in [0.0, 1.0], got {}",
                self.psi_target
            )
            .into());
        }
        if !self.eps_carry.is_finite() || !(0.0..=1.0).contains(&self.eps_carry) {
            return Err(format!(
                "keystone eps_carry must be finite and in [0.0, 1.0], got {}",
                self.eps_carry
            )
            .into());
        }
        if !self.delta.is_finite() || self.delta <= 0.0 {
            return Err(format!(
                "keystone delta must be finite and > 0.0, got {}",
                self.delta
            )
            .into());
        }
        if !self.tau_gate.is_finite() || self.tau_gate < 0.0 {
            return Err(format!(
                "keystone tau_gate must be finite and >= 0.0, got {}",
                self.tau_gate
            )
            .into());
        }
        if !self.b_cap.is_finite() || self.b_cap < 1.0 {
            return Err(format!(
                "keystone b_cap must be finite and >= 1.0, got {}",
                self.b_cap
            )
            .into());
        }
        if !self.v_scale_k.is_finite() || self.v_scale_k < 1.0 {
            return Err(format!(
                "keystone v_scale_k must be finite and >= 1.0, got {}",
                self.v_scale_k
            )
            .into());
        }
        Ok(())
    }
}

/// Summary of logical page-slice tags (`R` / `K` / `C`) and BOS-in-`R` validation for a mounted view.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    any(feature = "server", feature = "runtime-core"),
    derive(serde::Deserialize, serde::Serialize)
)]
pub struct KeystoneSliceSummary {
    pub anchor_brick: Option<String>,
    pub mode: KeystoneMode,
    pub balance: f32,
    pub v_scale_k: f32,
    pub k_pages: usize,
    pub c_pages: usize,
    pub r_pages: usize,
    pub bos_in_rest_verified: bool,
    pub execution_status: String,
}

/// Enforces the Wave 5 A9 Pivot #4 BOS / `KVD_SYSTEM_PRIMER` sink isolation invariant:
/// token `0` (BOS) and `[0, primer_len)` MUST strictly reside in the untouched Rest slice `R`,
/// NEVER in `K` (Keystone) or `C` (Carried).
pub fn assert_bos_in_rest_slice(
    k_spans: &[(u64, u64)],
    c_spans: &[(u64, u64)],
    primer_len: u64,
) -> Result<()> {
    let guard_end = primer_len.max(1);
    for &(start, end) in k_spans {
        if end > start && start < guard_end {
            return Err(format!(
                "BOS/primer sink isolation violation: Keystone K span [{start}, {end}) overlaps Rest sink [0, {guard_end}); isolate token 0 and KVD_SYSTEM_PRIMER strictly in R"
            )
            .into());
        }
    }
    for &(start, end) in c_spans {
        if end > start && start < guard_end {
            return Err(format!(
                "BOS/primer sink isolation violation: Carried C span [{start}, {end}) overlaps Rest sink [0, {guard_end}); isolate token 0 and KVD_SYSTEM_PRIMER strictly in R"
            )
            .into());
        }
    }
    Ok(())
}

/// Builds the 1-byte-per-logical-page `uint8_t page_slice_tag[total_pages]` table (`0=R, 1=K, 2=C`)
/// for a mounted brick list and verifies the BOS-in-`R` invariant whenever an active Keystone
/// policy is configured.
pub fn build_keystone_page_slice_tags(
    bricks: &[BrickRecord],
    config: &KeystoneKvbConfig,
) -> Result<(Vec<u8>, KeystoneSliceSummary)> {
    config.validate()?;
    let total_pages: usize = bricks.iter().map(|b| b.page_ids.len()).sum();
    let mut tags = vec![KeystoneSliceTag::Rest as u8; total_pages];
    let mut k_spans = Vec::new();
    let mut c_spans = Vec::new();
    let mut k_pages = 0usize;
    let mut c_pages = 0usize;
    let mut r_pages = 0usize;
    let mut page_cursor = 0usize;
    let mut tok_cursor = 0u64;
    let mut anchor_found = false;

    for (idx, brick) in bricks.iter().enumerate() {
        let n_p = brick.page_ids.len();
        let tok_start = tok_cursor;
        let tok_end = tok_cursor.saturating_add(brick.n_tokens);
        let is_primer_sink = idx == 0 && brick.orig_pos_offset == 0 && bricks.len() > 1;
        let is_anchor = config
            .anchor_brick
            .as_deref()
            .is_some_and(|a| a == brick.brick_id);

        let tag = if is_anchor {
            anchor_found = true;
            k_spans.push((tok_start, tok_end));
            k_pages += n_p;
            KeystoneSliceTag::Keystone
        } else if is_primer_sink || tok_end <= config.primer_tokens.max(1) {
            r_pages += n_p;
            KeystoneSliceTag::Rest
        } else if config.anchor_brick.is_some() {
            c_spans.push((tok_start, tok_end));
            c_pages += n_p;
            KeystoneSliceTag::Carried
        } else {
            r_pages += n_p;
            KeystoneSliceTag::Rest
        };

        for slot in &mut tags[page_cursor..page_cursor + n_p] {
            *slot = tag as u8;
        }
        page_cursor += n_p;
        tok_cursor = tok_end;
    }

    if let Some(anchor) = config.anchor_brick.as_deref()
        && !anchor_found
    {
        return Err(format!(
            "keystone_anchor_brick {anchor:?} is not present in mounted brick_ids"
        )
        .into());
    }

    if !config.is_identity() {
        assert_bos_in_rest_slice(&k_spans, &c_spans, config.primer_tokens)?;
    }

    let execution_status = if config.is_identity() {
        "bypass".to_owned()
    } else {
        "staged_page_tags_cubin_ready_awaiting_aot_qsa_graph_seam".to_owned()
    };

    Ok((
        tags,
        KeystoneSliceSummary {
            anchor_brick: config.anchor_brick.clone(),
            mode: config.mode,
            balance: config.balance,
            v_scale_k: config.v_scale_k,
            k_pages,
            c_pages,
            r_pages,
            bos_in_rest_verified: true,
            execution_status,
        },
    ))
}

#[cfg(any(feature = "server", feature = "runtime-core"))]
fn default_lightning_top_k_pages() -> usize {
    crate::offload::lightning_5m::LIGHTNING_TOP_K_PAGES_DEFAULT
}

#[cfg(any(feature = "server", feature = "runtime-core"))]
fn default_lightning_brick_gap() -> u64 {
    crate::offload::lightning_5m::LIGHTNING_DEFAULT_BRICK_GAP
}

#[cfg(any(feature = "server", feature = "runtime-core"))]
fn default_lightning_k_cand() -> usize {
    crate::offload::lightning_5m::LIGHTNING_K_CAND_DEFAULT
}

#[cfg(any(feature = "server", feature = "runtime-core"))]
fn default_true_bool() -> bool {
    true
}

#[cfg(any(feature = "server", feature = "runtime-core"))]
fn default_lightning_suffix_cap() -> usize {
    crate::offload::lightning_5m::LIGHTNING_KOBAYASHI_SUFFIX_CAP
}

#[cfg(any(feature = "server", feature = "runtime-core"))]
fn default_lightning_lookahead_k() -> usize {
    crate::async_transfer::lightning_lookahead::MAX_GDN_LOOKAHEAD_K
}

/// Explicit opt-in configuration for Phase 2 `Lightning-5M` (`arm3` NoPE-only Stage-1 FP8 scan
/// + brick-scoped Virtual MRoPE + `sym_norm` GDN + `Keystone-AutoBoost` + 3-GDN lookahead DMA).
///
/// Defaults strictly to `enabled: false`, preserving 100% bit-identical zero-overhead bypass
/// on all existing `/v1/kv/mount`, `/v1/kv/patch`, `jepa_gdn_ortho_sym_norm`, and
/// `keystone_flash_3way_autoboost` paths.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    any(feature = "server", feature = "runtime-core"),
    derive(serde::Deserialize, serde::Serialize)
)]
pub struct Lightning5MConfig {
    #[cfg_attr(any(feature = "server", feature = "runtime-core"), serde(default))]
    pub enabled: bool,
    #[cfg_attr(
        any(feature = "server", feature = "runtime-core"),
        serde(default = "default_lightning_top_k_pages")
    )]
    pub top_k_pages: usize,
    #[cfg_attr(
        any(feature = "server", feature = "runtime-core"),
        serde(default = "default_lightning_brick_gap")
    )]
    pub brick_gap: u64,
    #[cfg_attr(
        any(feature = "server", feature = "runtime-core"),
        serde(default = "default_one_f32")
    )]
    pub keystone_boost: f32,
    #[cfg_attr(
        any(feature = "server", feature = "runtime-core"),
        serde(default = "default_one_f32")
    )]
    pub gamma_gdn: f32,
    #[cfg_attr(
        any(feature = "server", feature = "runtime-core"),
        serde(default = "default_lightning_k_cand")
    )]
    pub k_cand: usize,
    #[cfg_attr(
        any(feature = "server", feature = "runtime-core"),
        serde(default = "default_true_bool")
    )]
    pub nope_only_stage1: bool,
    #[cfg_attr(
        any(feature = "server", feature = "runtime-core"),
        serde(default = "default_lightning_suffix_cap")
    )]
    pub suffix_flush_cap: usize,
    #[cfg_attr(
        any(feature = "server", feature = "runtime-core"),
        serde(default = "default_lightning_lookahead_k")
    )]
    pub lookahead_k: usize,
}

impl Default for Lightning5MConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            top_k_pages: crate::offload::lightning_5m::LIGHTNING_TOP_K_PAGES_DEFAULT,
            brick_gap: crate::offload::lightning_5m::LIGHTNING_DEFAULT_BRICK_GAP,
            keystone_boost: 1.0,
            gamma_gdn: DEFAULT_GDN_DAMPING_GAMMA,
            k_cand: crate::offload::lightning_5m::LIGHTNING_K_CAND_DEFAULT,
            nope_only_stage1: true,
            suffix_flush_cap: crate::offload::lightning_5m::LIGHTNING_KOBAYASHI_SUFFIX_CAP,
            lookahead_k: crate::async_transfer::lightning_lookahead::MAX_GDN_LOOKAHEAD_K,
        }
    }
}

impl Lightning5MConfig {
    /// Returns `true` only when `Lightning-5M` was explicitly enabled.
    #[inline]
    pub const fn is_active(&self) -> bool {
        self.enabled
    }

    /// Validates all active parameters. When `enabled == false`, succeeds immediately with zero work.
    pub fn validate(&self) -> Result<()> {
        if !self.enabled {
            return Ok(());
        }
        if self.top_k_pages == 0 {
            return Err("lightning_5m.top_k_pages must be >= 1".into());
        }
        if self.k_cand == 0 {
            return Err("lightning_5m.k_cand must be >= 1".into());
        }
        if !self.keystone_boost.is_finite() || self.keystone_boost < 1.0 {
            return Err("lightning_5m.keystone_boost must be a finite float >= 1.0".into());
        }
        if !self.gamma_gdn.is_finite() || !(0.0..=1.0).contains(&self.gamma_gdn) {
            return Err("lightning_5m.gamma_gdn must be a finite float in [0.0, 1.0]".into());
        }
        if self.suffix_flush_cap == 0
            || self.suffix_flush_cap > crate::offload::lightning_5m::LIGHTNING_KOBAYASHI_SUFFIX_CAP
            || !self
                .suffix_flush_cap
                .is_multiple_of(crate::offload::lightning_5m::LIGHTNING_PAGE_TOKENS)
        {
            return Err(format!(
                "lightning_5m.suffix_flush_cap ({}) must be a positive multiple of {} and <= {}",
                self.suffix_flush_cap,
                crate::offload::lightning_5m::LIGHTNING_PAGE_TOKENS,
                crate::offload::lightning_5m::LIGHTNING_KOBAYASHI_SUFFIX_CAP
            )
            .into());
        }
        if self.lookahead_k == 0
            || self.lookahead_k > crate::async_transfer::lightning_lookahead::MAX_GDN_LOOKAHEAD_K
        {
            return Err(format!(
                "lightning_5m.lookahead_k ({}) must be in 1..={}",
                self.lookahead_k,
                crate::async_transfer::lightning_lookahead::MAX_GDN_LOOKAHEAD_K
            )
            .into());
        }
        Ok(())
    }

    /// Deterministic non-zero fingerprint when enabled; exact `0` when disabled so `MountViewKey`
    /// and manifest hashes remain bit-identical on the disabled default path.
    pub fn cache_fingerprint(&self) -> u64 {
        if !self.enabled {
            return 0;
        }
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        mix(&mut h, b"lightning_5m_v1");
        mix(&mut h, &(self.top_k_pages as u64).to_le_bytes());
        mix(&mut h, &self.brick_gap.to_le_bytes());
        let kb = if self.keystone_boost == 0.0 {
            0.0f32
        } else {
            self.keystone_boost
        };
        let gd = if self.gamma_gdn == 0.0 {
            0.0f32
        } else {
            self.gamma_gdn
        };
        mix(&mut h, &kb.to_bits().to_le_bytes());
        mix(&mut h, &gd.to_bits().to_le_bytes());
        mix(&mut h, &(self.k_cand as u64).to_le_bytes());
        mix(&mut h, &[u8::from(self.nope_only_stage1)]);
        mix(&mut h, &(self.suffix_flush_cap as u64).to_le_bytes());
        mix(&mut h, &(self.lookahead_k as u64).to_le_bytes());
        if h == 0 { 1 } else { h }
    }
}

/// Mount-time telemetry summary emitted when `lightning_5m.enabled == true`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    any(feature = "server", feature = "runtime-core"),
    derive(serde::Deserialize, serde::Serialize)
)]
pub struct Lightning5MMountSummary {
    pub enabled: bool,
    pub top_k_pages: usize,
    pub brick_gap: u64,
    pub keystone_boost: f32,
    pub gamma_gdn: f32,
    pub nope_only_stage1: bool,
    pub k_cand: usize,
    pub suffix_flush_cap: usize,
    pub lookahead_k: usize,
    pub logical_pages: usize,
    pub virtual_span_tokens: u64,
    pub bos_in_rest_verified: bool,
}

/// Computes the validated `Lightning-5M` virtual MRoPE span & BOS-in-`R` verification for a
/// mounted brick list when `config.enabled == true`.
pub fn build_lightning_5m_mount_summary(
    bricks: &[BrickRecord],
    config: &Lightning5MConfig,
    anchor_brick: Option<&str>,
    primer_tokens: u64,
) -> Result<Lightning5MMountSummary> {
    config.validate()?;
    let logical_pages: usize = bricks.iter().map(|b| b.page_ids.len()).sum();
    let mut virtual_span_tokens = 0u64;
    let mut k_spans = Vec::new();
    let mut c_spans = Vec::new();
    let mut tok_cursor = 0u64;

    for (idx, brick) in bricks.iter().enumerate() {
        if idx > 0 {
            virtual_span_tokens = virtual_span_tokens.saturating_add(config.brick_gap);
        }
        virtual_span_tokens = virtual_span_tokens.saturating_add(brick.n_tokens);

        let tok_start = tok_cursor;
        let tok_end = tok_cursor.saturating_add(brick.n_tokens);
        let is_anchor = anchor_brick.is_some_and(|a| a == brick.brick_id);
        let is_primer = idx == 0 && brick.orig_pos_offset == 0 && bricks.len() > 1;
        if is_anchor {
            k_spans.push((tok_start, tok_end));
        } else if !is_primer && anchor_brick.is_some() && tok_end > primer_tokens.max(1) {
            c_spans.push((tok_start, tok_end));
        }
        tok_cursor = tok_end;
    }

    if config.keystone_boost > 1.0 || anchor_brick.is_some() {
        assert_bos_in_rest_slice(&k_spans, &c_spans, primer_tokens)?;
    }

    Ok(Lightning5MMountSummary {
        enabled: config.enabled,
        top_k_pages: config.top_k_pages,
        brick_gap: config.brick_gap,
        keystone_boost: config.keystone_boost,
        gamma_gdn: config.gamma_gdn,
        nope_only_stage1: config.nope_only_stage1,
        k_cand: config.k_cand,
        suffix_flush_cap: config.suffix_flush_cap,
        lookahead_k: config.lookahead_k,
        logical_pages,
        virtual_span_tokens,
        bos_in_rest_verified: true,
    })
}

/// Telemetry returned by [`reduce_3way_keystone_autoboost_host`] for algebraic verification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Keystone3WayTelemetry {
    pub p_k_before: f32,
    pub p_c_before: f32,
    pub s_pie: f32,
    pub p_k_after: f32,
    pub p_c_after: f32,
    pub p_r_after: f32,
    pub b_eff: f32,
    pub v_k_eff: f32,
    pub max_pie_err: f32,
    pub max_row_sum_err: f32,
    pub clamp_floor_violation: f32,
}

/// Pure-Rust FP32 mirror of `keystone_flash_3way_autoboost_kernel` for CPU unit testing and
/// algebraic equivalence verification (zero GPU required).
#[allow(clippy::too_many_arguments)]
pub fn reduce_3way_keystone_autoboost_host(
    o_k: Option<&[f32]>,
    lse_k: &[f32],
    o_c: Option<&[f32]>,
    lse_c: &[f32],
    o_r: Option<&[f32]>,
    lse_r: &[f32],
    num_q_heads: usize,
    head_dim: usize,
    config: &KeystoneKvbConfig,
) -> Result<(Vec<f32>, Vec<f32>, Vec<Keystone3WayTelemetry>)> {
    config.validate()?;
    let num_rows = lse_k.len();
    if lse_c.len() != num_rows || lse_r.len() != num_rows {
        return Err("lse_k, lse_c, lse_r must have identical row counts".into());
    }
    if head_dim == 0 || num_q_heads == 0 {
        return Err("head_dim and num_q_heads must be positive".into());
    }
    let expected = num_rows
        .checked_mul(head_dim)
        .ok_or("reduce_3way_keystone_autoboost_host size overflow")?;
    for (name, opt) in [("o_k", o_k), ("o_c", o_c), ("o_r", o_r)] {
        if let Some(buf) = opt
            && buf.len() != expected
        {
            return Err(format!("{name} length {} != expected {expected}", buf.len()).into());
        }
    }
    if let Some(mask) = config.head_exempt_mask.as_deref()
        && mask.len() != num_q_heads
    {
        return Err(format!(
            "head_exempt_mask length {} != num_q_heads {num_q_heads}",
            mask.len()
        )
        .into());
    }

    let mut out = vec![0.0f32; expected];
    let mut lse_out = vec![f32::NEG_INFINITY; num_rows];
    let mut telem = Vec::with_capacity(num_rows);
    const EPS: f32 = 1e-12;

    for row in 0..num_rows {
        let lk = lse_k[row];
        let lc = lse_c[row];
        let lr = lse_r[row];

        let m = lk.max(lc).max(lr);
        let all_empty = m.is_infinite() && m.is_sign_negative();
        let m_safe = if all_empty { 0.0 } else { m };

        let z_k = if lk.is_infinite() && lk.is_sign_negative() {
            0.0
        } else {
            (lk - m_safe).exp()
        };
        let z_c = if lc.is_infinite() && lc.is_sign_negative() {
            0.0
        } else {
            (lc - m_safe).exp()
        };
        let z_r = if lr.is_infinite() && lr.is_sign_negative() {
            0.0
        } else {
            (lr - m_safe).exp()
        };
        let z_tot = z_k + z_c + z_r;
        let z_tot_safe = z_tot.max(1e-38);
        let inv_z_tot = 1.0 / z_tot_safe;

        let s_num = z_k + z_c;
        let p_k = z_k * inv_z_tot;
        let p_c = z_c * inv_z_tot;
        let s_pie = s_num * inv_z_tot;

        let mut b_eff = match config.mode {
            KeystoneMode::Static => config.balance,
            KeystoneMode::RatioClip => {
                if p_k > EPS && p_c > EPS && config.psi_target > 0.0 {
                    let denom_d = p_k + config.delta;
                    let b_raw = config.psi_target / denom_d;
                    let b_max = ((s_pie - config.eps_carry).max(p_k) / denom_d).max(1.0);
                    b_raw.max(1.0).min(b_max)
                } else {
                    1.0
                }
            }
            KeystoneMode::ExactTarget => {
                if p_k > EPS && p_c > EPS && config.psi_target > p_k {
                    let psi_hi = (s_pie - config.eps_carry).max(p_k);
                    let psi_star = config.psi_target.max(0.0).min(psi_hi).max(p_k);
                    let rem_c = (s_pie - psi_star).max(EPS);
                    let b_exact = (psi_star * p_c) / (rem_c * p_k).max(EPS);
                    b_exact.max(1.0)
                } else {
                    1.0
                }
            }
            KeystoneMode::GatedAutoboost => {
                if p_k > EPS && p_c > EPS && config.psi_target > 0.0 {
                    let denom_d = p_k + config.delta;
                    let b_raw = config.psi_target / denom_d;
                    let b_soft = (s_pie - config.eps_carry).max(p_k) / denom_d;
                    let b_hi = config.b_cap.min(b_soft).max(1.0);
                    let b_clamped = b_raw.max(1.0).min(b_hi);
                    let gate = p_k / (p_k + config.tau_gate.max(1e-12));
                    (b_clamped - 1.0).mul_add(gate, 1.0)
                } else {
                    1.0
                }
            }
        };

        let mut v_k_eff = config.v_scale_k;
        if let Some(mask) = config.head_exempt_mask.as_deref() {
            let h = row % num_q_heads;
            if mask[h] != 0 {
                b_eff = 1.0;
                v_k_eff = 1.0;
            }
        }

        let (w_k, w_c) = if b_eff != 1.0 {
            let denom = b_eff.mul_add(z_k, z_c);
            if denom > EPS {
                let alpha_c = s_num / denom;
                let alpha_k = b_eff * alpha_c;
                (alpha_k * z_k, alpha_c * z_c)
            } else {
                (z_k, z_c)
            }
        } else {
            (z_k, z_c)
        };
        let w_k_v = if v_k_eff != 1.0 { w_k * v_k_eff } else { w_k };

        let row_base = row * head_dim;
        if z_tot > 0.0 {
            for d in 0..head_dim {
                let idx = row_base + d;
                let ok = if z_k > 0.0 {
                    o_k.map_or(0.0, |b| b[idx])
                } else {
                    0.0
                };
                let oc = if z_c > 0.0 {
                    o_c.map_or(0.0, |b| b[idx])
                } else {
                    0.0
                };
                let or_ = if z_r > 0.0 {
                    o_r.map_or(0.0, |b| b[idx])
                } else {
                    0.0
                };
                out[idx] = w_k_v.mul_add(ok, w_c.mul_add(oc, z_r * or_)) * inv_z_tot;
            }
            lse_out[row] = m_safe + z_tot.ln();
        }

        let p_k_after = w_k * inv_z_tot;
        let p_c_after = w_c * inv_z_tot;
        let p_r_after = z_r * inv_z_tot;
        let floor_target = p_c.min(config.eps_carry);
        let clamp_floor_violation = if z_tot > 0.0 {
            (floor_target - p_c_after).max(0.0)
        } else {
            0.0
        };
        telem.push(Keystone3WayTelemetry {
            p_k_before: p_k,
            p_c_before: p_c,
            s_pie,
            p_k_after,
            p_c_after,
            p_r_after,
            b_eff,
            v_k_eff,
            max_pie_err: if z_tot > 0.0 {
                (p_k_after + p_c_after - s_pie).abs()
            } else {
                0.0
            },
            max_row_sum_err: if z_tot > 0.0 {
                (p_k_after + p_c_after + p_r_after - 1.0).abs()
            } else {
                0.0
            },
            clamp_floor_violation,
        });
    }

    Ok((out, lse_out, telem))
}

/// Flattens `state_layout.recurrent_spans` into per-head `(byte_offsets, n_elems, max_head_elems)`
/// descriptors using `state_layout.arch_profile.recurrent_head_elems()` (`8_192` for Mistral-5 GDP,
/// `16_384` for Qwen4 GDN) for the native SM120 `kvb2_batch_gdn_ortho_*` kernels.
pub fn build_gdn_ortho_head_plan(state_layout: &StateRowKvLinkLayout) -> (Vec<u64>, Vec<i64>, i64) {
    let arch_head_elems = state_layout.arch_profile.recurrent_head_elems();
    let mut head_offsets = Vec::new();
    let mut head_elems_vec = Vec::new();
    let mut max_head_elems = 0i64;
    for &(span_off, span_bytes) in &state_layout.recurrent_spans {
        if span_bytes == 0 || !span_bytes.is_multiple_of(4) {
            continue;
        }
        let Ok(n_elems_usize) = usize::try_from(span_bytes / 4) else {
            continue;
        };
        if n_elems_usize == 0 {
            continue;
        }
        let head_elems = infer_recurrent_head_elems(n_elems_usize, arch_head_elems);
        let n_heads = n_elems_usize / head_elems;
        let head_bytes = (head_elems as u64) * 4;
        let head_elems_i64 = head_elems as i64;
        if head_elems_i64 > max_head_elems {
            max_head_elems = head_elems_i64;
        }
        for h in 0..n_heads {
            head_offsets.push(span_off + (h as u64) * head_bytes);
            head_elems_vec.push(head_elems_i64);
        }
    }
    (head_offsets, head_elems_vec, max_head_elems)
}

/// Pure-Rust mirror of the SM120 `kvb2_batch_gdn_ortho_solve` kernel: solves per-brick FP64
/// delta combination weights `alpha[0..k]` purely from the symmetric FP64 Gram matrix
/// `gram[i * k + j] = <Δ_i, Δ_j>`.
pub fn solve_gdn_ortho_gram_weights_host(gram: &[f64], k: usize, symmetric: bool) -> Vec<f64> {
    if k == 0 {
        return Vec::new();
    }
    if k == 1 {
        return vec![1.0];
    }
    debug_assert_eq!(gram.len(), k * k);

    if !symmetric {
        let mut q_mat = vec![0.0f64; k * k];
        let mut p_mat = vec![0.0f64; k * k];
        let mut total_c = vec![0.0f64; k];
        let mut c = vec![0.0f64; k];
        let mut sum_delta_norms = 0.0f64;
        let mut r = 0usize;

        for i in 0..k {
            let d_norm = gram[i * k + i].max(0.0).sqrt();
            sum_delta_norms += d_norm;
            c.fill(0.0);
            c[i] = 1.0;

            if r > 0 {
                for _ in 0..2 {
                    for m in 0..r {
                        let mut proj = 0.0f64;
                        for a in 0..=i {
                            proj += c[a] * p_mat[m * k + a];
                        }
                        for a in 0..=i {
                            c[a] -= proj * q_mat[m * k + a];
                        }
                    }
                }
            }

            let mut u_norm_sq = 0.0f64;
            for a in 0..=i {
                let mut gc_a = 0.0f64;
                for b in 0..=i {
                    gc_a += gram[a * k + b] * c[b];
                }
                u_norm_sq += c[a] * gc_a;
            }
            let u_norm = u_norm_sq.max(0.0).sqrt();
            let thresh = JEPA_GDN_ORTHO_EPS.max(JEPA_GDN_ORTHO_REL_TOL * d_norm);
            if u_norm > thresh {
                let inv_norm = 1.0 / u_norm;
                for a in 0..=i {
                    total_c[a] += c[a];
                    q_mat[r * k + a] = c[a] * inv_norm;
                }
                for a in 0..k {
                    let mut p_val = 0.0f64;
                    for b in 0..=i {
                        p_val += gram[a * k + b] * q_mat[r * k + b];
                    }
                    p_mat[r * k + a] = p_val;
                }
                r += 1;
            }
        }

        let mut cur_norm_sq = 0.0f64;
        for a in 0..k {
            let mut gt_a = 0.0f64;
            for b in 0..k {
                gt_a += gram[a * k + b] * total_c[b];
            }
            cur_norm_sq += total_c[a] * gt_a;
        }
        let cur_norm = cur_norm_sq.max(0.0).sqrt();
        let target_norm = sum_delta_norms / (k as f64);
        let scale = if cur_norm > JEPA_GDN_ORTHO_EPS {
            target_norm / cur_norm
        } else {
            0.0
        };
        return total_c.into_iter().map(|v| v * scale).collect();
    }

    // Order-invariant Löwdin symmetric orthogonalization in Gram space.
    let norms: Vec<f64> = (0..k).map(|i| gram[i * k + i].max(0.0).sqrt()).collect();
    let mut cos_gram = vec![0.0f64; k * k];
    for i in 0..k {
        if norms[i] <= JEPA_GDN_ORTHO_EPS {
            continue;
        }
        for j in 0..k {
            if norms[j] <= JEPA_GDN_ORTHO_EPS {
                continue;
            }
            cos_gram[i * k + j] = gram[i * k + j] / (norms[i] * norms[j]);
        }
    }

    let (eigvals, eigvecs) = jacobi_symmetric_eigh(&cos_gram, k);
    let eig_tol = JEPA_GDN_ORTHO_EPS.max(JEPA_GDN_LOWDIN_EIG_TOL);
    let mut z_scaled = vec![0.0f64; k];
    let mut cur_norm_sq = 0.0f64;
    for m in 0..k {
        let mut z_m = 0.0f64;
        for j in 0..k {
            z_m += eigvecs[j * k + m] * norms[j];
        }
        if eigvals[m] > eig_tol {
            z_scaled[m] = z_m / eigvals[m].sqrt();
            cur_norm_sq += z_m * z_m;
        }
    }
    let cur_norm = cur_norm_sq.max(0.0).sqrt();
    let target_norm = norms.iter().sum::<f64>() / (k as f64);
    let scale = if cur_norm > JEPA_GDN_ORTHO_EPS {
        target_norm / cur_norm
    } else {
        0.0
    };

    let mut alpha = vec![0.0f64; k];
    for i in 0..k {
        if norms[i] <= JEPA_GDN_ORTHO_EPS {
            continue;
        }
        let mut w_i = 0.0f64;
        for m in 0..k {
            w_i += eigvecs[i * k + m] * z_scaled[m];
        }
        alpha[i] = scale * (w_i / norms[i]);
    }
    alpha
}

/// Pure-Rust mirror of the 3-pass SM120 GPU pipeline (`gram` -> `solve` -> `apply`) for CPU
/// equivalence testing against [`compose_gdn_ortho_heads`].
pub fn compose_gdn_ortho_heads_via_gram_host(
    dst: &mut [f32],
    bricks: &[&[f32]],
    warm: Option<&[f32]>,
    head_elems: usize,
    symmetric: bool,
) -> Result<()> {
    let total_len = dst.len();
    if total_len == 0 {
        return Ok(());
    }
    if head_elems == 0 || !total_len.is_multiple_of(head_elems) {
        return Err(format!(
            "compose_gdn_ortho_heads_via_gram_host requires dst.len() ({total_len}) to be a multiple of head_elems ({head_elems})"
        )
        .into());
    }
    if bricks.is_empty() {
        dst.fill(0.0);
        return Ok(());
    }
    if bricks.len() == 1 {
        dst.copy_from_slice(bricks[0]);
        return Ok(());
    }
    let k = bricks.len();
    let n_heads = total_len / head_elems;
    for h in 0..n_heads {
        let lo = h * head_elems;
        let hi = lo + head_elems;
        let w_slice = warm.map(|w| &w[lo..hi]);
        let mut gram = vec![0.0f64; k * k];
        for idx in 0..head_elems {
            let wf = w_slice.map_or(0.0f32, |w| w[idx]);
            let mut deltas = vec![0.0f64; k];
            for b in 0..k {
                deltas[b] = f64::from(if w_slice.is_some() {
                    bricks[b][lo + idx] - wf
                } else {
                    bricks[b][lo + idx]
                });
            }
            for i in 0..k {
                for j in i..k {
                    gram[i * k + j] += deltas[i] * deltas[j];
                }
            }
        }
        for i in 0..k {
            for j in (i + 1)..k {
                gram[j * k + i] = gram[i * k + j];
            }
        }
        let alpha = solve_gdn_ortho_gram_weights_host(&gram, k, symmetric);
        let dst_head = &mut dst[lo..hi];
        if let Some(w) = w_slice {
            for idx in 0..head_elems {
                let wf = w[idx];
                let mut acc = 0.0f64;
                for b in 0..k {
                    let delta = bricks[b][lo + idx] - wf;
                    acc = alpha[b].mul_add(f64::from(delta), acc);
                }
                dst_head[idx] = (f64::from(wf) + acc) as f32;
            }
        } else {
            for idx in 0..head_elems {
                let mut acc = 0.0f64;
                for b in 0..k {
                    acc = alpha[b].mul_add(f64::from(bricks[b][lo + idx]), acc);
                }
                dst_head[idx] = acc as f32;
            }
        }
    }
    Ok(())
}

/// Partitions `bricks` into `(warm_brick_idx, active_brick_indices)` for primer-aware
/// JEPA-GDN-Ortho composition.
///
/// When `bricks.len() >= 2`, `bricks[0].orig_pos_offset == 0`, and at least one brick in
/// `bricks[1..]` is primer-conditioned (`orig_pos_offset > 0`), Slot-0 (`bricks[0]`) serves
/// as `S_warm` (if it retains `STATE_ROWS`) and the state-bearing bricks in `bricks[1..]`
/// form the active delta set `ΔS_i = S_i - S_warm`. Otherwise `S_warm` is `None`
/// (zero-centered) and all state-bearing bricks participate.
pub fn jepa_gdn_ortho_partition_bricks(bricks: &[BrickRecord]) -> (Option<usize>, Vec<usize>) {
    let has_primer_at_0 = bricks.len() >= 2
        && bricks[0].orig_pos_offset == 0
        && bricks[1..].iter().any(|b| b.orig_pos_offset > 0);
    if has_primer_at_0 {
        let active: Vec<usize> = bricks
            .iter()
            .enumerate()
            .skip(1)
            .filter(|(_, b)| !b.state_stripped())
            .map(|(i, _)| i)
            .collect();
        if !active.is_empty() {
            let warm = (!bricks[0].state_stripped()).then_some(0);
            return (warm, active);
        }
        if !bricks[0].state_stripped() {
            return (None, vec![0]);
        }
        return (None, Vec::new());
    }
    let active: Vec<usize> = bricks
        .iter()
        .enumerate()
        .filter(|(_, b)| !b.state_stripped())
        .map(|(i, _)| i)
        .collect();
    (None, active)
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
        ComposeMode::JepaGdnOrthoNorm | ComposeMode::JepaGdnOrthoSymNorm => {
            let mut inputs: Vec<&[f32]> = Vec::with_capacity(2);
            if let Some(a) = src_a
                && a.len() == dst.len()
            {
                inputs.push(a);
            }
            if let Some(b) = src_b
                && b.len() == dst.len()
            {
                inputs.push(b);
            }
            let _ = compose_gdn_ortho_span_host(
                dst,
                &inputs,
                None,
                mode.is_jepa_gdn_ortho_sym(),
            );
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

/// Where the state of a `.kvb` brick is that lies on the card: in a live GPU `STATE_ROWS` slot, in host memory, from where it
/// comes back when a joining reads it, or explicitly `Stripped` (e.g. offloaded with `strip_state=true` to save ~62 MiB/brick)
/// and gone. A brick that is not on the card has its state with its pages; `Present` says only that there is one then.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BrickState {
    Present(StateSlotId),
    InHostMemory(Arc<Vec<u8>>),
    Stripped,
}

impl BrickState {
    pub fn slot(&self) -> Option<StateSlotId> {
        match self {
            Self::Present(slot) => Some(*slot),
            Self::InHostMemory(_) | Self::Stripped => None,
        }
    }

    pub fn in_host_memory(&self) -> Option<&Arc<Vec<u8>>> {
        match self {
            Self::InHostMemory(bytes) => Some(bytes),
            Self::Present(_) | Self::Stripped => None,
        }
    }

    pub fn is_stripped(&self) -> bool {
        matches!(self, Self::Stripped)
    }
}

/// Raw GPU KV page + optional `STATE_ROWS` bytes captured during `/v1/kv/offload` and restored
/// bit-for-bit during `/v1/kv/reload`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OffloadedBrickPayload {
    /// Concatenated page bytes ordered plane-major: `[plane_0 page_0..n][plane_1 page_0..n]...`.
    pub pages_blob: Vec<u8>,
    /// Raw `STATE_ROWS` row bytes for the brick's `state_slot_id` (empty when `state_stripped`). Lent: the state can stay in
    /// host memory when the pages go back to the card.
    pub state_row_blob: Arc<Vec<u8>>,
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

    pub fn holds(&self, handle: &str) -> bool {
        self.views.contains_key(handle)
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

    /// Every view that is held, with one pin each.
    pub fn kept(&self) -> impl Iterator<Item = CheckpointId> {
        self.views.values().map(|&(id, _)| id)
    }

    /// Every view that is held, with the number of its callers.
    pub fn borrows(&self) -> impl Iterator<Item = (&str, usize)> {
        self.views.iter().map(|(handle, &(_, callers))| (handle.as_str(), callers))
    }

    pub fn len(&self) -> usize {
        self.views.len()
    }

    pub fn is_empty(&self) -> bool {
        self.views.is_empty()
    }
}

/// Said to a caller whose waiting time for room is not one.
pub const WAIT_SECONDS_ERROR: &str = "kvlink_wait_seconds (wait_seconds in /v1/kv/mount) must be a finite number of seconds, 0 or more. The server sets no upper limit: with a very large number the request waits until there is room or the client closes the connection";

/// Bounded LRU capacity for cached inline `H_bus` manifest root views backing
/// `(H_bus, tail_token_ids)` linear prefix caching behind `kvlink_brick_ids`. A server that
/// answers more requests at once keeps one for each.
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
    compute_manifest_bus_hash_with_gamma_gdn(
        bricks,
        mode,
        DEFAULT_GDN_DAMPING_GAMMA,
        core_parameters,
    )
}

/// Damping-aware manifest fingerprint `H_bus`. Bit-identical to [`compute_manifest_bus_hash`]
/// whenever `gamma_gdn == 1.0`, and domain-separated whenever `gamma_gdn != 1.0`.
pub fn compute_manifest_bus_hash_with_gamma_gdn(
    bricks: &[BrickRecord],
    mode: ComposeMode,
    gamma_gdn: f32,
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
        ComposeMode::JepaGdnOrthoNorm => {
            hash.update([3u8]);
        }
        ComposeMode::JepaGdnOrthoSymNorm => {
            hash.update([4u8]);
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
    if gamma_gdn != DEFAULT_GDN_DAMPING_GAMMA {
        let canonical_damping = if gamma_gdn == 0.0 { 0.0f32 } else { gamma_gdn };
        hash.update(b"gamma_gdn\0");
        hash.update(canonical_damping.to_bits().to_le_bytes());
    }
    hash.finalize().into()
}

/// Lightning-5M-aware manifest fingerprint `H_bus`. Bit-identical to
/// [`compute_manifest_bus_hash_with_gamma_gdn`] whenever `lightning_5m` is `None` or
/// `enabled == false`, and domain-separated whenever `lightning_5m.enabled == true`.
pub fn compute_manifest_bus_hash_with_lightning_5m(
    bricks: &[BrickRecord],
    mode: ComposeMode,
    gamma_gdn: f32,
    lightning_5m: Option<&Lightning5MConfig>,
    core_parameters: &CoreParameters,
) -> [u8; 32] {
    let base = compute_manifest_bus_hash_with_gamma_gdn(bricks, mode, gamma_gdn, core_parameters);
    let Some(cfg) = lightning_5m.filter(|c| c.is_active()) else {
        return base;
    };
    let mut hash = Blake2b::<U32>::new();
    hash.update(b"kvlink-hbus-lightning-5m-v1\0");
    hash.update(base);
    hash.update(cfg.cache_fingerprint().to_le_bytes());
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
    /// Made to store a file behind it, and no question has read it since. It leaves with the last of the storings: the
    /// next one stands behind one file more and would not find it.
    pub storings_only: bool,
    /// The files whose states it was made from.
    pub states_of: Vec<String>,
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

    /// Every copy that is held, with the number of its callers.
    pub fn borrows(&self) -> impl Iterator<Item = (&str, usize)> {
        let entries = self.active.values().chain(self.draining.values());
        entries.filter(|entry| entry.active_borrows > 0).map(|entry| (entry.checkpoint_handle.as_str(), entry.active_borrows))
    }

    /// Every copy that this cache keeps, with one pin each.
    pub fn kept(&self) -> impl Iterator<Item = CheckpointId> {
        self.active.values().chain(self.draining.values()).map(|entry| entry.checkpoint_id)
    }

    /// Copies that nobody has borrowed: only the pin of this cache keeps them.
    pub fn idle(&self) -> std::collections::HashSet<CheckpointId> {
        self.active.values().filter(|entry| entry.active_borrows == 0).map(|entry| entry.checkpoint_id).collect()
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

    /// Says who has just borrowed the copy. `made`: it was made for this caller.
    pub fn borrowed_by(&mut self, checkpoint_handle: &str, storing: bool, made: bool) {
        if let Some(h_bus) = self.by_handle.get(checkpoint_handle)
            && let Some(entry) = self.active.get_mut(h_bus)
        {
            entry.storings_only = storing && (made || entry.storings_only);
        }
    }

    /// Says which files gave their states to the copy.
    pub fn made_from_states_of(&mut self, checkpoint_handle: &str, files: Vec<String>) {
        if let Some(h_bus) = self.by_handle.get(checkpoint_handle)
            && let Some(entry) = self.active.get_mut(h_bus)
        {
            entry.states_of = files;
        }
    }

    /// Whether a copy that somebody reads at this moment was made from the state of this file.
    pub fn state_is_in_use(&self, brick_id: &str) -> bool {
        let entries = self.active.values().chain(self.draining.values());
        entries.filter(|entry| entry.active_borrows > 0).any(|entry| entry.states_of.iter().any(|id| id == brick_id))
    }

    /// Whether the copy is still held here, by its callers or for the next question.
    pub fn holds(&self, checkpoint_handle: &str) -> bool {
        self.by_handle.contains_key(checkpoint_handle) || self.draining.contains_key(checkpoint_handle)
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
            storings_only: false,
            states_of: Vec::new(),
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
    /// LRU-evicted while in use) or was read by storings only, and its `active_borrows` just
    /// reached `0`, signaling the caller to unpin & reclaim the checkpoint subtree immediately.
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
            if entry.active_borrows == 0 && entry.storings_only {
                return self.remove_active_by_handle(checkpoint_handle);
            }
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

    /// Evicts the least-recently-used **idle** (`active_borrows == 0`) cached `H_bus` manifest
    /// view so its pinned MRoPE-repositioned KV pages and `STATE_ROWS` slot can be reclaimed
    /// immediately under VRAM arena pressure. Returns `None` if all cached views are currently
    /// borrowed by in-flight requests.
    pub fn evict_lru_idle(&mut self) -> Option<ManifestViewEntry> {
        let victim_key = self
            .active
            .iter()
            .filter(|(_, e)| e.active_borrows == 0)
            .min_by_key(|(_, e)| e.last_used_seq)
            .map(|(k, _)| *k)?;
        let victim = self.active.remove(&victim_key)?;
        self.by_handle.remove(&victim.checkpoint_handle);
        Some(victim)
    }

    /// Total number of KV pages currently held by active cached manifest views.
    pub fn total_cached_pages(&self) -> usize {
        self.active.values().map(|e| e.n_pages).sum()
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
        ComposeMode::JepaGdnOrthoNorm | ComposeMode::JepaGdnOrthoSymNorm => {
            if bricks.iter().all(|b| b.state_stripped()) {
                return Err(Error::admission(
                    AdmissionError::Conflict,
                    "cannot mount all-stripped bricks under jepa_gdn_ortho; at least one brick must retain STATE_ROWS",
                ));
            }
        }
    }
    Ok(())
}

/// Sets the daily SSD write cap that the person chose; `None` for the default.
pub fn set_nvme_tbw_24h_cap_bytes(bytes: Option<u64>) {
    NVME_TBW_24H_CAP_OPTION.store(bytes.unwrap_or(u64::MAX), Ordering::Relaxed);
}

/// The daily SSD write cap for offloaded bricks: that of the prefix store if it has one, else the option.
pub fn nvme_tbw_24h_cap_bytes(store_cap: Option<u64>) -> u64 {
    store_cap.unwrap_or_else(|| match NVME_TBW_24H_CAP_OPTION.load(Ordering::Relaxed) {
        u64::MAX => DEFAULT_NVME_TBW_24H_CAP_BYTES,
        bytes => bytes,
    })
}

/// Threads for matrix work on the processor (LoRA patches, orthonormal states): `RAYON_NUM_THREADS`,
/// or else the processor's, at most 8, so that the threads that serve requests keep room.
pub fn compute_threads() -> usize {
    compute_threads_from(
        std::env::var("RAYON_NUM_THREADS").ok().as_deref(),
        std::thread::available_parallelism().map_or(4, |n| n.get()),
    )
}

fn compute_threads_from(chosen: Option<&str>, available: usize) -> usize {
    chosen
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&threads| threads > 0)
        .unwrap_or(available.min(8))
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
    parse_proc_meminfo_bytes(meminfo, "MemAvailable:")
}

fn parse_proc_meminfo_bytes(meminfo: &str, field: &str) -> Option<u64> {
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix(field) {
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

/// The reserve that fits a computer with so much memory, in whole tenths of a GiB as in KVDeck.
/// The maximum when the total is not known.
pub fn default_ram_reserve_bytes(mem_total_bytes: Option<u64>) -> u64 {
    const GIB: f64 = (1u64 << 30) as f64;
    let Some(total) = mem_total_bytes.filter(|&total| total > 0) else {
        return MAX_RAM_RESERVE_BYTES;
    };
    let tenths = (total as f64 / GIB * RAM_RESERVE_SHARE * 10.0).round();
    ((tenths / 10.0 * GIB) as u64).min(MAX_RAM_RESERVE_BYTES)
}

/// Sets the reserve that the person chose; `None` for the one that fits the computer.
pub fn set_ram_reserve_bytes(bytes: Option<u64>) {
    RAM_RESERVE_OPTION.store(bytes.unwrap_or(u64::MAX), Ordering::Relaxed);
}

/// Host memory that brick offloads leave free on this computer.
pub fn ram_reserve_bytes() -> u64 {
    match RAM_RESERVE_OPTION.load(Ordering::Relaxed) {
        u64::MAX => default_ram_reserve_bytes(
            std::fs::read_to_string("/proc/meminfo")
                .ok()
                .and_then(|text| parse_proc_meminfo_bytes(&text, "MemTotal:")),
        ),
        bytes => bytes,
    }
}

/// Kept free under a cgroup memory limit when bricks move to host RAM: room for the engine's own work.
pub const CGROUP_SPARE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Bytes that offloaded bricks may still take: what is left above the host's reserve and,
/// if this process has cgroup limits, below the nearest of them.
pub fn ram_offload_room_bytes(
    mem_available_bytes: u64,
    cgroup_room_bytes: u64,
    ram_reserve_bytes: u64,
) -> u64 {
    mem_available_bytes
        .saturating_sub(ram_reserve_bytes)
        .min(cgroup_room_bytes.saturating_sub(CGROUP_SPARE_BYTES))
}

/// What decides how much host memory offloaded bricks may still take.
#[derive(Clone, Copy, Debug)]
pub struct RamOffloadRoom {
    /// `MemAvailable` of the computer.
    pub available: u64,
    pub reserve: u64,
    /// What the nearest cgroup limit of this process leaves, and that limit.
    pub process_room: u64,
    pub process_limit: u64,
}

impl RamOffloadRoom {
    pub fn read() -> Result<Self> {
        let available = read_proc_mem_available_bytes()?;
        let (process_room, process_limit) = flare_eos::memory_room_and_limit(available, u64::MAX);
        Ok(Self { available, reserve: ram_reserve_bytes(), process_room, process_limit })
    }

    pub fn bytes(&self) -> u64 {
        ram_offload_room_bytes(self.available, self.process_room, self.reserve)
    }

    /// How much has to be freed before `bytes` more may be taken; 0 if they fit.
    pub fn missing_bytes(&self, bytes: u64) -> u64 {
        let computer = bytes.saturating_add(self.reserve).saturating_sub(self.available);
        let process = bytes.saturating_add(CGROUP_SPARE_BYTES).saturating_sub(self.process_room);
        computer.max(process)
    }

    /// Why `offload_bytes` have no room, with the limit that is nearer.
    pub fn refusal(&self, offload_bytes: u64) -> Error {
        let mib = |bytes: u64| bytes / (1024 * 1024);
        let why = if self.process_room.saturating_sub(CGROUP_SPARE_BYTES)
            < self.available.saturating_sub(self.reserve)
        {
            let has = match self.process_limit {
                u64::MAX => "the computer has".to_string(),
                limit => format!("the memory limit of this process ({} MiB) leaves", mib(limit)),
            };
            format!(
                "{has} {} MiB, and {} MiB of them stay free for the server's own work",
                mib(self.process_room),
                mib(CGROUP_SPARE_BYTES),
            )
        } else {
            format!(
                "the computer has {} MiB of host memory available, and {} MiB of them stay free (--kvlink-ram-reserve)",
                mib(self.available),
                mib(self.reserve),
            )
        };
        Error::admission(
            AdmissionError::InsufficientStorage,
            format!("ram offload rejected: no room for {} MiB: {why}", mib(offload_bytes)),
        )
    }
}

/// [`ram_offload_room_bytes`] at this moment.
pub fn read_ram_offload_room_bytes() -> Result<u64> {
    Ok(RamOffloadRoom::read()?.bytes())
}

/// Another brick whose copy in host memory was given up, so that a new one fits.
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub struct KvDisplacedBrick {
    pub brick_id: String,
    /// True: it is gone and has to be stored again. False: it still lies on the disk and can be reloaded.
    pub deleted: bool,
}

/// For the log: what left host memory. At most 20 names, a request can move hundreds.
pub(crate) fn displaced_names(displaced: &[KvDisplacedBrick]) -> String {
    let names = |deleted: bool| {
        let all: Vec<&str> =
            displaced.iter().filter(|brick| brick.deleted == deleted).map(|brick| brick.brick_id.as_str()).collect();
        let more = if all.len() > 20 { format!(" and {} more", all.len() - 20) } else { String::new() };
        format!("{} [{}{more}]", all.len(), all[..all.len().min(20)].join(", "))
    };
    format!("other bricks left host memory for it: deleted {}, only on the disk now {}", names(true), names(false))
}

/// Makes sure that `bytes` more of host memory may be taken for `brick_id`. If they do not fit, the
/// moved-out bricks that are needed least go first, but only if that is enough. Those in `wanted`,
/// which the same request has named, stay. Returns the ones that went.
pub fn make_ram_room(
    registry: &mut BrickRegistry,
    ram_gdsf_clock: &mut f64,
    brick_id: &str,
    bytes: u64,
    room: &RamOffloadRoom,
    wanted: &[String],
) -> Result<Vec<KvDisplacedBrick>> {
    let missing = room.missing_bytes(bytes);
    if missing == 0 {
        return Ok(Vec::new());
    }
    let others: Vec<&BrickRecord> = registry
        .iter()
        .filter(|brick| brick.tier == BrickTier::Ram && brick.brick_id != brick_id && !wanted.contains(&brick.brick_id))
        .collect();
    let (victims, next_clock) = select_gdsf_victims(&others, *ram_gdsf_clock, missing);
    let freed: u64 = victims
        .iter()
        .filter_map(|id| registry.get_ram_payload(id))
        .map(|payload| payload.byte_len())
        .sum();
    if freed < missing {
        return Err(room.refusal(bytes));
    }
    *ram_gdsf_clock = next_clock;
    let mut displaced = Vec::with_capacity(victims.len());
    for victim in victims {
        registry.take_ram_payload(&victim);
        if let Some(brick) = registry.get_mut(&victim) {
            let deleted = brick.nvme_path.is_none();
            if deleted {
                registry.remove(&victim);
            } else {
                brick.tier = BrickTier::Nvme;
                brick.ram_bytes = 0;
            }
            displaced.push(KvDisplacedBrick { brick_id: victim, deleted });
        }
    }
    Ok(displaced)
}

/// Validates the form of an NVMe offload directory: an absolute path without `..` that names a folder,
/// not a whole file system. Which folders a request may name is up to [`nvme_offload_dir_for_request`].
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
            format!("nvme_dir {trimmed:?} must be an absolute path"),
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
    if normalized.file_name().is_none() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("nvme_dir {trimmed:?} must name a folder"),
        ));
    }
    Ok(normalized)
}

/// The folder for an offload request: `base`, which only the start option sets, or a folder below it
/// that the request names. Whoever can send a request must not be able to write anywhere else.
pub fn nvme_offload_dir_for_request(base: &Path, requested: Option<&str>) -> Result<PathBuf> {
    let Some(requested) = requested else {
        return Ok(base.to_path_buf());
    };
    let dir = validate_nvme_offload_dir(requested)?;
    if !dir.starts_with(base) {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "nvme_dir {requested:?} must be {} or a folder below it (--kvlink-nvme-offload-dir)",
                base.display()
            ),
        ));
    }
    Ok(dir)
}

/// Creates `dir`, which is `base` or below it, and returns its real path. `base` itself may be a
/// symbolic link, because the person named it; one below it could lead out, so it is refused.
pub fn create_nvme_offload_dir(base: &Path, dir: &Path) -> Result<PathBuf> {
    let failed =
        |path: &Path, e| format!("failed to create nvme offload directory {}: {e}", path.display());
    std::fs::create_dir_all(base).map_err(|e| failed(base, e))?;
    let mut real = std::fs::canonicalize(base).map_err(|e| failed(base, e))?;
    let below = dir.strip_prefix(base).map_err(|_| {
        format!("nvme offload directory {} is not below {}", dir.display(), base.display())
    })?;
    for part in below {
        real.push(part);
        match std::fs::create_dir(&real) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let kind = std::fs::symlink_metadata(&real).map_err(|e| failed(&real, e))?;
                if !kind.is_dir() {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "nvme_dir: {} is a link or a file; only real folders below {} are used",
                            real.display(),
                            base.display()
                        ),
                    ));
                }
            }
            Err(e) => return Err(failed(&real, e).into()),
        }
    }
    Ok(real)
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

/// What stands in a `KVB2OFFL` file before the pages: the header and the length of the pages.
fn kvb2_offload_head(record: &BrickRecord, payload: &OffloadedBrickPayload) -> Result<Vec<u8>> {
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
    let mut out = Vec::with_capacity(8 + 4 + 4 + header_bytes.len() + 8);
    out.extend_from_slice(KVB2_OFFLOAD_MAGIC);
    out.extend_from_slice(&KVB2_OFFLOAD_VERSION.to_le_bytes());
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&(payload.pages_blob.len() as u64).to_le_bytes());
    Ok(out)
}

/// Serializes `(record, payload)` into the self-describing `KVB2OFFL` binary container format.
pub fn encode_kvb2_offload_file(
    record: &BrickRecord,
    payload: &OffloadedBrickPayload,
) -> Result<Vec<u8>> {
    let mut out = kvb2_offload_head(record, payload)?;
    out.reserve_exact(payload.pages_blob.len() + 8 + payload.state_row_blob.len());
    out.extend_from_slice(&payload.pages_blob);
    out.extend_from_slice(&(payload.state_row_blob.len() as u64).to_le_bytes());
    out.extend_from_slice(&payload.state_row_blob);
    Ok(out)
}

/// What the server wrote to the disk, by length and time. Another server may use the same folder, and a brick of the same name
/// lies in the same place there: only what is still the same belongs to this one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OwnCopy {
    pub bytes: u64,
    pub modified: std::time::SystemTime,
}

impl OwnCopy {
    /// None if it is no file.
    fn of(there: std::io::Result<std::fs::Metadata>) -> Option<Self> {
        let there = there.ok().filter(std::fs::Metadata::is_file)?;
        Some(Self { bytes: there.len(), modified: there.modified().ok()? })
    }
}

/// Atomically writes a `.kvb2` offloaded brick file (`tmp -> rename`) inside `dir`. A `.kvb3` file in its place belongs to
/// somebody else and is not written over.
pub fn write_kvb2_offload_atomic(
    dir: &Path,
    record: &BrickRecord,
    payload: &OffloadedBrickPayload,
) -> Result<(PathBuf, OwnCopy)> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("failed to create nvme offload directory {}: {e}", dir.display()))?;
    let head = kvb2_offload_head(record, payload)?;
    let state_len = (payload.state_row_blob.len() as u64).to_le_bytes();
    // As `encode_kvb2_offload_file`, but written from where the parts lie.
    let parts = [&head[..], &payload.pages_blob, &state_len, &payload.state_row_blob];
    let filename = sanitize_brick_filename(&record.brick_id);
    let final_path = dir.join(&filename);
    if final_path.is_file() {
        use std::io::Read as _;
        let mut magic = [0u8; 8];
        let there = std::fs::File::open(&final_path).and_then(|mut file| file.read_exact(&mut magic));
        if there.is_ok() && magic == KVB3_MAGIC {
            return Err(format!("somebody's .kvb3 file lies at {}, where this brick would go", final_path.display()).into());
        }
    }
    let seq = OFFLOAD_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dir.join(format!("{filename}.tmp.{}.{seq}", std::process::id()));
    let write = || -> Result<OwnCopy> {
        use std::io::Write as _;
        // A left-over of this name is removed and never written through: it could be a link.
        let _ = std::fs::remove_file(&tmp_path);
        let mut file = std::fs::File::create_new(&tmp_path)
            .map_err(|e| format!("failed to create tmp offload file {}: {e}", tmp_path.display()))?;
        for part in parts {
            file.write_all(part)
                .map_err(|e| format!("failed to write tmp offload file {}: {e}", tmp_path.display()))?;
        }
        file.sync_data()
            .map_err(|e| format!("failed to sync tmp offload file {}: {e}", tmp_path.display()))?;
        drop(file);
        // Under this name nobody else can have replaced it yet.
        let written = OwnCopy::of(std::fs::symlink_metadata(&tmp_path));
        written.ok_or_else(|| format!("failed to look at tmp offload file {}", tmp_path.display()).into())
    };
    // One that was only begun does not stay: it takes room, and holds text that may be forgotten later.
    let written = write().inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp_path);
    })?;
    std::fs::rename(&tmp_path, &final_path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        format!(
            "failed to atomically rename {} -> {}: {e}",
            tmp_path.display(),
            final_path.display()
        )
    })?;
    Ok((final_path, written))
}

/// Reads and validates a `KVB2OFFL` binary container from disk.
pub fn read_kvb2_offload_file(path: &Path) -> Result<(Kvb2OffloadHeader, OffloadedBrickPayload)> {
    use std::io::Read as _;
    let failed = |e: std::io::Error| format!("failed to read offloaded brick {}: {e}", path.display());
    let truncated = |what: &str| format!("truncated KVB2OFFL {what} in {}", path.display());
    let mut file = std::fs::File::open(path).map_err(failed)?;
    // Every length is held against what is left of the file before memory is asked for it.
    let mut left = file.metadata().map_err(failed)?.len();
    let mut take = |len: u64, what: &str| -> Result<Vec<u8>> {
        left = left.checked_sub(len).ok_or_else(|| truncated(what))?;
        let mut part = vec![0u8; usize::try_from(len).map_err(|_| truncated(what))?];
        file.read_exact(&mut part).map_err(failed)?;
        Ok(part)
    };
    let u64_of = |part: Vec<u8>| u64::from_le_bytes(part.try_into().unwrap());
    let start = take(16, "start")?;
    if &start[..8] != KVB2_OFFLOAD_MAGIC {
        return Err(format!("invalid KVB2OFFL magic in {}", path.display()).into());
    }
    let version = u32::from_le_bytes(start[8..12].try_into().unwrap());
    if version != KVB2_OFFLOAD_VERSION {
        return Err(format!("unsupported KVB2OFFL version {version} in {}", path.display()).into());
    }
    let header_len = u32::from_le_bytes(start[12..16].try_into().unwrap());
    let header: Kvb2OffloadHeader = serde_json::from_slice(&take(u64::from(header_len), "header")?)
        .map_err(|e| format!("corrupt KVB2OFFL header JSON in {}: {e}", path.display()))?;
    let pages_len = u64_of(take(8, "pages length")?);
    let pages_blob = take(pages_len, "pages blob")?;
    let row_len = u64_of(take(8, "state_row length")?);
    let state_row_blob = take(row_len, "state row")?;
    if left != 0 {
        return Err(format!("truncated or trailing bytes in KVB2OFFL {}", path.display()).into());
    }
    let payload = OffloadedBrickPayload {
        pages_blob,
        state_row_blob: Arc::new(state_row_blob),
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
    if snapshot.nvme_owned && snapshot.nvme_written.is_some_and(|own| OwnCopy::of(file.metadata()) != Some(own)) {
        return Err(Error::execution(
            ExecutionError::State,
            format!(
                "{} is not what this server wrote for brick {:?}: it was changed, or another server uses the same folder. Store the brick again",
                path.display(),
                snapshot.brick_id
            ),
        ));
    }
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

/// Removes the copy of `brick` that this server wrote to the disk. Whatever else lies in its place now stays.
fn remove_own_copy(brick: &BrickRecord) {
    let Some(path) = brick.nvme_path.as_ref().filter(|_| brick.nvme_owned) else { return };
    if brick.nvme_written.is_some_and(|own| OwnCopy::of(std::fs::symlink_metadata(path)) == Some(own)) {
        let _ = std::fs::remove_file(path);
    }
}

/// Evicts matching bricks from `registry` and unlinks on-disk files ONLY when
/// `delete_files == true` AND `brick.nvme_owned == true` AND the file is still the one this server wrote.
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
        removed.iter().for_each(remove_own_copy);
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
    /// Files were joined with this one since it is on the card. Before, it may be one of the last of a list that is still
    /// being stored, see `Worker::states_leave_after_storing`.
    pub joined: bool,
    pub checkpoint_id: Option<CheckpointId>,
    pub checkpoint_handle: Option<String>,
    /// The state behind the front and this text, which this brick was made from. It is ordinary cache:
    /// the next file of the same chain starts from it, and it leaves when its pages are needed.
    pub front_checkpoint: Option<CheckpointId>,
    /// The name of all text up to the end of this one: what stood in front when it was read, and itself.
    /// Two texts with the same name have the same pages and the same state. None if it was not read here.
    pub front_end: Option<crate::cache::PrefixKey>,
    /// The name of the text that stood in front of this one, without itself. None if there was none, or if joined files
    /// stood there.
    pub front_start: Option<crate::cache::PrefixKey>,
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
    /// The file at `nvme_path` as this server wrote it. It goes along when the brick is brought back.
    pub nvme_written: Option<OwnCopy>,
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
            joined: false,
            checkpoint_id,
            checkpoint_handle,
            front_checkpoint: None,
            front_end: None,
            front_start: None,
            orig_pos_offset,
            n_tokens,
            vram_bytes: 0,
            ram_bytes: 0,
            disk_bytes: 0,
            nvme_path: None,
            nvme_owned: false,
            nvme_written: None,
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

    /// Without a card no state has a content. In tests it is the name of the text that it was read from.
    #[cfg(test)]
    pub(crate) fn state_mark(&self) -> u32 {
        self.front_end.map_or(0, |end| u32::from_le_bytes(*end.digest.first_chunk().unwrap()))
    }

    pub fn state_stripped(&self) -> bool {
        self.state.is_stripped()
    }

    /// The state behind the front and this text, and the last page of this text while it is on the card.
    /// A file without a front has only one state, and that is it.
    pub fn front(&self) -> Option<(CheckpointId, Option<PageId>)> {
        let own = self.checkpoint_id.filter(|_| self.orig_pos_offset == 0);
        Some((self.front_checkpoint.or(own)?, self.page_ids.last().copied()))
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
        if let BrickState::Present(slot) = state {
            self.state_slot_id = slot;
        }
        self.state = state;
        self
    }
}

/// Multi-tier registry of extracted `.kvb` bricks with strict `core_parameters` isolation
/// and RAM offload payload ownership.
#[derive(Clone, Debug)]
pub struct BrickRegistry {
    bricks: HashMap<String, BrickRecord>,
    /// Lent while a file goes back to the card, not copied: a copy cost more time than the transfer.
    ram_payloads: HashMap<String, Arc<OffloadedBrickPayload>>,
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

    /// Pages on the card that only this registry knows: bricks brought back without a checkpoint.
    pub fn pages_without_checkpoint(&self) -> usize {
        self.bricks
            .values()
            .filter(|brick| brick.tier == BrickTier::Vram && brick.checkpoint_id.is_none())
            .map(|brick| brick.page_ids.len())
            .sum()
    }

    pub fn set_page_tokens(&mut self, page_tokens: usize) {
        self.page_tokens = page_tokens.max(1);
    }

    pub fn page_tokens(&self) -> usize {
        self.page_tokens.max(1)
    }

    /// The record as [`Self::register`] would enter it, or why it would not.
    fn checked(&self, mut record: BrickRecord) -> Result<BrickRecord> {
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
        Ok(record)
    }

    /// Enters a brick, in place of one with the same name. What the server had written of that one to the disk goes, unless
    /// the new one still lies there: nobody would know of it any more, and it would stay when the brick is forgotten.
    pub fn register(&mut self, record: BrickRecord) -> Result<()> {
        let mut record = self.checked(record)?;
        if record.tier == BrickTier::Vram {
            self.ram_payloads.remove(&record.brick_id);
        }
        self.next_revision = self.next_revision.saturating_add(1);
        record.revision = self.next_revision;
        let path = record.nvme_path.clone();
        if let Some(old) = self.bricks.insert(record.brick_id.clone(), record)
            && old.nvme_path != path
        {
            remove_own_copy(&old);
        }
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
        self.ram_payloads.insert(brick_id, Arc::new(payload));
    }

    pub fn get_ram_payload(&self, brick_id: &str) -> Option<&Arc<OffloadedBrickPayload>> {
        self.ram_payloads.get(brick_id)
    }

    pub fn take_ram_payload(&mut self, brick_id: &str) -> Option<Arc<OffloadedBrickPayload>> {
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
    /// Mistral-5 / NemoChonk Nano (`mistral5`): 100% pure NoPE Sparse MQA + planar FP8 DSA
    /// `index_k` (`INDEX_132`) + 32-layer rank-3 Householder Gated DeltaProduct (GDP) FP32
    /// recurrent state (`64 × 128 = 8_192` elems/head) + optional 1-token-shifted depth-3 MTP.
    Mistral5NoPeGdp {
        gdp_head_elems: usize,
        has_mtp: bool,
    },
    /// Position-invariant / NoPE architecture (0 K-rotation, no QSA invalidation).
    PositionInvariant,
}

impl KvArchProfile {
    /// Returns the per-head FP32 element count for recurrent state Löwdin/MGS orthogonalization
    /// (`8_192` for Mistral-5 GDP `64 × 128`, `16_384` for Qwen4 GDN `128 × 128`).
    pub fn recurrent_head_elems(self) -> usize {
        match self {
            Self::Mistral5NoPeGdp { gdp_head_elems, .. } if gdp_head_elems > 0 => gdp_head_elems,
            Self::Mistral5NoPeGdp { .. } => MISTRAL5_GDP_HEAD_ELEMS,
            _ => GDN_RECURRENT_HEAD_ELEMS,
        }
    }

    /// True when this architecture attaches a 1-token-shifted speculative MTP drafter that
    /// requires safe 2-step draft-width clamping on synthetic checkpoint attaches.
    pub fn has_shifted_mtp(self) -> bool {
        matches!(self, Self::Mistral5NoPeGdp { has_mtp: true, .. })
    }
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

/// Parses `"block{B}.key"` or `"cache.block{B}.key"` into `Some(B)` (Mistral-5 Sparse MQA).
fn parse_block_dot_key_index(plane_name: &str) -> Option<usize> {
    let base = plane_name
        .strip_prefix("cache.")
        .unwrap_or(plane_name);
    let rest = base.strip_prefix("block")?;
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

        let mut recurrent_spans: Vec<(u64, u64)> = row_fields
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

        // 2. Scan KV page planes and contract markers for architecture detection.
        let mut global_layer_keys: Vec<(usize, u64)> = Vec::new();
        let mut has_block_key = false;
        let mut has_index_k_plane = false;
        let mut has_mtp_plane = false;
        let mut has_selector_plane = false;
        for plane in &geometry.planes {
            let lower = plane.name.to_ascii_lowercase();
            let base = lower.strip_prefix("cache.").unwrap_or(lower.as_str());
            if lower.contains("selector") || lower.contains("compressed_k") {
                has_selector_plane = true;
            }
            if !lower.contains("draft")
                && let Some(layer_idx) = parse_layer_dot_key_index(&plane.name)
            {
                global_layer_keys.push((layer_idx, plane.unit_bytes));
            }
            if parse_block_dot_key_index(&plane.name).is_some() {
                has_block_key = true;
            }
            if base.ends_with(".index_k") {
                has_index_k_plane = true;
            }
            if base.starts_with("mtp.") {
                has_mtp_plane = true;
            }
        }
        let has_index_132_codec = geometry
            .codec_fields
            .iter()
            .any(|f| f.encoding == CODEC_ENCODING_INDEX_132);
        let has_tml_marker = contract
            .is_some_and(|c| c.frontend.assistant_marker.contains("message_model"));
        let has_mistral_marker = contract
            .is_some_and(|c| c.frontend.assistant_marker.contains("[/INST]"));
        let zero_pos_dims = contract.is_none_or(|c| c.frontend.position_dimensions == 0);

        let mut arch_profile = KvArchProfile::QwenMrRope;
        let mut local_ring_offsets = Vec::new();
        let mut local_ring_pages = 0u32;
        let mut local_ring_page_bytes = 0u64;

        // 3a. Detect Mistral-5 / NemoChonk Nano (`Mistral5NoPeGdp`):
        //     - `block{B}.key` + `.index_k` (`INDEX_132`) Sparse MQA planes, zero QSA selector,
        //       and `position_dimensions == 0` or `[/INST]` assistant marker.
        //     - Discover all 32 GDP `block{B}.recurrent` FP32 spans (`local_heads * 64 * 128 * 4`
        //       = `786_432 B` TP1 / `393_216 B` TP2 / `196_608 B` TP4) directly from the leading
        //       interleaved `(block{B}.convolution [BF16], block{B}.recurrent [BYTES])` prefix
        //       pairs in `row_fields` (`ignition/preparation/contract.py` tags `(H, 64, 128)` FP32
        //       as `CodecEncoding.BYTES` rather than `FLOAT32_MATRIX_128`).
        if has_block_key
            && (has_index_k_plane || has_index_132_codec)
            && !has_selector_plane
            && (zero_pos_dims || has_mistral_marker)
        {
            arch_profile = KvArchProfile::Mistral5NoPeGdp {
                gdp_head_elems: MISTRAL5_GDP_HEAD_ELEMS,
                has_mtp: has_mtp_plane,
            };
            if recurrent_spans.is_empty() {
                let head_bytes = (MISTRAL5_GDP_HEAD_ELEMS as u64).saturating_mul(4);
                let mut expected_pair: Option<(u64, u64)> = None;
                let mut idx = 0usize;
                while idx + 1 < row_fields.len() {
                    let f_conv = row_fields[idx];
                    let f_rec = row_fields[idx + 1];
                    let conv_ok = matches!(
                        f_conv.encoding,
                        CODEC_ENCODING_BFLOAT16
                            | CODEC_ENCODING_CONVOLUTION_20
                            | CODEC_ENCODING_CONVOLUTION_32
                    ) && f_conv.length > 0;
                    let rec_ok = f_rec.encoding == CODEC_ENCODING_BYTES
                        && head_bytes > 0
                        && f_rec.length >= head_bytes
                        && f_rec.length.is_multiple_of(head_bytes);
                    if !conv_ok || !rec_ok {
                        break;
                    }
                    match expected_pair {
                        None => expected_pair = Some((f_conv.length, f_rec.length)),
                        Some((exp_conv, exp_rec))
                            if f_conv.length == exp_conv && f_rec.length == exp_rec => {}
                        Some(_) => break,
                    }
                    recurrent_spans.push((f_rec.offset, f_rec.length));
                    idx += 2;
                }
            }
        }

        // 3b. Fallback for cores without `draft_cursor`: in `qwen38/state.py` and
        //     `mistral5/pool.py`, `consumed_tokens` is the first 8-byte `Bytes` (`encoding == 0`)
        //     field following the recurrent/conv block.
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

        // 3c. Detect Inkling 2 bounded-local relative-position architecture (`Arch #3`):
        //     - Global planes named `[cache.]layer{L}.key` / `.value`, zero selector planes,
        //       zero FP32 GDN recurrent spans, TMLv0 assistant marker or 128-tok non-MRoPE layout.
        //     - First `2 * n_local_layers` regions in `STATE_ROWS` starting at offset `0` are
        //       contiguous FP8 local K/V rings of `ring_pages = (1024 / page_tokens) + 1` pages
        //       (Inkling 2 Mini: 8 global visits {5,11,17,23,29,35,41,47} => 40 local visits =>
        //       80 rings × 9 × 131,072 B = 94,371,840 B <= consumed_tokens_offset).
        if matches!(arch_profile, KvArchProfile::QwenMrRope)
            && !global_layer_keys.is_empty()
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
/// (`Inkling2RelPos`, `Mistral5NoPeGdp`, `PositionInvariant`) straight to zero-rotation
/// `PositionInvariant` copy!
pub fn classify_kv_plane_for_arch(name: &str, arch: KvArchProfile) -> KvPlaneKind {
    match arch {
        KvArchProfile::Inkling2RelPos { .. }
        | KvArchProfile::Mistral5NoPeGdp { .. }
        | KvArchProfile::PositionInvariant => KvPlaneKind::PositionInvariant,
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
    compose_state_row_bytes_host_with_warm(dst_row, brick_rows, None, layout, mode, total_tokens)
}

/// Architecture-aware host `STATE_ROWS` recurrent orthogonalization helper: routes
/// `layout.arch_profile.recurrent_head_elems()` (`8_192` for Mistral-5 GDP, `16_384` for
/// Qwen4 GDN) and optional mount-boundary damping `gamma_gdn` cleanly through
/// [`compose_state_row_bytes_host_with_warm_and_damping`].
pub fn compose_gdn_ortho_state_row_bytes(
    dst_row: &mut [u8],
    brick_rows: &[&[u8]],
    warm_row: Option<&[u8]>,
    layout: &StateRowKvLinkLayout,
    symmetric: bool,
    gamma_gdn: f32,
    total_tokens: u64,
) -> Result<()> {
    let mode = if symmetric {
        ComposeMode::JepaGdnOrthoSymNorm
    } else {
        ComposeMode::JepaGdnOrthoNorm
    };
    compose_state_row_bytes_host_with_warm_and_damping(
        dst_row,
        brick_rows,
        warm_row,
        layout,
        mode,
        gamma_gdn,
        total_tokens,
    )
}

/// Pure host reference implementation of `STATE_ROWS` composition with optional primer row
/// `warm_row` (`S_warm`) for `JepaGdnOrthoNorm` / `JepaGdnOrthoSymNorm`.
pub fn compose_state_row_bytes_host_with_warm(
    dst_row: &mut [u8],
    brick_rows: &[&[u8]],
    warm_row: Option<&[u8]>,
    layout: &StateRowKvLinkLayout,
    mode: ComposeMode,
    total_tokens: u64,
) -> Result<()> {
    compose_state_row_bytes_host_with_warm_and_damping(
        dst_row,
        brick_rows,
        warm_row,
        layout,
        mode,
        DEFAULT_GDN_DAMPING_GAMMA,
        total_tokens,
    )
}

/// Pure host reference implementation of `STATE_ROWS` composition with optional primer row
/// `warm_row` (`S_warm`) and mount-boundary damping `gamma_gdn`.
pub fn compose_state_row_bytes_host_with_warm_and_damping(
    dst_row: &mut [u8],
    brick_rows: &[&[u8]],
    warm_row: Option<&[u8]>,
    layout: &StateRowKvLinkLayout,
    mode: ComposeMode,
    gamma_gdn: f32,
    total_tokens: u64,
) -> Result<()> {
    if brick_rows.is_empty() {
        return Err("compose_state_row_bytes_host requires at least one brick row".into());
    }
    let row_len = dst_row.len();
    if brick_rows.iter().any(|r| r.len() != row_len) {
        return Err("all brick state rows must match dst_row byte length".into());
    }
    if let Some(w) = warm_row
        && w.len() != row_len
    {
        return Err("warm_row must match dst_row byte length".into());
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
            ComposeMode::JepaGdnOrthoNorm | ComposeMode::JepaGdnOrthoSymNorm => {
                let brick_vecs: Vec<Vec<f32>> = brick_rows.iter().map(|r| read_f32s(r)).collect();
                let brick_slices: Vec<&[f32]> = brick_vecs.iter().map(|v| v.as_slice()).collect();
                let warm_vec = warm_row.map(read_f32s);
                compose_gdn_ortho_span_host_with_head_elems(
                    &mut acc,
                    &brick_slices,
                    warm_vec.as_deref(),
                    layout.arch_profile.recurrent_head_elems(),
                    mode.is_jepa_gdn_ortho_sym(),
                    gamma_gdn,
                )?;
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

/// So many of the last bricks give their state to a `decay_blend`, beside the first one.
pub const STATES_OF_THE_LAST: usize = 4;

/// The bricks, by their place in the list, whose states a joining reads. `decay_blend` reads the first one and the last
/// [`STATES_OF_THE_LAST`]: with 16 and with 64 files answers were as good as with all states (within 1.3 points of 100). It
/// takes what is there if none of these has a state any more. `local_rings`: the model
/// keeps the last text itself in the state (Inkling 2), and that of any brick may be wanted.
pub fn states_read(bricks: &[BrickRecord], mode: ComposeMode, local_rings: bool) -> Vec<usize> {
    let with_state = |places: &mut dyn Iterator<Item = usize>| -> Vec<usize> {
        places.filter(|&place| !bricks[place].state_stripped()).collect()
    };
    let all = || with_state(&mut (0..bricks.len()));
    match mode {
        _ if local_rings => all(),
        ComposeMode::NaiveLast | ComposeMode::NaiveZero => all().pop().into_iter().collect(),
        ComposeMode::DecayBlend { .. } => {
            let last = bricks.len().saturating_sub(STATES_OF_THE_LAST);
            let some = with_state(&mut (0..bricks.len()).filter(|&place| place == 0 || place >= last));
            if some.is_empty() { all() } else { some }
        }
        ComposeMode::JepaGdnOrthoNorm | ComposeMode::JepaGdnOrthoSymNorm => all(),
    }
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
        ComposeMode::JepaGdnOrthoNorm | ComposeMode::JepaGdnOrthoSymNorm => Vec::new(),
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

/// Kernel arguments for `keystone_flash_3way_autoboost_kernel` (& `_bf16_kernel`).
#[derive(Clone, Copy, Debug)]
pub struct Keystone3WayAutoboostArgs {
    pub o_k: u64,
    pub lse_k: u64,
    pub o_c: u64,
    pub lse_c: u64,
    pub o_r: u64,
    pub lse_r: u64,
    pub o_out: u64,
    pub lse_out: u64,
    pub head_exempt_mask: u64,
    pub mode: KeystoneMode,
    pub balance: f32,
    pub psi_target: f32,
    pub eps_carry: f32,
    pub delta: f32,
    pub tau_gate: f32,
    pub b_cap: f32,
    pub v_scale_k: f32,
    pub num_rows: i32,
    pub num_q_heads: i32,
    pub head_dim: i32,
}

/// Device arguments for SM120 `lightning_fp8_nope_stage1_scan` (Kernel 14).
#[derive(Clone, Copy, Debug)]
pub struct LightningFp8NopeStage1ScanArgs {
    pub k_fp8: u64,
    pub k_descale: u64,
    pub q_fp32: u64,
    pub q_weights: u64,
    pub scores_out: u64,
    pub block_max_out: u64,
    pub block_argmax_out: u64,
    pub n_layers: i32,
    pub n_tokens: i64,
    pub n_q_heads: i32,
    pub head_dim: i32,
    pub nope_start: i32,
    pub nope_end: i32,
    pub page_size: i32,
    pub brick_tokens: i64,
    pub sink_exempt_tokens: i32,
    pub local_exempt_tokens: i32,
    pub block_n: u32,
}

/// Device arguments for SM120 `lightning_virtual_mrope_scatter` (Kernel 15).
#[derive(Clone, Copy, Debug)]
pub struct LightningVirtualMRoPEScatterArgs {
    pub src_plane_ptrs: u64,
    pub dst_plane_ptrs: u64,
    pub src_pages: u64,
    pub dst_pages: u64,
    pub src_orig_pos: u64,
    pub dst_virtual_pos: u64,
    pub n_planes: i32,
    pub n_selected_pages: i32,
    pub src_unit_bytes: u64,
    pub dst_unit_bytes: u64,
    pub page_tokens: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub rotary_dim: i32,
    pub rope_theta: f32,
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
    fn_batch_gdn_ortho_gram: usize,
    fn_batch_gdn_ortho_solve: usize,
    fn_batch_gdn_ortho_apply: usize,
    fn_keystone_3way_autoboost_f32: usize,
    fn_keystone_3way_autoboost_bf16: usize,
    fn_lightning_fp8_nope_stage1_scan: usize,
    fn_lightning_virtual_mrope_scatter: usize,
    stream: Stream,
    sync_event: Event,
    d_page_table: Option<DeviceBuffer>,
    d_page_table_cap: usize,
    d_staging: Option<DeviceBuffer>,
    d_staging_cap: usize,
    d_ortho_workspace: Option<DeviceBuffer>,
    d_ortho_workspace_cap: usize,
    staging_host: Vec<u8>,
    out_buffer: Option<OutBuffer>,
}

/// A file leaves the card in pieces of this size, and so many of them have a place in pinned host memory.
const OUT_PIECE_BYTES: usize = 1 << 20;
const OUT_PLACES: usize = 32;
/// The pinned host memory that [`KvLinkGpuComposer::pin_out_buffer`] takes, once and for good.
pub const OUT_BUFFER_BYTES: u64 = (OUT_PIECE_BYTES * OUT_PLACES) as u64;

/// Pinned memory on the way from the card to host memory.
struct OutBuffer {
    host: PinnedHost,
    /// One for each place: the card has filled it.
    filled: Vec<Event>,
    helpers: usize,
}

/// Memory for a file from the card, not cleared. glibc keeps what is asked for in pieces of up to 32 MiB on its heap, and
/// after a file has left it there, a small piece of something else above it is enough that the system does not get it
/// back. A larger one has a mapping of its own, unless the heap already holds that much room in one piece. What is not
/// written to costs nothing.
fn host_memory_for(bytes: usize) -> Vec<u8> {
    Vec::with_capacity(if bytes == 0 { 0 } else { bytes.max(33 << 20) })
}

/// A part of a file in host memory, and where its bytes lie on the card, in this order.
struct OutPiece<'a> {
    to: &'a mut [MaybeUninit<u8>],
    from: Vec<(u64, usize)>,
}

/// Cuts `to`, which takes up all `ranges` of the card one after the other, into pieces. Ranges that touch become one.
fn out_pieces(mut to: &mut [MaybeUninit<u8>], ranges: impl IntoIterator<Item = (u64, usize)>) -> Vec<OutPiece<'_>> {
    let mut pieces = Vec::new();
    let (mut from, mut held) = (Vec::<(u64, usize)>::new(), 0);
    let mut cut = |from: &mut Vec<(u64, usize)>, held: &mut usize| {
        let (piece, rest) = std::mem::take(&mut to).split_at_mut(std::mem::take(held));
        to = rest;
        pieces.push(OutPiece { to: piece, from: std::mem::take(from) });
    };
    for (mut address, mut bytes) in ranges {
        while bytes > 0 {
            let part = bytes.min(OUT_PIECE_BYTES - held);
            match from.last_mut() {
                Some((start, length)) if *start + *length as u64 == address => *length += part,
                _ => from.push((address, part)),
            }
            held += part;
            address += part as u64;
            bytes -= part;
            if held == OUT_PIECE_BYTES || from.len() == BATCH_ENTRIES {
                cut(&mut from, &mut held);
            }
        }
    }
    if held > 0 {
        cut(&mut from, &mut held);
    }
    pieces
}

/// Brings `pieces` to host memory by way of `places` places of `OUT_PIECE_BYTES` each at `buffer`. This thread orders
/// them from the card with `order(place, ranges)` and waits for them with `wait(place)`; `helpers` threads copy them on.
/// Their time goes into memory that is new: the system hands it out page by page and clears each one, and several
/// threads do that side by side. Without an error every byte of the pieces is written. With one, some are not, and the
/// card may still be writing into the buffer.
///
/// # Safety
/// The buffer is that large, and nobody else uses it until this returns.
unsafe fn bring_out(
    buffer: usize,
    places: usize,
    helpers: usize,
    pieces: Vec<OutPiece<'_>>,
    mut order: impl FnMut(usize, &[(u64, usize)]) -> Result<()>,
    mut wait: impl FnMut(usize) -> Result<()>,
) -> Result<()> {
    let copy = |place: usize, to: &mut [MaybeUninit<u8>]| {
        let from = (buffer + place * OUT_PIECE_BYTES) as *const MaybeUninit<u8>;
        // SAFETY: The place is filled and is ordered again only after this copy; no piece is longer than a place.
        unsafe { std::ptr::copy_nonoverlapping(from, to.as_mut_ptr(), to.len()) };
    };
    let (filled, work) = mpsc::channel::<(usize, &mut [MaybeUninit<u8>])>();
    let work = Mutex::new(work);
    let (emptied, empty) = mpsc::channel();
    std::thread::scope(|scope| {
        let filled = filled; // Dropped at the end of this block, and the helpers stop.
        let mut help = 0;
        for _ in 0..helpers {
            let (work, copy, emptied) = (&work, &copy, emptied.clone());
            let helper = move || {
                loop {
                    let next = work.lock().unwrap().recv();
                    let Ok((place, to)) = next else { return };
                    copy(place, to);
                    let _ = emptied.send(place);
                }
            };
            let started = std::thread::Builder::new().name("flare-kv-out".into()).spawn_scoped(scope, helper);
            help += usize::from(started.is_ok());
        }
        let mut free: Vec<usize> = (0..places).rev().collect();
        let mut ordered = VecDeque::new();
        let mut pieces = pieces.into_iter().peekable();
        loop {
            free.extend(empty.try_iter());
            while pieces.peek().is_some()
                && let Some(place) = free.pop()
            {
                let piece = pieces.next().unwrap();
                order(place, &piece.from)?;
                ordered.push_back((place, piece.to));
            }
            if let Some((place, to)) = ordered.pop_front() {
                wait(place)?;
                if help == 0 {
                    copy(place, to);
                    free.push(place);
                } else {
                    let _ = filled.send((place, to));
                }
            } else if pieces.peek().is_some() {
                free.extend(empty.recv());
            } else {
                return Ok(()); // The scope waits until the last piece is copied.
            }
        }
    })
}

struct GdnOrthoGpuPlan<'a> {
    warm_row_addr: Option<u64>,
    active_row_addrs: &'a [u64],
    symmetric: bool,
    gdn_damping_gamma: f64,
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
            let fn_batch_gdn_ortho_gram = module.function(
                CStr::from_bytes_with_nul(b"kvb2_batch_gdn_ortho_gram\0").unwrap(),
            )?;
            let fn_batch_gdn_ortho_solve = module.function(
                CStr::from_bytes_with_nul(b"kvb2_batch_gdn_ortho_solve\0").unwrap(),
            )?;
            let fn_batch_gdn_ortho_apply = module.function(
                CStr::from_bytes_with_nul(b"kvb2_batch_gdn_ortho_apply\0").unwrap(),
            )?;
            let fn_keystone_3way_autoboost_f32 = module.function(
                CStr::from_bytes_with_nul(b"keystone_flash_3way_autoboost_kernel\0").unwrap(),
            )?;
            let fn_keystone_3way_autoboost_bf16 = module.function(
                CStr::from_bytes_with_nul(b"keystone_flash_3way_autoboost_bf16_kernel\0").unwrap(),
            )?;
            let fn_lightning_fp8_nope_stage1_scan = module.function(
                CStr::from_bytes_with_nul(b"lightning_fp8_nope_stage1_scan\0").unwrap(),
            )?;
            let fn_lightning_virtual_mrope_scatter = module.function(
                CStr::from_bytes_with_nul(b"lightning_virtual_mrope_scatter\0").unwrap(),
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
                fn_batch_gdn_ortho_gram,
                fn_batch_gdn_ortho_solve,
                fn_batch_gdn_ortho_apply,
                fn_keystone_3way_autoboost_f32,
                fn_keystone_3way_autoboost_bf16,
                fn_lightning_fp8_nope_stage1_scan,
                fn_lightning_virtual_mrope_scatter,
                stream,
                sync_event,
                d_page_table: None,
                d_page_table_cap: 0,
                d_staging: None,
                d_staging_cap: 0,
                d_ortho_workspace: None,
                d_ortho_workspace_cap: 0,
                staging_host: Vec::with_capacity(64 * 1024),
                out_buffer: None,
            });
        }
        Ok(self.loaded.as_mut().unwrap())
    }

    /// Dispatches `keystone_flash_3way_autoboost_kernel` (FP32 `O_out`) on the composer's
    /// normal-priority CUDA stream.
    ///
    /// # Safety
    /// Non-zero device pointers in `args` must be valid device allocations in this composer's
    /// CUDA context sized for `(num_rows, head_dim)` / `(num_rows,)` / `(num_q_heads,)`.
    pub unsafe fn launch_keystone_3way_autoboost_f32(
        &mut self,
        args: &Keystone3WayAutoboostArgs,
    ) -> Result<()> {
        unsafe { self.launch_keystone_3way_autoboost_inner(args, false) }
    }

    /// Dispatches `keystone_flash_3way_autoboost_bf16_kernel` (BF16 `O_out`) on the composer's
    /// normal-priority CUDA stream.
    ///
    /// # Safety
    /// Non-zero device pointers in `args` must be valid device allocations in this composer's
    /// CUDA context sized for `(num_rows, head_dim)` / `(num_rows,)` / `(num_q_heads,)`.
    pub unsafe fn launch_keystone_3way_autoboost_bf16(
        &mut self,
        args: &Keystone3WayAutoboostArgs,
    ) -> Result<()> {
        unsafe { self.launch_keystone_3way_autoboost_inner(args, true) }
    }

    unsafe fn launch_keystone_3way_autoboost_inner(
        &mut self,
        args: &Keystone3WayAutoboostArgs,
        out_bf16: bool,
    ) -> Result<()> {
        if args.num_rows <= 0 || args.head_dim <= 0 || args.num_q_heads <= 0 {
            return Err(
                "keystone_flash_3way_autoboost requires positive num_rows, num_q_heads, head_dim"
                    .into(),
            );
        }
        let loaded = self.ensure_loaded()?;
        let grid_x = u32::try_from(args.num_rows)
            .map_err(|_| "keystone_flash_3way_autoboost num_rows exceeds u32")?;
        let mut o_k = args.o_k;
        let mut lse_k = args.lse_k;
        let mut o_c = args.o_c;
        let mut lse_c = args.lse_c;
        let mut o_r = args.o_r;
        let mut lse_r = args.lse_r;
        let mut o_out = args.o_out;
        let mut lse_out = args.lse_out;
        let mut head_mask = args.head_exempt_mask;
        let mut mode = args.mode.mode_id();
        let mut balance = args.balance;
        let mut psi_target = args.psi_target;
        let mut eps_carry = args.eps_carry;
        let mut delta = args.delta;
        let mut tau_gate = args.tau_gate;
        let mut b_cap = args.b_cap;
        let mut v_scale_k = args.v_scale_k;
        let mut num_rows = args.num_rows;
        let mut num_q_heads = args.num_q_heads;
        let mut head_dim = args.head_dim;
        let mut params: [*mut c_void; 20] = [
            (&mut o_k as *mut u64).cast(),
            (&mut lse_k as *mut u64).cast(),
            (&mut o_c as *mut u64).cast(),
            (&mut lse_c as *mut u64).cast(),
            (&mut o_r as *mut u64).cast(),
            (&mut lse_r as *mut u64).cast(),
            (&mut o_out as *mut u64).cast(),
            (&mut lse_out as *mut u64).cast(),
            (&mut head_mask as *mut u64).cast(),
            (&mut mode as *mut i32).cast(),
            (&mut balance as *mut f32).cast(),
            (&mut psi_target as *mut f32).cast(),
            (&mut eps_carry as *mut f32).cast(),
            (&mut delta as *mut f32).cast(),
            (&mut tau_gate as *mut f32).cast(),
            (&mut b_cap as *mut f32).cast(),
            (&mut v_scale_k as *mut f32).cast(),
            (&mut num_rows as *mut i32).cast(),
            (&mut num_q_heads as *mut i32).cast(),
            (&mut head_dim as *mut i32).cast(),
        ];
        let (func, name) = if out_bf16 {
            (
                loaded.fn_keystone_3way_autoboost_bf16,
                "keystone_flash_3way_autoboost_bf16_kernel",
            )
        } else {
            (
                loaded.fn_keystone_3way_autoboost_f32,
                "keystone_flash_3way_autoboost_kernel",
            )
        };
        unsafe { loaded.stream.launch_1d(func, grid_x, 256, 0, &mut params, name) }
    }

    /// Dispatches `lightning_fp8_nope_stage1_scan` (Kernel 14) on the composer's normal-priority
    /// CUDA stream over arbitrary `N <= 5,000,000+` FP8 E4M3FN keys without mutating `k_fp8`.
    ///
    /// # Safety
    /// All non-zero device pointers in `args` must reference valid device allocations in this
    /// composer's CUDA context sized for the specified `[n_layers, n_tokens, head_dim]` geometry.
    pub unsafe fn launch_lightning_fp8_nope_stage1_scan(
        &mut self,
        args: &LightningFp8NopeStage1ScanArgs,
    ) -> Result<()> {
        if args.n_layers <= 0 || args.n_tokens <= 0 || args.n_q_heads <= 0 || args.head_dim <= 0 {
            return Err(
                "lightning_fp8_nope_stage1_scan requires positive n_layers, n_tokens, n_q_heads, head_dim"
                    .into(),
            );
        }
        let block_n = args.block_n.clamp(32, 256);
        let n_blocks_i64 = (args.n_tokens + i64::from(block_n) - 1) / i64::from(block_n);
        let grid_x = u32::try_from(n_blocks_i64)
            .map_err(|_| "lightning_fp8_nope_stage1_scan grid_x exceeds u32")?;
        let grid_y = u32::try_from(args.n_layers)
            .map_err(|_| "lightning_fp8_nope_stage1_scan grid_y exceeds u32")?;
        let loaded = self.ensure_loaded()?;
        let mut k_fp8 = args.k_fp8;
        let mut k_descale = args.k_descale;
        let mut q_fp32 = args.q_fp32;
        let mut q_weights = args.q_weights;
        let mut scores_out = args.scores_out;
        let mut block_max_out = args.block_max_out;
        let mut block_argmax_out = args.block_argmax_out;
        let mut n_layers = args.n_layers;
        let mut n_tokens = args.n_tokens;
        let mut n_q_heads = args.n_q_heads;
        let mut head_dim = args.head_dim;
        let mut nope_start = args.nope_start;
        let mut nope_end = args.nope_end;
        let mut page_size = args.page_size;
        let mut brick_tokens = args.brick_tokens;
        let mut sink_exempt_tokens = args.sink_exempt_tokens;
        let mut local_exempt_tokens = args.local_exempt_tokens;
        let mut params: [*mut c_void; 17] = [
            (&mut k_fp8 as *mut u64).cast(),
            (&mut k_descale as *mut u64).cast(),
            (&mut q_fp32 as *mut u64).cast(),
            (&mut q_weights as *mut u64).cast(),
            (&mut scores_out as *mut u64).cast(),
            (&mut block_max_out as *mut u64).cast(),
            (&mut block_argmax_out as *mut u64).cast(),
            (&mut n_layers as *mut i32).cast(),
            (&mut n_tokens as *mut i64).cast(),
            (&mut n_q_heads as *mut i32).cast(),
            (&mut head_dim as *mut i32).cast(),
            (&mut nope_start as *mut i32).cast(),
            (&mut nope_end as *mut i32).cast(),
            (&mut page_size as *mut i32).cast(),
            (&mut brick_tokens as *mut i64).cast(),
            (&mut sink_exempt_tokens as *mut i32).cast(),
            (&mut local_exempt_tokens as *mut i32).cast(),
        ];
        unsafe {
            loaded.stream.launch_2d(
                loaded.fn_lightning_fp8_nope_stage1_scan,
                grid_x,
                grid_y,
                block_n,
                0,
                &mut params,
                "lightning_fp8_nope_stage1_scan",
            )
        }
    }

    /// Dispatches `lightning_virtual_mrope_scatter` (Kernel 15) on the composer's normal-priority
    /// CUDA stream, assigning clean brick-scoped virtual MRoPE positions to top-`K` resident VRAM
    /// pages without mutating the archived cold bank.
    ///
    /// # Safety
    /// All device pointers in `args` must reference valid device allocations in this composer's
    /// CUDA context sized for `[n_planes]` and `[n_selected_pages]`.
    pub unsafe fn launch_lightning_virtual_mrope_scatter(
        &mut self,
        args: &LightningVirtualMRoPEScatterArgs,
    ) -> Result<()> {
        if args.n_planes <= 0
            || args.n_selected_pages <= 0
            || args.page_tokens <= 0
            || args.n_kv_heads <= 0
            || args.head_dim <= 0
        {
            return Err(
                "lightning_virtual_mrope_scatter requires positive plane/page/head dimensions"
                    .into(),
            );
        }
        let total_rows = i64::from(args.n_selected_pages)
            * i64::from(args.page_tokens)
            * i64::from(args.n_kv_heads);
        let grid_x = u32::try_from(total_rows)
            .map_err(|_| "lightning_virtual_mrope_scatter grid_x exceeds u32")?;
        let grid_y = u32::try_from(args.n_planes)
            .map_err(|_| "lightning_virtual_mrope_scatter grid_y exceeds u32")?;
        let loaded = self.ensure_loaded()?;
        let mut src_plane_ptrs = args.src_plane_ptrs;
        let mut dst_plane_ptrs = args.dst_plane_ptrs;
        let mut src_pages = args.src_pages;
        let mut dst_pages = args.dst_pages;
        let mut src_orig_pos = args.src_orig_pos;
        let mut dst_virtual_pos = args.dst_virtual_pos;
        let mut n_planes = args.n_planes;
        let mut n_selected_pages = args.n_selected_pages;
        let mut src_unit_bytes = args.src_unit_bytes;
        let mut dst_unit_bytes = args.dst_unit_bytes;
        let mut page_tokens = args.page_tokens;
        let mut n_kv_heads = args.n_kv_heads;
        let mut head_dim = args.head_dim;
        let mut rotary_dim = args.rotary_dim;
        let mut rope_theta = args.rope_theta;
        let mut params: [*mut c_void; 15] = [
            (&mut src_plane_ptrs as *mut u64).cast(),
            (&mut dst_plane_ptrs as *mut u64).cast(),
            (&mut src_pages as *mut u64).cast(),
            (&mut dst_pages as *mut u64).cast(),
            (&mut src_orig_pos as *mut u64).cast(),
            (&mut dst_virtual_pos as *mut u64).cast(),
            (&mut n_planes as *mut i32).cast(),
            (&mut n_selected_pages as *mut i32).cast(),
            (&mut src_unit_bytes as *mut u64).cast(),
            (&mut dst_unit_bytes as *mut u64).cast(),
            (&mut page_tokens as *mut i32).cast(),
            (&mut n_kv_heads as *mut i32).cast(),
            (&mut head_dim as *mut i32).cast(),
            (&mut rotary_dim as *mut i32).cast(),
            (&mut rope_theta as *mut f32).cast(),
        ];
        unsafe {
            loaded.stream.launch_2d(
                loaded.fn_lightning_virtual_mrope_scatter,
                grid_x,
                grid_y,
                64,
                0,
                &mut params,
                "lightning_virtual_mrope_scatter",
            )
        }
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
        if args.mode.is_jepa_gdn_ortho() {
            return Err(
                "kvb2_compose_gdn_state only supports naive_zero/naive_last/decay_blend; use compose_bricks_gpu[_selective] for jepa_gdn_ortho[_sym]_norm"
                    .into(),
            );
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

    /// Waits until everything that was copied so far is there.
    pub fn wait_for_copies(&mut self) -> Result<()> {
        let loaded = self.ensure_loaded()?;
        loaded.stream.record(&loaded.sync_event)?;
        loaded.sync_event.synchronize()
    }

    /// Copies one state as it is, on the card, and waits until it is there.
    ///
    /// # Safety
    /// Both slots must be valid live `STATE_ROWS` allocations in `geometry`.
    pub unsafe fn copy_state_dtod(
        &mut self,
        geometry: &CacheGeometry,
        src: StateSlotId,
        dst: StateSlotId,
    ) -> Result<()> {
        let unit = geometry.row.unit_bytes;
        let bytes = usize::try_from(unit).map_err(|_| "state row exceeds host address space")?;
        let address = |slot: StateSlotId| {
            geometry.row.address.checked_add(u64::from(slot.0) * unit).ok_or("state row address overflow")
        };
        let loaded = self.ensure_loaded()?;
        unsafe {
            loaded.stream.copy_dtod_async(address(dst)?, address(src)?, bytes)?;
        }
        self.wait_for_copies()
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
        gdn_ortho: Option<GdnOrthoGpuPlan<'_>>,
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

        let (ortho_head_offsets, ortho_head_elems, ortho_max_head_elems) = if gdn_ortho.is_some() {
            build_gdn_ortho_head_plan(state_layout)
        } else {
            (Vec::new(), Vec::new(), 0)
        };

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
        let ortho_staged = if let Some(ref plan) = gdn_ortho
            && plan.active_row_addrs.len() >= 2
            && plan.active_row_addrs.len() <= KVB2_GDN_ORTHO_MAX_K
            && !ortho_head_offsets.is_empty()
            && ortho_head_offsets.len() <= KVB2_GDN_ORTHO_MAX_GRID_Y
        {
            let active_off = pack_staged_bytes(&mut loaded.staging_host, plan.active_row_addrs);
            let head_offs_off = pack_staged_bytes(&mut loaded.staging_host, &ortho_head_offsets);
            let head_elems_off = pack_staged_bytes(&mut loaded.staging_host, &ortho_head_elems);
            Some((
                active_off,
                head_offs_off,
                head_elems_off,
                plan.active_row_addrs.len(),
                ortho_head_offsets.len(),
                ortho_max_head_elems,
                plan.warm_row_addr.unwrap_or(0),
                plan.symmetric,
                plan.gdn_damping_gamma,
            ))
        } else {
            None
        };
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
        if let Some((
            active_off,
            head_offs_off,
            head_elems_off,
            n_bricks,
            total_heads,
            max_head_elems,
            warm_ptr_val,
            symmetric,
            gdn_damping_gamma,
        )) = ortho_staged
        {
            // Native SM120 3-kernel JEPA-GDN-Ortho path (ZERO host PCIe round-trip!):
            //   4a. `kvb2_batch_gdn_ortho_gram`  : FP64 KxK per-head Gram matrix across all heads
            //   4b. `kvb2_batch_gdn_ortho_solve` : 1-warp/head FP64 MGS or Lowdin Jacobi solve
            //   4c. `kvb2_batch_gdn_ortho_apply` : FP64-accumulated per-head linear apply
            let gram_bytes = total_heads
                .checked_mul(n_bricks)
                .and_then(|v| v.checked_mul(n_bricks))
                .and_then(|v| v.checked_mul(size_of::<f64>()))
                .ok_or("jepa_gdn_ortho GPU gram workspace size overflow")?;
            let alpha_bytes = total_heads
                .checked_mul(n_bricks)
                .and_then(|v| v.checked_mul(size_of::<f64>()))
                .ok_or("jepa_gdn_ortho GPU alpha workspace size overflow")?;
            let workspace_bytes = gram_bytes
                .checked_add(alpha_bytes)
                .ok_or("jepa_gdn_ortho GPU workspace size overflow")?;
            if loaded.d_ortho_workspace.is_none() || loaded.d_ortho_workspace_cap < workspace_bytes {
                loaded.d_ortho_workspace = Some(loaded.stream.alloc_device(workspace_bytes)?);
                loaded.d_ortho_workspace_cap = workspace_bytes;
            }
            let d_gram_base = loaded.d_ortho_workspace.as_ref().unwrap().ptr();
            let d_alpha_base = d_gram_base
                .checked_add(gram_bytes as u64)
                .ok_or("jepa_gdn_ortho GPU alpha workspace address overflow")?;

            let total_heads_u32 = u32::try_from(total_heads)
                .map_err(|_| "kvb2_batch_gdn_ortho total_heads exceeds u32")?;
            let mut d_active_rows = d_base + active_off;
            let mut warm_ptr = warm_ptr_val;
            let mut n_bricks_i32 = n_bricks as i32;
            let mut d_head_offs = d_base + head_offs_off;
            let mut d_head_elems = d_base + head_elems_off;
            let mut total_heads_i32 = total_heads as i32;
            let mut d_gram = d_gram_base;
            let mut gram_params: [*mut c_void; 7] = [
                (&mut d_active_rows as *mut u64).cast(),
                (&mut warm_ptr as *mut u64).cast(),
                (&mut n_bricks_i32 as *mut i32).cast(),
                (&mut d_head_offs as *mut u64).cast(),
                (&mut d_head_elems as *mut u64).cast(),
                (&mut total_heads_i32 as *mut i32).cast(),
                (&mut d_gram as *mut u64).cast(),
            ];
            unsafe {
                loaded.stream.launch_1d(
                    loaded.fn_batch_gdn_ortho_gram,
                    total_heads_u32,
                    256,
                    0,
                    &mut gram_params,
                    "kvb2_batch_gdn_ortho_gram",
                )?;
            }

            let mut symmetric_i32 = i32::from(symmetric);
            let mut d_alpha = d_alpha_base;
            let mut solve_params: [*mut c_void; 5] = [
                (&mut d_gram as *mut u64).cast(),
                (&mut n_bricks_i32 as *mut i32).cast(),
                (&mut total_heads_i32 as *mut i32).cast(),
                (&mut symmetric_i32 as *mut i32).cast(),
                (&mut d_alpha as *mut u64).cast(),
            ];
            unsafe {
                loaded.stream.launch_1d(
                    loaded.fn_batch_gdn_ortho_solve,
                    total_heads_u32,
                    32,
                    0,
                    &mut solve_params,
                    "kvb2_batch_gdn_ortho_solve",
                )?;
            }

            let blocks_per_head = u32::try_from((max_head_elems + 255) / 256)
                .unwrap_or(8)
                .clamp(1, 8);
            let mut dst_ptr = dst_row_addr;
            let mut damping_f64 = gdn_damping_gamma;
            let mut apply_params: [*mut c_void; 9] = [
                (&mut dst_ptr as *mut u64).cast(),
                (&mut d_active_rows as *mut u64).cast(),
                (&mut warm_ptr as *mut u64).cast(),
                (&mut n_bricks_i32 as *mut i32).cast(),
                (&mut d_head_offs as *mut u64).cast(),
                (&mut d_head_elems as *mut u64).cast(),
                (&mut total_heads_i32 as *mut i32).cast(),
                (&mut d_alpha as *mut u64).cast(),
                (&mut damping_f64 as *mut f64).cast(),
            ];
            unsafe {
                loaded.stream.launch_2d(
                    loaded.fn_batch_gdn_ortho_apply,
                    blocks_per_head,
                    total_heads_u32,
                    256,
                    0,
                    &mut apply_params,
                    "kvb2_batch_gdn_ortho_apply",
                )?;
            }
        } else if run_gdn_kernel && !span_offsets.is_empty() && max_span_n_fp32 > 0 {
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

    /// Composes ONLY `state_layout.recurrent_spans` natively on GPU via the 3-kernel SM120
    /// pipeline (`kvb2_batch_gdn_ortho_gram` -> `kvb2_batch_gdn_ortho_solve` ->
    /// `kvb2_batch_gdn_ortho_apply`) with ZERO host PCIe round-trip of the GDN state tensors.
    /// Automatically falls back to [`Self::compose_gdn_ortho_gpu_via_host`] only when
    /// `active_row_addrs.len() > KVB2_GDN_ORTHO_MAX_K` (`32`) or `total_heads > 65_535`.
    ///
    /// # Safety
    /// All device row addresses must be valid live GPU `STATE_ROWS` allocations in this
    /// composer's CUDA context.
    pub unsafe fn compose_gdn_ortho_gpu(
        &mut self,
        state_layout: &StateRowKvLinkLayout,
        dst_row_addr: u64,
        active_row_addrs: &[u64],
        warm_row_addr: Option<u64>,
        symmetric: bool,
    ) -> Result<()> {
        unsafe {
            self.compose_gdn_ortho_gpu_with_damping(
                state_layout,
                dst_row_addr,
                active_row_addrs,
                warm_row_addr,
                symmetric,
                DEFAULT_GDN_DAMPING_GAMMA,
            )
        }
    }

    /// Mount-boundary damped variant of [`Self::compose_gdn_ortho_gpu`].
    ///
    /// # Safety
    /// All device row addresses must be valid live GPU `STATE_ROWS` allocations in this
    /// composer's CUDA context.
    pub unsafe fn compose_gdn_ortho_gpu_with_damping(
        &mut self,
        state_layout: &StateRowKvLinkLayout,
        dst_row_addr: u64,
        active_row_addrs: &[u64],
        warm_row_addr: Option<u64>,
        symmetric: bool,
        gamma_gdn: f32,
    ) -> Result<()> {
        let g_damp = validate_gamma_gdn(Some(gamma_gdn))?;
        if active_row_addrs.len() <= 1 || state_layout.recurrent_spans.is_empty() {
            return Ok(());
        }
        let (head_offsets, head_elems, max_head_elems) = build_gdn_ortho_head_plan(state_layout);
        if head_offsets.is_empty() || max_head_elems <= 0 {
            return Ok(());
        }
        if active_row_addrs.len() > KVB2_GDN_ORTHO_MAX_K
            || head_offsets.len() > KVB2_GDN_ORTHO_MAX_GRID_Y
        {
            return unsafe {
                self.compose_gdn_ortho_gpu_via_host(
                    state_layout,
                    dst_row_addr,
                    active_row_addrs,
                    warm_row_addr,
                    symmetric,
                    g_damp,
                )
            };
        }

        let n_bricks = active_row_addrs.len();
        let total_heads = head_offsets.len();
        let gram_bytes = total_heads
            .checked_mul(n_bricks)
            .and_then(|v| v.checked_mul(n_bricks))
            .and_then(|v| v.checked_mul(size_of::<f64>()))
            .ok_or("jepa_gdn_ortho GPU gram workspace size overflow")?;
        let alpha_bytes = total_heads
            .checked_mul(n_bricks)
            .and_then(|v| v.checked_mul(size_of::<f64>()))
            .ok_or("jepa_gdn_ortho GPU alpha workspace size overflow")?;
        let workspace_bytes = gram_bytes
            .checked_add(alpha_bytes)
            .ok_or("jepa_gdn_ortho GPU workspace size overflow")?;

        let loaded = self.ensure_loaded()?;
        loaded.staging_host.clear();
        let active_off = pack_staged_bytes(&mut loaded.staging_host, active_row_addrs);
        let head_offs_off = pack_staged_bytes(&mut loaded.staging_host, &head_offsets);
        let head_elems_off = pack_staged_bytes(&mut loaded.staging_host, &head_elems);

        let required_stage = loaded.staging_host.len().max(KVLINK_STAGING_MIN_BYTES);
        if loaded.d_staging.is_none() || loaded.d_staging_cap < loaded.staging_host.len() {
            loaded.d_staging = Some(loaded.stream.alloc_device(required_stage)?);
            loaded.d_staging_cap = required_stage;
        }
        if loaded.d_ortho_workspace.is_none() || loaded.d_ortho_workspace_cap < workspace_bytes {
            loaded.d_ortho_workspace = Some(loaded.stream.alloc_device(workspace_bytes)?);
            loaded.d_ortho_workspace_cap = workspace_bytes;
        }

        let d_base = loaded.d_staging.as_ref().unwrap().ptr();
        unsafe {
            loaded.stream.copy_htod_async(
                d_base,
                loaded.staging_host.as_ptr().cast::<c_void>(),
                loaded.staging_host.len(),
            )?;
        }

        let d_gram_base = loaded.d_ortho_workspace.as_ref().unwrap().ptr();
        let d_alpha_base = d_gram_base
            .checked_add(gram_bytes as u64)
            .ok_or("jepa_gdn_ortho GPU alpha workspace address overflow")?;

        let total_heads_u32 = u32::try_from(total_heads)
            .map_err(|_| "kvb2_batch_gdn_ortho total_heads exceeds u32")?;
        let mut d_active_rows = d_base + active_off;
        let mut warm_ptr = warm_row_addr.unwrap_or(0);
        let mut n_bricks_i32 = n_bricks as i32;
        let mut d_head_offs = d_base + head_offs_off;
        let mut d_head_elems = d_base + head_elems_off;
        let mut total_heads_i32 = total_heads as i32;
        let mut d_gram = d_gram_base;
        let mut gram_params: [*mut c_void; 7] = [
            (&mut d_active_rows as *mut u64).cast(),
            (&mut warm_ptr as *mut u64).cast(),
            (&mut n_bricks_i32 as *mut i32).cast(),
            (&mut d_head_offs as *mut u64).cast(),
            (&mut d_head_elems as *mut u64).cast(),
            (&mut total_heads_i32 as *mut i32).cast(),
            (&mut d_gram as *mut u64).cast(),
        ];
        unsafe {
            loaded.stream.launch_1d(
                loaded.fn_batch_gdn_ortho_gram,
                total_heads_u32,
                256,
                0,
                &mut gram_params,
                "kvb2_batch_gdn_ortho_gram",
            )?;
        }

        let mut symmetric_i32 = i32::from(symmetric);
        let mut d_alpha = d_alpha_base;
        let mut solve_params: [*mut c_void; 5] = [
            (&mut d_gram as *mut u64).cast(),
            (&mut n_bricks_i32 as *mut i32).cast(),
            (&mut total_heads_i32 as *mut i32).cast(),
            (&mut symmetric_i32 as *mut i32).cast(),
            (&mut d_alpha as *mut u64).cast(),
        ];
        unsafe {
            loaded.stream.launch_1d(
                loaded.fn_batch_gdn_ortho_solve,
                total_heads_u32,
                32,
                0,
                &mut solve_params,
                "kvb2_batch_gdn_ortho_solve",
            )?;
        }

        let blocks_per_head = u32::try_from((max_head_elems + 255) / 256)
            .unwrap_or(8)
            .clamp(1, 8);
        let mut dst_ptr = dst_row_addr;
        let mut damping_f64 = f64::from(g_damp);
        let mut apply_params: [*mut c_void; 9] = [
            (&mut dst_ptr as *mut u64).cast(),
            (&mut d_active_rows as *mut u64).cast(),
            (&mut warm_ptr as *mut u64).cast(),
            (&mut n_bricks_i32 as *mut i32).cast(),
            (&mut d_head_offs as *mut u64).cast(),
            (&mut d_head_elems as *mut u64).cast(),
            (&mut total_heads_i32 as *mut i32).cast(),
            (&mut d_alpha as *mut u64).cast(),
            (&mut damping_f64 as *mut f64).cast(),
        ];
        unsafe {
            loaded.stream.launch_2d(
                loaded.fn_batch_gdn_ortho_apply,
                blocks_per_head,
                total_heads_u32,
                256,
                0,
                &mut apply_params,
                "kvb2_batch_gdn_ortho_apply",
            )?;
        }

        loaded.stream.record(&loaded.sync_event)?;
        loaded.sync_event.synchronize()?;
        Ok(())
    }

    /// Host fallback for `state_layout.recurrent_spans` JEPA-GDN-Ortho composition when
    /// `K > KVB2_GDN_ORTHO_MAX_K` (`32`) or `total_heads > 65_535`, processing one recurrent
    /// span at a time (`~2 MiB/brick` peak host RAM) via `copy_dtoh_async` -> bounded-thread
    /// Rust compute -> `copy_htod_async` directly into `dst_row_addr`.
    ///
    /// # Safety
    /// All device row addresses must be valid live GPU `STATE_ROWS` allocations in this
    /// composer's CUDA context.
    unsafe fn compose_gdn_ortho_gpu_via_host(
        &mut self,
        state_layout: &StateRowKvLinkLayout,
        dst_row_addr: u64,
        active_row_addrs: &[u64],
        warm_row_addr: Option<u64>,
        symmetric: bool,
        gamma_gdn: f32,
    ) -> Result<()> {
        if active_row_addrs.len() <= 1 || state_layout.recurrent_spans.is_empty() {
            return Ok(());
        }
        let valid_spans: Vec<(u64, usize)> = state_layout
            .recurrent_spans
            .iter()
            .filter_map(|&(off, len)| {
                if len == 0 || !len.is_multiple_of(4) {
                    return None;
                }
                usize::try_from(len).ok().map(|len_usize| (off, len_usize))
            })
            .collect();
        if valid_spans.is_empty() {
            return Ok(());
        }
        let max_elems = valid_spans
            .iter()
            .map(|&(_, len)| len / 4)
            .max()
            .unwrap_or(0);
        if max_elems == 0 {
            return Ok(());
        }

        let loaded = self.ensure_loaded()?;
        let mut warm_buf = if warm_row_addr.is_some() {
            vec![0.0f32; max_elems]
        } else {
            Vec::new()
        };
        let mut src_bufs: Vec<Vec<f32>> = (0..active_row_addrs.len())
            .map(|_| vec![0.0f32; max_elems])
            .collect();
        let mut dst_buf = vec![0.0f32; max_elems];

        for &(offset, len_bytes) in &valid_spans {
            let n_elems = len_bytes / 4;
            if let Some(w_addr) = warm_row_addr {
                let src = w_addr
                    .checked_add(offset)
                    .ok_or("jepa_gdn_ortho warm span GPU address overflow")?;
                unsafe {
                    loaded.stream.copy_dtoh_async(
                        warm_buf[..n_elems].as_mut_ptr().cast::<c_void>(),
                        src,
                        len_bytes,
                    )?;
                }
            }
            for (&row_addr, buf) in active_row_addrs.iter().zip(src_bufs.iter_mut()) {
                let src = row_addr
                    .checked_add(offset)
                    .ok_or("jepa_gdn_ortho brick span GPU address overflow")?;
                unsafe {
                    loaded.stream.copy_dtoh_async(
                        buf[..n_elems].as_mut_ptr().cast::<c_void>(),
                        src,
                        len_bytes,
                    )?;
                }
            }
            loaded.stream.record(&loaded.sync_event)?;
            loaded.sync_event.synchronize()?;

            let src_slices: Vec<&[f32]> =
                src_bufs.iter().map(|b| &b[..n_elems]).collect();
            let warm_slice = warm_row_addr.map(|_| &warm_buf[..n_elems]);
            compose_gdn_ortho_span_host_with_head_elems(
                &mut dst_buf[..n_elems],
                &src_slices,
                warm_slice,
                state_layout.arch_profile.recurrent_head_elems(),
                symmetric,
                gamma_gdn,
            )?;

            let dst = dst_row_addr
                .checked_add(offset)
                .ok_or("jepa_gdn_ortho dst span GPU address overflow")?;
            unsafe {
                loaded.stream.copy_htod_async(
                    dst,
                    dst_buf[..n_elems].as_ptr().cast::<c_void>(),
                    len_bytes,
                )?;
            }
            loaded.stream.record(&loaded.sync_event)?;
            loaded.sync_event.synchronize()?;
        }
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
        unsafe {
            self.compose_bricks_gpu_with_damping(
                geometry,
                state_layout,
                bricks,
                dst_pages,
                dst_slot,
                mode,
                DEFAULT_GDN_DAMPING_GAMMA,
            )
        }
    }

    /// Mount-boundary damped variant of [`Self::compose_bricks_gpu`]: applies
    /// `S_damped = gamma_gdn * S_composed` across all GDN recurrent spans with exact bit-identical
    /// bypass at `gamma_gdn == 1.0` and exact zero-fill at `gamma_gdn == 0.0`.
    ///
    /// # Safety
    /// `geometry` plane/row addresses and all page/state slot IDs must be valid live
    /// GPU allocations in this composer's CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn compose_bricks_gpu_with_damping(
        &mut self,
        geometry: &CacheGeometry,
        state_layout: &StateRowKvLinkLayout,
        bricks: &[BrickRecord],
        dst_pages: &[PageId],
        dst_slot: StateSlotId,
        mode: ComposeMode,
        gamma_gdn: f32,
    ) -> Result<()> {
        let g_damp = validate_gamma_gdn(Some(gamma_gdn))?;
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

        let mut ortho_plan: Option<(Option<u64>, Vec<u64>, bool)> = None;
        let (gdn_src_ptrs, gdn_weights, run_gdn_kernel) = if g_damp == 0.0 {
            (Vec::new(), Vec::new(), true)
        } else {
            match mode {
                ComposeMode::NaiveZero => (Vec::new(), Vec::new(), true),
                ComposeMode::NaiveLast => {
                    if g_damp != 1.0 {
                        (vec![copy_row_addr], vec![g_damp], true)
                    } else {
                        (Vec::new(), Vec::new(), false)
                    }
                }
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
                        if g_damp != 1.0 {
                            (vec![ptrs[0]], vec![g_damp], true)
                        } else {
                            (Vec::new(), Vec::new(), false)
                        }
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
                        if g_damp != 1.0 {
                            for w in &mut weights {
                                *w *= g_damp;
                            }
                        }
                        (ptrs, weights, true)
                    }
                }
                ComposeMode::JepaGdnOrthoNorm | ComposeMode::JepaGdnOrthoSymNorm => {
                    let (warm_idx, active_indices) = jepa_gdn_ortho_partition_bricks(bricks);
                    let mut active_addrs = Vec::with_capacity(active_indices.len());
                    for idx in active_indices {
                        if let BrickState::Present(slot) = bricks[idx].state {
                            let addr = geometry
                                .row
                                .address
                                .checked_add(u64::from(slot.0) * row_bytes)
                                .ok_or("brick state row address overflow")?;
                            active_addrs.push(addr);
                        }
                    }
                    let warm_addr = match warm_idx.and_then(|idx| bricks[idx].state.slot()) {
                        Some(slot) => Some(
                            geometry
                                .row
                                .address
                                .checked_add(u64::from(slot.0) * row_bytes)
                                .ok_or("primer state row address overflow")?,
                        ),
                        None => None,
                    };
                    if active_addrs.len() == 1 {
                        copy_row_addr = active_addrs[0];
                        if g_damp != 1.0 {
                            (vec![active_addrs[0]], vec![g_damp], true)
                        } else {
                            (Vec::new(), Vec::new(), false)
                        }
                    } else if active_addrs.len() >= 2 {
                        ortho_plan = Some((warm_addr, active_addrs, mode.is_jepa_gdn_ortho_sym()));
                        (Vec::new(), Vec::new(), false)
                    } else {
                        (Vec::new(), Vec::new(), false)
                    }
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

        let (ortho_gpu_ok, ortho_host_fallback) = match &ortho_plan {
            Some((_, active_addrs, _)) => {
                let (head_offs, _, _) = build_gdn_ortho_head_plan(state_layout);
                let fits_gpu = active_addrs.len() <= KVB2_GDN_ORTHO_MAX_K
                    && head_offs.len() <= KVB2_GDN_ORTHO_MAX_GRID_Y;
                (fits_gpu, !fits_gpu)
            }
            None => (false, false),
        };
        let gdn_ortho_arg = if ortho_gpu_ok {
            ortho_plan
                .as_ref()
                .map(|(warm_addr, active_addrs, symmetric)| GdnOrthoGpuPlan {
                    warm_row_addr: *warm_addr,
                    active_row_addrs: active_addrs.as_slice(),
                    symmetric: *symmetric,
                    gdn_damping_gamma: f64::from(g_damp),
                })
        } else {
            None
        };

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
                gdn_ortho_arg,
                &local_ring_copies,
                pos_target,
                false,
            )?;
            if ortho_host_fallback
                && let Some((warm_addr, active_addrs, symmetric)) = ortho_plan
            {
                self.compose_gdn_ortho_gpu_via_host(
                    state_layout,
                    dst_row_addr,
                    &active_addrs,
                    warm_addr,
                    symmetric,
                    g_damp,
                )?;
            }
        }
        Ok(())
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
        unsafe {
            self.compose_bricks_gpu_selective_with_damping(
                geometry,
                state_layout,
                bricks,
                copy_ops,
                dst_slot,
                mode,
                DEFAULT_GDN_DAMPING_GAMMA,
            )
        }
    }

    /// Mount-boundary damped variant of [`Self::compose_bricks_gpu_selective`].
    ///
    /// # Safety
    /// All pages and state slot IDs must be valid live GPU allocations in `geometry`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn compose_bricks_gpu_selective_with_damping(
        &mut self,
        geometry: &CacheGeometry,
        state_layout: &StateRowKvLinkLayout,
        bricks: &[BrickRecord],
        copy_ops: &[(PageId, PageId, i64)],
        dst_slot: StateSlotId,
        mode: ComposeMode,
        gamma_gdn: f32,
    ) -> Result<()> {
        let g_damp = validate_gamma_gdn(Some(gamma_gdn))?;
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
        let mut last_row_addr = geometry
            .row
            .address
            .checked_add(u64::from(last_present_slot.0) * row_bytes)
            .ok_or("last brick state row address overflow")?;

        let mut ortho_plan: Option<(Option<u64>, Vec<u64>, bool)> = None;
        let (gdn_src_ptrs, gdn_weights, run_gdn_kernel) = if g_damp == 0.0 {
            (Vec::new(), Vec::new(), true)
        } else {
            match mode {
                ComposeMode::NaiveZero => (Vec::new(), Vec::new(), true),
                ComposeMode::NaiveLast => {
                    if g_damp != 1.0 {
                        (vec![last_row_addr], vec![g_damp], true)
                    } else {
                        (Vec::new(), Vec::new(), false)
                    }
                }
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
                    if ptrs.is_empty() {
                        (Vec::new(), Vec::new(), false)
                    } else if ptrs.len() == 1 {
                        if g_damp != 1.0 {
                            last_row_addr = ptrs[0];
                            (vec![ptrs[0]], vec![g_damp], true)
                        } else {
                            (Vec::new(), Vec::new(), false)
                        }
                    } else {
                        if ptrs.len() < bricks.len() {
                            let sum: f32 = weights.iter().sum();
                            if sum > 0.0 {
                                for w in &mut weights {
                                    *w /= sum;
                                }
                            }
                        }
                        if g_damp != 1.0 {
                            for w in &mut weights {
                                *w *= g_damp;
                            }
                        }
                        (ptrs, weights, true)
                    }
                }
                ComposeMode::JepaGdnOrthoNorm | ComposeMode::JepaGdnOrthoSymNorm => {
                    let (warm_idx, active_indices) = jepa_gdn_ortho_partition_bricks(bricks);
                    let mut active_addrs = Vec::with_capacity(active_indices.len());
                    for idx in active_indices {
                        if let BrickState::Present(slot) = bricks[idx].state {
                            let addr = geometry
                                .row
                                .address
                                .checked_add(u64::from(slot.0) * row_bytes)
                                .ok_or("brick state row address overflow")?;
                            active_addrs.push(addr);
                        }
                    }
                    let warm_addr = match warm_idx.and_then(|idx| bricks[idx].state.slot()) {
                        Some(slot) => Some(
                            geometry
                                .row
                                .address
                                .checked_add(u64::from(slot.0) * row_bytes)
                                .ok_or("primer state row address overflow")?,
                        ),
                        None => None,
                    };
                    if active_addrs.len() == 1 {
                        last_row_addr = active_addrs[0];
                        if g_damp != 1.0 {
                            (vec![active_addrs[0]], vec![g_damp], true)
                        } else {
                            (Vec::new(), Vec::new(), false)
                        }
                    } else if active_addrs.len() >= 2 {
                        ortho_plan = Some((warm_addr, active_addrs, mode.is_jepa_gdn_ortho_sym()));
                        (Vec::new(), Vec::new(), false)
                    } else {
                        (Vec::new(), Vec::new(), false)
                    }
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

        let (ortho_gpu_ok, ortho_host_fallback) = match &ortho_plan {
            Some((_, active_addrs, _)) => {
                let (head_offs, _, _) = build_gdn_ortho_head_plan(state_layout);
                let fits_gpu = active_addrs.len() <= KVB2_GDN_ORTHO_MAX_K
                    && head_offs.len() <= KVB2_GDN_ORTHO_MAX_GRID_Y;
                (fits_gpu, !fits_gpu)
            }
            None => (false, false),
        };
        let gdn_ortho_arg = if ortho_gpu_ok {
            ortho_plan
                .as_ref()
                .map(|(warm_addr, active_addrs, symmetric)| GdnOrthoGpuPlan {
                    warm_row_addr: *warm_addr,
                    active_row_addrs: active_addrs.as_slice(),
                    symmetric: *symmetric,
                    gdn_damping_gamma: f64::from(g_damp),
                })
        } else {
            None
        };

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
                gdn_ortho_arg,
                &local_ring_copies,
                pos_target,
                false,
            )?;
            if ortho_host_fallback
                && let Some((warm_addr, active_addrs, symmetric)) = ortho_plan
            {
                self.compose_gdn_ortho_gpu_via_host(
                    state_layout,
                    dst_row_addr,
                    &active_addrs,
                    warm_addr,
                    symmetric,
                    g_damp,
                )?;
            }
        }
        Ok(())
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
                None,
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
                None,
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

    /// Whether files still leave the card without the pinned memory that makes it fast.
    pub fn lacks_out_buffer(&self) -> bool {
        self.loaded.as_ref().is_none_or(|loaded| loaded.out_buffer.is_none())
    }

    /// Takes the pinned memory through which files leave the card, [`OUT_BUFFER_BYTES`]. The caller has looked that there
    /// is room for it. Without it files still leave, more slowly.
    pub fn pin_out_buffer(&mut self) -> Result<()> {
        let loaded = self.ensure_loaded()?;
        let host = loaded.stream.host_buffer(OUT_BUFFER_BYTES as usize)?;
        let filled = (0..OUT_PLACES).map(|_| loaded.stream.blocking_event()).collect::<Result<_>>()?;
        // Half of the processors, so that a small computer stays usable. More than 16 brought little where it was measured.
        let helpers = std::thread::available_parallelism().map_or(0, |all| (all.get() / 2).min(16));
        loaded.out_buffer = Some(OutBuffer { host, filled, helpers });
        Ok(())
    }

    /// Copies a brick's raw GPU KV pages across all planes + optionally its `STATE_ROWS` slot off GPU into host memory
    /// and waits for them. They go through the pinned memory of [`Self::pin_out_buffer`] if that is there, else each range
    /// straight to its place. When `strip_state == true` (or `state_slot.is_none()`), skips copying `STATE_ROWS`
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
        let (_, row_bytes) = brick_geometry_bytes(geometry, page_ids.len());
        let row_len = usize::try_from(row_bytes).map_err(|_| "offload row_bytes exceeds usize")?;
        let mut page_ranges = Vec::with_capacity(geometry.planes.len() * page_ids.len());
        for plane in &geometry.planes {
            let unit_usize =
                usize::try_from(plane.unit_bytes).map_err(|_| "plane unit_bytes exceeds usize")?;
            for &page in page_ids {
                let src_addr = plane
                    .address
                    .checked_add((page.0 as u64).saturating_mul(plane.unit_bytes))
                    .ok_or("offload page GPU address overflow")?;
                page_ranges.push((src_addr, unit_usize));
            }
        }
        let state_range = match state_slot.filter(|_| !strip_state) {
            Some(slot) => Some((
                geometry
                    .row
                    .address
                    .checked_add((slot.0 as u64).saturating_mul(row_bytes))
                    .ok_or("offload STATE_ROWS GPU address overflow")?,
                row_len,
            )),
            None => None,
        };

        // Not cleared: the ranges fill all of it.
        let pages_len = page_ranges.iter().map(|&(_, bytes)| bytes).sum();
        let state_len = state_range.map_or(0, |(_, bytes)| bytes);
        let mut pages_blob = host_memory_for(pages_len);
        let mut state_row_blob = host_memory_for(state_len);
        let mut pieces = out_pieces(&mut pages_blob.spare_capacity_mut()[..pages_len], page_ranges);
        pieces.extend(out_pieces(&mut state_row_blob.spare_capacity_mut()[..state_len], state_range));
        if let Some(out) = &loaded.out_buffer {
            let (stream, buffer) = (&loaded.stream, out.host.address());
            let order = |place: usize, ranges: &[(u64, usize)]| {
                let (sources, sizes): (Vec<u64>, Vec<usize>) = ranges.iter().copied().unzip();
                let mut next = (buffer + place * OUT_PIECE_BYTES) as u64;
                let mut to = Vec::with_capacity(sizes.len());
                for &bytes in &sizes {
                    to.push(next);
                    next += bytes as u64;
                }
                // SAFETY: The caller vouches for the card's side, and the buffer is not freed or reused before the card is done.
                unsafe { stream.copy_batch(&to, &sources, &sizes)? };
                stream.record(&out.filled[place])
            };
            // SAFETY: The buffer has `OUT_PLACES` places, and only this call uses it.
            let brought = unsafe {
                bring_out(buffer, OUT_PLACES, out.helpers, pieces, order, |place| out.filled[place].synchronize())
            };
            if let Err(err) = brought {
                if loaded.stream.synchronize().is_err() {
                    // Whether the card still writes there is not known, so nobody may get this memory again.
                    std::mem::forget(loaded.out_buffer.take());
                }
                return Err(err);
            }
        } else {
            for OutPiece { mut to, from } in pieces {
                for (src_addr, bytes) in from {
                    let (part, rest) = to.split_at_mut(bytes);
                    unsafe { loaded.stream.copy_dtoh_async(part.as_mut_ptr().cast::<c_void>(), src_addr, bytes)? };
                    to = rest;
                }
            }
            loaded.stream.record(&loaded.sync_event)?;
            loaded.sync_event.synchronize()?;
        }
        // SAFETY: All pieces have been brought, and together they are these bytes.
        unsafe {
            pages_blob.set_len(pages_len);
            state_row_blob.set_len(state_len);
        }
        Ok(OffloadedBrickPayload {
            pages_blob,
            state_row_blob: Arc::new(state_row_blob),
            plane_unit_bytes: geometry.planes.iter().map(|p| p.unit_bytes).collect(),
            row_unit_bytes: if state_range.is_some() { row_bytes } else { 0 },
            state_stripped: state_range.is_none(),
        })
    }

    /// Restores an offloaded brick's raw KV pages + optional `STATE_ROWS` slot back onto freshly
    /// allocated GPU pages and state slot via `cuMemcpyHtoDAsync` and synchronizes before returning.
    /// Without a slot the state stays in host memory.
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
    /// Optional continuous BF16 audio/external embedding spans spliced into the extracted brick.
    #[serde(default)]
    pub audio_embeds_spans: Option<Vec<crate::audio_embeds::AudioEmbedSpanInput>>,
    /// Store this text behind these stored bricks as a question would read them: joined, not read
    /// anew. Instead of `primer_text`, `primer_tokens` and `chat_prefix_system`.
    #[serde(default)]
    pub behind_brick_ids: Vec<String>,
    /// How `behind_brick_ids` are joined, as in `/v1/kv/mount`.
    #[serde(default = "default_compose_mode_str")]
    pub behind_compose_mode: String,
    #[serde(default)]
    pub behind_gamma: Option<f32>,
}

impl KvExtractRequest {
    /// Whether what stands in front is said in one way only, and the text is not to be read behind itself.
    pub(crate) fn check_behind(&self) -> Result<()> {
        if self.behind_brick_ids.is_empty() {
            return Ok(());
        }
        let refused = if self.behind_brick_ids.contains(&self.brick_id) {
            "a brick cannot be stored behind itself; store it under another name"
        } else if self.primer_text.as_deref().is_some_and(|text| !text.is_empty())
            || self.primer_tokens.as_deref().is_some_and(|tokens| !tokens.is_empty())
            || self.chat_prefix_system.is_some()
            || self.audio_embeds_spans.as_deref().is_some_and(|spans| !spans.is_empty())
        {
            "behind_brick_ids takes the place of primer_text, primer_tokens and chat_prefix_system, and has no audio"
        } else {
            return Ok(());
        };
        Err(crate::Error::admission(crate::AdmissionError::Invalid, refused))
    }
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
    /// Optional mount-boundary GDN recurrent state damping factor (`[0.0, 1.0]`, default `1.0`).
    /// Production opt-in `0.50` cures split-brick / Coding / ARC-C bleed; `0.0` is Exp X7 pure QSA.
    #[serde(default, alias = "gdn_damping_gamma")]
    pub gamma_gdn: Option<f32>,
    /// Optional structured Wave 5 A9 Keystone-KVB configuration (`mode`, `psi_target`, `tau_gate`,
    /// `eps_carry`, `b_cap`, `v_scale_k`, `anchor_brick`, `head_exempt_mask`).
    #[serde(default)]
    pub keystone: Option<KeystoneKvbConfig>,
    /// Flat backward-compatible Keystone balance override (`>= 1.0`, default `1.0`).
    #[serde(default)]
    pub keystone_balance: Option<f32>,
    /// Flat backward-compatible Keystone anchor brick ID.
    #[serde(default)]
    pub keystone_anchor_brick: Option<String>,
    /// Flat backward-compatible `PRISM-V` anchor value multiplier (`>= 1.0`, default `1.0`).
    #[serde(default)]
    pub keystone_v_scale_k: Option<f32>,
    /// Explicit opt-in Phase 2 `Lightning-5M` configuration (`enabled: false` default).
    #[serde(default)]
    pub lightning_5m: Option<Lightning5MConfig>,
    #[serde(default)]
    pub core_parameters: CoreParameters,
    /// So many seconds the files may wait for room for their copy. The server sets no upper limit: a caller that asks
    /// for more waits until its connection ends. Without it a joining that finds no room is refused at once.
    #[serde(default)]
    pub wait_seconds: Option<f64>,
    /// Tokens of the longest prompt that is to be read behind the copy, its output limit, and whether the text of the
    /// files is among the tokens.
    #[serde(skip)]
    pub own_tokens: usize,
    #[serde(skip)]
    pub own_output: u32,
    #[serde(skip)]
    pub own_tokens_hold_files: bool,
    /// A file is to be stored behind the copy, and no question asks for it.
    #[serde(skip)]
    pub for_storing: bool,
}

#[cfg(any(feature = "server", feature = "runtime-core"))]
impl KvMountRequest {
    /// Resolves structured `keystone` + flat `keystone_*` fields into a validated optional
    /// [`KeystoneKvbConfig`]. Returns `Ok(None)` when no Keystone fields were supplied.
    pub fn resolve_keystone_config(&self) -> Result<Option<KeystoneKvbConfig>> {
        if self.keystone.is_none()
            && self.keystone_balance.is_none()
            && self.keystone_anchor_brick.is_none()
            && self.keystone_v_scale_k.is_none()
        {
            return Ok(None);
        }
        let mut cfg = self.keystone.clone().unwrap_or_default();
        if let Some(b) = self.keystone_balance {
            cfg.balance = b;
        }
        if let Some(anchor) = &self.keystone_anchor_brick {
            cfg.anchor_brick = Some(anchor.clone());
        }
        if let Some(v) = self.keystone_v_scale_k {
            cfg.v_scale_k = v;
        }
        cfg.validate()?;
        Ok(Some(cfg))
    }

    /// Resolves opt-in `lightning_5m` configuration. Returns `Ok(None)` whenever absent or
    /// `enabled == false` (strict zero-overhead bypass).
    pub fn resolve_lightning_5m_config(&self) -> Result<Option<Lightning5MConfig>> {
        let Some(cfg) = self.lightning_5m.as_ref() else {
            return Ok(None);
        };
        if !cfg.is_active() {
            return Ok(None);
        }
        cfg.validate()?;
        Ok(Some(cfg.clone()))
    }

    /// Resolves effective mount-boundary `gamma_gdn`, preferring explicit `request.gamma_gdn`,
    /// falling back to `lightning_5m.gamma_gdn` when `lightning_5m.enabled == true`, and
    /// defaulting strictly to `1.0` otherwise.
    pub fn resolve_effective_gamma_gdn(&self) -> Result<f32> {
        if self.gamma_gdn.is_some() {
            return validate_gamma_gdn(self.gamma_gdn);
        }
        if let Some(cfg) = self.lightning_5m.as_ref().filter(|c| c.is_active()) {
            return validate_gamma_gdn(Some(cfg.gamma_gdn));
        }
        Ok(DEFAULT_GDN_DAMPING_GAMMA)
    }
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
    #[serde(default = "default_one_f32")]
    pub gamma_gdn: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keystone_slice_summary: Option<KeystoneSliceSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lightning_5m_summary: Option<Lightning5MMountSummary>,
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
    /// Whether a text that is stored behind the very text in front of this file would be read alone, at this moment. False too
    /// if joined files stood in front, or nothing.
    #[serde(default)]
    pub front_kept: bool,
    /// The same for a text that is stored behind this file, with all that stood in front of it.
    #[serde(default)]
    pub end_kept: bool,
    pub vram_bytes: u64,
    pub ram_bytes: u64,
    pub disk_bytes: u64,
    pub state_slot_id: Option<u32>,
    /// Where its state lies: beside the text of a brick on the card it can be in host memory, and it comes back by itself when a
    /// joining reads it. `null`: it was thrown away. A server without this field leaves every state where the brick is.
    #[serde(default)]
    pub state_tier: Option<BrickTier>,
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
    /// Pages that can be had: free ones, those on their way back, and all that gives way when room is needed: what
    /// nobody holds, states included, joined copies that nobody reads, and unpromised places of running requests.
    /// Left out is the text in front of a stored file where the card was too full to separate the two
    /// (`flare_kvlink_held_front_pages`).
    #[serde(default)]
    pub room_pages: usize,
    /// The same number under its older name. A server that does not send `room_pages` leaves out the joined copies,
    /// the pages on their way and the unpromised places.
    #[serde(default)]
    pub obtainable_pages: usize,
    pub prefix_cached_pages: usize,
    pub snapshot_backing_pages: usize,
    pub kvlink_brick_pages: usize,
    pub kvlink_brick_count: usize,
    /// Bricks on the card whose states lie in host memory. A server that does not send this keeps every state with its brick.
    #[serde(default)]
    pub states_in_host_memory: usize,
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
    /// One entry for each brick of the request: `ok` (moved), `skipped` (was not on the card), `refused` (no room, or the
    /// daily limit of the disk) or `error`. One that was refused is still on the card.
    pub results: Vec<KvOffloadBrickResult>,
    pub tbw_24h_bytes: u64,
    pub tbw_24h_cap_bytes: u64,
    /// Bricks that the request did not name and that had to leave host memory for it.
    #[serde(default)]
    pub displaced: Vec<KvDisplacedBrick>,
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
    /// One entry for each brick of the request, also when the request as a whole ends with an error.
    #[serde(default)]
    pub results: Vec<KvReloadBrickResult>,
}

/// Per-brick status entry inside [`KvReloadResponse`].
#[cfg(any(feature = "server", feature = "runtime-core"))]
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct KvReloadBrickResult {
    pub brick_id: String,
    /// `ok` (brought back), `skipped` (was on the card already), `unknown` (not stored), `refused` or `error`.
    pub status: String,
    /// Where it lies now. None: the server does not know it.
    pub tier: Option<BrickTier>,
    pub reason: Option<String>,
}

/// How a brick that could not be moved is reported: `refused` if room was short or the daily limit of the disk is reached,
/// so that it can go later, and `error` for everything else, a full disk too.
#[cfg(any(feature = "server", feature = "runtime-core"))]
pub fn move_failure_status(err: &Error) -> String {
    use AdmissionError::{Capacity, InsufficientStorage, TooManyRequests};
    let later = matches!(err, Error::Admission(Capacity(_) | InsufficientStorage(_) | TooManyRequests(_)));
    if later { "refused" } else { "error" }.to_owned()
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
    fn moved_out_bricks_stay_under_the_nearest_limit() {
        let gib = 1u64 << 30;
        let room = |available, limit| ram_offload_room_bytes(available, limit, 14 * gib);
        assert_eq!(room(50 * gib, 50 * gib), 36 * gib); // no limit: the reserve of the computer
        assert_eq!(room(50 * gib, 5 * gib), 3 * gib); // a limit of this process is nearer
        assert_eq!(room(50 * gib, gib), 0);
        assert_eq!(room(10 * gib, 50 * gib), 0);
    }

    #[test]
    fn a_refused_move_to_host_memory_names_the_nearer_limit() {
        let gib = 1u64 << 30;
        let room = |available, process_room, process_limit| RamOffloadRoom {
            available: available * gib,
            reserve: 14 * gib,
            process_room: process_room * gib,
            process_limit,
        };
        // 36 GiB are available, but this process may take 8 and has taken 6.
        let limited = room(36, 2, 8 * gib);
        assert_eq!(limited.bytes(), 0);
        assert_eq!(
            limited.refusal(120 << 20).to_string(),
            "ram offload rejected: no room for 120 MiB: the memory limit of this process (8192 MiB) \
             leaves 2048 MiB, and 2048 MiB of them stay free for the server's own work"
        );
        // No reserve and no limit of its own: what the server needs for its work still stays.
        let unreserved = RamOffloadRoom { reserve: 0, ..room(2, 2, u64::MAX) };
        assert_eq!(
            unreserved.refusal(120 << 20).to_string(),
            "ram offload rejected: no room for 120 MiB: the computer has 2048 MiB, \
             and 2048 MiB of them stay free for the server's own work"
        );
        // No limit of its own: the reserve of the computer.
        let full = room(14, 14, u64::MAX);
        assert_eq!(full.bytes(), 0);
        assert_eq!(
            full.refusal(120 << 20).to_string(),
            "ram offload rejected: no room for 120 MiB: the computer has 14336 MiB of host memory available, \
             and 14336 MiB of them stay free (--kvlink-ram-reserve)"
        );
        let refusal = full.refusal(1);
        assert!(matches!(refusal, Error::Admission(AdmissionError::InsufficientStorage(_))));
    }

    /// Memory of a pretended card. An ordered piece is in its place only once somebody has waited for it, as late as the
    /// real card may bring it.
    struct Card {
        bytes: Vec<u8>,
        ordered: Vec<(usize, Vec<(u64, usize)>)>,
        /// The order or the wait with this number fails.
        fails: Option<(bool, usize)>,
        calls: [usize; 2],
    }

    impl Card {
        fn new(bytes: usize) -> Self {
            let bytes = (0..bytes).map(|i| (i.wrapping_mul(0x9E37_79B9) >> 11) as u8).collect();
            Self { bytes, ordered: Vec::new(), fails: None, calls: [0; 2] }
        }

        fn call(&mut self, wait: bool) -> Result<()> {
            self.calls[usize::from(wait)] += 1;
            if self.fails == Some((wait, self.calls[usize::from(wait)])) { Err("the card fails".into()) } else { Ok(()) }
        }

        fn bring_out(&mut self, buffer: &mut [u8], helpers: usize, ranges: &[(u64, usize)]) -> Result<Vec<u8>> {
            let mut out = vec![MaybeUninit::new(0xEE); ranges.iter().map(|range| range.1).sum()];
            let (places, base) = (buffer.len() / OUT_PIECE_BYTES, buffer.as_mut_ptr() as usize);
            let card = std::cell::RefCell::new(self);
            let order = |place: usize, from: &[(u64, usize)]| {
                card.borrow_mut().call(false)?;
                // What lay there before is gone from now on.
                unsafe { std::ptr::write_bytes((base + place * OUT_PIECE_BYTES) as *mut u8, 0xAA, OUT_PIECE_BYTES) };
                card.borrow_mut().ordered.push((place, from.to_vec()));
                Ok(())
            };
            let wait = |place: usize| {
                let mut card = card.borrow_mut();
                card.call(true)?;
                let (first, from) = card.ordered.remove(0);
                assert_eq!(first, place, "waited for in the order in which they were ordered");
                let mut to = base + place * OUT_PIECE_BYTES;
                for (address, bytes) in from {
                    let part = &card.bytes[address as usize..][..bytes];
                    unsafe { std::ptr::copy_nonoverlapping(part.as_ptr(), to as *mut u8, bytes) };
                    to += bytes;
                }
                Ok(())
            };
            let pieces = out_pieces(&mut out, ranges.iter().copied());
            unsafe { bring_out(base, places, helpers, pieces, order, wait)? };
            Ok(out.into_iter().map(|byte| unsafe { byte.assume_init() }).collect())
        }
    }

    /// Pages of two sizes all over the card, and a state of more than five pieces.
    fn ranges_of_a_file() -> Vec<(u64, usize)> {
        let pages = |start: u64, unit: usize| (0..300u64).map(move |i| (start + (i * 7 % 300) * unit as u64, unit));
        pages(5, 32768).chain(pages(10_000_000, 4096)).chain([(12_000_001, 5 * OUT_PIECE_BYTES + 777)]).collect()
    }

    #[test]
    fn a_file_leaves_the_card_whole_whoever_helps() {
        let mut card = Card::new(40 << 20);
        let ranges = ranges_of_a_file();
        let whole: Vec<u8> =
            ranges.iter().flat_map(|&(address, bytes)| card.bytes[address as usize..][..bytes].to_vec()).collect();
        for places in [1, 3, OUT_PLACES] {
            let mut buffer = vec![0u8; places * OUT_PIECE_BYTES];
            for helpers in [0, 1, 7] {
                let out = card.bring_out(&mut buffer, helpers, &ranges).unwrap();
                assert!(out == whole, "{places} places, {helpers} helpers");
                assert!(card.ordered.is_empty());
            }
        }
        assert!(card.bring_out(&mut [], 3, &[]).unwrap().is_empty());
    }

    #[test]
    #[cfg(all(target_os = "linux", target_env = "gnu", target_pointer_width = "64"))]
    fn the_memory_of_a_small_file_goes_back_to_the_system() {
        // In a process of its own: other tests can leave so much room on the heap that no mapping is needed.
        if std::env::var_os("KVLINK_ALONE").is_none() {
            let name = "kvlink::tests::the_memory_of_a_small_file_goes_back_to_the_system";
            let run = std::process::Command::new(std::env::current_exe().unwrap())
                .args([name, "--exact", "--test-threads=1"])
                .env("KVLINK_ALONE", "1")
                .output()
                .unwrap();
            let said = String::from_utf8_lossy(&run.stdout);
            assert!(run.status.success() && said.contains("1 passed"), "{said}");
            return;
        }
        // The lowest bits of the word in front of what malloc gives: 2 means a mapping of its own.
        let own_mapping = |memory: &Vec<u8>| unsafe { *memory.as_ptr().cast::<usize>().sub(1) & 2 != 0 };
        // The first large piece that is given back raises the limit up to which malloc uses the heap.
        drop(std::hint::black_box(Vec::<u8>::with_capacity(31 << 20)));
        for bytes in [1, 8 << 20, 32 << 20, 120 << 20] {
            let memory = std::hint::black_box(host_memory_for(bytes));
            assert!(memory.capacity() >= bytes && own_mapping(&memory), "{bytes} bytes");
        }
        assert_eq!(host_memory_for(0).capacity(), 0);
    }

    #[test]
    fn a_fault_of_the_card_in_the_middle_of_a_file_is_told_and_nobody_waits_for_ever() {
        let ranges = ranges_of_a_file();
        let mut buffer = vec![0u8; 3 * OUT_PIECE_BYTES];
        for helpers in [0, 4] {
            for fails in [(false, 1), (false, 5), (true, 1), (true, 4)] {
                let mut card = Card { fails: Some(fails), ..Card::new(40 << 20) };
                let err = card.bring_out(&mut buffer, helpers, &ranges).unwrap_err();
                assert_eq!(err.to_string(), "the card fails");
            }
        }
    }

    #[test]
    fn pieces_hold_no_more_than_one_order_may_and_miss_nothing() {
        let sizes = |ranges: &[(u64, usize)]| {
            let mut to = vec![MaybeUninit::uninit(); ranges.iter().map(|range| range.1).sum()];
            let pieces = out_pieces(&mut to, ranges.iter().copied());
            for piece in &pieces {
                assert_eq!(piece.to.len(), piece.from.iter().map(|range| range.1).sum::<usize>());
            }
            pieces.iter().map(|piece| (piece.to.len(), piece.from.len())).collect::<Vec<_>>()
        };
        // Pages behind each other become one range.
        assert_eq!(sizes(&[(0, 4096), (4096, 4096), (12288, 4096)]), [(12288, 2)]);
        // One range over several pieces, the rest shares its piece with the next one.
        assert_eq!(sizes(&[(0, 2 * OUT_PIECE_BYTES + 5), (1 << 40, 9)]), [(OUT_PIECE_BYTES, 1), (OUT_PIECE_BYTES, 1), (14, 2)]);
        // Many small ranges: the number is the limit.
        let small: Vec<_> = (0..BATCH_ENTRIES as u64 + 3).map(|i| (i * 100, 10)).collect();
        assert_eq!(sizes(&small), [(BATCH_ENTRIES * 10, BATCH_ENTRIES), (30, 3)]);
        assert!(sizes(&[]).is_empty());
    }

    /// A copy of each file before its transfer took four fifths of the way back to the card.
    #[test]
    fn a_file_in_host_memory_is_lent_and_not_copied() {
        let mut bricks = BrickRegistry::new();
        let payload = OffloadedBrickPayload {
            plane_unit_bytes: vec![96],
            pages_blob: vec![7; 96],
            state_row_blob: vec![8; 32].into(),
            row_unit_bytes: 32,
            state_stripped: false,
        };
        let lies_at = (payload.pages_blob.as_ptr(), payload.state_row_blob.as_ptr());
        bricks.set_ram_payload("file".into(), payload);
        let lent = bricks.get_ram_payload("file").cloned().unwrap();
        assert_eq!((lent.pages_blob.as_ptr(), lent.state_row_blob.as_ptr()), lies_at);
        // Whoever has it keeps it whole, also when the registry gives it up.
        bricks.remove("file");
        assert_eq!((&lent.pages_blob[..], &lent.state_row_blob[..]), (&[7; 96][..], &[8; 32][..]));
    }

    #[test]
    fn a_file_on_the_disk_is_read_whole_or_refused() {
        let dir = std::env::temp_dir().join(format!("flare-kvb2-whole-{}", std::process::id()));
        let record = BrickRecord::new(
            "file", vec![PageId(1)], StateSlotId(0), None, 0, 64, vec![1; 64], CoreParameters::new(),
        );
        let payload = OffloadedBrickPayload {
            plane_unit_bytes: vec![5000],
            pages_blob: (0..5000u32).map(|i| i as u8).collect(),
            state_row_blob: Arc::new((0..777u32).map(|i| (i * 3) as u8).collect()),
            row_unit_bytes: 777,
            state_stripped: false,
        };
        let (path, written) = write_kvb2_offload_atomic(&dir, &record, &payload).unwrap();
        let whole = std::fs::read(&path).unwrap();
        assert_eq!(whole, encode_kvb2_offload_file(&record, &payload).unwrap());
        assert_eq!(written.bytes, whole.len() as u64);
        assert_eq!(read_kvb2_offload_file(&path).unwrap().1, payload);
        let pages_at = whole.len() - 777 - 8 - 5000 - 8;
        let refused = |bytes: &[u8]| {
            std::fs::write(&path, bytes).unwrap();
            read_kvb2_offload_file(&path).unwrap_err().to_string()
        };
        for end in [0, 7, 15, 16, pages_at - 1, pages_at + 7, pages_at + 8, whole.len() - 778, whole.len() - 1] {
            assert!(refused(&whole[..end]).contains("truncated"), "{end}");
        }
        assert!(refused(&[&whole[..], &[0]].concat()).contains("trailing"));
        // A length that cannot be true asks for no memory.
        for length in [5001 + 8 + 777, u64::MAX] {
            let mut wrong = whole.clone();
            wrong[pages_at..pages_at + 8].copy_from_slice(&length.to_le_bytes());
            assert!(refused(&wrong).contains("truncated"));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// What a full disk had cut off stayed on it, with the text in it. This test starts itself again with a limit for the
    /// size of a file, which ends the writing in the same place.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_file_that_cannot_be_written_whole_leaves_nothing_on_the_disk() {
        const LIMITED: &str = "FLARE_TEST_FILES_ARE_LIMITED";
        const NAME: &str = "kvlink::tests::a_file_that_cannot_be_written_whole_leaves_nothing_on_the_disk";
        if std::env::var_os(LIMITED).is_none() {
            let ran = std::process::Command::new("sh")
                .args(["-c", "trap '' XFSZ; ulimit -f 8; exec \"$@\"", "sh"])
                .arg(std::env::current_exe().unwrap())
                .args(["--exact", NAME, "--nocapture"])
                .env(LIMITED, "1")
                .output()
                .unwrap();
            let said = String::from_utf8_lossy(&ran.stdout);
            assert!(ran.status.success() && said.contains("1 passed"), "{said}{}", String::from_utf8_lossy(&ran.stderr));
            return;
        }
        let dir = std::env::temp_dir().join(format!("flare-kvb2-cut-{}", std::process::id()));
        let record = BrickRecord::new(
            "file", vec![PageId(1)], StateSlotId(0), None, 0, 64, vec![1; 64], CoreParameters::new(),
        );
        let of = |bytes: usize| OffloadedBrickPayload {
            plane_unit_bytes: vec![bytes as u64],
            pages_blob: vec![7; bytes],
            state_row_blob: vec![8; 32].into(),
            row_unit_bytes: 32,
            state_stripped: false,
        };
        let (path, _) = write_kvb2_offload_atomic(&dir, &record, &of(64)).unwrap();
        let error = write_kvb2_offload_atomic(&dir, &record, &of(64 << 10)).unwrap_err();
        assert!(error.to_string().contains("failed to write"), "{error}");
        // The one that was written before is still there and whole.
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        assert_eq!(read_kvb2_offload_file(&path).unwrap().1, of(64));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Some systems take `Work` and `work` for the same folder. A move from one to the other wrote the copy anew and deleted
    /// it as the old one. A link stands for such a system here.
    #[cfg(unix)]
    #[test]
    fn one_folder_under_two_names_keeps_the_new_copy() {
        let dir = std::env::temp_dir().join(format!("flare-kvb2-two-names-{}", std::process::id()));
        let (real, other) = (dir.join("Work"), dir.join("work"));
        std::fs::create_dir_all(&real).unwrap();
        std::os::unix::fs::symlink(&real, &other).unwrap();
        let mut record = BrickRecord::new(
            "file", vec![PageId(1)], StateSlotId(0), None, 0, 64, vec![1; 64], CoreParameters::new(),
        );
        let payload = OffloadedBrickPayload {
            plane_unit_bytes: vec![96],
            pages_blob: vec![7; 96],
            state_row_blob: vec![8; 32].into(),
            row_unit_bytes: 32,
            state_stripped: false,
        };
        record.tier = BrickTier::Nvme;
        record.nvme_owned = true;
        let mut bricks = BrickRegistry::new();
        for (folder, seconds) in [(&real, 1), (&other, 2)] {
            let (path, _) = write_kvb2_offload_atomic(folder, &record, &payload).unwrap();
            let file = std::fs::File::options().write(true).open(&path).unwrap();
            file.set_modified(std::time::UNIX_EPOCH + Duration::from_secs(seconds)).unwrap();
            record.nvme_written = OwnCopy::of(file.metadata());
            record.nvme_path = Some(path);
            bricks.register(record.clone()).unwrap();
        }
        assert_eq!(load_offloaded_brick_from_disk(bricks.get("file").unwrap()).unwrap(), payload);
        evict_bricks_with_disk_policy(&mut bricks, &[], None, true, true);
        assert_eq!(std::fs::read_dir(&real).unwrap().count(), 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_brick_takes_no_more_host_memory_than_there_is_room() {
        let (gib, need) = (1u64 << 30, 96u64); // a payload of 96 bytes, as below
        // Every limit alone: the computer's reserve, the limit of the process, and no reserve at all.
        for (reserve, process_room) in [(14 * gib, u64::MAX), (0, 3 * gib), (0, 2 * gib), (0, 0), (14 * gib, 0)] {
            for available in [0, reserve, reserve + need - 1, reserve + need, 36 * gib] {
                let room = RamOffloadRoom { available, reserve, process_room, process_limit: 8 * gib };
                let usable = room.bytes();
                for bytes in [1, need, usable, usable + 1] {
                    if bytes > 0 {
                        assert_eq!(room.missing_bytes(bytes) == 0, bytes <= usable, "{room:?} {bytes}");
                    }
                }
            }
        }
        let brick = |id: &str, page: u32| {
            let payload = OffloadedBrickPayload {
                plane_unit_bytes: vec![need],
                pages_blob: vec![7; need as usize],
                state_row_blob: Default::default(),
                row_unit_bytes: 0,
                state_stripped: true,
            };
            assert_eq!(payload.byte_len(), need);
            let mut brick = BrickRecord::new(
                id, vec![PageId(page)], StateSlotId(0), None, 0, 64, vec![1; 64], CoreParameters::new(),
            );
            (brick.tier, brick.ram_bytes) = (BrickTier::Ram, need);
            (brick, payload)
        };
        // `usable` bytes are left above a reserve of zero, by the limit of the process.
        let room = |usable: u64| RamOffloadRoom {
            available: 36 * gib,
            reserve: 0,
            process_room: CGROUP_SPARE_BYTES + usable,
            process_limit: 8 * gib,
        };
        fn refused<T>(result: Result<T>) -> bool {
            matches!(result, Err(Error::Admission(AdmissionError::InsufficientStorage(_))))
        }
        // Nothing to throw out: exactly what fits is taken, one byte more is not.
        let (mut empty, mut clock) = (BrickRegistry::new(), 0.0);
        assert!(make_ram_room(&mut empty, &mut clock, "new", need, &room(need), &[]).is_ok());
        assert!(refused(make_ram_room(&mut empty, &mut clock, "new", need + 1, &room(need), &[])));
        assert!(refused(make_ram_room(&mut empty, &mut clock, "new", need, &room(0), &[])));
        // Two others lie there. One leaves if that is enough; if both are not enough, both stay.
        let mut two = BrickRegistry::new();
        for (id, page) in [("a", 1), ("b", 2)] {
            let (record, payload) = brick(id, page);
            two.register(record).unwrap();
            two.set_ram_payload(id.into(), payload);
        }
        assert!(refused(make_ram_room(&mut two, &mut clock, "new", 2 * need + 1, &room(0), &[])));
        assert_eq!(two.len(), 2);
        // One that the same request has named stays, and so the other leaves; if both are named, nothing has room.
        let named = ["a".to_owned(), "b".to_owned()];
        assert!(refused(make_ram_room(&mut two, &mut clock, "new", need, &room(0), &named)));
        assert_eq!(two.len(), 2);
        let gone = make_ram_room(&mut two, &mut clock, "new", need, &room(0), &named[..1]).unwrap();
        assert_eq!(gone, [KvDisplacedBrick { brick_id: "b".into(), deleted: true }]);
        assert_eq!((two.len(), two.get_ram_payload("a").is_some()), (1, true));
        assert!(make_ram_room(&mut two, &mut clock, "new", need, &room(need), &[]).is_ok());
        assert_eq!(two.len(), 1);
        // The other way in, `/v1/kv/register_kvb3`, reckons the same.
        let (mut record, payload) = brick("file", 3);
        record.tier = BrickTier::Vram;
        let file = std::env::temp_dir().join(format!("flare-ram-room-{}.kvb3", std::process::id()));
        let bytes = encode_flare_kvb3(&record, &payload, &[], [1; 16], [2; 16], [3; 16]).unwrap();
        std::fs::write(&file, bytes).unwrap();
        let request: KvRegisterKvb3Request = serde_json::from_value(serde_json::json!({
            "brick_id": "file", "path": file, "state_stripped": true, "snapshot_slots": 0
        }))
        .unwrap();
        let register = |usable| {
            register_kvb3_into_registry(
                &mut BrickRegistry::new(), &mut 0.0, None, &request, CoreParameters::new(), &room(usable),
            )
            .map(|_| ())
        };
        assert!(refused(register(0)));
        assert!(refused(register(need - 1)));
        register(need).unwrap();
        // One that cannot be entered takes nobody's place.
        two.set_page_tokens(128);
        let refusal = register_kvb3_into_registry(&mut two, &mut 0.0, None, &request, CoreParameters::new(), &room(0));
        assert!(refusal.unwrap_err().to_string().contains("page_tokens"));
        assert!(two.get("a").is_some() && two.get_ram_payload("a").is_some());
        two.set_page_tokens(64);
        // It takes the place of another one, and says of which.
        let (said, _) = register_kvb3_into_registry(
            &mut two, &mut 0.0, None, &request, CoreParameters::new(), &room(0),
        )
        .unwrap();
        assert_eq!(said.displaced, [KvDisplacedBrick { brick_id: "a".into(), deleted: true }]);
        std::fs::remove_file(file).unwrap();
    }

    /// Whoever reads `refused` makes room and asks again. That does not help with a file from another model.
    #[test]
    fn only_what_can_go_later_is_called_refused() {
        use AdmissionError::*;
        for later in [Capacity, InsufficientStorage, TooManyRequests] {
            assert_eq!(move_failure_status(&Error::admission(later, "")), "refused");
        }
        for never in [Conflict, Invalid, Forbidden, Unavailable] {
            assert_eq!(move_failure_status(&Error::admission(never, "")), "error");
        }
        assert_eq!(move_failure_status(&"the file is broken".into()), "error");
    }

    #[test]
    fn the_ram_reserve_fits_the_computer_as_in_kvdeck() {
        let gib = 1u64 << 30;
        // (MemTotal in kB, `host_memory.ram_floor_gib()` of KVDeck for it, in tenths of a GiB)
        for (total_kb, tenths) in [
            (7_900_000u64, 12u64),
            (16_300_000, 25),
            (32_700_000, 50),
            (49_200_000, 75),
            (65_600_000, 100),
            (96_000_000, 140),
            (131_800_000, 140),
        ] {
            let reserve = default_ram_reserve_bytes(Some(total_kb * 1024));
            assert_eq!((reserve as f64 / gib as f64 * 10.0).round() as u64, tenths);
        }
        assert_eq!(default_ram_reserve_bytes(None), 14 * gib);
        // 32 GB with half of it free: a stored file finds room. With 14 GiB for everybody it found 1.
        let reserve = default_ram_reserve_bytes(Some(32_700_000 * 1024));
        assert_eq!(ram_offload_room_bytes(15 * gib, u64::MAX, reserve), 10 * gib);
    }

    #[test]
    fn a_request_names_only_folders_below_the_base() {
        let base = Path::new("/home/test/.cache/flare/kvlink-bricks");
        let dir = |requested| nvme_offload_dir_for_request(base, requested);
        assert_eq!(dir(None).unwrap(), base);
        assert_eq!(dir(Some("/home/test/.cache/flare/kvlink-bricks/")).unwrap(), base);
        assert_eq!(
            dir(Some("/home/test/.cache/flare/kvlink-bricks/./project")).unwrap(),
            base.join("project")
        );
        for outside in [
            "",
            "/",
            "project",
            "/home/test/.cache/flare",
            "/home/test/.cache/flare/kvlink-bricks2",
            "/home/test/.cache/flare/kvlink-bricks/../../../.ssh",
            "/etc",
        ] {
            let error = dir(Some(outside)).unwrap_err();
            assert!(matches!(error, Error::Admission(AdmissionError::Invalid(_))), "{outside}");
        }
        // The option itself takes any folder of the person, but not a whole file system.
        assert!(validate_nvme_offload_dir("/srv/bricks").is_ok());
        assert!(validate_nvme_offload_dir("/").is_err());
    }

    #[cfg(unix)]
    #[test]
    fn no_link_below_the_base_leads_out_of_it() {
        let temp = tempfile::tempdir().unwrap();
        let (base, outside) = (temp.path().join("base"), temp.path().join("outside"));
        let real = create_nvme_offload_dir(&base, &base.join("a/b")).unwrap();
        assert_eq!(real, std::fs::canonicalize(&base).unwrap().join("a/b"));
        assert!(real.is_dir());
        create_nvme_offload_dir(&base, &base.join("a/b")).unwrap(); // again

        std::fs::create_dir(&outside).unwrap();
        std::os::unix::fs::symlink(&outside, base.join("out")).unwrap();
        std::os::unix::fs::symlink(temp.path().join("nowhere"), base.join("a/dangling")).unwrap();
        for dir in ["out", "out/new", "a/dangling", "a/dangling/new"] {
            let error = create_nvme_offload_dir(&base, &base.join(dir)).unwrap_err();
            assert!(matches!(error, Error::Admission(AdmissionError::Invalid(_))), "{dir}");
        }
        assert_eq!(std::fs::read_dir(&outside).unwrap().count(), 0);
        assert!(!temp.path().join("nowhere").exists());

        // The person may move the base to another disk and leave a link in its place.
        let linked = temp.path().join("linked");
        std::os::unix::fs::symlink(&outside, &linked).unwrap();
        let moved = create_nvme_offload_dir(&linked, &linked.join("project")).unwrap();
        assert_eq!(moved, std::fs::canonicalize(&outside).unwrap().join("project"));
    }

    // The only test that sets the cap, which is one for the process.
    #[test]
    fn the_daily_write_cap_follows_the_option_without_a_prefix_store() {
        assert_eq!(nvme_tbw_24h_cap_bytes(None), DEFAULT_NVME_TBW_24H_CAP_BYTES);
        set_nvme_tbw_24h_cap_bytes(Some(100 << 30));
        assert_eq!(nvme_tbw_24h_cap_bytes(None), 100 << 30);
        assert_eq!(nvme_tbw_24h_cap_bytes(Some(5)), 5);
        set_nvme_tbw_24h_cap_bytes(None);
    }

    #[test]
    fn a_chosen_number_of_threads_is_kept() {
        assert_eq!(compute_threads_from(None, 4), 4);
        assert_eq!(compute_threads_from(None, 128), 8);
        assert_eq!(compute_threads_from(Some("32"), 128), 32);
        assert_eq!(compute_threads_from(Some("0"), 4), 4);
        assert_eq!(compute_threads_from(Some("many"), 4), 4);
    }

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
            b"kvb2_batch_stitch_local_rings".as_slice(),
            b"kvb2_batch_gdn_ortho_gram".as_slice(),
            b"kvb2_batch_gdn_ortho_solve".as_slice(),
            b"kvb2_batch_gdn_ortho_apply".as_slice(),
            b"keystone_flash_3way_autoboost_kernel".as_slice(),
            b"keystone_flash_3way_autoboost_bf16_kernel".as_slice(),
            b"lightning_fp8_nope_stage1_scan".as_slice(),
            b"lightning_virtual_mrope_scatter".as_slice(),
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

    fn test_l2_norm(xs: &[f32]) -> f64 {
        xs.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt()
    }

    fn test_dot(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum()
    }

    fn test_max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn make_ortho_test_brick(
        id: &str,
        orig_pos_offset: u64,
        slot: u32,
        stripped: bool,
    ) -> BrickRecord {
        let mut rec = BrickRecord::new(
            id,
            vec![PageId(slot)],
            StateSlotId(slot),
            None,
            orig_pos_offset,
            64,
            vec![1; 64],
            CoreParameters::default(),
        );
        if stripped {
            rec = rec.with_state(BrickState::Stripped);
        }
        rec
    }

    #[test]
    fn compose_mode_parse_all_five_modes_and_ids() {
        let m0 = ComposeMode::parse("naive_zero", None).unwrap();
        let m1 = ComposeMode::parse("naive_last", None).unwrap();
        let m2 = ComposeMode::parse("decay_blend", Some(0.65)).unwrap();
        let m3 = ComposeMode::parse("jepa_gdn_ortho_norm", None).unwrap();
        let m4 = ComposeMode::parse("jepa_gdn_ortho_sym_norm", Some(0.65)).unwrap();

        assert_eq!(m0, ComposeMode::NaiveZero);
        assert_eq!(m1, ComposeMode::NaiveLast);
        assert_eq!(m2, ComposeMode::DecayBlend { gamma: 0.65 });
        assert_eq!(m3, ComposeMode::JepaGdnOrthoNorm);
        assert_eq!(m4, ComposeMode::JepaGdnOrthoSymNorm);

        assert_eq!(m0.mode_id(), 0);
        assert_eq!(m1.mode_id(), 1);
        assert_eq!(m2.mode_id(), 2);
        assert_eq!(m3.mode_id(), 3);
        assert_eq!(m4.mode_id(), 4);

        assert!(!m2.is_jepa_gdn_ortho());
        assert!(m3.is_jepa_gdn_ortho());
        assert!(!m3.is_jepa_gdn_ortho_sym());
        assert!(m4.is_jepa_gdn_ortho());
        assert!(m4.is_jepa_gdn_ortho_sym());

        assert!(ComposeMode::parse("unknown_mode", None).is_err());

        // Distinct H_bus hashes across all 5 modes.
        let bricks = vec![
            make_ortho_test_brick("b0", 0, 0, false),
            make_ortho_test_brick("f1", 64, 1, false),
            make_ortho_test_brick("f2", 64, 2, false),
        ];
        let params = CoreParameters::default();
        let hashes = [m0, m1, m2, m3, m4].map(|m| compute_manifest_bus_hash(&bricks, m, &params));
        for i in 0..hashes.len() {
            for j in (i + 1)..hashes.len() {
                assert_ne!(hashes[i], hashes[j], "mode {i} and mode {j} collided in H_bus");
            }
        }
    }

    #[test]
    fn jepa_gdn_ortho_k1_identity_and_duplicate_zero_double_counting() {
        let heads = 4usize;
        let head_dim = 32usize;
        let total = heads * head_dim;

        let warm: Vec<f32> = (0..total).map(|i| ((i as f32) * 0.13).sin() * 0.7).collect();
        let s1: Vec<f32> = (0..total)
            .map(|i| warm[i] + ((i as f32) * 0.37 + 0.5).cos() * 1.3)
            .collect();

        for symmetric in [false, true] {
            for warm_opt in [None, Some(warm.as_slice())] {
                // 1. K = 1 exact identity.
                let mut dst_k1 = vec![0.0f32; total];
                compose_gdn_ortho_heads(&mut dst_k1, &[s1.as_slice()], warm_opt, head_dim, symmetric)
                    .unwrap();
                assert!(
                    test_max_abs_diff(&dst_k1, &s1) < 1e-6,
                    "K=1 identity failed (sym={symmetric}, warm={})",
                    warm_opt.is_some()
                );

                // 2. Duplicate bricks [s1, s1, s1, s1] -> exact s1 (zero double-counting).
                let mut dst_dup = vec![0.0f32; total];
                compose_gdn_ortho_heads(
                    &mut dst_dup,
                    &[s1.as_slice(), s1.as_slice(), s1.as_slice(), s1.as_slice()],
                    warm_opt,
                    head_dim,
                    symmetric,
                )
                .unwrap();
                assert!(
                    test_max_abs_diff(&dst_dup, &s1) < 1e-5,
                    "duplicate-brick zero double-counting failed (sym={symmetric}, warm={}, max_diff={})",
                    warm_opt.is_some(),
                    test_max_abs_diff(&dst_dup, &s1)
                );
            }
        }
    }

    #[test]
    fn jepa_gdn_ortho_k8_equal_brick1_retention_and_exact_norm_matching() {
        let heads = 4usize;
        let head_dim = 64usize;
        let total = heads * head_dim;
        let k = 8usize;

        let warm: Vec<f32> = (0..total).map(|i| ((i as f32) * 0.09).sin() * 0.5).collect();
        // Construct K=8 mutually orthogonal equal-norm deltas per head (non-overlapping 8-element blocks).
        let mut bricks: Vec<Vec<f32>> = Vec::with_capacity(k);
        let mut deltas: Vec<Vec<f32>> = Vec::with_capacity(k);
        for b in 0..k {
            let mut s = warm.clone();
            let mut d = vec![0.0f32; total];
            for h in 0..heads {
                let scale = 1.0 + 0.5 * (h as f32);
                let block_start = h * head_dim + b * 8;
                for j in 0..8 {
                    let v = scale * (if (j + b) % 2 == 0 { 1.0 } else { -1.0 });
                    d[block_start + j] = v;
                    s[block_start + j] += v;
                }
            }
            bricks.push(s);
            deltas.push(d);
        }
        let brick_slices: Vec<&[f32]> = bricks.iter().map(|v| v.as_slice()).collect();

        for symmetric in [false, true] {
            let mut dst = vec![0.0f32; total];
            compose_gdn_ortho_heads(&mut dst, &brick_slices, Some(&warm), head_dim, symmetric)
                .unwrap();

            for h in 0..heads {
                let lo = h * head_dim;
                let hi = lo + head_dim;
                let delta_comp: Vec<f32> = (lo..hi).map(|i| dst[i] - warm[i]).collect();

                // Per-head Frobenius norm ratio normR == ||delta_comp|| / mean_i ||delta_i|| ≈ 1.0.
                let mean_norm: f64 = deltas
                    .iter()
                    .map(|d| test_l2_norm(&d[lo..hi]))
                    .sum::<f64>()
                    / (k as f64);
                let comp_norm = test_l2_norm(&delta_comp);
                let norm_r = comp_norm / mean_norm;
                assert!(
                    (norm_r - 1.0).abs() < 1e-5,
                    "sym={symmetric} head={h}: expected normR ≈ 1.0, got {norm_r}"
                );

                // Equal Brick-1..Brick-8 retention: every brick has cosine == 1 / sqrt(8).
                let expected_cos = 1.0 / (k as f64).sqrt();
                let mut cosines = Vec::with_capacity(k);
                for b in 0..k {
                    let db = &deltas[b][lo..hi];
                    let cos = test_dot(&delta_comp, db) / (comp_norm * test_l2_norm(db));
                    assert!(
                        (cos - expected_cos).abs() < 1e-5,
                        "sym={symmetric} head={h} brick={b}: cos={cos}, expected {expected_cos}"
                    );
                    cosines.push(cos);
                }
                assert!(
                    (cosines[0] - cosines[k - 1]).abs() < 1e-6,
                    "Brick-1 retention ({}) != Brick-8 retention ({})",
                    cosines[0],
                    cosines[k - 1]
                );
            }
        }
    }

    #[test]
    fn jepa_gdn_ortho_sym_norm_is_order_permutation_invariant() {
        let heads = 4usize;
        let head_dim = 48usize;
        let total = heads * head_dim;
        let k = 8usize;

        // Deterministic correlated non-orthogonal multi-head bricks with varying norms.
        let warm: Vec<f32> = (0..total).map(|i| ((i as f32) * 0.17).cos() * 0.6).collect();
        let common: Vec<f32> = (0..total).map(|i| ((i as f32) * 0.23 + 0.3).sin()).collect();
        let mut bricks: Vec<Vec<f32>> = Vec::with_capacity(k);
        for b in 0..k {
            let amp = 0.7 + 0.19 * (b as f32);
            let s: Vec<f32> = (0..total)
                .map(|i| {
                    let phase = ((i * (b + 3) + b * 17) as f32) * 0.11;
                    warm[i] + amp * (0.45 * common[i] + phase.sin() + 0.3 * (phase * 1.7).cos())
                })
                .collect();
            bricks.push(s);
        }

        let perms: [&[usize]; 5] = [
            &[0, 1, 2, 3, 4, 5, 6, 7],
            &[7, 6, 5, 4, 3, 2, 1, 0],
            &[3, 0, 7, 2, 5, 1, 6, 4],
            &[5, 2, 0, 6, 1, 7, 4, 3],
            &[1, 4, 7, 0, 3, 6, 2, 5],
        ];

        for warm_opt in [None, Some(warm.as_slice())] {
            let ref_slices: Vec<&[f32]> = perms[0].iter().map(|&idx| bricks[idx].as_slice()).collect();
            let mut ref_out = vec![0.0f32; total];
            compose_gdn_ortho_heads(&mut ref_out, &ref_slices, warm_opt, head_dim, true).unwrap();

            for &perm in &perms[1..] {
                let perm_slices: Vec<&[f32]> = perm.iter().map(|&idx| bricks[idx].as_slice()).collect();
                let mut out = vec![0.0f32; total];
                compose_gdn_ortho_heads(&mut out, &perm_slices, warm_opt, head_dim, true).unwrap();
                let max_diff = test_max_abs_diff(&ref_out, &out);
                assert!(
                    max_diff < 1e-4,
                    "Löwdin permutation invariance violated (warm={}, perm={perm:?}, max_diff={max_diff})",
                    warm_opt.is_some()
                );
            }

            // Also verify per-head normR ≈ 1.0 on correlated bricks.
            for h in 0..heads {
                let lo = h * head_dim;
                let hi = lo + head_dim;
                let mean_norm: f64 = bricks
                    .iter()
                    .map(|b| {
                        let d: Vec<f32> = match warm_opt {
                            Some(w) => (lo..hi).map(|i| b[i] - w[i]).collect(),
                            None => b[lo..hi].to_vec(),
                        };
                        test_l2_norm(&d)
                    })
                    .sum::<f64>()
                    / (k as f64);
                let comp_delta: Vec<f32> = match warm_opt {
                    Some(w) => (lo..hi).map(|i| ref_out[i] - w[i]).collect(),
                    None => ref_out[lo..hi].to_vec(),
                };
                let norm_r = test_l2_norm(&comp_delta) / mean_norm;
                assert!(
                    (norm_r - 1.0).abs() < 1e-5,
                    "correlated Löwdin normR={norm_r} (warm={}, head={h})",
                    warm_opt.is_some()
                );
            }
        }
    }

    #[test]
    fn jepa_gdn_ortho_full_matrix128_parallel_heads_and_primer_partition() {
        // 1. Exercise full Float32Matrix128 (4 heads x 128 x 128 = 65_536 floats) parallel path.
        let n_heads = 4usize;
        let total = n_heads * GDN_RECURRENT_HEAD_ELEMS;
        let warm: Vec<f32> = (0..total).map(|i| ((i % 257) as f32) * 0.002 - 0.25).collect();
        let b0: Vec<f32> = (0..total)
            .map(|i| warm[i] + (((i * 3 + 7) % 193) as f32) * 0.005 - 0.45)
            .collect();
        let b1: Vec<f32> = (0..total)
            .map(|i| warm[i] + (((i * 5 + 11) % 211) as f32) * 0.004 - 0.40)
            .collect();
        let b2: Vec<f32> = (0..total)
            .map(|i| warm[i] + (((i * 7 + 13) % 223) as f32) * 0.006 - 0.60)
            .collect();

        let mut out_abc = vec![0.0f32; total];
        let mut out_cba = vec![0.0f32; total];
        compose_gdn_ortho_span_host(&mut out_abc, &[&b0, &b1, &b2], Some(&warm), true).unwrap();
        compose_gdn_ortho_span_host(&mut out_cba, &[&b2, &b1, &b0], Some(&warm), true).unwrap();
        assert!(
            test_max_abs_diff(&out_abc, &out_cba) < 1e-5,
            "full 128x128 parallel Löwdin permutation diff={}",
            test_max_abs_diff(&out_abc, &out_cba)
        );

        // 2. Verify primer-aware partitioning across primed, unprimed, and stripped configs.
        let primer = make_ortho_test_brick("b0", 0, 0, false);
        let primer_stripped = make_ortho_test_brick("b0", 0, 0, true);
        let f1_primed = make_ortho_test_brick("f1", 64, 1, false);
        let f2_primed = make_ortho_test_brick("f2", 64, 2, false);
        let f1_unprimed = make_ortho_test_brick("f1", 0, 1, false);
        let f2_unprimed = make_ortho_test_brick("f2", 0, 2, false);

        assert_eq!(
            jepa_gdn_ortho_partition_bricks(&[primer.clone(), f1_primed.clone(), f2_primed.clone()]),
            (Some(0), vec![1, 2])
        );
        assert_eq!(
            jepa_gdn_ortho_partition_bricks(&[primer.clone(), f1_primed.clone()]),
            (Some(0), vec![1])
        );
        assert_eq!(
            jepa_gdn_ortho_partition_bricks(&[
                primer_stripped,
                f1_primed.clone(),
                f2_primed.clone(),
            ]),
            (None, vec![1, 2])
        );
        assert_eq!(
            jepa_gdn_ortho_partition_bricks(&[primer.clone(), f1_unprimed, f2_unprimed]),
            (None, vec![0, 1, 2])
        );
        assert_eq!(
            jepa_gdn_ortho_partition_bricks(&[f1_primed, f2_primed]),
            (None, vec![0, 1])
        );
    }

    #[test]
    fn jepa_gdn_ortho_state_row_bytes_preserves_metadata_and_validates_stripped() {
        let mut fields = Vec::new();
        let mut offset = 0u64;
        let mut push_field = |len: u64, encoding: u32| -> u64 {
            offset = offset.div_ceil(64) * 64;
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
        let gdn_rec = push_field(32, CODEC_ENCODING_FLOAT32_MATRIX_128); // 8 f32s
        let gdn_conv = push_field(32, 20);
        let consumed_off = push_field(8, CODEC_ENCODING_BYTES);
        let row_bytes = offset.div_ceil(64) * 64;

        let geometry = CacheGeometry {
            page_tokens: 64,
            page_capacity: 16,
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

        let write_f32s = |row: &mut [u8], vals: &[f32]| {
            let start = gdn_rec as usize;
            for (chunk, &v) in row[start..start + vals.len() * 4].chunks_exact_mut(4).zip(vals) {
                chunk.copy_from_slice(&v.to_le_bytes());
            }
        };
        let read_f32s = |row: &[u8]| -> Vec<f32> {
            let start = gdn_rec as usize;
            row[start..start + 32]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };

        let mut warm_row = vec![0u8; row_bytes as usize];
        write_f32s(&mut warm_row, &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);

        let mut row_a = vec![0x11u8; row_bytes as usize];
        row_a[gdn_conv as usize..gdn_conv as usize + 32].fill(0xAA);
        write_f32s(&mut row_a, &[3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]); // delta = [2, 0, ...]

        let mut row_b = vec![0x22u8; row_bytes as usize];
        row_b[gdn_conv as usize..gdn_conv as usize + 32].fill(0xBB);
        write_f32s(&mut row_b, &[1.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]); // delta = [0, 2, ...]

        for mode in [
            ComposeMode::JepaGdnOrthoNorm,
            ComposeMode::JepaGdnOrthoSymNorm,
        ] {
            let mut dst = vec![0u8; row_bytes as usize];
            compose_state_row_bytes_host_with_warm(
                &mut dst,
                &[&row_a, &row_b],
                Some(&warm_row),
                &layout,
                mode,
                192,
            )
            .unwrap();
            // Non-GDN metadata preserved from tail row (`row_b`) and consumed_tokens stamped.
            assert_eq!(&dst[gdn_conv as usize..gdn_conv as usize + 32], &[0xBBu8; 32]);
            assert_eq!(
                i64::from_le_bytes(
                    dst[consumed_off as usize..consumed_off as usize + 8]
                        .try_into()
                        .unwrap()
                ),
                192
            );
            // Expected composed vector: warm + (1/sqrt(2)) * [2, 2, 0, ...] = [1 + sqrt(2), 1 + sqrt(2), 1, ...]
            let got = read_f32s(&dst);
            let exp = 1.0 + std::f32::consts::SQRT_2;
            assert!((got[0] - exp).abs() < 1e-5, "mode={mode:?} got[0]={}", got[0]);
            assert!((got[1] - exp).abs() < 1e-5, "mode={mode:?} got[1]={}", got[1]);
            for &v in &got[2..] {
                assert!((v - 1.0).abs() < 1e-5, "mode={mode:?} tail={v}");
            }
        }

        // validate_mount_states fails closed when all bricks are stripped.
        let stripped = vec![
            make_ortho_test_brick("s0", 0, 0, true),
            make_ortho_test_brick("s1", 64, 1, true),
        ];
        assert!(validate_mount_states(&stripped, ComposeMode::JepaGdnOrthoNorm).is_err());
        assert!(validate_mount_states(&stripped, ComposeMode::JepaGdnOrthoSymNorm).is_err());
    }

    #[test]
    fn jepa_gdn_ortho_gram_pipeline_matches_host_reference_across_k_modes_and_degeneracies() {
        let heads = 4usize;
        let head_dim = 64usize;
        let total = heads * head_dim;

        let make_rel_err = |a: &[f32], b: &[f32]| -> f64 {
            let diff_norm = a
                .iter()
                .zip(b.iter())
                .map(|(&x, &y)| {
                    let d = f64::from(x) - f64::from(y);
                    d * d
                })
                .sum::<f64>()
                .sqrt();
            let ref_norm = test_l2_norm(b).max(1e-12);
            diff_norm / ref_norm
        };

        // Test warm = None, moderate warm, and large-offset warm (checks zero cancellation!).
        let warm_mod: Vec<f32> = (0..total).map(|i| ((i as f32) * 0.13).sin() * 0.9).collect();
        let warm_big: Vec<f32> = (0..total)
            .map(|i| 100.0 + ((i as f32) * 0.07).cos() * 5.0)
            .collect();
        let common: Vec<f32> = (0..total).map(|i| ((i as f32) * 0.19 + 0.4).sin()).collect();

        for &k in &[1usize, 2, 4, 8, 12, 16] {
            for (warm_label, warm_opt) in [
                ("none", None),
                ("mod", Some(warm_mod.as_slice())),
                ("big", Some(warm_big.as_slice())),
            ] {
                let mut bricks: Vec<Vec<f32>> = Vec::with_capacity(k);
                for b in 0..k {
                    let amp = 0.6 + 0.17 * (b as f32);
                    let s: Vec<f32> = (0..total)
                        .map(|i| {
                            let w = warm_opt.map_or(0.0f32, |ws| ws[i]);
                            let phase = ((i * (b + 3) + b * 29) as f32) * 0.093;
                            w + amp
                                * (0.4 * common[i]
                                    + phase.sin()
                                    + 0.35 * (phase * 1.618).cos())
                        })
                        .collect();
                    bricks.push(s);
                }
                let slices: Vec<&[f32]> = bricks.iter().map(|v| v.as_slice()).collect();

                for symmetric in [false, true] {
                    let mut ref_out = vec![0.0f32; total];
                    let mut gram_out = vec![0.0f32; total];
                    compose_gdn_ortho_heads(&mut ref_out, &slices, warm_opt, head_dim, symmetric)
                        .unwrap();
                    compose_gdn_ortho_heads_via_gram_host(
                        &mut gram_out,
                        &slices,
                        warm_opt,
                        head_dim,
                        symmetric,
                    )
                    .unwrap();
                    let rel = make_rel_err(&gram_out, &ref_out);
                    assert!(
                        rel < 1e-5,
                        "Gram pipeline diverged from host ref: K={k}, warm={warm_label}, sym={symmetric}, rel_err={rel:.3e}"
                    );

                    // Verify exact per-head Frobenius norm matching on Gram pipeline output.
                    if k >= 2 {
                        for h in 0..heads {
                            let lo = h * head_dim;
                            let hi = lo + head_dim;
                            let mean_norm: f64 = slices
                                .iter()
                                .map(|b| {
                                    let d: Vec<f32> = match warm_opt {
                                        Some(w) => (lo..hi).map(|i| b[i] - w[i]).collect(),
                                        None => b[lo..hi].to_vec(),
                                    };
                                    test_l2_norm(&d)
                                })
                                .sum::<f64>()
                                / (k as f64);
                            let comp_delta: Vec<f32> = match warm_opt {
                                Some(w) => (lo..hi).map(|i| gram_out[i] - w[i]).collect(),
                                None => gram_out[lo..hi].to_vec(),
                            };
                            let norm_r = test_l2_norm(&comp_delta) / mean_norm;
                            assert!(
                                (norm_r - 1.0).abs() < 1e-4,
                                "Gram pipeline norm_preserve violated: K={k}, warm={warm_label}, sym={symmetric}, head={h}, normR={norm_r}"
                            );
                        }
                    }
                }
            }
        }

        // Degenerate / collinear / duplicate / zero bricks (K = 4 and K = 8).
        let base_delta: Vec<f32> = (0..total).map(|i| ((i as f32) * 0.27).sin() * 1.5).collect();
        let orth_delta: Vec<f32> = (0..total).map(|i| ((i as f32) * 0.41 + 1.1).cos() * 1.2).collect();
        let b_dup0: Vec<f32> = (0..total).map(|i| warm_mod[i] + base_delta[i]).collect();
        let b_dup1: Vec<f32> = (0..total).map(|i| warm_mod[i] + 2.0 * base_delta[i]).collect(); // collinear
        let b_zero: Vec<f32> = warm_mod.clone(); // zero delta
        let b_orth: Vec<f32> = (0..total).map(|i| warm_mod[i] + orth_delta[i]).collect();
        let b_combo: Vec<f32> = (0..total)
            .map(|i| warm_mod[i] + 0.5 * base_delta[i] - 0.75 * orth_delta[i])
            .collect(); // exact linear combination in span

        let degenerate_sets: [Vec<&[f32]>; 3] = [
            vec![b_dup0.as_slice(), b_dup0.as_slice(), b_dup0.as_slice(), b_dup0.as_slice()],
            vec![b_zero.as_slice(), b_zero.as_slice()],
            vec![
                b_dup0.as_slice(),
                b_dup1.as_slice(),
                b_zero.as_slice(),
                b_orth.as_slice(),
                b_combo.as_slice(),
                b_dup0.as_slice(),
                b_orth.as_slice(),
                b_zero.as_slice(),
            ],
        ];
        for (case_idx, set) in degenerate_sets.iter().enumerate() {
            for symmetric in [false, true] {
                let mut ref_out = vec![0.0f32; total];
                let mut gram_out = vec![0.0f32; total];
                compose_gdn_ortho_heads(&mut ref_out, set, Some(&warm_mod), head_dim, symmetric)
                    .unwrap();
                compose_gdn_ortho_heads_via_gram_host(
                    &mut gram_out,
                    set,
                    Some(&warm_mod),
                    head_dim,
                    symmetric,
                )
                .unwrap();
                let max_diff = test_max_abs_diff(&gram_out, &ref_out);
                assert!(
                    max_diff < 1e-4,
                    "degenerate case {case_idx} sym={symmetric}: max_diff={max_diff:.3e}"
                );
            }
        }

        // Full Float32Matrix128 (2 heads x 128 x 128) multi-head equivalence check.
        let full_total = 2 * GDN_RECURRENT_HEAD_ELEMS;
        let full_warm: Vec<f32> = (0..full_total).map(|i| ((i % 251) as f32) * 0.003 - 0.3).collect();
        let full_bricks: Vec<Vec<f32>> = (0..4)
            .map(|b| {
                (0..full_total)
                    .map(|i| {
                        full_warm[i] + (((i * (b + 2) + b * 19) % 199) as f32) * 0.004 - 0.4
                    })
                    .collect()
            })
            .collect();
        let full_slices: Vec<&[f32]> = full_bricks.iter().map(|v| v.as_slice()).collect();
        for symmetric in [false, true] {
            let mut ref_out = vec![0.0f32; full_total];
            let mut gram_out = vec![0.0f32; full_total];
            compose_gdn_ortho_heads(
                &mut ref_out,
                &full_slices,
                Some(&full_warm),
                GDN_RECURRENT_HEAD_ELEMS,
                symmetric,
            )
            .unwrap();
            compose_gdn_ortho_heads_via_gram_host(
                &mut gram_out,
                &full_slices,
                Some(&full_warm),
                GDN_RECURRENT_HEAD_ELEMS,
                symmetric,
            )
            .unwrap();
            let rel = make_rel_err(&gram_out, &ref_out);
            assert!(
                rel < 1e-5,
                "full 128x128 Gram pipeline diverged: sym={symmetric}, rel_err={rel:.3e}"
            );
        }
    }

    #[test]
    fn gdn_ortho_head_plan_flattens_full_and_synthetic_spans() {
        let mut layout = StateRowKvLinkLayout::default();
        // 2 full Qwen4 spans (32 heads x 128 x 128 x 4 B = 2_097_152 B each) + 1 tiny synthetic span (32 B = 8 floats).
        let full_span_bytes = (32 * GDN_RECURRENT_HEAD_ELEMS * 4) as u64;
        layout.recurrent_spans = vec![
            (0, full_span_bytes),
            (full_span_bytes + 4096, full_span_bytes),
            (2 * full_span_bytes + 8192, 32),
        ];
        let (offs, elems, max_elems) = build_gdn_ortho_head_plan(&layout);
        assert_eq!(offs.len(), 65);
        assert_eq!(elems.len(), 65);
        assert_eq!(max_elems, GDN_RECURRENT_HEAD_ELEMS as i64);
        assert_eq!(offs[0], 0);
        assert_eq!(offs[1], (GDN_RECURRENT_HEAD_ELEMS * 4) as u64);
        assert_eq!(offs[32], full_span_bytes + 4096);
        assert_eq!(offs[64], 2 * full_span_bytes + 8192);
        assert_eq!(elems[0], GDN_RECURRENT_HEAD_ELEMS as i64);
        assert_eq!(elems[64], 8);
    }

    #[test]
    fn manifest_view_cache_evict_lru_idle_respects_active_borrows() {
        let mut cache = ManifestViewCache::with_capacity(8);
        let b0 = make_ortho_test_brick("b0", 0, 0, false);
        let b1 = make_ortho_test_brick("b1", 64, 1, false);
        let b2 = make_ortho_test_brick("b2", 64, 2, false);

        // Insert 3 views (all initially borrowed with active_borrows = 1).
        let h0 = [1u8; 32];
        let h1 = [2u8; 32];
        let h2 = [3u8; 32];
        assert!(
            cache
                .insert_and_borrow(h0, CheckpointId::new(10), "v0".into(), &[b0.clone()], 64, 10)
                .is_empty()
        );
        assert!(
            cache
                .insert_and_borrow(h1, CheckpointId::new(11), "v1".into(), &[b1.clone()], 64, 20)
                .is_empty()
        );
        assert!(
            cache
                .insert_and_borrow(h2, CheckpointId::new(12), "v2".into(), &[b2.clone()], 64, 30)
                .is_empty()
        );
        assert_eq!(cache.total_cached_pages(), 60);

        // All 3 are actively borrowed -> evict_lru_idle must return None.
        assert!(cache.evict_lru_idle().is_none());

        // Release v1 and v2 (v0 remains borrowed). Touch v1 via borrow+release so v2 is oldest idle.
        assert!(cache.release("v1").is_none());
        assert!(cache.release("v2").is_none());
        assert!(cache.borrow_hit(&h1, &[b1.clone()]).is_some());
        assert!(cache.release("v1").is_none());

        // Oldest idle must be v2 (30 pages), then v1 (20 pages), leaving borrowed v0 (10 pages).
        let ev1 = cache.evict_lru_idle().expect("expected idle v2");
        assert_eq!(ev1.checkpoint_handle, "v2");
        assert_eq!(cache.total_cached_pages(), 30);

        let ev2 = cache.evict_lru_idle().expect("expected idle v1");
        assert_eq!(ev2.checkpoint_handle, "v1");
        assert_eq!(cache.total_cached_pages(), 10);

        // Only borrowed v0 remains -> None.
        assert!(cache.evict_lru_idle().is_none());
        assert_eq!(cache.len(), 1);
    }

    #[test]
    #[ignore = "requires a free SM120 GPU; run with CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 cargo test --lib --features 'server runtime-core' jepa_gdn_ortho_gpu_equivalence_and_microbench -- --ignored --nocapture"]
    fn jepa_gdn_ortho_gpu_equivalence_and_microbench() {
        type CuInit = unsafe extern "C" fn(u32) -> i32;
        type CuDeviceGet = unsafe extern "C" fn(*mut i32, i32) -> i32;
        type CuCtxCreate = unsafe extern "C" fn(*mut *mut c_void, u32, i32) -> i32;
        type CuCtxDestroy = unsafe extern "C" fn(*mut c_void) -> i32;

        let lib = unsafe { libloading::Library::new("libcuda.so.1").expect("load libcuda.so.1") };
        let mut ctx: *mut c_void = std::ptr::null_mut();
        let mut dev: i32 = 0;
        unsafe {
            let cu_init: libloading::Symbol<CuInit> = lib.get(b"cuInit\0").unwrap();
            let cu_dev_get: libloading::Symbol<CuDeviceGet> = lib.get(b"cuDeviceGet\0").unwrap();
            let cu_ctx_create: libloading::Symbol<CuCtxCreate> =
                lib.get(b"cuCtxCreate_v2\0").unwrap();
            assert_eq!(cu_init(0), 0, "cuInit failed");
            assert_eq!(cu_dev_get(&mut dev, 0), 0, "cuDeviceGet(0) failed");
            assert_eq!(cu_ctx_create(&mut ctx, 0, dev), 0, "cuCtxCreate_v2 failed");
        }

        let stream = Stream::open(ctx as usize, dev).expect("open CUDA stream");
        let mut composer = KvLinkGpuComposer::new(ctx as usize, dev);

        // Part 1: Exact numerical equivalence across K in {2, 4, 8, 12}, MGS & Lowdin,
        // warm = None / Some, plus collinear/duplicate degenerate bricks on 2 full 128x128 spans.
        let n_spans = 2usize;
        let heads_per_span = 4usize;
        let span_elems = heads_per_span * GDN_RECURRENT_HEAD_ELEMS;
        let span_bytes = (span_elems * 4) as u64;
        let row_bytes = (n_spans as u64) * span_bytes;
        let mut layout = StateRowKvLinkLayout::default();
        for s in 0..n_spans {
            layout.recurrent_spans.push(((s as u64) * span_bytes, span_bytes));
        }
        let total_elems = n_spans * span_elems;

        let d_warm = stream.alloc_device(row_bytes as usize).unwrap();
        let d_dst = stream.alloc_device(row_bytes as usize).unwrap();
        let d_bricks: Vec<DeviceBuffer> = (0..12)
            .map(|_| stream.alloc_device(row_bytes as usize).unwrap())
            .collect();

        let warm_host: Vec<f32> = (0..total_elems)
            .map(|i| ((i % 251) as f32) * 0.004 - 0.5)
            .collect();
        unsafe {
            stream
                .copy_htod_async(d_warm.ptr(), warm_host.as_ptr().cast(), row_bytes as usize)
                .unwrap();
        }
        let common_host: Vec<f32> = (0..total_elems)
            .map(|i| (((i * 7 + 13) % 199) as f32) * 0.005 - 0.5)
            .collect();
        let mut bricks_host: Vec<Vec<f32>> = Vec::with_capacity(12);
        for b in 0..12 {
            let amp = 0.65 + 0.11 * (b as f32);
            let data: Vec<f32> = (0..total_elems)
                .map(|i| {
                    let v = (((i * (b + 3) + b * 31) % 227) as f32) * 0.004 - 0.45;
                    warm_host[i] + amp * (0.35 * common_host[i] + v)
                })
                .collect();
            unsafe {
                stream
                    .copy_htod_async(d_bricks[b].ptr(), data.as_ptr().cast(), row_bytes as usize)
                    .unwrap();
            }
            bricks_host.push(data);
        }
        stream.synchronize().unwrap();

        let mut gpu_out = vec![0.0f32; total_elems];
        for &k in &[2usize, 4, 8, 12] {
            let active_addrs: Vec<u64> = d_bricks[..k].iter().map(|b| b.ptr()).collect();
            for use_warm in [false, true] {
                let warm_ptr = use_warm.then_some(d_warm.ptr());
                for symmetric in [false, true] {
                    unsafe {
                        composer
                            .compose_gdn_ortho_gpu(
                                &layout,
                                d_dst.ptr(),
                                &active_addrs,
                                warm_ptr,
                                symmetric,
                            )
                            .unwrap();
                        stream
                            .copy_dtoh_async(
                                gpu_out.as_mut_ptr().cast(),
                                d_dst.ptr(),
                                row_bytes as usize,
                            )
                            .unwrap();
                    }
                    stream.synchronize().unwrap();

                    let mut max_rel = 0.0f64;
                    for s in 0..n_spans {
                        let lo = s * span_elems;
                        let hi = lo + span_elems;
                        let host_slices: Vec<&[f32]> =
                            bricks_host[..k].iter().map(|b| &b[lo..hi]).collect();
                        let warm_slice = use_warm.then_some(&warm_host[lo..hi]);
                        let mut host_ref = vec![0.0f32; span_elems];
                        compose_gdn_ortho_span_host(&mut host_ref, &host_slices, warm_slice, symmetric)
                            .unwrap();
                        let diff_norm = gpu_out[lo..hi]
                            .iter()
                            .zip(host_ref.iter())
                            .map(|(&g, &r)| {
                                let d = f64::from(g) - f64::from(r);
                                d * d
                            })
                            .sum::<f64>()
                            .sqrt();
                        let ref_norm = test_l2_norm(&host_ref).max(1e-12);
                        max_rel = max_rel.max(diff_norm / ref_norm);
                    }
                    assert!(
                        max_rel <= 1e-4,
                        "GPU vs host mismatch: K={k}, warm={use_warm}, sym={symmetric}, rel_err={max_rel:.3e}"
                    );
                    eprintln!(
                        "[PASS] GPU equivalence K={k:2} warm={use_warm:5} sym={symmetric:5} max_rel_err={max_rel:.3e}"
                    );
                }
            }
        }

        // Duplicate / collinear degeneracy check on GPU (K=4 identical bricks -> exact identity).
        let dup_addrs = vec![d_bricks[0].ptr(); 4];
        for symmetric in [false, true] {
            unsafe {
                composer
                    .compose_gdn_ortho_gpu(
                        &layout,
                        d_dst.ptr(),
                        &dup_addrs,
                        Some(d_warm.ptr()),
                        symmetric,
                    )
                    .unwrap();
                stream
                    .copy_dtoh_async(gpu_out.as_mut_ptr().cast(), d_dst.ptr(), row_bytes as usize)
                    .unwrap();
            }
            stream.synchronize().unwrap();
            let max_diff = test_max_abs_diff(&gpu_out, &bricks_host[0]);
            assert!(
                max_diff < 1e-4,
                "GPU duplicate bricks failed (sym={symmetric}, max_diff={max_diff:.3e})"
            );
            eprintln!("[PASS] GPU duplicate/collinear K=4 sym={symmetric:5} max_diff={max_diff:.3e}");
        }

        // Part 2: Full Qwen4-35B-A3B latency microbench (30 GDN spans x 32 heads x 128 x 128 FP32 = 60 MiB/brick).
        drop(d_bricks);
        drop(d_warm);
        drop(d_dst);
        let q_spans = 30usize;
        let q_span_bytes = (32 * GDN_RECURRENT_HEAD_ELEMS * 4) as u64;
        let q_row_bytes = (q_spans as u64) * q_span_bytes; // 60 MiB
        let mut q_layout = StateRowKvLinkLayout::default();
        for s in 0..q_spans {
            q_layout.recurrent_spans.push(((s as u64) * q_span_bytes, q_span_bytes));
        }
        let q_warm = stream.alloc_device(q_row_bytes as usize).unwrap();
        let q_dst = stream.alloc_device(q_row_bytes as usize).unwrap();
        let q_bricks: Vec<DeviceBuffer> = (0..8)
            .map(|_| stream.alloc_device(q_row_bytes as usize).unwrap())
            .collect();
        for &k in &[2usize, 4, 8] {
            let addrs: Vec<u64> = q_bricks[..k].iter().map(|b| b.ptr()).collect();
            for symmetric in [false, true] {
                for _ in 0..5 {
                    unsafe {
                        composer
                            .compose_gdn_ortho_gpu(
                                &q_layout,
                                q_dst.ptr(),
                                &addrs,
                                Some(q_warm.ptr()),
                                symmetric,
                            )
                            .unwrap();
                    }
                }
                let iters = 25;
                let t0 = Instant::now();
                for _ in 0..iters {
                    unsafe {
                        composer
                            .compose_gdn_ortho_gpu(
                                &q_layout,
                                q_dst.ptr(),
                                &addrs,
                                Some(q_warm.ptr()),
                                symmetric,
                            )
                            .unwrap();
                    }
                }
                let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
                let mode_name = if symmetric {
                    "jepa_gdn_ortho_sym_norm"
                } else {
                    "jepa_gdn_ortho_norm"
                };
                eprintln!("[BENCH] Qwen4-35B (30x32x128x128) {mode_name} K={k}: {avg_ms:.3} ms");
            }
        }

        drop(q_bricks);
        drop(q_warm);
        drop(q_dst);
        drop(composer);
        drop(stream);
        unsafe {
            let cu_ctx_destroy: libloading::Symbol<CuCtxDestroy> =
                lib.get(b"cuCtxDestroy_v2\0").unwrap();
            let _ = cu_ctx_destroy(ctx);
        }
    }

    #[test]
    fn gamma_gdn_damping_bypass_scale_zero_and_manifest_hash() {
        assert_eq!(validate_gamma_gdn(None).unwrap(), 1.0);
        assert_eq!(validate_gamma_gdn(Some(0.5)).unwrap(), 0.5);
        assert_eq!(validate_gamma_gdn(Some(0.0)).unwrap(), 0.0);
        assert!(validate_gamma_gdn(Some(-0.01)).is_err());
        assert!(validate_gamma_gdn(Some(1.01)).is_err());
        assert!(validate_gamma_gdn(Some(f32::NAN)).is_err());

        let warm = vec![0.25f32; 16];
        let b0: Vec<f32> = (0..16).map(|i| 0.25 + ((i as f32) * 0.13).sin()).collect();
        let b1: Vec<f32> = (0..16).map(|i| 0.25 + ((i as f32) * 0.29).cos()).collect();
        let b2: Vec<f32> = (0..16).map(|i| 0.25 + ((i as f32) * 0.07 - 0.4)).collect();
        let bricks = [b0.as_slice(), b1.as_slice(), b2.as_slice()];

        for symmetric in [false, true] {
            let mut ref_out = vec![0.0f32; 16];
            let mut bypass_out = vec![0.0f32; 16];
            let mut half_out = vec![0.0f32; 16];
            let mut zero_out = vec![99.0f32; 16];
            compose_gdn_ortho_span_host(&mut ref_out, &bricks, Some(&warm), symmetric).unwrap();
            compose_gdn_ortho_span_host_with_damping(
                &mut bypass_out,
                &bricks,
                Some(&warm),
                symmetric,
                1.0,
            )
            .unwrap();
            compose_gdn_ortho_span_host_with_damping(
                &mut half_out,
                &bricks,
                Some(&warm),
                symmetric,
                0.5,
            )
            .unwrap();
            compose_gdn_ortho_span_host_with_damping(
                &mut zero_out,
                &bricks,
                Some(&warm),
                symmetric,
                0.0,
            )
            .unwrap();

            assert_eq!(
                bypass_out, ref_out,
                "gamma_gdn=1.0 must be bit-exact identical to undamped compose"
            );
            for (h, r) in half_out.iter().zip(ref_out.iter()) {
                assert!((*h - 0.5 * *r).abs() < 1e-6);
            }
            assert!(zero_out.iter().all(|&v| v == 0.0));
        }

        let params = CoreParameters::default();
        let dummy = vec![BrickRecord::new(
            "b0",
            vec![PageId(0)],
            StateSlotId(1),
            None,
            0,
            64,
            vec![1u32; 64],
            params.clone(),
        )];
        let h_base = compute_manifest_bus_hash(&dummy, ComposeMode::JepaGdnOrthoSymNorm, &params);
        let h_one = compute_manifest_bus_hash_with_gamma_gdn(
            &dummy,
            ComposeMode::JepaGdnOrthoSymNorm,
            1.0,
            &params,
        );
        let h_half = compute_manifest_bus_hash_with_gamma_gdn(
            &dummy,
            ComposeMode::JepaGdnOrthoSymNorm,
            0.5,
            &params,
        );
        let h_zero = compute_manifest_bus_hash_with_gamma_gdn(
            &dummy,
            ComposeMode::JepaGdnOrthoSymNorm,
            0.0,
            &params,
        );
        assert_eq!(h_base, h_one, "gamma_gdn=1.0 must preserve exact H_bus hash");
        assert_ne!(h_one, h_half);
        assert_ne!(h_half, h_zero);
    }

    #[test]
    fn keystone_3way_autoboost_algebra_invariants_bayram_prism_and_empty_slices() {
        let num_q_heads = 4usize;
        let head_dim = 8usize;
        // 4 heads with distinct probability regimes:
        //   h=0: Carried-focused query (p_K = 0.002, p_C = 0.800, p_R = 0.198) -> inverted-selectivity test
        //   h=1: Anchor-focused query  (p_K = 0.25,  p_C = 0.65,  p_R = 0.10)  -> active boost test
        //   h=2: Near-floor carried    (p_K = 0.77,  p_C = 0.03,  p_R = 0.20)  -> p_C < eps_carry=0.05 floor test
        //   h=3: Bayram-exempt head    (p_K = 0.25,  p_C = 0.65,  p_R = 0.10)  -> pinned to b=1, v=1
        let probs: [(f32, f32, f32); 4] = [
            (0.002, 0.800, 0.198),
            (0.250, 0.650, 0.100),
            (0.770, 0.030, 0.200),
            (0.250, 0.650, 0.100),
        ];
        let lse_k: Vec<f32> = probs.iter().map(|(pk, _, _)| pk.ln()).collect();
        let lse_c: Vec<f32> = probs.iter().map(|(_, pc, _)| pc.ln()).collect();
        let lse_r: Vec<f32> = probs.iter().map(|(_, _, pr)| pr.ln()).collect();

        let o_k = vec![1.0f32; num_q_heads * head_dim];
        let o_c = vec![2.0f32; num_q_heads * head_dim];
        let o_r = vec![3.0f32; num_q_heads * head_dim];

        // 1. Exact 0.0 bit-identical bypass at Static(1.0) vs GatedAutoboost(psi=0.0)
        let cfg_id = KeystoneKvbConfig::default();
        assert!(cfg_id.is_identity());
        let (out_id, lse_id, tel_id) = reduce_3way_keystone_autoboost_host(
            Some(&o_k),
            &lse_k,
            Some(&o_c),
            &lse_c,
            Some(&o_r),
            &lse_r,
            num_q_heads,
            head_dim,
            &cfg_id,
        )
        .unwrap();
        let cfg_gated_zero = KeystoneKvbConfig {
            mode: KeystoneMode::GatedAutoboost,
            psi_target: 0.0,
            ..KeystoneKvbConfig::default()
        };
        assert!(cfg_gated_zero.is_identity());
        let (out_gz, lse_gz, _) = reduce_3way_keystone_autoboost_host(
            Some(&o_k),
            &lse_k,
            Some(&o_c),
            &lse_c,
            Some(&o_r),
            &lse_r,
            num_q_heads,
            head_dim,
            &cfg_gated_zero,
        )
        .unwrap();
        assert_eq!(out_id, out_gz);
        assert_eq!(lse_id, lse_gz);
        for t in &tel_id {
            assert!(t.max_pie_err < 1e-6);
            assert!(t.max_row_sum_err < 1e-6);
        }

        // 2. Wave 5 A9 GatedAutoBoost + Bayram head_exempt_mask on h=3
        let mut cfg_a9 = KeystoneKvbConfig::a9_production("anchor", 64);
        cfg_a9.head_exempt_mask = Some(vec![0, 0, 0, 1]);
        let (out_a9, _, tel_a9) = reduce_3way_keystone_autoboost_host(
            Some(&o_k),
            &lse_k,
            Some(&o_c),
            &lse_c,
            Some(&o_r),
            &lse_r,
            num_q_heads,
            head_dim,
            &cfg_a9,
        )
        .unwrap();
        // Inverted-selectivity cure on h=0: p_K=0.002 -> b_eff ~ 1.154 (NOT 400x!)
        assert!(
            (tel_a9[0].b_eff - 1.1538).abs() < 0.01,
            "expected inverted-selectivity b_eff ~ 1.154, got {}",
            tel_a9[0].b_eff
        );
        // Active anchor boost on h=1: b_eff > 1.0 and p_K_after > p_K_before
        assert!(tel_a9[1].b_eff > 2.5);
        assert!(tel_a9[1].p_k_after > tel_a9[1].p_k_before);
        // Carried-context floor on h=2 (p_C=0.03 < eps_carry=0.05 -> untouched!)
        assert_eq!(tel_a9[2].b_eff, 1.0);
        // Bayram-exempt h=3: bit-exact 0.0 diff vs identity
        assert_eq!(tel_a9[3].b_eff, 1.0);
        assert_eq!(
            &out_a9[3 * head_dim..4 * head_dim],
            &out_id[3 * head_dim..4 * head_dim],
            "Bayram-exempt head must have bit-exact 0.0 diff"
        );
        // Pie preservation + zero clamp floor violation across all heads
        for t in &tel_a9 {
            assert!(t.max_pie_err < 1e-6);
            assert!(t.max_row_sum_err < 1e-6);
            assert_eq!(t.clamp_floor_violation, 0.0);
        }

        // 3. PRISM-V (b=1.0, v_scale_k=2.5): softmax probs untouched, O_K scaled 2.5x
        let cfg_prism = KeystoneKvbConfig::prism_v("anchor", 2.5, 64);
        let (out_prism, _, tel_prism) = reduce_3way_keystone_autoboost_host(
            Some(&o_k),
            &lse_k,
            Some(&o_c),
            &lse_c,
            Some(&o_r),
            &lse_r,
            num_q_heads,
            head_dim,
            &cfg_prism,
        )
        .unwrap();
        for h in 0..num_q_heads {
            assert_eq!(tel_prism[h].b_eff, 1.0);
            assert!((tel_prism[h].p_k_after - tel_prism[h].p_k_before).abs() < 1e-6);
            assert!((tel_prism[h].p_c_after - tel_prism[h].p_c_before).abs() < 1e-6);
            let expected =
                probs[h].0 * 2.5 * 1.0 + probs[h].1 * 2.0 + probs[h].2 * 3.0;
            assert!((out_prism[h * head_dim] - expected).abs() < 1e-5);
        }

        // 4. Empty-slice safety (K=-inf, C=-inf, K=C=-inf, all=-inf)
        let (out_empty, lse_empty, _) = reduce_3way_keystone_autoboost_host(
            Some(&o_k),
            &[f32::NEG_INFINITY, 0.0, f32::NEG_INFINITY, f32::NEG_INFINITY],
            Some(&o_c),
            &[0.0, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY],
            Some(&o_r),
            &[0.0, 0.0, 0.0, f32::NEG_INFINITY],
            num_q_heads,
            head_dim,
            &cfg_a9,
        )
        .unwrap();
        assert!(out_empty.iter().all(|v| v.is_finite()));
        assert!((out_empty[2 * head_dim] - 3.0).abs() < 1e-6);
        assert_eq!(out_empty[3 * head_dim], 0.0);
        assert!(lse_empty[3].is_infinite() && lse_empty[3].is_sign_negative());
    }

    #[test]
    fn keystone_bos_in_rest_guard_and_page_slice_tags() {
        let params = CoreParameters::default();
        let make_brick = |id: &str, orig_pos: u64, n_pages: usize| {
            BrickRecord::new(
                id,
                (0..n_pages).map(|i| PageId(i as u32)).collect(),
                StateSlotId(1),
                None,
                orig_pos,
                (n_pages as u64) * 64,
                vec![1u32; n_pages * 64],
                params.clone(),
            )
        };

        let primer = make_brick("primer", 0, 1);
        let anchor = make_brick("soul", 64, 2);
        let carried = make_brick("doc_a", 64, 3);

        // Valid layout: primer in R [0..64), soul in K [64..192), doc_a in C [192..384)
        let cfg = KeystoneKvbConfig::a9_production("soul", 64);
        let (tags, summary) =
            build_keystone_page_slice_tags(&[primer.clone(), anchor.clone(), carried.clone()], &cfg)
                .unwrap();
        assert_eq!(tags, vec![0, 1, 1, 2, 2, 2]);
        assert_eq!(summary.r_pages, 1);
        assert_eq!(summary.k_pages, 2);
        assert_eq!(summary.c_pages, 3);
        assert!(summary.bos_in_rest_verified);

        // Invalid layout: anchor starts at token 0 (BOS in K!) -> must be rejected!
        let bad_anchor = make_brick("soul", 0, 2);
        let err = build_keystone_page_slice_tags(&[bad_anchor, carried], &cfg).unwrap_err();
        assert!(
            err.to_string().contains("BOS/primer sink isolation violation"),
            "unexpected error: {err}"
        );
    }

    #[cfg(any(feature = "server", feature = "runtime-core"))]
    #[test]
    fn kv_mount_request_serde_backward_compat_and_aliases() {
        // Legacy request without gamma_gdn or keystone fields
        let legacy: KvMountRequest =
            serde_json::from_str(r#"{"brick_ids":["b0","b1"],"compose_mode":"jepa_gdn_ortho_sym_norm"}"#)
                .unwrap();
        assert_eq!(legacy.gamma_gdn, None);
        assert_eq!(validate_gamma_gdn(legacy.gamma_gdn).unwrap(), 1.0);
        assert_eq!(legacy.resolve_keystone_config().unwrap(), None);

        // New request with `gdn_damping_gamma` alias + flat Keystone fields
        let alias_req: KvMountRequest = serde_json::from_str(
            r#"{
                "brick_ids":["primer","soul","doc1"],
                "compose_mode":"jepa_gdn_ortho_sym_norm",
                "gdn_damping_gamma":0.5,
                "keystone_balance":2.0,
                "keystone_anchor_brick":"soul",
                "keystone_v_scale_k":1.5
            }"#,
        )
        .unwrap();
        assert_eq!(alias_req.gamma_gdn, Some(0.5));
        let ks = alias_req.resolve_keystone_config().unwrap().unwrap();
        assert_eq!(ks.balance, 2.0);
        assert_eq!(ks.anchor_brick.as_deref(), Some("soul"));
        assert_eq!(ks.v_scale_k, 1.5);
    }

    #[cfg(any(feature = "server", feature = "runtime-core"))]
    #[test]
    fn lightning_5m_disabled_zero_overhead_bypass_and_enabled_bos_guard() {
        let params = CoreParameters::default();
        let make_brick = |id: &str, orig_pos: u64, n_pages: usize| {
            BrickRecord::new(
                id,
                (0..n_pages).map(|i| PageId(i as u32)).collect(),
                StateSlotId(1),
                None,
                orig_pos,
                (n_pages as u64) * 64,
                vec![7u32; n_pages * 64],
                params.clone(),
            )
        };
        let primer = make_brick("primer", 0, 1);
        let soul = make_brick("soul", 64, 2);
        let doc = make_brick("doc", 64, 3);
        let bricks = [primer.clone(), soul.clone(), doc.clone()];

        // 1. Default / `enabled: false` must be exact zero-overhead bypass:
        //    - resolve_lightning_5m_config() == None
        //    - effective gamma_gdn == 1.0
        //    - cache_fingerprint() == 0
        //    - H_bus bit-identical to baseline `compute_manifest_bus_hash`
        let disabled_req: KvMountRequest = serde_json::from_str(
            r#"{
                "brick_ids":["primer","soul","doc"],
                "compose_mode":"jepa_gdn_ortho_sym_norm",
                "lightning_5m":{"enabled":false,"top_k_pages":16,"brick_gap":128,"keystone_boost":2.5,"gamma_gdn":0.5}
            }"#,
        )
        .unwrap();
        assert_eq!(disabled_req.resolve_lightning_5m_config().unwrap(), None);
        assert_eq!(disabled_req.resolve_effective_gamma_gdn().unwrap(), 1.0);
        assert_eq!(
            disabled_req.lightning_5m.as_ref().unwrap().cache_fingerprint(),
            0
        );
        let h_base = compute_manifest_bus_hash(&bricks, ComposeMode::JepaGdnOrthoSymNorm, &params);
        let h_dis = compute_manifest_bus_hash_with_lightning_5m(
            &bricks,
            ComposeMode::JepaGdnOrthoSymNorm,
            1.0,
            disabled_req.lightning_5m.as_ref(),
            &params,
        );
        assert_eq!(h_base, h_dis, "enabled: false must preserve bit-identical H_bus");

        // 2. Enabled `Lightning-5M` opt-in request:
        let enabled_req: KvMountRequest = serde_json::from_str(
            r#"{
                "brick_ids":["primer","soul","doc"],
                "compose_mode":"jepa_gdn_ortho_sym_norm",
                "keystone_anchor_brick":"soul",
                "lightning_5m":{
                    "enabled":true,
                    "top_k_pages":32,
                    "brick_gap":128,
                    "keystone_boost":2.0,
                    "gamma_gdn":0.5
                }
            }"#,
        )
        .unwrap();
        let lcfg = enabled_req.resolve_lightning_5m_config().unwrap().unwrap();
        assert!(lcfg.enabled);
        assert_eq!(lcfg.top_k_pages, 32);
        assert_eq!(lcfg.brick_gap, 128);
        assert_eq!(lcfg.keystone_boost, 2.0);
        assert_eq!(lcfg.gamma_gdn, 0.5);
        assert_eq!(enabled_req.resolve_effective_gamma_gdn().unwrap(), 0.5);
        assert_ne!(lcfg.cache_fingerprint(), 0);

        let h_en = compute_manifest_bus_hash_with_lightning_5m(
            &bricks,
            ComposeMode::JepaGdnOrthoSymNorm,
            0.5,
            Some(&lcfg),
            &params,
        );
        assert_ne!(h_base, h_en, "enabled Lightning-5M must domain-separate H_bus");

        // Virtual span with 3 bricks (64 + 128 + 192 = 384 tok) + 2 gaps * 128 = 640 tokens.
        let summary =
            build_lightning_5m_mount_summary(&bricks, &lcfg, Some("soul"), 64).unwrap();
        assert_eq!(summary.logical_pages, 6);
        assert_eq!(summary.virtual_span_tokens, 64 + 128 + 128 + 128 + 192);
        assert!(summary.bos_in_rest_verified);

        // 3. BOS-in-R guard: anchoring primer at token 0 must fail closed!
        let err = build_lightning_5m_mount_summary(&bricks, &lcfg, Some("primer"), 64).unwrap_err();
        assert!(
            err.to_string().contains("BOS/primer sink isolation violation"),
            "expected BOS-in-R error, got {err}"
        );
    }

    #[test]
    fn decoupled_cache_logical_index_capacity_5m_and_resident_page_table() {
        let cap = crate::cache::LogicalIndexCapacity::lightning_5m_default();
        assert_eq!(cap.vram_kv_page_capacity, 4_096);
        assert_eq!(cap.index_page_capacity, 78_125);
        assert_eq!(cap.max_logical_tokens(), 5_000_000);
        assert_eq!(cap.max_resident_tokens(), 262_144);

        let mut table = crate::cache::ResidentPageTable::new(cap);
        // Bind logical page at 4.99M tokens (page 78_000) into resident VRAM slot 3.
        assert_eq!(
            table
                .bind(crate::cache::IndexPageId(78_000), PageId(3))
                .unwrap(),
            None
        );
        assert_eq!(
            table.lookup(crate::cache::IndexPageId(78_000)),
            Some(PageId(3))
        );
        // Rebinding physical slot 3 evicts logical 78_000 cleanly.
        assert_eq!(
            table
                .bind(crate::cache::IndexPageId(12), PageId(3))
                .unwrap(),
            Some(crate::cache::IndexPageId(78_000))
        );
        assert_eq!(table.lookup(crate::cache::IndexPageId(78_000)), None);
        assert_eq!(table.lookup(crate::cache::IndexPageId(12)), Some(PageId(3)));
        assert_eq!(table.resident_count(), 1);
        // Out-of-bounds logical or physical IDs are rejected.
        assert!(
            table
                .bind(crate::cache::IndexPageId(78_125), PageId(0))
                .is_err()
        );
        assert!(
            table
                .bind(crate::cache::IndexPageId(0), PageId(4_096))
                .is_err()
        );
    }

    /// Helper constructing a faithful Mistral-5 / NemoChonk Nano (`mistral5`) `CacheGeometry`
    /// matching `hyperflare_recipes/recipes/mistral5/pool.py` + `contract.py` for TP1 (`world=1`)
    /// or TP2 (`world=2`), with or without depth-3 shifted MTP.
    fn build_mistral5_test_geometry(
        world: u64,
        include_mtp: bool,
        speculative_tokens: u64,
        mtp_trailing_pages: bool,
    ) -> (CacheGeometry, Vec<(u64, u64)>, u64) {
        let sparse_blocks = [3usize, 7, 12, 17, 22, 27, 32, 36];
        let mut planes = Vec::new();
        let mut codec_fields = Vec::new();
        let mut next_addr = 0x2000_0000u64;
        let mut push_plane = |name: String, unit_bytes: u64, encoding: u32| {
            planes.push(Plane {
                name: name.clone(),
                address: next_addr,
                unit_bytes,
            });
            codec_fields.push(CodecField {
                buffer: name,
                offset: 0,
                length: unit_bytes,
                encoding,
            });
            next_addr += 0x100_0000;
        };

        for b in sparse_blocks {
            push_plane(format!("cache.block{b}.key"), 16_384, CODEC_ENCODING_BYTES);
            push_plane(format!("cache.block{b}.value"), 16_384, CODEC_ENCODING_BYTES);
            push_plane(format!("cache.block{b}.key_scales"), 512, CODEC_ENCODING_BYTES);
            push_plane(format!("cache.block{b}.value_scales"), 512, CODEC_ENCODING_BYTES);
            push_plane(format!("cache.block{b}.index_k"), 8_448, CODEC_ENCODING_INDEX_132);
        }
        if include_mtp {
            push_plane("cache.mtp.key".into(), 32_768, CODEC_ENCODING_BFLOAT16);
            push_plane("cache.mtp.value".into(), 32_768, CODEC_ENCODING_BFLOAT16);
            push_plane("cache.mtp.index_k".into(), 8_448, CODEC_ENCODING_INDEX_132);
        }

        let mut cursor = 0u64;
        let align256 = |x: u64| x.div_ceil(256) * 256;
        let mut push_row_field = |length: u64, encoding: u32| -> u64 {
            let off = align256(cursor);
            codec_fields.push(CodecField {
                buffer: "state_pool".into(),
                offset: off,
                length,
                encoding,
            });
            cursor = off + length;
            off
        };

        // 32 GDP blocks: interleaved (block{B}.convolution [BF16], block{B}.recurrent [BYTES]).
        let local_heads = 24 / world;
        let conv_channels = 16_896 / world;
        let conv_width = 3 + speculative_tokens;
        let conv_bytes = conv_channels * conv_width * 2;
        let rec_bytes = local_heads * (MISTRAL5_GDP_HEAD_ELEMS as u64) * 4;
        let mut expected_rec_spans = Vec::with_capacity(32);
        for _ in 0..32 {
            let _conv_off = push_row_field(conv_bytes, CODEC_ENCODING_BFLOAT16);
            let rec_off = push_row_field(rec_bytes, CODEC_ENCODING_BYTES);
            expected_rec_spans.push((rec_off, rec_bytes));
        }
        // Partial KV/index pages for 8 Sparse MQA blocks.
        for _ in sparse_blocks {
            push_row_field(16_384, CODEC_ENCODING_BYTES);
            push_row_field(16_384, CODEC_ENCODING_BYTES);
            push_row_field(512, CODEC_ENCODING_BYTES);
            push_row_field(512, CODEC_ENCODING_BYTES);
            push_row_field(8_448, CODEC_ENCODING_INDEX_132);
        }
        // Optional trailing shifted MTP pages (2 pages when `mtp_trailing_pages = true`).
        if include_mtp {
            let mult = if mtp_trailing_pages { 2 } else { 1 };
            push_row_field(32_768 * mult, CODEC_ENCODING_BFLOAT16);
            push_row_field(32_768 * mult, CODEC_ENCODING_BFLOAT16);
            push_row_field(8_448 * mult, CODEC_ENCODING_INDEX_132);
        }
        // `last_hidden` [3072] BF16 + `consumed_tokens` [1] i64.
        let _last_hidden = push_row_field(3_072 * 2, CODEC_ENCODING_BFLOAT16);
        let consumed_off = push_row_field(8, CODEC_ENCODING_BYTES);
        let row_bytes = align256(cursor);

        let geometry = CacheGeometry {
            page_tokens: 64,
            page_capacity: 1_024,
            row_capacity: 32,
            row: Plane {
                name: "state_pool".into(),
                address: 0x1000_0000,
                unit_bytes: row_bytes,
            },
            planes,
            placement: Default::default(),
            codec_fields,
            snapshot_pages: Vec::new(),
        };
        (geometry, expected_rec_spans, consumed_off)
    }

    #[test]
    fn mistral5_nemochonk_nano_arch_profile_32_gdp_spans_and_zero_rotation() {
        // 1. TP1 with depth-3 MTP enabled (`786_432` B per GDP layer × 32 layers).
        let (geom_tp1_mtp, exp_tp1_spans, exp_tp1_consumed) =
            build_mistral5_test_geometry(1, true, 3, true);
        let layout_tp1 = StateRowKvLinkLayout::from_geometry_and_contract(&geom_tp1_mtp, None);
        assert_eq!(
            layout_tp1.arch_profile,
            KvArchProfile::Mistral5NoPeGdp {
                gdp_head_elems: MISTRAL5_GDP_HEAD_ELEMS,
                has_mtp: true,
            }
        );
        assert_eq!(layout_tp1.arch_profile.recurrent_head_elems(), 8_192);
        assert!(layout_tp1.arch_profile.has_shifted_mtp());
        assert_eq!(layout_tp1.recurrent_spans.len(), 32);
        assert_eq!(layout_tp1.recurrent_spans, exp_tp1_spans);
        assert!(layout_tp1.recurrent_spans.iter().all(|&(_, len)| len == 786_432));
        assert_eq!(layout_tp1.consumed_tokens_offset, Some(exp_tp1_consumed));
        assert!(layout_tp1.qsa_raw_invalidate_spans.is_empty());
        assert!(layout_tp1.qsa_raw_anchor_offsets.is_empty());
        assert!(layout_tp1.local_ring_offsets.is_empty());

        // Every Mistral-5 KV / scale / index_k / MTP plane MUST route to PositionInvariant (0 RoPE!).
        for plane in &geom_tp1_mtp.planes {
            assert_eq!(
                classify_kv_plane_for_arch(&plane.name, layout_tp1.arch_profile),
                KvPlaneKind::PositionInvariant,
                "Mistral-5 NoPE plane {} must never be rotated as Qwen MRoPE",
                plane.name
            );
        }
        // Contrast: under QwenMrRope, `cache.block3.key` WOULD have been misclassified as MainKeyFp8!
        assert_eq!(
            classify_kv_plane_for_arch("cache.block3.key", KvArchProfile::QwenMrRope),
            KvPlaneKind::MainKeyFp8
        );

        // 2. TP2 plain without MTP (`393_216` B per GDP layer × 32 layers, `has_mtp = false`).
        let (geom_tp2_plain, exp_tp2_spans, exp_tp2_consumed) =
            build_mistral5_test_geometry(2, false, 0, false);
        let layout_tp2 = StateRowKvLinkLayout::from_geometry_and_contract(&geom_tp2_plain, None);
        assert_eq!(
            layout_tp2.arch_profile,
            KvArchProfile::Mistral5NoPeGdp {
                gdp_head_elems: MISTRAL5_GDP_HEAD_ELEMS,
                has_mtp: false,
            }
        );
        assert!(!layout_tp2.arch_profile.has_shifted_mtp());
        assert_eq!(layout_tp2.recurrent_spans.len(), 32);
        assert_eq!(layout_tp2.recurrent_spans, exp_tp2_spans);
        assert!(layout_tp2.recurrent_spans.iter().all(|&(_, len)| len == 393_216));
        assert_eq!(layout_tp2.consumed_tokens_offset, Some(exp_tp2_consumed));
    }

    #[test]
    fn mistral5_gdp_8192_head_plan_and_lowdin_ortho_no_pair_merging() {
        // 1. Verify `build_gdn_ortho_head_plan` produces 768 × 8,192 heads at TP1 and
        //    384 × 8,192 heads at TP2 (NEVER collapsing into 12/6 fake 16,384-elem head pairs!).
        let (geom_tp1, _, _) = build_mistral5_test_geometry(1, true, 3, true);
        let layout_tp1 = StateRowKvLinkLayout::from_geometry_and_contract(&geom_tp1, None);
        let (offs_tp1, elems_tp1, max_tp1) = build_gdn_ortho_head_plan(&layout_tp1);
        assert_eq!(offs_tp1.len(), 32 * 24);
        assert_eq!(elems_tp1.len(), 32 * 24);
        assert_eq!(max_tp1, 8_192);
        assert!(elems_tp1.iter().all(|&e| e == 8_192));
        assert_eq!(offs_tp1[1] - offs_tp1[0], (8_192 * 4) as u64);

        let (geom_tp2, _, _) = build_mistral5_test_geometry(2, false, 0, false);
        let layout_tp2 = StateRowKvLinkLayout::from_geometry_and_contract(&geom_tp2, None);
        let (offs_tp2, elems_tp2, max_tp2) = build_gdn_ortho_head_plan(&layout_tp2);
        assert_eq!(offs_tp2.len(), 32 * 12);
        assert_eq!(max_tp2, 8_192);
        assert!(elems_tp2.iter().all(|&e| e == 8_192));

        // 2. Construct a compact 1-layer, 2-head GDP row (`2 × 8_192 = 16_384` f32s = 65_536 B):
        //    NOTE: `16_384` is an exact multiple of `GDN_RECURRENT_HEAD_ELEMS` (`16_384`), so
        //    Bug C (Qwen 16_384 fallback) would merge head 0 and head 1 into ONE 16_384-elem head!
        let conv_off = 0u64;
        let conv_bytes = 256u64;
        let rec_off = 256u64;
        let rec_elems = 2 * MISTRAL5_GDP_HEAD_ELEMS;
        let rec_bytes = (rec_elems * 4) as u64;
        let mtp_off = rec_off + rec_bytes;
        let mtp_bytes = 256u64;
        let consumed_off = mtp_off + mtp_bytes;
        let row_len = (consumed_off + 256) as usize;

        let layout = StateRowKvLinkLayout {
            arch_profile: KvArchProfile::Mistral5NoPeGdp {
                gdp_head_elems: MISTRAL5_GDP_HEAD_ELEMS,
                has_mtp: true,
            },
            recurrent_spans: vec![(rec_off, rec_bytes)],
            consumed_tokens_offset: Some(consumed_off),
            ..Default::default()
        };

        let mut warm_f32 = vec![0.0f32; rec_elems];
        let mut b0_f32 = vec![0.0f32; rec_elems];
        let mut b1_f32 = vec![0.0f32; rec_elems];
        // Give head 0 and head 1 deliberately distinct correlation regimes:
        // - Head 0: strongly aligned deltas (cos ~ 1.0)
        // - Head 1: orthogonal deltas (cos ~ 0.0)
        // Merging head 0 + head 1 into one 16,384-elem Gram matrix would corrupt both!
        for i in 0..MISTRAL5_GDP_HEAD_ELEMS {
            let x = ((i % 97) as f32 - 48.0) * 0.01;
            warm_f32[i] = 0.25 * x;
            b0_f32[i] = warm_f32[i] + x;
            b1_f32[i] = warm_f32[i] + 1.5 * x;

            let j = MISTRAL5_GDP_HEAD_ELEMS + i;
            warm_f32[j] = -0.1 * x;
            if i < MISTRAL5_GDP_HEAD_ELEMS / 2 {
                b0_f32[j] = warm_f32[j] + 2.0 * x;
                b1_f32[j] = warm_f32[j];
            } else {
                b0_f32[j] = warm_f32[j];
                b1_f32[j] = warm_f32[j] + 2.0 * x;
            }
        }

        let pack_row = |vals: &[f32], conv_tag: u8, mtp_tag: u8| -> Vec<u8> {
            let mut row = vec![0u8; row_len];
            row[conv_off as usize..(conv_off + conv_bytes) as usize].fill(conv_tag);
            for (chunk, &v) in row[rec_off as usize..(rec_off + rec_bytes) as usize]
                .chunks_exact_mut(4)
                .zip(vals.iter())
            {
                chunk.copy_from_slice(&v.to_le_bytes());
            }
            row[mtp_off as usize..(mtp_off + mtp_bytes) as usize].fill(mtp_tag);
            row
        };
        let warm_row = pack_row(&warm_f32, 0x11, 0x22);
        let brick0_row = pack_row(&b0_f32, 0x33, 0x44);
        let brick1_row = pack_row(&b1_f32, 0x55, 0x66);

        let mut dst_row = vec![0u8; row_len];
        compose_gdn_ortho_state_row_bytes(
            &mut dst_row,
            &[&brick0_row, &brick1_row],
            Some(&warm_row),
            &layout,
            true,
            1.0,
            131_072,
        )
        .unwrap();

        // Direct 8,192-elem reference must match bit-for-bit (<= 1e-6).
        let mut ref_8192 = vec![0.0f32; rec_elems];
        compose_gdn_ortho_heads(
            &mut ref_8192,
            &[&b0_f32, &b1_f32],
            Some(&warm_f32),
            MISTRAL5_GDP_HEAD_ELEMS,
            true,
        )
        .unwrap();
        let got_f32: Vec<f32> = dst_row[rec_off as usize..(rec_off + rec_bytes) as usize]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert!(
            test_max_abs_diff(&got_f32, &ref_8192) < 1e-6,
            "Mistral-5 GDP 8,192-elem Löwdin mismatch: {}",
            test_max_abs_diff(&got_f32, &ref_8192)
        );

        // And it MUST strictly differ from the buggy 16,384-elem merged-pair output!
        let mut buggy_16384 = vec![0.0f32; rec_elems];
        compose_gdn_ortho_heads(
            &mut buggy_16384,
            &[&b0_f32, &b1_f32],
            Some(&warm_f32),
            GDN_RECURRENT_HEAD_ELEMS,
            true,
        )
        .unwrap();
        assert!(
            test_max_abs_diff(&got_f32, &buggy_16384) > 1e-2,
            "expected distinct output vs buggy 16,384-elem head-pair merge"
        );

        // Last brick's conv1d and trailing shifted MTP pages are preserved; consumed_tokens stamped!
        assert_eq!(
            &dst_row[conv_off as usize..(conv_off + conv_bytes) as usize],
            &[0x55u8; 256]
        );
        assert_eq!(
            &dst_row[mtp_off as usize..(mtp_off + mtp_bytes) as usize],
            &[0x66u8; 256]
        );
        assert_eq!(
            i64::from_le_bytes(
                dst_row[consumed_off as usize..(consumed_off + 8) as usize]
                    .try_into()
                    .unwrap()
            ),
            131_072
        );
    }

    #[test]
    fn mistral5_shifted_mtp_draft_clamp_on_synthetic_attach() {
        use crate::scheduler::{
            KVLINK_DFLASH_REFRESH_STEPS, KVLINK_DFLASH_REFRESH_TAIL_THRESHOLD,
            dflash_refresh_steps_for_attach, speculative_refresh_steps_for_attach,
        };
        // Non-synthetic requests are never clamped (even with shifted MTP).
        assert_eq!(speculative_refresh_steps_for_attach(false, 0, true), 0);
        assert_eq!(speculative_refresh_steps_for_attach(false, 64, true), 0);

        // Mistral-5 shifted MTP (`has_shifted_mtp = true`) clamps 2 steps on synthetic attach
        // for both short tails (< 16) and longer tails (>= 16) as P0 safe seam default.
        assert_eq!(
            speculative_refresh_steps_for_attach(true, 4, true),
            KVLINK_DFLASH_REFRESH_STEPS
        );
        assert_eq!(
            speculative_refresh_steps_for_attach(true, KVLINK_DFLASH_REFRESH_TAIL_THRESHOLD + 64, true),
            KVLINK_DFLASH_REFRESH_STEPS
        );
        assert_eq!(KVLINK_DFLASH_REFRESH_STEPS, 2);

        // Non-shifted DFlash2 (`has_shifted_mtp = false`) preserves exact `< 16` threshold.
        assert_eq!(
            dflash_refresh_steps_for_attach(true, KVLINK_DFLASH_REFRESH_TAIL_THRESHOLD - 1),
            KVLINK_DFLASH_REFRESH_STEPS
        );
        assert_eq!(
            dflash_refresh_steps_for_attach(true, KVLINK_DFLASH_REFRESH_TAIL_THRESHOLD),
            0
        );
    }
}
