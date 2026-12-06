/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! KVLink Phase 2: VRAM-resident SM120 `KVB2-FP8` GPU-to-GPU brick compose engine,
//! `BrickRegistry` with `core_parameters` manifold isolation, and `/v1/kv/*` DTOs.

use std::{
    collections::HashMap,
    ffi::{CStr, c_void},
};

use blake2::{Blake2b, Digest, digest::consts::U16};
use flare_selene::{CacheGeometry, CheckpointId, PageId, StateSlotId};

use crate::{
    Error, ExecutionError, Result,
    cuda::{DeviceBuffer, Event, LoadedModule, Stream},
    model::CoreParameters,
};

/// Pre-compiled 0-spill SM120 (`sm_120a`) CUDA cubin implementing:
/// - `kvb2_mount_k_mrope_fp8`
/// - `kvb2_shift_compressed_k_mrope`
/// - `kvb2_compose_gdn_state`
pub const KVB2_FP8_MROPE_SHIFT_CUBIN: &[u8] = include_bytes!("kvlink/kvb2_fp8_mrope_shift.cubin");

/// Default page alignment (`64` tokens = `16 × kpool(4)` records).
pub const KVLINK_PAGE_TOKENS: usize = 64;
/// Default normalized `DECAY_BLEND` weight `gamma` for GDN `S` composition.
pub const DEFAULT_DECAY_BLEND_GAMMA: f32 = 0.65;
/// Default Qwen4 partial RoPE rotary dim (`25%` of `head_dim = 256`).
pub const QWEN4_ROTARY_DIM: i32 = 64;
/// Default Qwen4 RoPE theta (`1e7`).
pub const QWEN4_ROPE_THETA: f32 = 1e7;
/// Default Qwen4 interleaved 3-axis MRoPE sections `(11, 11, 10)`.
pub const QWEN4_MROPE_SECTIONS: [i32; 3] = [11, 11, 10];
/// Default Qwen4 QSA `compressed_k_cache` records per 64-token page (`64 / 4 = 16`).
pub const QWEN4_COMPRESSED_RECORDS_PER_PAGE: i32 = 16;

/// ELF machine ID for NVIDIA CUDA cubins (`EM_CUDA`).
const EM_CUDA: u16 = 190;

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

/// VRAM-resident extracted brick metadata stored inside [`BrickRegistry`].
#[derive(Clone, Debug, PartialEq)]
pub struct BrickRecord {
    pub brick_id: String,
    pub page_ids: Vec<PageId>,
    pub state_slot_id: StateSlotId,
    pub checkpoint_id: Option<CheckpointId>,
    /// Starting token position at which this brick was originally prefilled (e.g. primer length).
    pub orig_pos_offset: u64,
    pub n_tokens: u64,
    pub tokens: Vec<u32>,
    pub core_parameters: CoreParameters,
    pub core_parameters_digest: [u8; 16],
    pub aligned_64: bool,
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
        let aligned_64 = n_tokens > 0 && n_tokens.is_multiple_of(KVLINK_PAGE_TOKENS as u64);
        Self {
            brick_id: brick_id.into(),
            page_ids,
            state_slot_id,
            checkpoint_id,
            orig_pos_offset,
            n_tokens,
            tokens,
            core_parameters,
            core_parameters_digest: digest,
            aligned_64,
        }
    }
}

/// VRAM-resident registry of extracted `.kvb` bricks with strict `core_parameters` isolation.
#[derive(Clone, Debug, Default)]
pub struct BrickRegistry {
    bricks: HashMap<String, BrickRecord>,
}

impl BrickRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, record: BrickRecord) -> Result<()> {
        if record.brick_id.trim().is_empty() {
            return Err("brick_id must be nonempty".into());
        }
        if record.n_tokens == 0 {
            return Err("extracted brick must contain at least one token".into());
        }
        if !record.aligned_64 || !record.n_tokens.is_multiple_of(KVLINK_PAGE_TOKENS as u64) {
            return Err(format!(
                "brick {:?} length {} must be 64-token page aligned (kpool=4)",
                record.brick_id, record.n_tokens
            )
            .into());
        }
        let expected_pages = (record.n_tokens / KVLINK_PAGE_TOKENS as u64) as usize;
        if record.page_ids.len() != expected_pages {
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
        self.bricks.insert(record.brick_id.clone(), record);
        Ok(())
    }

    pub fn get(&self, brick_id: &str) -> Option<&BrickRecord> {
        self.bricks.get(brick_id)
    }

    pub fn remove(&mut self, brick_id: &str) -> Option<BrickRecord> {
        self.bricks.remove(brick_id)
    }

    pub fn len(&self) -> usize {
        self.bricks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bricks.is_empty()
    }

    /// Resolves `brick_ids` for a mount operation, strictly rejecting missing bricks or
    /// any brick whose `core_parameters` (e.g. `steering_scale`) differs from `expected_params`.
    pub fn resolve_for_mount(
        &self,
        brick_ids: &[String],
        expected_params: &CoreParameters,
    ) -> Result<Vec<BrickRecord>> {
        if brick_ids.is_empty() {
            return Err("brick_ids must be nonempty".into());
        }
        let expected_digest = core_parameters_digest(expected_params);
        let mut resolved = Vec::with_capacity(brick_ids.len());
        for id in brick_ids {
            let brick = self
                .bricks
                .get(id)
                .ok_or_else(|| format!("unknown brick_id {id:?} in BrickRegistry"))?;
            if brick.core_parameters_digest != expected_digest {
                return Err(format!(
                    "core_parameters mismatch for brick {:?}: cross-manifold mount rejected (expected {:?}, brick has {:?})",
                    id, expected_params, brick.core_parameters
                )
                .into());
            }
            resolved.push(brick.clone());
        }
        Ok(resolved)
    }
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

struct LoadedKvLinkKernels {
    _module: LoadedModule,
    fn_mount_k_mrope_fp8: usize,
    fn_shift_compressed_k_mrope: usize,
    fn_compose_gdn_state: usize,
    stream: Stream,
    sync_event: Event,
    d_page_table: Option<DeviceBuffer>,
    d_page_table_cap: usize,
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
            self.loaded = Some(LoadedKvLinkKernels {
                _module: module,
                fn_mount_k_mrope_fp8,
                fn_shift_compressed_k_mrope,
                fn_compose_gdn_state,
                stream,
                sync_event,
                d_page_table: None,
                d_page_table_cap: 0,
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

    /// Composes `bricks` GPU-to-GPU directly into `dst_pages` and `dst_slot` using
    /// `geometry`, executing MRoPE shifts on `compressed_k_cache` planes when a brick's
    /// target position differs from `orig_pos_offset`, composing `STATE_ROWS` via
    /// `kvb2_compose_gdn_state`, and performing an explicit event sync before returning.
    ///
    /// # Safety
    /// `geometry` plane/row addresses and all page/state slot IDs must be valid live
    /// GPU allocations in this composer's CUDA context.
    pub unsafe fn compose_bricks_gpu(
        &mut self,
        geometry: &CacheGeometry,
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

        // 1. Copy every KV plane GPU-to-GPU into destination pages, applying in-place
        //    MRoPE delta shifts on `compressed_k` planes when `pos_target != orig_pos_offset`.
        let mut dst_cursor = 0usize;
        let mut pos_target = 0i64;
        for brick in bricks {
            let brick_pages = brick.page_ids.len();
            let dst_slice = &dst_pages[dst_cursor..dst_cursor + brick_pages];
            unsafe {
                self.copy_pages_dtod(geometry, &brick.page_ids, dst_slice)?;
            }
            let delta = pos_target - brick.orig_pos_offset as i64;
            if delta != 0 {
                // Shift any `compressed_k` plane pages in place on the destination pages.
                for plane in &geometry.planes {
                    if !plane.name.contains("compressed_k") {
                        continue;
                    }
                    let recs_per_page = QWEN4_COMPRESSED_RECORDS_PER_PAGE;
                    // Each BF16 record holds `compressed_head_dim` elements (2 bytes each).
                    let bytes_per_record = plane.unit_bytes / recs_per_page as u64;
                    let compressed_head_dim = (bytes_per_record / 2) as i32;
                    if compressed_head_dim < QWEN4_ROTARY_DIM {
                        continue;
                    }
                    for &dst_page in dst_slice {
                        let page_addr = plane
                            .address
                            .checked_add(u64::from(dst_page.0) * plane.unit_bytes)
                            .ok_or("compressed_k page address overflow")?;
                        unsafe {
                            self.launch_shift_compressed_k_mrope(&ShiftCompressedKMropeArgs {
                                src_compressed_k: page_addr,
                                dst_compressed_k: page_addr,
                                dst_page_table: 0,
                                delta_pos_3d: 0,
                                pos_target,
                                orig_pos_offset: brick.orig_pos_offset as i64,
                                n_records: recs_per_page,
                                records_per_page: recs_per_page,
                                n_heads: 1,
                                compressed_head_dim,
                                rotary_dim: QWEN4_ROTARY_DIM,
                                rope_theta: QWEN4_ROPE_THETA,
                                mrope_s0: QWEN4_MROPE_SECTIONS[0],
                                mrope_s1: QWEN4_MROPE_SECTIONS[1],
                                mrope_s2: QWEN4_MROPE_SECTIONS[2],
                            })?;
                        }
                    }
                }
            }
            pos_target += brick.n_tokens as i64;
            dst_cursor += brick_pages;
        }

        // 2. Compose STATE_ROWS into `dst_slot`.
        let row_bytes = geometry.row.unit_bytes;
        let row_bytes_usize =
            usize::try_from(row_bytes).map_err(|_| "STATE_ROWS unit_bytes exceeds usize")?;
        let dst_row_addr = geometry
            .row
            .address
            .checked_add(u64::from(dst_slot.0) * row_bytes)
            .ok_or("destination state row address overflow")?;
        let last_slot = bricks.last().unwrap().state_slot_id;
        let last_row_addr = geometry
            .row
            .address
            .checked_add(u64::from(last_slot.0) * row_bytes)
            .ok_or("last brick state row address overflow")?;

        // Copy full row metadata from the last brick first, then compose the FP32 recurrent slice.
        {
            let loaded = self.ensure_loaded()?;
            unsafe {
                loaded
                    .stream
                    .copy_dtod_async(dst_row_addr, last_row_addr, row_bytes_usize)?;
            }
        }

        // Qwen4 GDN recurrent block is FP32 (`4`-byte elements); compose over the aligned FP32 count.
        let n_fp32 = (row_bytes / 4) as i64;
        if n_fp32 > 0 {
            match mode {
                ComposeMode::NaiveZero => unsafe {
                    self.launch_compose_gdn_state(&ComposeGdnStateArgs {
                        dst_recurrent: dst_row_addr,
                        src_a_recurrent: 0,
                        src_b_recurrent: 0,
                        n_elements: n_fp32,
                        mode: ComposeMode::NaiveZero,
                        renorm_scale: 1.0,
                    })?;
                },
                ComposeMode::NaiveLast => unsafe {
                    self.launch_compose_gdn_state(&ComposeGdnStateArgs {
                        dst_recurrent: dst_row_addr,
                        src_a_recurrent: 0,
                        src_b_recurrent: last_row_addr,
                        n_elements: n_fp32,
                        mode: ComposeMode::NaiveLast,
                        renorm_scale: 1.0,
                    })?;
                },
                ComposeMode::DecayBlend { gamma } => {
                    if bricks.len() == 1 {
                        unsafe {
                            self.launch_compose_gdn_state(&ComposeGdnStateArgs {
                                dst_recurrent: dst_row_addr,
                                src_a_recurrent: 0,
                                src_b_recurrent: last_row_addr,
                                n_elements: n_fp32,
                                mode: ComposeMode::NaiveLast,
                                renorm_scale: 1.0,
                            })?;
                        }
                    } else {
                        // Seed `dst` from brick 0, then iteratively fold bricks 1..N with
                        // normalized convex `DECAY_BLEND(gamma)` weights summing to 1.0.
                        let first_row_addr = geometry
                            .row
                            .address
                            .checked_add(u64::from(bricks[0].state_slot_id.0) * row_bytes)
                            .ok_or("first brick state row address overflow")?;
                        {
                            let loaded = self.ensure_loaded()?;
                            unsafe {
                                loaded.stream.copy_dtod_async(
                                    dst_row_addr,
                                    first_row_addr,
                                    row_bytes_usize,
                                )?;
                            }
                        }
                        for brick in &bricks[1..] {
                            let src_b = geometry
                                .row
                                .address
                                .checked_add(u64::from(brick.state_slot_id.0) * row_bytes)
                                .ok_or("brick state row address overflow")?;
                            unsafe {
                                self.launch_compose_gdn_state(&ComposeGdnStateArgs {
                                    dst_recurrent: dst_row_addr,
                                    src_a_recurrent: dst_row_addr,
                                    src_b_recurrent: src_b,
                                    n_elements: n_fp32,
                                    mode: ComposeMode::DecayBlend { gamma },
                                    renorm_scale: 1.0,
                                })?;
                            }
                        }
                    }
                }
            }
        }

        // 3. Explicit stream event sync before returning (Guard A: zero race before publish).
        self.synchronize()?;
        Ok(())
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
