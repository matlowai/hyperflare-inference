/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! KVLink control-plane orchestration extracted cleanly out of `runtime.rs`:
//! - `ModelRuntime` async client methods (`/v1/kv/{bricks,extract,mount,patch,evict,offload,reload}`
//!   plus atomic inline ephemeral view mount & RAII release)
//! - `Worker` handlers (`KvLinkWorkerState`, hard `SSD = OFF` HTTP 403 gate, `BrickState::Stripped`,
//!   tier-aware GDSF Host RAM eviction, ephemeral view auto-cull at `refcount == 0`,
//!   `finalize_kv_extract`, synthetic attach resolution, mid-decode rebase/rewind, and loop break).

use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
};

use tokio::sync::{mpsc as async_mpsc, oneshot};

use super::{
    GenerationEvent, Incoming, LoopBreakPark, ModelRuntime, Prompt, RebasedTokens, RequestOutcome,
    RestoreWait, RewoundTokens, Worker, format_ruled_out_marker, rebase_message_boundaries,
    splice_rebased_prefix_tokens, splice_rewind_dead_branch_tokens, trim_incomplete_utf8_tail,
};
use crate::{
    AdmissionError, Error, ExecutionError, Failure, Result,
    model::SamplingParameters,
};

pub(super) struct PendingKvExtract {
    pub brick_id: String,
    pub primer_len: usize,
    pub body_tokens: Vec<u32>,
    pub core_parameters: crate::model::CoreParameters,
    pub immutable: bool,
    pub started: std::time::Instant,
    pub _events_rx: async_mpsc::Receiver<GenerationEvent>,
    pub reply: oneshot::Sender<Result<crate::kvlink::KvExtractResponse>>,
}

pub(super) enum KvControlCommand {
    Bricks {
        reply: oneshot::Sender<Result<crate::kvlink::KvBricksInventoryResponse>>,
    },
    Extract {
        brick_id: String,
        primer_len: usize,
        body_tokens: Vec<u32>,
        immutable: bool,
        prompt: Prompt,
        started: std::time::Instant,
        reply: oneshot::Sender<Result<crate::kvlink::KvExtractResponse>>,
    },
    Mount {
        request: crate::kvlink::KvMountRequest,
        core_parameters: crate::model::CoreParameters,
        ephemeral: bool,
        cache_manifest: bool,
        started: std::time::Instant,
        reply: oneshot::Sender<Result<crate::kvlink::KvMountResponse>>,
    },
    ReleaseView {
        checkpoint_handle: String,
    },
    ReleaseManifestView {
        checkpoint_handle: String,
    },
    Patch {
        request: crate::kvlink::KvPatchRequest,
        core_parameters: crate::model::CoreParameters,
        replacement_tokens: Option<Vec<u32>>,
        started: std::time::Instant,
        reply: oneshot::Sender<Result<crate::kvlink::KvPatchResponse>>,
    },
    Evict {
        request: crate::kvlink::KvEvictRequest,
        reply: oneshot::Sender<Result<crate::kvlink::KvEvictResponse>>,
    },
    Offload {
        request: crate::kvlink::KvOffloadRequest,
        started: std::time::Instant,
        reply: oneshot::Sender<Result<crate::kvlink::KvOffloadResponse>>,
    },
    Reload {
        request: crate::kvlink::KvReloadRequest,
        started: std::time::Instant,
        reply: oneshot::Sender<Result<crate::kvlink::KvReloadResponse>>,
    },
    RegisterKvb3 {
        request: crate::kvlink::KvRegisterKvb3Request,
        core_parameters: crate::model::CoreParameters,
        reply: oneshot::Sender<Result<crate::kvlink::KvRegisterKvb3Response>>,
    },
    LoraScale {
        scale: f32,
        reply: oneshot::Sender<Result<crate::kvlink::LoraScaleResponse>>,
    },
}

/// Consolidated KVLink runtime state held behind a single field on `Worker<'a>`.
#[derive(Default)]
pub(super) struct KvLinkWorkerState {
    pub receiver: Option<mpsc::Receiver<KvControlCommand>>,
    pub bricks: crate::kvlink::BrickRegistry,
    pub composer: Option<crate::kvlink::KvLinkGpuComposer>,
    pub geometry: Option<flare_selene::CacheGeometry>,
    pub state_layout: crate::kvlink::StateRowKvLinkLayout,
    pub tbw: crate::kvlink::RollingTbwTracker,
    /// Opt-in NVMe offload directory under `/mnt/weights` (`None` = SSD OFF by default).
    pub nvme_offload_dir: Option<PathBuf>,
    /// Optional post-load in-place VRAM LoRA patcher (mutated only while GPU worker is idle).
    #[cfg(feature = "runtime-core")]
    pub lora_patcher: Option<Arc<Mutex<crate::runtime_core::LoraPatcher>>>,
    /// Monotonically non-decreasing GDSF eviction clock for Host RAM bricks.
    pub ram_gdsf_clock: f64,
    /// Refcounted ephemeral inline-mounted view checkpoints (auto-culled at `refcount == 0`).
    pub ephemeral_views: crate::kvlink::EphemeralViewTracker,
    /// Bounded LRU cache of `H_bus` manifest root views backing `(H_bus, tail_token_ids)`
    /// linear prefix caching behind `kvlink_brick_ids + kvlink_tail_only=true`.
    pub manifest_views: crate::kvlink::ManifestViewCache,
    pub synthetic_tokens: HashMap<String, Vec<u32>>,
    pub synthetic_params: HashMap<String, [u8; 16]>,
}

const NVME_DISABLED_ERROR_MSG: &str = "KVLink NVMe offload is disabled by default (0 B/day consumer SSD wear); restart flare with --kvlink-nvme-offload-dir <path under /mnt/weights> to opt in";

impl ModelRuntime {
    fn send_kv_command(&self, cmd: KvControlCommand) -> Result<()> {
        if !self.healthy() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared model runtime is unavailable",
            ));
        }
        self.kv_sender.send(cmd).map_err(|_| {
            Error::execution(
                ExecutionError::Closed,
                "model worker stopped before handling kvlink command",
            )
        })
    }

    pub async fn kv_extract(
        &self,
        request: crate::kvlink::KvExtractRequest,
        frontend: &crate::frontend::Frontend,
    ) -> Result<crate::kvlink::KvExtractResponse> {
        let started = std::time::Instant::now();
        if request.brick_id.trim().is_empty() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "brick_id must be nonempty",
            ));
        }
        let core_parameters = self
            .config
            .contract
            .resolve_core_parameters(&request.core_parameters)
            .map_err(|e| e.admission_context(AdmissionError::Invalid))?;
        let page_tokens = self.config.contract.cache.page_tokens.max(1);
        // Guard C: encode raw file/code text strictly with `encode_ordinary` (`parse_special = false`)
        // so source-code strings like `<|im_end|>` or `</think>` never inject fake control tokens.
        let mut primer_raw = match (&request.primer_tokens, &request.primer_text) {
            (Some(tokens), _) => tokens.clone(),
            (None, Some(text)) if !text.is_empty() => frontend
                .encode_ordinary(text)
                .map_err(|e| e.admission_context(AdmissionError::Invalid))?,
            _ => Vec::new(),
        };
        let mut body_raw = match (&request.body_tokens, &request.body_text) {
            (Some(tokens), _) => tokens.clone(),
            (None, Some(text)) => frontend
                .encode_ordinary(text)
                .map_err(|e| e.admission_context(AdmissionError::Invalid))?,
            (None, None) => {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "kv/extract requires body_tokens or body_text",
                ));
            }
        };
        if body_raw.is_empty() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "kv/extract body must be nonempty",
            ));
        }
        if let Some(sys) = request.chat_prefix_system.as_deref() {
            let mut chat_prefix =
                super::super::request::render_chat_prefix_for_system(frontend, sys)
                    .map_err(|e| e.admission_context(AdmissionError::Invalid))?;
            if !primer_raw.is_empty() {
                chat_prefix.extend(primer_raw);
                primer_raw = chat_prefix;
            } else {
                chat_prefix.extend(body_raw);
                body_raw = chat_prefix;
            }
        }
        let primer = if primer_raw.is_empty() {
            Vec::new()
        } else {
            crate::kvlink::BpeValidPagePadder::pad(frontend, &primer_raw, page_tokens)
                .map_err(|e| e.admission_context(AdmissionError::Invalid))?
        };
        let body = crate::kvlink::BpeValidPagePadder::pad(frontend, &body_raw, page_tokens)
            .map_err(|e| e.admission_context(AdmissionError::Invalid))?;
        let primer_len = primer.len();
        let endpoint_len = primer_len + body.len();
        let sentinel =
            crate::kvlink::BpeValidPagePadder::sentinel_token(frontend, body.last().copied());
        let mut tokens = Vec::with_capacity(endpoint_len + 1);
        tokens.extend_from_slice(&primer);
        tokens.extend_from_slice(&body);
        tokens.push(sentinel);
        if tokens.len() + 1 > self.config.limits.max_sequence_tokens {
            return Err(Error::admission(
                AdmissionError::Context,
                "kv/extract sequence exceeds model context",
            ));
        }
        if tokens
            .iter()
            .any(|&id| id as usize >= self.config.contract.vocabulary)
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "kv/extract token IDs exceed model vocabulary",
            ));
        }
        let mut message_boundaries = Vec::new();
        if primer_len > 0 && primer_len < endpoint_len {
            message_boundaries.push(primer_len);
        }
        message_boundaries.push(endpoint_len);
        let data = crate::model::PromptData {
            positions: (0..tokens.len()).map(|i| [i as i64; 3]).collect(),
            vision_token_indices: vec![-1; tokens.len()],
            spans: Vec::new(),
        };
        let prompt = Prompt {
            tokens,
            message_boundaries,
            data,
            conditioned_inputs: Vec::new(),
            conditioning: Vec::new(),
            sampling: SamplingParameters {
                top_k: 1,
                ..Default::default()
            },
            core_parameters,
            max_new_tokens: 1,
            reasoning_cut: None,
            loop_breaker: None,
            loop_breaker_profile: Default::default(),
            wait_fork_governor: None,
            stop_sequences: Vec::new(),
            stop_strings: Vec::new(),
            grammar: None,
            grammar_reasoning: None,
            ignore_eos: true,
            logprobs: false,
            internal_logprobs: false,
            logprob_token_ids: Vec::new(),
            prompt_logprobs: false,
            preserve_message_anchor: false,
            force_boundary_snapshots: true,
            skip_host_prefix_offload: true,
            include_loop_telemetry: false,
            loop_telemetry_output: None,
            kvlink_checkpoint_id: None,
            kvlink_tail_only: false,
            kvlink_tail_cache: false,
            explicit_output_limit: false,
        };
        let (reply_tx, reply_rx) = oneshot::channel();
        self.send_kv_command(KvControlCommand::Extract {
            brick_id: request.brick_id,
            primer_len,
            body_tokens: body,
            immutable: request.immutable,
            prompt,
            started,
            reply: reply_tx,
        })?;
        reply_rx.await.map_err(|_| {
            Error::execution(
                ExecutionError::Worker,
                "model worker closed before completing kv/extract",
            )
        })?
    }

    pub async fn kv_mount(
        &self,
        request: crate::kvlink::KvMountRequest,
    ) -> Result<crate::kvlink::KvMountResponse> {
        self.kv_mount_mode(request, false, false).await
    }

    /// Atomically composes and pins an ephemeral inline View checkpoint (`refcount = 1`) for
    /// `/v1/chat/completions` with `kvlink_brick_ids`, preventing any mount->chat eviction race.
    pub async fn kv_mount_ephemeral(
        &self,
        request: crate::kvlink::KvMountRequest,
    ) -> Result<crate::kvlink::KvMountResponse> {
        self.kv_mount_mode(request, true, false).await
    }

    /// Borrows a cached `H_bus` manifest root view (or composes + pins one into the bounded
    /// `ManifestViewCache` LRU) for `/v1/chat/completions` with `kvlink_brick_ids` +
    /// `kvlink_tail_only = true`, enabling `(H_bus, tail_token_ids)` linear prefix caching.
    pub async fn kv_mount_cached_manifest(
        &self,
        request: crate::kvlink::KvMountRequest,
    ) -> Result<crate::kvlink::KvMountResponse> {
        self.kv_mount_mode(request, false, true).await
    }

    async fn kv_mount_mode(
        &self,
        request: crate::kvlink::KvMountRequest,
        ephemeral: bool,
        cache_manifest: bool,
    ) -> Result<crate::kvlink::KvMountResponse> {
        let started = std::time::Instant::now();
        if request.brick_ids.is_empty() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "brick_ids must be nonempty",
            ));
        }
        crate::kvlink::ComposeMode::parse(&request.compose_mode, request.gamma)
            .map_err(|e| e.admission_context(AdmissionError::Invalid))?;
        let core_parameters = self
            .config
            .contract
            .resolve_core_parameters(&request.core_parameters)
            .map_err(|e| e.admission_context(AdmissionError::Invalid))?;
        let (reply_tx, reply_rx) = oneshot::channel();
        self.send_kv_command(KvControlCommand::Mount {
            request,
            core_parameters,
            ephemeral,
            cache_manifest,
            started,
            reply: reply_tx,
        })?;
        reply_rx.await.map_err(|_| {
            Error::execution(
                ExecutionError::Worker,
                "model worker closed before completing kv/mount",
            )
        })?
    }

    /// Fire-and-forget release of an ephemeral inline View checkpoint (invoked from `Drop`).
    pub fn kv_release_view(&self, checkpoint_handle: String) {
        if self.healthy() {
            let _ = self.kv_sender.send(KvControlCommand::ReleaseView {
                checkpoint_handle,
            });
        }
    }

    /// Fire-and-forget release of a cached `H_bus` manifest root borrow (invoked from `Drop`).
    pub fn kv_release_manifest_view(&self, checkpoint_handle: String) {
        if self.healthy() {
            let _ = self.kv_sender.send(KvControlCommand::ReleaseManifestView {
                checkpoint_handle,
            });
        }
    }

    pub async fn kv_patch(
        &self,
        request: crate::kvlink::KvPatchRequest,
        frontend: &crate::frontend::Frontend,
    ) -> Result<crate::kvlink::KvPatchResponse> {
        let started = std::time::Instant::now();
        if request.base_checkpoint_id.trim().is_empty() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "base_checkpoint_id must be nonempty",
            ));
        }
        let core_parameters = self
            .config
            .contract
            .resolve_core_parameters(&request.core_parameters)
            .map_err(|e| e.admission_context(AdmissionError::Invalid))?;
        let page_tokens = self.config.contract.cache.page_tokens.max(1);
        let replacement_tokens = if request.replacement_brick_id.is_some() {
            None
        } else if let Some(tokens) = &request.replacement_tokens {
            if tokens.is_empty() {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "replacement_tokens must be nonempty",
                ));
            }
            Some(
                crate::kvlink::BpeValidPagePadder::pad(frontend, tokens, page_tokens)
                    .map_err(|e| e.admission_context(AdmissionError::Invalid))?,
            )
        } else if let Some(text) = &request.replacement_text {
            let encoded = frontend
                .encode_ordinary(text)
                .map_err(|e| e.admission_context(AdmissionError::Invalid))?;
            if encoded.is_empty() {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "replacement_text must be nonempty",
                ));
            }
            Some(
                crate::kvlink::BpeValidPagePadder::pad(frontend, &encoded, page_tokens)
                    .map_err(|e| e.admission_context(AdmissionError::Invalid))?,
            )
        } else {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "kv/patch requires replacement_brick_id, replacement_text, or replacement_tokens",
            ));
        };
        let (reply_tx, reply_rx) = oneshot::channel();
        self.send_kv_command(KvControlCommand::Patch {
            request,
            core_parameters,
            replacement_tokens,
            started,
            reply: reply_tx,
        })?;
        reply_rx.await.map_err(|_| {
            Error::execution(
                ExecutionError::Worker,
                "model worker closed before completing kv/patch",
            )
        })?
    }

    pub async fn kv_evict(
        &self,
        request: crate::kvlink::KvEvictRequest,
    ) -> Result<crate::kvlink::KvEvictResponse> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.send_kv_command(KvControlCommand::Evict {
            request,
            reply: reply_tx,
        })?;
        reply_rx.await.map_err(|_| {
            Error::execution(
                ExecutionError::Worker,
                "model worker closed before completing kv/evict",
            )
        })?
    }

    pub async fn kv_bricks(&self) -> Result<crate::kvlink::KvBricksInventoryResponse> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.send_kv_command(KvControlCommand::Bricks { reply: reply_tx })?;
        reply_rx.await.map_err(|_| {
            Error::execution(
                ExecutionError::Worker,
                "model worker closed before completing kv/bricks",
            )
        })?
    }

    pub async fn kv_offload(
        &self,
        request: crate::kvlink::KvOffloadRequest,
    ) -> Result<crate::kvlink::KvOffloadResponse> {
        let started = std::time::Instant::now();
        if request.brick_ids.is_empty() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "brick_ids must be nonempty",
            ));
        }
        let target = crate::kvlink::BrickTier::parse_offload_target(&request.target)?;
        if target == crate::kvlink::BrickTier::Nvme {
            if self.kvlink_nvme_offload_dir.is_none() {
                return Err(Error::admission(
                    AdmissionError::Forbidden,
                    NVME_DISABLED_ERROR_MSG,
                ));
            }
            if !request.immutable {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "nvme offload requires immutable=true to protect SSD TBW",
                ));
            }
            if let Some(dir) = request.nvme_dir.as_deref() {
                crate::kvlink::validate_nvme_offload_dir(dir)?;
            }
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.send_kv_command(KvControlCommand::Offload {
            request,
            started,
            reply: reply_tx,
        })?;
        reply_rx.await.map_err(|_| {
            Error::execution(
                ExecutionError::Worker,
                "model worker closed before completing kv/offload",
            )
        })?
    }

    pub async fn kv_reload(
        &self,
        request: crate::kvlink::KvReloadRequest,
    ) -> Result<crate::kvlink::KvReloadResponse> {
        let started = std::time::Instant::now();
        if request.brick_ids.is_empty() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "brick_ids must be nonempty",
            ));
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.send_kv_command(KvControlCommand::Reload {
            request,
            started,
            reply: reply_tx,
        })?;
        reply_rx.await.map_err(|_| {
            Error::execution(
                ExecutionError::Worker,
                "model worker closed before completing kv/reload",
            )
        })?
    }

    pub async fn kv_register_kvb3(
        &self,
        request: crate::kvlink::KvRegisterKvb3Request,
    ) -> Result<crate::kvlink::KvRegisterKvb3Response> {
        if request.brick_id.trim().is_empty() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "brick_id must be nonempty",
            ));
        }
        if request.path.trim().is_empty() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "path must be nonempty",
            ));
        }
        let core_parameters = self
            .config
            .contract
            .resolve_core_parameters(&request.core_parameters)
            .map_err(|e| e.admission_context(AdmissionError::Invalid))?;
        let (reply_tx, reply_rx) = oneshot::channel();
        self.send_kv_command(KvControlCommand::RegisterKvb3 {
            request,
            core_parameters,
            reply: reply_tx,
        })?;
        reply_rx.await.map_err(|_| {
            Error::execution(
                ExecutionError::Worker,
                "model worker closed before completing kv/register_kvb3",
            )
        })?
    }

    pub fn lora_status(&self) -> crate::kvlink::LoraStatus {
        #[cfg(feature = "runtime-core")]
        if let Some(patcher) = &self.lora_patcher {
            return patcher.lock().unwrap_or_else(|e| e.into_inner()).status();
        }
        crate::kvlink::LoraStatus::disabled()
    }

    pub async fn lora_set_scale(&self, scale: f32) -> Result<crate::kvlink::LoraScaleResponse> {
        if !scale.is_finite() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "scale must be a finite float",
            ));
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.send_kv_command(KvControlCommand::LoraScale {
            scale,
            reply: reply_tx,
        })?;
        reply_rx.await.map_err(|_| {
            Error::execution(
                ExecutionError::Worker,
                "model worker closed before completing lora/scale",
            )
        })?
    }
}

impl<'a> Worker<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attach_kvlink(
        &mut self,
        kv_receiver: mpsc::Receiver<KvControlCommand>,
        geometry: Option<flare_selene::CacheGeometry>,
        context: usize,
        device: i32,
        nvme_offload_dir: Option<PathBuf>,
        #[cfg(feature = "runtime-core")]
        lora_patcher: Option<Arc<Mutex<crate::runtime_core::LoraPatcher>>>,
    ) {
        self.kvlink.receiver = Some(kv_receiver);
        self.kvlink.nvme_offload_dir = nvme_offload_dir;
        #[cfg(feature = "runtime-core")]
        {
            self.kvlink.lora_patcher = lora_patcher;
        }
        self.kvlink.state_layout = geometry
            .as_ref()
            .map(|g| {
                crate::kvlink::StateRowKvLinkLayout::from_geometry_and_contract(
                    g,
                    Some(&self.config.contract),
                )
            })
            .unwrap_or_default();
        self.kvlink.geometry = geometry;
        if context != 0 {
            self.kvlink.composer = Some(crate::kvlink::KvLinkGpuComposer::new(context, device));
        }
    }

    pub(super) fn drain_kv_commands(&mut self) -> Result<bool> {
        let mut commands = Vec::new();
        if let Some(receiver) = &self.kvlink.receiver {
            while let Ok(cmd) = receiver.try_recv() {
                commands.push(cmd);
            }
        }
        if commands.is_empty() {
            return Ok(false);
        }
        for cmd in commands {
            match cmd {
                KvControlCommand::Bricks { reply } => {
                    let result = Ok(self.handle_kv_bricks());
                    let _ = reply.send(result);
                }
                KvControlCommand::Extract {
                    brick_id,
                    primer_len,
                    body_tokens,
                    immutable,
                    prompt,
                    started,
                    reply,
                } => {
                    let core_parameters = prompt.core_parameters.clone();
                    let (events, events_rx) = async_mpsc::channel(16);
                    let (admission, _admitted) = oneshot::channel();
                    let (first_token, _first_ready) = oneshot::channel();
                    let cancelled = Arc::new(AtomicBool::new(false));
                    let failure = Arc::new(Mutex::new(None));
                    let metrics = Arc::new(super::super::metrics::Metrics::new(
                        self.config.limits.pages,
                        self.config.contract.cache.page_tokens,
                        self.config.decode_weight_bytes,
                        self.config.completion_token_capacity,
                    ));
                    let outcome = RequestOutcome::new(metrics.clone(), false);
                    let incoming = Incoming {
                        _capacity: None,
                        arrival_ns: super::super::observation::monotonic_ns(),
                        publications: Default::default(),
                        prompt_score_end: 0,
                        prompt_scored: 0,
                        prompt,
                        events,
                        admission: Mutex::new(Some(admission)),
                        first_token: std::cell::Cell::new(Some(first_token)),
                        cancelled,
                        failure,
                        outcome,
                        metrics,
                        observation: None,
                        host_lookup: false,
                        readmitted: false,
                        blocked: None,
                        pool_lookup: None,
                        pool_lookup_started: None,
                        pool_lookup_reissued: false,
                        host_lookup_outcome: None,
                        pool_plan: None,
                        restore_wait: RestoreWait::default(),
                        grammar_reasoning_mode: None,
                        parked_synthetic_handle: None,
                        pending_extract: Some(PendingKvExtract {
                            brick_id,
                            primer_len,
                            body_tokens,
                            core_parameters,
                            immutable,
                            started,
                            _events_rx: events_rx,
                            reply,
                        }),
                    };
                    self.pending.push_back(incoming);
                }
                KvControlCommand::Mount {
                    request,
                    core_parameters,
                    ephemeral,
                    cache_manifest,
                    started,
                    reply,
                } => {
                    let result = self.handle_kv_mount_inner(
                        request,
                        core_parameters,
                        ephemeral,
                        cache_manifest,
                        started,
                    );
                    let _ = reply.send(result);
                }
                KvControlCommand::ReleaseView { checkpoint_handle } => {
                    self.handle_kv_release_view(&checkpoint_handle);
                }
                KvControlCommand::ReleaseManifestView { checkpoint_handle } => {
                    self.handle_kv_release_manifest_view(&checkpoint_handle);
                }
                KvControlCommand::Patch {
                    request,
                    core_parameters,
                    replacement_tokens,
                    started,
                    reply,
                } => {
                    let result =
                        self.handle_kv_patch(request, core_parameters, replacement_tokens, started);
                    let _ = reply.send(result);
                }
                KvControlCommand::Evict { request, reply } => {
                    let result = self.handle_kv_evict(request);
                    let _ = reply.send(result);
                }
                KvControlCommand::Offload {
                    request,
                    started,
                    reply,
                } => {
                    let result = self.handle_kv_offload(request, started);
                    let _ = reply.send(result);
                }
                KvControlCommand::Reload {
                    request,
                    started,
                    reply,
                } => {
                    let result = self.handle_kv_reload(request, started);
                    let _ = reply.send(result);
                }
                KvControlCommand::RegisterKvb3 {
                    request,
                    core_parameters,
                    reply,
                } => {
                    let result = self.handle_kv_register_kvb3(request, core_parameters);
                    let _ = reply.send(result);
                }
                KvControlCommand::LoraScale { scale, reply } => {
                    let result = self.handle_lora_scale(scale);
                    let _ = reply.send(result);
                }
            }
        }
        Ok(true)
    }

    fn handle_lora_scale(&mut self, scale: f32) -> Result<crate::kvlink::LoraScaleResponse> {
        if !scale.is_finite() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "scale must be a finite float",
            ));
        }
        #[cfg(feature = "runtime-core")]
        {
            let Some(patcher) = self.kvlink.lora_patcher.as_ref() else {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "no LoRA adapter loaded; restart flare with --lora-peft <PATH>",
                ));
            };
            // Quiescence gate: NEVER mutate VRAM weights while any request or CUDA graph is active.
            if self.scheduler.stats().active_requests > 0
                || !self.pending.is_empty()
                || !self.parked.is_empty()
                || self.scheduler.assert_idle().is_err()
            {
                return Err(Error::admission(
                    AdmissionError::Conflict,
                    "cannot change LoRA scale while requests or GPU steps are active",
                ));
            }
            patcher
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .apply_scale(scale)
        }
        #[cfg(not(feature = "runtime-core"))]
        {
            let _ = scale;
            Err(Error::admission(
                AdmissionError::Invalid,
                "LoRA patching requires the runtime-core feature",
            ))
        }
    }

    /// Resolves `incoming.prompt.kvlink_checkpoint_id` (or an active `parked_synthetic_handle`
    /// from a checkpoint-preserving park) during `Worker::admit`, splicing the synthetic
    /// checkpoint's prefix tokens explicitly whenever `prompt.kvlink_tail_only && !readmitted`.
    pub(super) fn resolve_kvlink_synthetic_attach(
        &self,
        incoming: &mut Incoming,
    ) -> std::result::Result<Option<crate::cache::CheckpointId>, Error> {
        if let Some(parked_handle) = incoming.parked_synthetic_handle.as_deref() {
            if let Some(lookup) = self.scheduler.lookup_synthetic_checkpoint(parked_handle)?
                && incoming.prompt.tokens.len() >= lookup.consumed_tokens as usize
            {
                incoming.host_lookup = false;
                return Ok(lookup.checkpoint);
            }
        }
        let Some(handle) = incoming.prompt.kvlink_checkpoint_id.clone() else {
            return Ok(None);
        };
        let lookup = match self.scheduler.lookup_synthetic_checkpoint(&handle)? {
            Some(lookup) => lookup,
            None => {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!("unknown or unready kvlink_checkpoint_id {handle:?}"),
                ));
            }
        };
        let req_digest = crate::kvlink::core_parameters_digest(&incoming.prompt.core_parameters);
        if let Some(&expected_digest) = self.kvlink.synthetic_params.get(&handle)
            && expected_digest != req_digest
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "core_parameters mismatch for kvlink_checkpoint_id {handle:?}: cross-manifold attach rejected"
                ),
            ));
        }
        let consumed = lookup.consumed_tokens as usize;
        let prefix_tokens = self
            .kvlink
            .synthetic_tokens
            .get(&handle)
            .filter(|toks| toks.len() == consumed)
            .cloned()
            .unwrap_or_else(|| vec![0; consumed]);
        splice_kvlink_synthetic_prompt(
            &mut incoming.prompt,
            incoming.readmitted,
            &prefix_tokens,
            self.config.limits.max_sequence_tokens,
        )?;
        incoming.host_lookup = false;
        Ok(lookup.checkpoint)
    }

    fn handle_kv_mount_inner(
        &mut self,
        request: crate::kvlink::KvMountRequest,
        core_parameters: crate::model::CoreParameters,
        ephemeral: bool,
        cache_manifest: bool,
        started: std::time::Instant,
    ) -> Result<crate::kvlink::KvMountResponse> {
        let mode = crate::kvlink::ComposeMode::parse(&request.compose_mode, request.gamma)
            .map_err(|e| e.admission_context(AdmissionError::Invalid))?;
        let bricks = self
            .kvlink
            .bricks
            .resolve_for_mount(&request.brick_ids, &core_parameters)?;
        // Fail closed with HTTP 409 Conflict if tail is Stripped under `naive_last` or all
        // bricks are Stripped under `decay_blend` / `naive_zero`.
        crate::kvlink::validate_mount_states(&bricks, mode)?;

        let total_pages: usize = bricks.iter().map(|b| b.page_ids.len()).sum();
        let total_tokens: u64 = bricks.iter().map(|b| b.n_tokens).sum();
        if total_tokens as usize > self.config.limits.max_sequence_tokens {
            return Err(Error::admission(
                AdmissionError::Context,
                "mounted brick sequence exceeds model context",
            ));
        }
        let digest = crate::kvlink::core_parameters_digest(&core_parameters);

        let h_bus = if cache_manifest {
            let h_bus = crate::kvlink::compute_manifest_bus_hash(&bricks, mode, &core_parameters);
            if let Some(hit) = self.kvlink.manifest_views.borrow_hit(&h_bus, &bricks) {
                if self
                    .scheduler
                    .lookup_synthetic_checkpoint(&hit.checkpoint_handle)
                    .ok()
                    .flatten()
                    .is_some()
                {
                    let now_ms = crate::kvlink::unix_now_ms();
                    let gdsf_clock = self.kvlink.ram_gdsf_clock;
                    for brick in &bricks {
                        if let Some(rec) = self.kvlink.bricks.get_mut(&brick.brick_id) {
                            rec.freq = rec.freq.saturating_add(1);
                            rec.last_used_ms = now_ms;
                            rec.stamp_gdsf_h(gdsf_clock);
                        }
                    }
                    return Ok(crate::kvlink::KvMountResponse {
                        checkpoint_id: hit.checkpoint_handle,
                        total_tokens: hit.total_tokens,
                        n_pages: hit.n_pages,
                        compose_ms: started.elapsed().as_secs_f64() * 1000.0,
                    });
                }
                let _ = self
                    .kvlink
                    .manifest_views
                    .remove_active_by_handle(&hit.checkpoint_handle);
            }
            Some(h_bus)
        } else {
            None
        };

        // Zero-copy tail-borrowing fast path for single-brick `orig_pos_offset == 0` under
        // `naive_last` when NOT building a domain-separated cached `H_bus` manifest root.
        if !cache_manifest
            && mode == crate::kvlink::ComposeMode::NaiveLast
            && bricks.len() == 1
            && bricks[0].orig_pos_offset == 0
            && !bricks[0].state_stripped()
            && let (Some(cp_id), Some(existing_handle)) = (
                bricks[0].checkpoint_id,
                bricks[0].checkpoint_handle.as_ref(),
            )
            && self
                .scheduler
                .lookup_synthetic_checkpoint(existing_handle)
                .ok()
                .flatten()
                .is_some()
        {
            let handle = existing_handle.clone();
            if ephemeral {
                if self.kvlink.ephemeral_views.register(handle.clone(), cp_id) {
                    if let Err(error) = self.scheduler.pin_checkpoint(cp_id) {
                        let _ = self.kvlink.ephemeral_views.release(&handle);
                        return Err(error);
                    }
                }
            }
            let now_ms = crate::kvlink::unix_now_ms();
            let gdsf_clock = self.kvlink.ram_gdsf_clock;
            if let Some(rec) = self.kvlink.bricks.get_mut(&bricks[0].brick_id) {
                rec.freq = rec.freq.saturating_add(1);
                rec.last_used_ms = now_ms;
                rec.stamp_gdsf_h(gdsf_clock);
            }
            self.kvlink
                .synthetic_tokens
                .entry(handle.clone())
                .or_insert_with(|| bricks[0].tokens.clone());
            self.kvlink.synthetic_params.entry(handle.clone()).or_insert(digest);
            return Ok(crate::kvlink::KvMountResponse {
                checkpoint_id: handle,
                total_tokens,
                n_pages: total_pages,
                compose_ms: started.elapsed().as_secs_f64() * 1000.0,
            });
        }

        let (dst_pages, dst_snaps) = self.scheduler.allocate_kvlink_storage(total_pages, 1)?;
        let dst_snap = dst_snaps[0];
        let dst_slot = self.scheduler.snapshot_slot(dst_snap);
        if let (Some(geometry), Some(composer)) =
            (&self.kvlink.geometry, &mut self.kvlink.composer)
        {
            if let Err(error) = unsafe {
                composer.compose_bricks_gpu(
                    geometry,
                    &self.kvlink.state_layout,
                    &bricks,
                    &dst_pages,
                    dst_slot,
                    mode,
                )
            } {
                self.scheduler
                    .release_kvlink_storage(dst_pages, vec![dst_snap]);
                return Err(error);
            }
        }
        let (cp_id, handle) = match self.scheduler.publish_synthetic_checkpoint(
            None,
            &dst_pages,
            crate::cache::StateSnapshot {
                id: dst_snap,
                consumed_tokens: total_tokens,
            },
            digest,
        ) {
            Ok(published) => published,
            Err(error) => {
                self.scheduler
                    .release_kvlink_storage(dst_pages, vec![dst_snap]);
                return Err(error);
            }
        };
        if let Some(h_bus) = h_bus {
            if let Err(error) = self.scheduler.pin_checkpoint(cp_id) {
                let _ = self.scheduler.try_reclaim_unpinned_checkpoint(cp_id);
                return Err(error);
            }
            let evicted = self.kvlink.manifest_views.insert_and_borrow(
                h_bus,
                cp_id,
                handle.clone(),
                &bricks,
                total_tokens,
                total_pages,
            );
            self.reclaim_manifest_view_entries(evicted);
        } else if ephemeral {
            if self.kvlink.ephemeral_views.register(handle.clone(), cp_id) {
                if let Err(error) = self.scheduler.pin_checkpoint(cp_id) {
                    let _ = self.kvlink.ephemeral_views.release(&handle);
                    let _ = self.scheduler.try_reclaim_unpinned_checkpoint(cp_id);
                    return Err(error);
                }
            }
        }
        let now_ms = crate::kvlink::unix_now_ms();
        let gdsf_clock = self.kvlink.ram_gdsf_clock;
        let mut combined_tokens = Vec::with_capacity(total_tokens as usize);
        for brick in &bricks {
            combined_tokens.extend_from_slice(&brick.tokens);
            if let Some(rec) = self.kvlink.bricks.get_mut(&brick.brick_id) {
                rec.freq = rec.freq.saturating_add(1);
                rec.last_used_ms = now_ms;
                rec.stamp_gdsf_h(gdsf_clock);
            }
        }
        self.kvlink.synthetic_tokens.insert(handle.clone(), combined_tokens);
        self.kvlink.synthetic_params.insert(handle.clone(), digest);
        Ok(crate::kvlink::KvMountResponse {
            checkpoint_id: handle,
            total_tokens,
            n_pages: total_pages,
            compose_ms: started.elapsed().as_secs_f64() * 1000.0,
        })
    }

    fn reclaim_manifest_view_entries(&mut self, entries: Vec<crate::kvlink::ManifestViewEntry>) {
        for entry in entries {
            let _ = self.scheduler.unpin_checkpoint(entry.checkpoint_id);
            let (_, reclaimed) = self
                .scheduler
                .try_reclaim_unpinned_checkpoint(entry.checkpoint_id)
                .unwrap_or((0, false));
            if reclaimed {
                self.kvlink.synthetic_tokens.remove(&entry.checkpoint_handle);
                self.kvlink.synthetic_params.remove(&entry.checkpoint_handle);
            }
        }
    }

    fn invalidate_manifest_views_for_bricks(&mut self, brick_ids: &[String]) {
        let evicted = self.kvlink.manifest_views.invalidate_for_bricks(brick_ids);
        self.reclaim_manifest_view_entries(evicted);
    }

    fn handle_kv_release_manifest_view(&mut self, checkpoint_handle: &str) {
        if let Some(evicted) = self.kvlink.manifest_views.release(checkpoint_handle) {
            self.reclaim_manifest_view_entries(vec![evicted]);
        }
    }

    fn handle_kv_release_view(&mut self, checkpoint_handle: &str) {
        if let Some(cp_id) = self.kvlink.ephemeral_views.release(checkpoint_handle) {
            let _ = self.scheduler.unpin_checkpoint(cp_id);
            let (_, reclaimed) = self
                .scheduler
                .try_reclaim_unpinned_checkpoint(cp_id)
                .unwrap_or((0, false));
            if reclaimed {
                self.kvlink.synthetic_tokens.remove(checkpoint_handle);
                self.kvlink.synthetic_params.remove(checkpoint_handle);
            }
        }
    }

    fn handle_kv_patch(
        &mut self,
        request: crate::kvlink::KvPatchRequest,
        core_parameters: crate::model::CoreParameters,
        replacement_tokens: Option<Vec<u32>>,
        started: std::time::Instant,
    ) -> Result<crate::kvlink::KvPatchResponse> {
        let base_id = self
            .scheduler
            .cache()
            .synthetic_checkpoint_id(&request.base_checkpoint_id)
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("unknown base_checkpoint_id {:?}", request.base_checkpoint_id),
                )
            })?;
        let digest = crate::kvlink::core_parameters_digest(&core_parameters);
        if let Some(&expected_digest) = self.kvlink.synthetic_params.get(&request.base_checkpoint_id)
            && expected_digest != digest
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "core_parameters mismatch against base_checkpoint_id manifold",
            ));
        }
        let page_tokens = self.config.contract.cache.page_tokens.max(1);
        let base_chain = self.scheduler.cache().page_chain(base_id)?;
        let base_pages = base_chain.len();
        if request.page_start > request.page_end || request.page_end > base_pages {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "patch page range [{}..{}) exceeds base checkpoint page count {base_pages}",
                    request.page_start, request.page_end
                ),
            ));
        }
        let (repl_brick, repl_tokens) = if let Some(brick_id) = &request.replacement_brick_id {
            let mut resolved = self
                .kvlink
                .bricks
                .resolve_for_mount(std::slice::from_ref(brick_id), &core_parameters)?;
            let brick = resolved.remove(0);
            let toks = brick.tokens.clone();
            let gdsf_clock = self.kvlink.ram_gdsf_clock;
            if let Some(rec) = self.kvlink.bricks.get_mut(brick_id) {
                rec.freq = rec.freq.saturating_add(1);
                rec.last_used_ms = crate::kvlink::unix_now_ms();
                rec.stamp_gdsf_h(gdsf_clock);
            }
            (Some(brick), toks)
        } else if let Some(toks) = replacement_tokens {
            (None, toks)
        } else {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "kv/patch requires replacement_brick_id, replacement_text, or replacement_tokens",
            ));
        };
        let repl_page_count = repl_tokens.len() / page_tokens;
        let new_total_pages = request.page_start + repl_page_count + (base_pages - request.page_end);
        let new_total_tokens = (new_total_pages * page_tokens) as u64;
        if new_total_tokens == 0
            || new_total_tokens as usize > self.config.limits.max_sequence_tokens
        {
            return Err(Error::admission(
                AdmissionError::Context,
                "patched checkpoint length is invalid or exceeds model context",
            ));
        }
        let base_snap = self.scheduler.cache().checkpoint(base_id)?.snapshot();
        let base_slot = self.scheduler.snapshot_slot(base_snap);
        self.scheduler.pin_checkpoint(base_id)?;
        let (cow_pages, cow_snaps) = match self.scheduler.allocate_kvlink_storage(repl_page_count, 1)
        {
            Ok(storage) => storage,
            Err(error) => {
                let _ = self.scheduler.unpin_checkpoint(base_id);
                return Err(error);
            }
        };
        let cow_snap = cow_snaps[0];
        let cow_slot = self.scheduler.snapshot_slot(cow_snap);
        if let (Some(geometry), Some(composer)) =
            (&self.kvlink.geometry, &mut self.kvlink.composer)
        {
            if let Err(error) = unsafe {
                composer.patch_pages_gpu(
                    geometry,
                    &self.kvlink.state_layout,
                    base_slot,
                    cow_slot,
                    repl_brick.as_ref(),
                    &cow_pages,
                    (request.page_start * page_tokens) as i64,
                    new_total_tokens,
                )
            } {
                self.scheduler
                    .release_kvlink_storage(cow_pages, vec![cow_snap]);
                let _ = self.scheduler.unpin_checkpoint(base_id);
                return Err(error);
            }
        }
        let patch_result = self.scheduler.patch_synthetic_checkpoint(
            base_id,
            request.page_start,
            request.page_end,
            &cow_pages,
            crate::cache::StateSnapshot {
                id: cow_snap,
                consumed_tokens: new_total_tokens,
            },
            digest,
            None,
        );
        let _ = self.scheduler.unpin_checkpoint(base_id);
        let (_, handle) = match patch_result {
            Ok(patched) => patched,
            Err(error) => {
                self.scheduler
                    .release_kvlink_storage(cow_pages, vec![cow_snap]);
                return Err(error);
            }
        };
        if let Some(base_tokens) = self
            .kvlink
            .synthetic_tokens
            .get(&request.base_checkpoint_id)
            .cloned()
        {
            let start_tok = (request.page_start * page_tokens).min(base_tokens.len());
            let end_tok = (request.page_end * page_tokens).min(base_tokens.len());
            let mut spliced = Vec::with_capacity(new_total_tokens as usize);
            spliced.extend_from_slice(&base_tokens[..start_tok]);
            spliced.extend_from_slice(&repl_tokens);
            spliced.extend_from_slice(&base_tokens[end_tok..]);
            self.kvlink.synthetic_tokens.insert(handle.clone(), spliced);
        }
        self.kvlink.synthetic_params.insert(handle.clone(), digest);
        Ok(crate::kvlink::KvPatchResponse {
            checkpoint_id: handle,
            patch_ms: started.elapsed().as_secs_f64() * 1000.0,
            total_tokens: new_total_tokens,
        })
    }

    fn handle_kv_evict(
        &mut self,
        request: crate::kvlink::KvEvictRequest,
    ) -> Result<crate::kvlink::KvEvictResponse> {
        let removed = crate::kvlink::evict_bricks_with_disk_policy(
            &mut self.kvlink.bricks,
            &request.brick_ids,
            request.prefix.as_deref(),
            request.all,
            request.delete_files,
        );
        let evicted = removed.len();
        let evicted_ids: Vec<String> = removed.iter().map(|b| b.brick_id.clone()).collect();
        self.invalidate_manifest_views_for_bricks(&evicted_ids);
        for brick in removed {
            if let Some(cp_id) = brick.checkpoint_id {
                let _ = self.scheduler.unpin_checkpoint(cp_id);
                let (_, reclaimed) = self
                    .scheduler
                    .try_reclaim_unpinned_checkpoint(cp_id)
                    .unwrap_or((0, false));
                if reclaimed
                    && let Some(handle) = brick.checkpoint_handle.as_deref()
                {
                    self.kvlink.synthetic_tokens.remove(handle);
                    self.kvlink.synthetic_params.remove(handle);
                }
            } else if brick.tier == crate::kvlink::BrickTier::Vram && !brick.page_ids.is_empty() {
                self.scheduler
                    .release_kvlink_storage(brick.page_ids, Vec::new());
            }
        }
        Ok(crate::kvlink::KvEvictResponse {
            evicted,
            remaining: self.kvlink.bricks.len(),
        })
    }

    fn tbw_snapshot(&mut self) -> (u64, u64) {
        let (selene_written, selene_cap) = self
            .store
            .as_ref()
            .map(|store| {
                let st = store.stats();
                (st.daily_bytes_written, st.daily_write_budget_bytes)
            })
            .unwrap_or((0, None));
        let used = selene_written.saturating_add(self.kvlink.tbw.bytes_24h());
        let cap = selene_cap.unwrap_or(crate::kvlink::DEFAULT_NVME_TBW_24H_CAP_BYTES);
        (used, cap)
    }

    fn handle_kv_bricks(&mut self) -> crate::kvlink::KvBricksInventoryResponse {
        let mut bricks: Vec<crate::kvlink::KvBrickInfo> = self
            .kvlink
            .bricks
            .iter()
            .map(|b| crate::kvlink::KvBrickInfo {
                brick_id: b.brick_id.clone(),
                tier: b.tier,
                n_tokens: b.n_tokens,
                n_pages: b.n_pages,
                orig_pos_offset: b.orig_pos_offset,
                vram_bytes: b.vram_bytes,
                ram_bytes: b.ram_bytes,
                disk_bytes: b.disk_bytes,
                state_slot_id: (b.tier == crate::kvlink::BrickTier::Vram && !b.state_stripped())
                    .then_some(b.state_slot_id.0),
                checkpoint_id: b.checkpoint_handle.clone(),
                aligned_64: b.aligned_64,
                core_parameters_digest: crate::kvlink::hex_digest16(&b.core_parameters_digest),
                immutable: b.immutable,
                state_stripped: b.state_stripped(),
                freq: b.freq,
                created_at_ms: b.created_at_ms,
                last_used_ms: b.last_used_ms,
            })
            .collect();
        bricks.sort_by(|a, b| a.brick_id.cmp(&b.brick_id));

        let sched_stats = self.scheduler.stats();
        let kvlink_brick_pages: usize = bricks
            .iter()
            .filter(|b| b.tier == crate::kvlink::BrickTier::Vram)
            .map(|b| b.n_pages)
            .sum();
        let ram_offload_bytes: u64 = bricks
            .iter()
            .filter(|b| b.tier == crate::kvlink::BrickTier::Ram)
            .map(|b| b.ram_bytes)
            .sum();
        let (selene_mem_bytes, selene_mem_cap) = self
            .store
            .as_ref()
            .map(|store| {
                let st = store.stats();
                (st.memory_bytes, st.memory_cap_bytes)
            })
            .unwrap_or((0, 0));
        let (tbw_24h_bytes, tbw_24h_cap_bytes) = self.tbw_snapshot();
        let nvme_enabled = self.kvlink.nvme_offload_dir.is_some();
        let nvme_dir = self
            .kvlink
            .nvme_offload_dir
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned());

        crate::kvlink::KvBricksInventoryResponse {
            arena: crate::kvlink::KvArenaStats {
                total_pages: self.scheduler.total_pages(),
                free_pages: sched_stats.free_pages,
                prefix_cached_pages: sched_stats.cached_pages.saturating_sub(kvlink_brick_pages),
                snapshot_backing_pages: self.scheduler.snapshot_backing_pages_count(),
                kvlink_brick_pages,
                kvlink_brick_count: bricks.len(),
                host_cache_bytes: selene_mem_bytes.saturating_add(ram_offload_bytes),
                host_cache_cap_bytes: selene_mem_cap,
            },
            bricks,
            tbw_24h_bytes,
            tbw_24h_cap_bytes,
            nvme_enabled,
            nvme_dir,
        }
    }

    fn handle_kv_offload(
        &mut self,
        request: crate::kvlink::KvOffloadRequest,
        started: std::time::Instant,
    ) -> Result<crate::kvlink::KvOffloadResponse> {
        let target = crate::kvlink::BrickTier::parse_offload_target(&request.target)?;
        let nvme_dir = if target == crate::kvlink::BrickTier::Nvme {
            let configured_dir = self.kvlink.nvme_offload_dir.clone().ok_or_else(|| {
                Error::admission(AdmissionError::Forbidden, NVME_DISABLED_ERROR_MSG)
            })?;
            if !request.immutable {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "nvme offload requires immutable=true to protect SSD TBW",
                ));
            }
            match request.nvme_dir.as_deref() {
                Some(override_dir) => Some(crate::kvlink::validate_nvme_offload_dir(override_dir)?),
                None => Some(configured_dir),
            }
        } else {
            None
        };

        let mut offloaded = Vec::new();
        let mut results = Vec::with_capacity(request.brick_ids.len());
        let mut reclaimed_vram_bytes = 0u64;
        let mut reclaimed_pages = 0usize;

        for brick_id in &request.brick_ids {
            let Some(snapshot) = self.kvlink.bricks.get(brick_id).cloned() else {
                results.push(crate::kvlink::KvOffloadBrickResult {
                    brick_id: brick_id.clone(),
                    status: "error".to_owned(),
                    tier: crate::kvlink::BrickTier::Vram,
                    reason: Some("unknown brick_id".to_owned()),
                });
                continue;
            };
            if snapshot.tier == target {
                results.push(crate::kvlink::KvOffloadBrickResult {
                    brick_id: brick_id.clone(),
                    status: "skipped".to_owned(),
                    tier: snapshot.tier,
                    reason: Some(format!("already offloaded to {}", target.as_str())),
                });
                continue;
            }
            if snapshot.tier != crate::kvlink::BrickTier::Vram {
                results.push(crate::kvlink::KvOffloadBrickResult {
                    brick_id: brick_id.clone(),
                    status: "skipped".to_owned(),
                    tier: snapshot.tier,
                    reason: Some(format!(
                        "brick is currently in {}, not vram",
                        snapshot.tier.as_str()
                    )),
                });
                continue;
            }

            let strip_state = request.strip_state || snapshot.state_stripped();
            let est_bytes = if let Some(geometry) = &self.kvlink.geometry {
                let (pb, rb) = crate::kvlink::brick_geometry_bytes(geometry, snapshot.n_pages);
                if strip_state { pb } else { pb.saturating_add(rb) }
            } else {
                snapshot.vram_bytes.max((snapshot.n_pages as u64) * 64)
            };

            if target == crate::kvlink::BrickTier::Ram {
                let mem_avail = crate::kvlink::read_proc_mem_available_bytes()?;
                let mut freed_ram_bytes = 0u64;
                if mem_avail.saturating_sub(est_bytes) < crate::kvlink::MIN_RAM_AVAILABLE_BYTES {
                    let shortfall = crate::kvlink::MIN_RAM_AVAILABLE_BYTES
                        .saturating_sub(mem_avail.saturating_sub(est_bytes));
                    let ram_refs: Vec<&crate::kvlink::BrickRecord> = self
                        .kvlink
                        .bricks
                        .iter()
                        .filter(|b| b.tier == crate::kvlink::BrickTier::Ram && b.brick_id != *brick_id)
                        .collect();
                    let (victims, next_clock) = crate::kvlink::select_gdsf_victims(
                        &ram_refs,
                        self.kvlink.ram_gdsf_clock,
                        shortfall,
                    );
                    self.kvlink.ram_gdsf_clock = next_clock;
                    for victim_id in victims {
                        if let Some(payload) = self.kvlink.bricks.take_ram_payload(&victim_id) {
                            freed_ram_bytes = freed_ram_bytes.saturating_add(payload.byte_len());
                        }
                        if let Some(rec) = self.kvlink.bricks.get_mut(&victim_id) {
                            if rec.nvme_path.is_some() {
                                rec.tier = crate::kvlink::BrickTier::Nvme;
                                rec.ram_bytes = 0;
                            } else {
                                self.kvlink.bricks.remove(&victim_id);
                            }
                        }
                    }
                }
                crate::kvlink::check_ram_offload_headroom(
                    mem_avail.saturating_add(freed_ram_bytes),
                    est_bytes,
                    crate::kvlink::MIN_RAM_AVAILABLE_BYTES,
                )?;
            } else {
                let selene_daily = self
                    .store
                    .as_ref()
                    .map(|s| s.stats().daily_bytes_written)
                    .unwrap_or(0);
                let cap = self
                    .store
                    .as_ref()
                    .and_then(|s| s.stats().daily_write_budget_bytes)
                    .unwrap_or(crate::kvlink::DEFAULT_NVME_TBW_24H_CAP_BYTES);
                self.kvlink.tbw.check_budget(
                    selene_daily,
                    est_bytes.saturating_add(4096),
                    cap,
                )?;
            }

            let payload = if let (Some(geometry), Some(composer)) =
                (&self.kvlink.geometry, &mut self.kvlink.composer)
            {
                unsafe {
                    composer.offload_brick_gpu(
                        geometry,
                        &snapshot.page_ids,
                        snapshot.state.slot(),
                        strip_state,
                    )?
                }
            } else {
                crate::kvlink::OffloadedBrickPayload {
                    pages_blob: vec![0u8; snapshot.n_pages * 64],
                    state_row_blob: if strip_state { Vec::new() } else { vec![0u8; 64] },
                    plane_unit_bytes: vec![64],
                    row_unit_bytes: if strip_state { 0 } else { 64 },
                    state_stripped: strip_state,
                }
            };
            let payload_bytes = payload.byte_len();

            let mut updated = snapshot.clone();
            updated.tier = target;
            updated.immutable |= request.immutable || target == crate::kvlink::BrickTier::Nvme;
            if strip_state {
                updated.state = crate::kvlink::BrickState::Stripped;
            }
            updated.vram_bytes = 0;
            updated.page_ids.clear();
            updated.checkpoint_id = None;
            updated.checkpoint_handle = None;

            let mut new_nvme_path: Option<std::path::PathBuf> = None;
            if target == crate::kvlink::BrickTier::Ram {
                updated.ram_bytes = payload_bytes;
                if updated.nvme_path.is_none() {
                    updated.disk_bytes = 0;
                }
                updated.stamp_gdsf_h(self.kvlink.ram_gdsf_clock);
                self.kvlink.bricks.set_ram_payload(brick_id.clone(), payload);
            } else {
                let dir = nvme_dir.as_ref().unwrap();
                let (path, bytes_written) =
                    crate::kvlink::write_kvb2_offload_atomic(dir, &updated, &payload)?;
                self.kvlink.tbw.record(bytes_written);
                updated.ram_bytes = 0;
                updated.disk_bytes = bytes_written;
                new_nvme_path = Some(path.clone());
                updated.nvme_path = Some(path);
                updated.nvme_owned = true;
                updated.kvb3_identity = None;
            }

            // Register the updated metadata BEFORE releasing VRAM storage so a registry error
            // can never leave freed pages/checkpoints dangling.
            if let Err(err) = self.kvlink.bricks.register(updated) {
                if target == crate::kvlink::BrickTier::Ram {
                    let _ = self.kvlink.bricks.take_ram_payload(brick_id);
                } else if let Some(path) = new_nvme_path {
                    let _ = std::fs::remove_file(path);
                }
                return Err(err);
            }
            self.invalidate_manifest_views_for_bricks(std::slice::from_ref(brick_id));

            if let Some(cp_id) = snapshot.checkpoint_id {
                let _ = self.scheduler.unpin_checkpoint(cp_id);
                let _ = self.scheduler.try_reclaim_unpinned_checkpoint(cp_id);
            } else if !snapshot.page_ids.is_empty() {
                self.scheduler
                    .release_kvlink_storage(snapshot.page_ids, Vec::new());
            }

            reclaimed_vram_bytes =
                reclaimed_vram_bytes.saturating_add(snapshot.vram_bytes.max(payload_bytes));
            reclaimed_pages = reclaimed_pages.saturating_add(snapshot.n_pages);
            offloaded.push(brick_id.clone());
            results.push(crate::kvlink::KvOffloadBrickResult {
                brick_id: brick_id.clone(),
                status: "ok".to_owned(),
                tier: target,
                reason: None,
            });
        }

        let (tbw_24h_bytes, tbw_24h_cap_bytes) = self.tbw_snapshot();
        Ok(crate::kvlink::KvOffloadResponse {
            offloaded,
            target: target.as_str().to_owned(),
            reclaimed_vram_bytes,
            reclaimed_pages,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            results,
            tbw_24h_bytes,
            tbw_24h_cap_bytes,
        })
    }

    fn handle_kv_reload(
        &mut self,
        request: crate::kvlink::KvReloadRequest,
        started: std::time::Instant,
    ) -> Result<crate::kvlink::KvReloadResponse> {
        let mut reloaded = Vec::new();
        let mut restored_vram_bytes = 0u64;
        let mut restored_pages = 0usize;

        for brick_id in &request.brick_ids {
            let Some(snapshot) = self.kvlink.bricks.get(brick_id).cloned() else {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!("unknown brick_id {brick_id:?}"),
                ));
            };
            if snapshot.tier == crate::kvlink::BrickTier::Vram {
                let gdsf_clock = self.kvlink.ram_gdsf_clock;
                if let Some(rec) = self.kvlink.bricks.get_mut(brick_id) {
                    rec.freq = rec.freq.saturating_add(1);
                    rec.last_used_ms = crate::kvlink::unix_now_ms();
                    rec.stamp_gdsf_h(gdsf_clock);
                }
                continue;
            }

            let payload = match snapshot.tier {
                crate::kvlink::BrickTier::Ram => self
                    .kvlink
                    .bricks
                    .get_ram_payload(brick_id)
                    .cloned()
                    .ok_or_else(|| {
                        Error::execution(
                            ExecutionError::State,
                            format!("missing RAM payload for offloaded brick {brick_id:?}"),
                        )
                    })?,
                crate::kvlink::BrickTier::Nvme => {
                    crate::kvlink::load_offloaded_brick_from_disk(&snapshot)?
                }
                crate::kvlink::BrickTier::Vram => unreachable!(),
            };

            let needed_snaps = usize::from(!payload.state_stripped);
            let (dst_pages, dst_snaps) = self
                .scheduler
                .allocate_kvlink_storage(snapshot.n_pages, needed_snaps)?;
            let dst_snap = dst_snaps.first().copied();
            let dst_slot = dst_snap
                .map(|snap| self.scheduler.snapshot_slot(snap))
                .unwrap_or(flare_selene::StateSlotId(0));
            let reload_slot = dst_snap.map(|_| dst_slot);
            if let (Some(geometry), Some(composer)) =
                (&self.kvlink.geometry, &mut self.kvlink.composer)
            {
                if let Err(err) = unsafe {
                    composer.reload_brick_gpu(geometry, &payload, &dst_pages, reload_slot)
                } {
                    self.scheduler
                        .release_kvlink_storage(dst_pages, dst_snaps);
                    return Err(err);
                }
            }

            let consumed_tokens = snapshot.n_tokens;
            let (cp_id, cp_handle) = if let Some(snap) = dst_snap {
                let (id, handle) = match self.scheduler.publish_synthetic_checkpoint(
                    None,
                    &dst_pages,
                    crate::cache::StateSnapshot {
                        id: snap,
                        consumed_tokens,
                    },
                    snapshot.core_parameters_digest,
                ) {
                    Ok(published) => published,
                    Err(err) => {
                        self.scheduler
                            .release_kvlink_storage(dst_pages, vec![snap]);
                        return Err(err);
                    }
                };
                if let Err(err) = self.scheduler.pin_checkpoint(id) {
                    let _ = self.scheduler.try_reclaim_unpinned_checkpoint(id);
                    return Err(err);
                }
                (Some(id), Some(handle))
            } else {
                // `BrickState::Stripped`: 0 STATE_ROWS snapshot slots reserved (~62 MiB saved);
                // `dst_pages` are owned directly by `BrickRecord` and released symmetrically on
                // evict/offload/overwrite.
                (None, None)
            };

            let vram_bytes = if let Some(geometry) = &self.kvlink.geometry {
                let (pb, rb) = crate::kvlink::brick_geometry_bytes(geometry, snapshot.n_pages);
                if payload.state_stripped {
                    pb
                } else {
                    pb.saturating_add(rb)
                }
            } else {
                payload.byte_len()
            };

            let mut updated = snapshot.clone();
            updated.tier = crate::kvlink::BrickTier::Vram;
            updated.page_ids = dst_pages.clone();
            updated.state_slot_id = dst_slot;
            updated.state = if payload.state_stripped {
                crate::kvlink::BrickState::Stripped
            } else {
                crate::kvlink::BrickState::Present(dst_slot)
            };
            updated.checkpoint_id = cp_id;
            updated.checkpoint_handle = cp_handle;
            updated.vram_bytes = vram_bytes;
            updated.ram_bytes = 0;
            updated.freq = updated.freq.saturating_add(1);
            updated.last_used_ms = crate::kvlink::unix_now_ms();
            updated.stamp_gdsf_h(self.kvlink.ram_gdsf_clock);
            if let Err(err) = self.kvlink.bricks.register(updated) {
                if let Some(id) = cp_id {
                    let _ = self.scheduler.unpin_checkpoint(id);
                    let _ = self.scheduler.try_reclaim_unpinned_checkpoint(id);
                } else {
                    self.scheduler
                        .release_kvlink_storage(dst_pages, Vec::new());
                }
                return Err(err);
            }

            restored_vram_bytes = restored_vram_bytes.saturating_add(vram_bytes);
            restored_pages = restored_pages.saturating_add(snapshot.n_pages);
            reloaded.push(brick_id.clone());
        }

        Ok(crate::kvlink::KvReloadResponse {
            reloaded,
            restored_vram_bytes,
            restored_pages,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
        })
    }

    fn handle_kv_register_kvb3(
        &mut self,
        request: crate::kvlink::KvRegisterKvb3Request,
        core_parameters: crate::model::CoreParameters,
    ) -> Result<crate::kvlink::KvRegisterKvb3Response> {
        let mem_avail = crate::kvlink::read_proc_mem_available_bytes()?;
        let (resp, replaced_vram) = crate::kvlink::register_kvb3_into_registry(
            &mut self.kvlink.bricks,
            &mut self.kvlink.ram_gdsf_clock,
            self.kvlink.geometry.as_ref(),
            &request,
            core_parameters,
            mem_avail,
        )?;
        self.invalidate_manifest_views_for_bricks(std::slice::from_ref(&request.brick_id));
        if let Some(old_vram) = replaced_vram {
            if let Some(cp_id) = old_vram.checkpoint_id {
                let _ = self.scheduler.unpin_checkpoint(cp_id);
                let _ = self.scheduler.try_reclaim_unpinned_checkpoint(cp_id);
            } else if !old_vram.page_ids.is_empty() {
                self.scheduler
                    .release_kvlink_storage(old_vram.page_ids, Vec::new());
            }
        }
        Ok(resp)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finalize_kv_extract(
        &mut self,
        brick_id: String,
        primer_len: usize,
        body_tokens: Vec<u32>,
        core_parameters: crate::model::CoreParameters,
        immutable: bool,
        started: std::time::Instant,
        live_tokens: &[u32],
    ) -> Result<crate::kvlink::KvExtractResponse> {
        let page_tokens = self.config.contract.cache.page_tokens.max(1);
        let endpoint_len = primer_len + body_tokens.len();
        let prefix_slice = if live_tokens.len() >= endpoint_len {
            &live_tokens[..endpoint_len]
        } else {
            return Err("kv/extract finished before consuming full brick tokens".into());
        };
        let param_values = self
            .config
            .contract
            .core_parameters
            .iter()
            .filter_map(|p| core_parameters.get(&p.name).map(|&v| (p.name.as_str(), v)));
        let mut history =
            crate::cache::PrefixHistory::with_core_parameters(self.config.identity, param_values);
        history.append(prefix_slice, &[])?;
        let lookup = self.scheduler.cache().lookup(&history)?;
        let Some(cp_id) = lookup.checkpoint else {
            return Err("kv/extract terminal checkpoint was not published in cache".into());
        };
        if lookup.consumed_tokens < endpoint_len as u64 {
            return Err(format!(
                "kv/extract terminal checkpoint published only {} of {} tokens",
                lookup.consumed_tokens, endpoint_len
            )
            .into());
        }
        let Some(snapshot) = lookup.snapshot else {
            return Err("kv/extract checkpoint missing STATE_ROWS snapshot".into());
        };
        let primer_pages = primer_len / page_tokens;
        let body_pages = body_tokens.len() / page_tokens;
        if lookup.pages.len() < primer_pages + body_pages {
            return Err(format!(
                "kv/extract checkpoint holds {} pages, need at least {}",
                lookup.pages.len(),
                primer_pages + body_pages
            )
            .into());
        }
        let brick_pages = lookup.pages[primer_pages..primer_pages + body_pages].to_vec();
        let n_tokens = body_tokens.len() as u64;
        let n_pages = brick_pages.len();
        let (replaced_cp, replaced_handle, replaced_raw_pages) = match self.kvlink.bricks.get(&brick_id) {
            Some(existing) if existing.checkpoint_id.is_some() => (
                existing.checkpoint_id,
                existing.checkpoint_handle.clone(),
                Vec::new(),
            ),
            Some(existing)
                if existing.tier == crate::kvlink::BrickTier::Vram
                    && !existing.page_ids.is_empty() =>
            {
                (None, None, existing.page_ids.clone())
            }
            _ => (None, None, Vec::new()),
        };
        let state_slot = self.scheduler.snapshot_slot(snapshot);
        let vram_bytes = self
            .kvlink
            .geometry
            .as_ref()
            .map(|g| {
                let (pb, rb) = crate::kvlink::brick_geometry_bytes(g, n_pages);
                pb.saturating_add(rb)
            })
            .unwrap_or(0);
        let extract_ms = started.elapsed().as_secs_f64() * 1000.0;
        let mut record = crate::kvlink::BrickRecord::new(
            brick_id.clone(),
            brick_pages,
            state_slot,
            Some(cp_id),
            primer_len as u64,
            n_tokens,
            body_tokens,
            core_parameters,
        )
        .with_vram_bytes(vram_bytes)
        .with_immutable(immutable)
        .with_build_ms(extract_ms);
        record.stamp_gdsf_h(self.kvlink.ram_gdsf_clock);
        self.scheduler.mark_skip_host_offload(cp_id);
        self.scheduler.pin_checkpoint(cp_id)?;
        if let Err(err) = crate::kvlink::bind_extracted_brick_synthetic_handle(
            &mut self.scheduler,
            &mut self.kvlink.synthetic_tokens,
            &mut self.kvlink.synthetic_params,
            &mut record,
            cp_id,
            primer_len,
            lookup.consumed_tokens,
            endpoint_len,
        ) {
            let _ = self.scheduler.unpin_checkpoint(cp_id);
            return Err(err);
        }
        let registered_handle = record.checkpoint_handle.clone();
        if let Err(err) = self.kvlink.bricks.register(record) {
            let _ = self.scheduler.unpin_checkpoint(cp_id);
            if let Some(h) = registered_handle {
                self.kvlink.synthetic_tokens.remove(&h);
                self.kvlink.synthetic_params.remove(&h);
            }
            return Err(err);
        }
        self.invalidate_manifest_views_for_bricks(std::slice::from_ref(&brick_id));
        if let Some(old_cp) = replaced_cp
            && old_cp != cp_id
        {
            let _ = self.scheduler.unpin_checkpoint(old_cp);
            let (_, reclaimed) = self
                .scheduler
                .try_reclaim_unpinned_checkpoint(old_cp)
                .unwrap_or((0, false));
            if reclaimed
                && let Some(old_h) = replaced_handle
            {
                self.kvlink.synthetic_tokens.remove(&old_h);
                self.kvlink.synthetic_params.remove(&old_h);
            }
        } else if !replaced_raw_pages.is_empty() {
            self.scheduler
                .release_kvlink_storage(replaced_raw_pages, Vec::new());
        }
        Ok(crate::kvlink::KvExtractResponse {
            brick_id,
            orig_pos_offset: primer_len as u64,
            n_tokens,
            n_pages,
            extract_ms,
        })
    }

    pub(super) fn execute_loop_break(
        &mut self,
        slot: usize,
        park: &LoopBreakPark,
        publish_terminal: bool,
    ) -> Result<()> {
        let Some(request) = self.active[slot].as_mut() else {
            return Ok(());
        };
        let handle = request.request;
        let Some(loop_breaker) = request.incoming.prompt.loop_breaker.take() else {
            return Ok(());
        };
        if request.incoming.cancelled.load(Ordering::Acquire) {
            return Ok(());
        }
        let live = self.scheduler.request(handle)?;
        let reused_prompt_tokens = request
            .carried
            .reused_prompt_tokens
            .unwrap_or(live.reused_prompt_tokens());
        if loop_breaker.closes_reasoning
            && let Some(grammar) = &mut request.incoming.prompt.grammar
            && let Err(error) = grammar.sync_mask()
        {
            request.incoming.fail(
                ExecutionError::Completion(Failure::caused_by(
                    format!("loop_breaker grammar advancement failed: {error}"),
                    error,
                ))
                .into(),
            );
            self.scheduler.cancel(handle)?;
            self.clear_active_slot(slot);
            return Ok(());
        }
        let inject_allowed = !loop_breaker.inject.is_empty()
            && (!loop_breaker.closes_reasoning
                || request.incoming.prompt.grammar.as_ref().is_none_or(|grammar| {
                    loop_breaker.inject.len() == 1 && grammar.allows(loop_breaker.inject[0])
                }));
        let reasoning_still_open = request
            .reasoning
            .as_ref()
            .is_some_and(|reasoning| reasoning.reasoning_open());
        let publications_before = request.incoming.publications.get();
        let mut injected = Vec::new();
        let mut loop_stop = false;
        let mut abandon = false;
        if reasoning_still_open && inject_allowed {
            let max_inject = (park.remaining as usize).min(
                self.config
                    .limits
                    .max_sequence_tokens
                    .saturating_sub(park.exact_len),
            );
            for &token in loop_breaker.inject.iter().take(max_inject) {
                match request.close_reasoning(
                    token,
                    &self.config.eos_token_ids,
                    reused_prompt_tokens,
                ) {
                    Ok(stopped) => {
                        injected.push(token);
                        if let Some(reasoning) = &mut request.reasoning {
                            let _ = reasoning.push(token);
                        }
                        if stopped {
                            loop_stop = true;
                            break;
                        }
                    }
                    Err(error) => {
                        request.incoming.fail(error);
                        abandon = true;
                        break;
                    }
                }
            }
        }
        if !injected.is_empty() && !abandon {
            if request.incoming.publications.get() != publications_before {
                let published_ns = super::super::observation::monotonic_ns();
                self.scheduler.advance_to(published_ns)?;
                request.carried.last_output_ns = Some(
                    request
                        .carried
                        .last_output_ns
                        .map_or(published_ns, |prev| prev.max(published_ns)),
                );
            }
            self.metrics
                .reasoning_budget_cuts
                .fetch_add(1, Ordering::Relaxed);
            self.metrics.progress(0, injected.len(), 0, 0, 0, 0);
        }
        if !abandon && request.incoming.cancelled.load(Ordering::Acquire) {
            return Ok(());
        }
        if abandon {
            self.scheduler.cancel(handle)?;
            self.clear_active_slot(slot);
            return Ok(());
        }
        if loop_breaker.closes_reasoning && !injected.is_empty() {
            request.incoming.prompt.reasoning_cut = None;
            if request.incoming.prompt.grammar.is_some() {
                request.incoming.grammar_reasoning_mode = Some(false);
            }
        }
        let remaining = park.remaining.saturating_sub(injected.len() as u32);
        if loop_stop || remaining == 0 {
            let live = self.scheduler.request(handle)?;
            let prompt_tokens = request
                .carried
                .prompt_tokens
                .unwrap_or(live.prompt_tokens);
            let generated_tokens = request.carried.generated_tokens + park.emitted;
            request.incoming.emit_finished(GenerationEvent::Finished {
                prompt_tokens,
                generated_tokens,
                reused_prompt_tokens,
                reason: if loop_stop { "stop" } else { "length" },
                termination: if loop_stop {
                    crate::output::Termination::UserStop
                } else {
                    crate::output::Termination::OutputLimit
                },
                stop_sequence: request
                    .text_stops
                    .as_ref()
                    .and_then(|s| s.matched().map(str::to_owned)),
            });
            self.scheduler.cancel(handle)?;
            self.clear_active_slot(slot);
            return Ok(());
        }
        let drop_reasoning = loop_breaker.closes_reasoning
            && !injected.is_empty()
            && !request.incoming.allow_reasoning_reentry();
        if publish_terminal {
            if drop_reasoning {
                request.reasoning = None;
            }
            self.park(slot, &injected, remaining)?;
        } else {
            let live = self.scheduler.request(handle)?;
            let mut tokens = live.tokens()[..park.exact_len].to_vec();
            if !injected.is_empty() {
                trim_incomplete_utf8_tail(&self.frontend, &mut tokens, live.prompt_tokens);
            }
            tokens.extend_from_slice(&injected);
            let close_grammar = loop_breaker.closes_reasoning
                && !injected.is_empty()
                && self.active[slot]
                    .as_ref()
                    .unwrap()
                    .incoming
                    .prompt
                    .grammar
                    .is_some();
            self.park_with_tokens(
                slot,
                tokens,
                park.emitted,
                remaining,
                false,
                close_grammar.then_some(false),
                drop_reasoning,
            )?;
        }
        Ok(())
    }

    /// Generalizes `park_with_tokens` for KVLink mid-decode golden prefix rebase.
    #[allow(dead_code)]
    pub(crate) fn rebase_with_prefix(
        &mut self,
        slot: usize,
        old_prefix_len: usize,
        golden_prefix_tokens: &[u32],
        golden_message_boundaries: Option<&[usize]>,
    ) -> Result<RebasedTokens> {
        let active = self
            .active
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or("cannot rebase an empty active slot")?;
        if !active.incoming.prompt.conditioning.is_empty() {
            return Err("mid-decode prefix rebase is only supported for text-only requests".into());
        }
        let handle = active.request;
        let live = self.scheduler.request(handle)?;
        let rebased = splice_rebased_prefix_tokens(
            live.tokens(),
            old_prefix_len,
            golden_prefix_tokens,
            self.config.limits.max_sequence_tokens,
        )?;
        let boundaries = rebase_message_boundaries(
            &active.incoming.prompt.message_boundaries,
            old_prefix_len,
            rebased.new_prompt_len,
            golden_message_boundaries,
        );
        let generated = live.generated_tokens;
        let remaining = active
            .incoming
            .prompt
            .max_new_tokens
            .saturating_sub(generated);
        self.park_with_tokens_inner(
            slot,
            rebased.tokens.clone(),
            Some(boundaries),
            generated,
            remaining,
            false,
            None,
            false,
            true,
        )?;
        Ok(rebased)
    }

    /// Generalizes `park_grammar_transition` for KVLink mid-`<think>` dead-branch rewind.
    #[allow(dead_code)]
    pub(crate) fn rewind_dead_branch(
        &mut self,
        slot: usize,
        rewind_offset: usize,
        ruled_out_summary: &str,
    ) -> Result<RewoundTokens> {
        let active = self
            .active
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or("cannot rewind an empty active slot")?;
        if !active.incoming.prompt.conditioning.is_empty() {
            return Err("dead-branch rewind is only supported for text-only requests".into());
        }
        let handle = active.request;
        let marker = format_ruled_out_marker(ruled_out_summary);
        let ruled_out_tokens = self.frontend.encode(&marker, false)?;
        let live = self.scheduler.request(handle)?;
        let rewound = splice_rewind_dead_branch_tokens(
            live.tokens(),
            live.prompt_tokens,
            rewind_offset,
            &ruled_out_tokens,
            self.config.limits.max_sequence_tokens,
        )?;
        let generated = live.generated_tokens;
        let reused_prompt_tokens = active
            .carried
            .reused_prompt_tokens
            .unwrap_or(live.reused_prompt_tokens());
        let max_new = active.incoming.prompt.max_new_tokens;
        let remaining = max_new
            .saturating_sub(generated)
            .saturating_sub(ruled_out_tokens.len() as u32);
        if let Some(active_mut) = self.active[slot].as_mut() {
            for &token in &ruled_out_tokens {
                let _ = active_mut.close_reasoning(
                    token,
                    &self.config.eos_token_ids,
                    reused_prompt_tokens,
                )?;
                if let Some(reasoning) = &mut active_mut.reasoning {
                    let _ = reasoning.push(token);
                }
            }
        }
        self.park_with_tokens_inner(
            slot,
            rewound.tokens.clone(),
            None,
            generated,
            remaining,
            false,
            None,
            false,
            true,
        )?;
        Ok(rewound)
    }

    /// Parks an active request after the conditional `\n\n -> Wait` fork governor substituted
    /// a low-conviction `Wait` token with a biased continuation `replacement`, trimming KV
    /// history back to `park.exact_len` (before the rejected `Wait`) and appending `replacement`
    /// for seamless prefix-cache re-admission.
    pub(super) fn execute_wait_fork_replace(
        &mut self,
        slot: usize,
        park: &WaitForkPark,
        publish_terminal: bool,
    ) -> Result<()> {
        let Some(request) = self.active[slot].as_ref() else {
            return Ok(());
        };
        if request.incoming.cancelled.load(Ordering::Acquire) {
            return Ok(());
        }
        let handle = request.request;
        let live = self.scheduler.request(handle)?;
        if park.remaining == 0 {
            let prompt_tokens = request
                .carried
                .prompt_tokens
                .unwrap_or(live.prompt_tokens);
            let generated_tokens = request.carried.generated_tokens + park.emitted;
            let reused_prompt_tokens = request
                .carried
                .reused_prompt_tokens
                .unwrap_or(live.reused_prompt_tokens());
            request.incoming.emit_finished(GenerationEvent::Finished {
                prompt_tokens,
                generated_tokens,
                reused_prompt_tokens,
                reason: "length",
                termination: crate::output::Termination::OutputLimit,
                stop_sequence: None,
            });
            if publish_terminal {
                self.scheduler.finish(handle)?;
            } else {
                self.scheduler.cancel(handle)?;
            }
            self.clear_active_slot(slot);
            return Ok(());
        }
        let mut tokens = live.tokens()[..park.exact_len].to_vec();
        tokens.push(park.replacement);
        self.park_with_tokens(
            slot,
            tokens,
            park.emitted,
            park.remaining,
            publish_terminal,
            None,
            false,
        )
    }
}

/// Explicitly splices a mounted KVLink synthetic checkpoint's `prefix_tokens` onto `prompt`
/// when `prompt.kvlink_tail_only && !readmitted`, and fails closed when `!prompt.kvlink_tail_only`
/// and `prompt.tokens.len() < prefix_tokens.len()`.
///
/// Clearing `prompt.kvlink_tail_only = false` immediately after splicing guarantees that any
/// subsequent re-admission (preemption, reasoning cut, loop break, or `WaitForkGovernor` park)
/// never double-prepends `prefix_tokens`.
pub fn splice_kvlink_synthetic_prompt(
    prompt: &mut Prompt,
    readmitted: bool,
    prefix_tokens: &[u32],
    max_sequence_tokens: usize,
) -> Result<()> {
    let consumed = prefix_tokens.len();
    if prompt.kvlink_tail_only && !readmitted {
        super::super::request::adjust_tail_only_output_limit(
            prompt,
            consumed,
            max_sequence_tokens,
        )?;
        let mut combined = Vec::with_capacity(consumed + prompt.tokens.len());
        combined.extend_from_slice(prefix_tokens);
        combined.extend_from_slice(&prompt.tokens);
        for boundary in &mut prompt.message_boundaries {
            *boundary += consumed;
        }
        crate::model::prompt_metadata(&mut prompt.data).resize_text(combined.len())?;
        prompt.tokens = combined;
        prompt.kvlink_tail_only = false;
    } else if !prompt.kvlink_tail_only && prompt.tokens.len() < consumed {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "prompt length ({}) is shorter than mounted kvlink checkpoint ({consumed} tokens); pass kvlink_tail_only: true to supply only the suffix",
                prompt.tokens.len()
            ),
        ));
    }
    Ok(())
}

/// Deferred rollback/replacement state when [`super::super::loop_policy::WaitForkGovernor`]
/// steers a low-conviction newline `Wait` fork onto a biased continuation token.
pub(super) struct WaitForkPark {
    pub(super) exact_len: usize,
    pub(super) emitted: u32,
    pub(super) remaining: u32,
    pub(super) replacement: u32,
}
