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
    collections::{HashMap, HashSet, VecDeque},
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
};

use tokio::sync::{mpsc as async_mpsc, oneshot};

use super::{
    Active, Carried, GenerationEvent, Incoming, LoopBreakPark, ModelRuntime, Parked, Prompt,
    RebasedTokens, RequestOutcome, RestoreWait, RewoundTokens, Worker, continuation_seed,
    format_ruled_out_marker, rebase_message_boundaries, splice_rebased_prefix_tokens,
    splice_rewind_dead_branch_tokens, trim_incomplete_utf8_tail,
};
use crate::{
    AdmissionError, Error, ExecutionError, Failure, Result,
    model::SamplingParameters,
    scheduler::{RequestHandle, RequestPhase},
};

#[derive(Clone, Debug)]
pub(super) enum HotSwapExciseMode {
    None,
    RewindToPrompt,
    SplicePages { start_page: usize, end_page: usize },
}

pub(super) struct HotSwapPark {
    pub terminal_seen: bool,
    pub batch_id: u64,
    pub agent_id: String,
    pub page_start: usize,
    pub page_end: usize,
    pub replacement_brick_id: Option<String>,
    pub inject_tokens: Vec<u32>,
    pub excise_mode: HotSwapExciseMode,
    pub core_parameters: crate::model::CoreParameters,
    pub started: std::time::Instant,
}

pub(super) struct PendingHotSwapBatch {
    pub started: std::time::Instant,
    pub remaining: usize,
    pub results: Vec<crate::kvlink::KvHotSwapAgentResult>,
    /// Shared rotated v2 physical pages created once by the first agent in a broadcast batch
    /// when `delta != 0` on MRoPE models so every sibling agent points to the exact same 1x VRAM.
    /// The pages, the view that holds them, and which storing of the piece they are a copy of.
    pub shared_shifted_v2: Option<(Vec<crate::cache::PageId>, String, u64)>,
    pub reply: Option<oneshot::Sender<Result<crate::kvlink::KvHotSwapResponse>>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct MountViewKey {
    pub brick_ids: Vec<String>,
    pub mode_id: i32,
    pub gamma_bits: u32,
    pub gamma_gdn_bits: u32,
    pub lightning_5m_fingerprint: u64,
    pub params_digest: [u8; 16],
}

#[derive(Clone, Debug)]
pub(super) struct MountedViewCacheEntry {
    pub checkpoint_id: crate::cache::CheckpointId,
    pub handle: String,
    pub brick_ids: Vec<String>,
    pub total_tokens: u64,
    pub n_pages: usize,
    pub persistent: bool,
    pub gamma_gdn: f32,
    pub keystone_slice_summary: Option<crate::kvlink::KeystoneSliceSummary>,
    pub lightning_5m_summary: Option<crate::kvlink::Lightning5MMountSummary>,
}

/// A borrowed view of joined bricks. It goes back when the borrower ends, also when it is cancelled.
struct BorrowedView<'a> {
    model: &'a ModelRuntime,
    handle: String,
}

impl Drop for BorrowedView<'_> {
    fn drop(&mut self) {
        self.model.kv_release_manifest_view(std::mem::take(&mut self.handle));
    }
}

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
        reply: oneshot::Sender<Result<KvMoved<crate::kvlink::KvOffloadResponse>>>,
    },
    Reload {
        request: crate::kvlink::KvReloadRequest,
        started: std::time::Instant,
        reply: oneshot::Sender<Result<KvMoved<crate::kvlink::KvReloadResponse>>>,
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
    Active {
        reply: oneshot::Sender<Result<crate::kvlink::KvActiveResponse>>,
    },
    HotSwap {
        request: crate::kvlink::KvHotSwapRequest,
        core_parameters: crate::model::CoreParameters,
        inject_tokens: Vec<u32>,
        started: std::time::Instant,
        reply: oneshot::Sender<Result<crate::kvlink::KvHotSwapResponse>>,
    },
}

/// What became of the bricks of a request, and the error with which it ends all the same: the first one, if a brick could not
/// be brought back or none could be moved away.
pub(in crate::server) type KvMoved<T> = (T, Option<Error>);

/// Consolidated KVLink runtime state held behind a single field on `Worker<'a>`.
#[derive(Default)]
pub(super) struct KvLinkWorkerState {
    pub receiver: Option<mpsc::Receiver<KvControlCommand>>,
    pub bricks: crate::kvlink::BrickRegistry,
    pub composer: Option<crate::kvlink::KvLinkGpuComposer>,
    pub geometry: Option<flare_selene::CacheGeometry>,
    pub state_layout: crate::kvlink::StateRowKvLinkLayout,
    pub tbw: crate::kvlink::RollingTbwTracker,
    /// Opt-in NVMe offload directory (`None` = SSD OFF by default). Requests write in it or below it.
    pub nvme_offload_dir: Option<PathBuf>,
    /// Optional post-load in-place VRAM LoRA patcher (mutated only while GPU worker is idle).
    #[cfg(feature = "runtime-core")]
    pub lora_patcher: Option<Arc<Mutex<crate::runtime_core::LoraPatcher>>>,
    /// Monotonically non-decreasing GDSF eviction clock for Host RAM bricks.
    pub ram_gdsf_clock: f64,
    /// Gives back the memory of files that are on the card again, see [`Worker::free_beside`].
    pub freeing: Option<std::thread::JoinHandle<()>>,
    /// A test says how much host memory the bricks may take in all.
    #[cfg(test)]
    pub ram_for_bricks: Option<u64>,
    /// Refcounted ephemeral inline-mounted view checkpoints (auto-culled at `refcount == 0`).
    pub ephemeral_views: crate::kvlink::EphemeralViewTracker,
    /// Level-1 canonical view dedup cache: concurrent agents mounting identical brick lists
    /// share a single `CheckpointId` and 1x physical VRAM pages (0 copies, 0 extra state slots).
    pub mounted_views: HashMap<MountViewKey, MountedViewCacheEntry>,
    /// In-flight multi-agent live hot-swap broadcast batches awaiting GPU snapshot drain.
    pub hotswap_batches: HashMap<u64, PendingHotSwapBatch>,
    pub next_hotswap_batch_id: u64,
    /// Bounded LRU cache of `H_bus` manifest root views backing `(H_bus, tail_token_ids)`
    /// linear prefix caching behind `kvlink_brick_ids + kvlink_tail_only=true`.
    pub manifest_views: crate::kvlink::ManifestViewCache,
    pub synthetic_tokens: HashMap<String, Vec<u32>>,
    pub synthetic_params: HashMap<String, [u8; 16]>,
    /// Joinings that found no room and may wait, in the order they came.
    pub waiting_mounts: VecDeque<WaitingMount>,
    /// What had come free when they were tried last. None: something has changed that it does not show.
    pub waiting_mounts_seen: Option<ComeFree>,
    /// The mark of the question that nobody will give room, see [`Worker::find_one_in_vain`].
    in_vain: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// Files whose states are to leave the card, one for each pass of the worker, see [`Worker::states_go_beside_answers`].
    pub states_to_go: VecDeque<String>,
    /// The copy that was joined last. Its question is on its way or is being read, see [`Worker::states_go_beside_answers`].
    joined_last: Option<String>,
    /// Counts the callers that have given a joined copy back. A copy that nobody reads any more changes no free page.
    copies_given_back: u64,
    /// Without a card no state has a content. A test gives each one a mark, and a copy has the mark of what it was made of.
    #[cfg(test)]
    pub state_marks: HashMap<u32, u32>,
    /// The marks that the last joining has read, one for each file of its list. None: that state was not looked at.
    #[cfg(test)]
    pub marks_joined: Vec<Option<u32>>,
}

/// Changes when a joining that found no room may find some.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ComeFree {
    completed: crate::cache::Fence,
    pages: usize,
    states: usize,
    slots: usize,
    queued: usize,
    copies_given_back: u64,
    /// States that are to leave the card.
    leaving: usize,
}

/// A joining whose caller waits for room.
pub(super) struct WaitingMount {
    request: crate::kvlink::KvMountRequest,
    core_parameters: crate::model::CoreParameters,
    ephemeral: bool,
    cache_manifest: bool,
    started: std::time::Instant,
    /// None: the time is longer than the clock can count.
    until: Option<std::time::Instant>,
    /// The pages it needs beside a state, and `PrefixCache::changes` when they were counted. While both stand, less room
    /// than that is an answer without another look at the files.
    pub needs: Option<(u64, usize)>,
    /// The free slots, stored files and copies given back when all was done to make a place for the state, in vain. It is
    /// done again when a request has ended, a file has left or a copy was given back, and not at every look: idle copies
    /// leave for it.
    place_sought: Option<(usize, usize, u64)>,
    reply: oneshot::Sender<Result<crate::kvlink::KvMountResponse>>,
}

/// Looks before a joining touches anything whether it can succeed.
#[derive(Default)]
struct RoomCheck {
    /// The room, once counted. None after something was touched.
    room: Option<usize>,
    /// The pages that the joining needs beside a state.
    needs: Option<usize>,
    /// It is refused if this try fails: it may be made although no place for the state is in sight. Pages of stored
    /// files that lie in the way are moved only when nothing else is left.
    last: bool,
    /// The look was good and the cache was asked for the pages.
    tried: bool,
    /// What a joining without a time to wait would do now, and what helps.
    helps: Helps,
    /// It needs more than the whole card.
    never: bool,
}

#[derive(Default, PartialEq)]
enum Helps {
    #[default]
    Nothing,
    /// Stored files hold enough pages of text in front of them.
    LettingFrontsGo,
    /// There are enough pages, but none in a row for the state.
    MovingPages,
    /// States are to leave the card anyway, and with them, or with them and the texts in front, there are enough pages.
    LettingStatesGo,
}

const NVME_DISABLED_ERROR_MSG: &str = "KVLink NVMe offload is disabled by default (0 B/day consumer SSD wear); restart flare with --kvlink-nvme-offload-dir (bricks then go to ~/.cache/flare/kvlink-bricks) or --kvlink-nvme-offload-dir <folder> to opt in";

/// Joined copies that a question keeps until its caller has the whole answer: its own, the first one after a swap, and
/// those that swaps have made.
fn held_copies(incoming: &Incoming) -> impl Iterator<Item = &str> {
    let own = incoming.prompt.kvlink_checkpoint_id.as_ref();
    let first = incoming.initial_kvlink_checkpoint_id.as_ref().filter(|first| Some(*first) != own);
    own.into_iter().chain(first).chain(&incoming.ephemeral_hotswap_handles).map(String::as_str)
}

/// A joined copy that its caller has asked for. If the caller goes away before it has the answer, the copy is given back.
pub(super) struct CopyOnItsWay {
    pub reply: oneshot::Receiver<Result<crate::kvlink::KvMountResponse>>,
    pub sender: mpsc::SyncSender<KvControlCommand>,
    pub ephemeral: bool,
    pub cache_manifest: bool,
}

impl Drop for CopyOnItsWay {
    fn drop(&mut self) {
        // From here on the worker cannot send any more and keeps the copy itself. What it has sent is here.
        self.reply.close();
        if let Ok(Ok(copy)) = self.reply.try_recv() {
            let checkpoint_handle = copy.checkpoint_id;
            if self.cache_manifest {
                let _ = self.sender.send(KvControlCommand::ReleaseManifestView { checkpoint_handle });
            } else if self.ephemeral {
                let _ = self.sender.send(KvControlCommand::ReleaseView { checkpoint_handle });
            }
        }
    }
}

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
        request.check_behind()?;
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
            crate::kvlink::BpeValidPagePadder::pad_with_next_token(
                frontend,
                &primer_raw,
                page_tokens,
                body_raw.first().copied(),
            )
            .map_err(|e| e.admission_context(AdmissionError::Invalid))?
        };
        let body = if let Some(pad_pages) = request.pad_to_pages {
            if pad_pages == 0 {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "pad_to_pages must be positive",
                ));
            }
            let target_tokens = pad_pages
                .checked_mul(page_tokens)
                .ok_or_else(|| Error::admission(AdmissionError::Invalid, "pad_to_pages overflow"))?;
            crate::kvlink::BpeValidPagePadder::pad_to_exact_tokens(
                frontend,
                &body_raw,
                target_tokens,
                None,
            )
            .map_err(|e| e.admission_context(AdmissionError::Invalid))?
        } else {
            crate::kvlink::BpeValidPagePadder::pad(frontend, &body_raw, page_tokens)
                .map_err(|e| e.admission_context(AdmissionError::Invalid))?
        };
        // The joined bricks this text is read behind. The guard gives the view back when this ends.
        let behind = if request.behind_brick_ids.is_empty() {
            None
        } else {
            let mounted = self
                .kv_mount_cached_manifest(crate::kvlink::KvMountRequest {
                    brick_ids: request.behind_brick_ids.clone(),
                    compose_mode: request.behind_compose_mode.clone(),
                    gamma: request.behind_gamma,
                    core_parameters: request.core_parameters.clone(),
                    // It waits for room as any other storing does: as long as something runs that may give some back.
                    wait_seconds: Some(f64::MAX),
                    own_tokens: body.len() + 1,
                    own_output: 1,
                    for_storing: true,
                    ..Default::default()
                })
                .await
                .map_err(|error| match error {
                    Error::Admission(AdmissionError::Capacity(short)) => Error::admission(
                        AdmissionError::Capacity,
                        format!("kv/extract: no room to join the files in front ({short}). Stored bricks hold it; give some back (/v1/kv/evict) or move them to host memory (/v1/kv/offload)"),
                    ),
                    error => error,
                })?;
            Some((
                usize::try_from(mounted.total_tokens).map_err(|_| "joined bricks exceed the address space")?,
                BorrowedView { model: self, handle: mounted.checkpoint_id },
            ))
        };
        let primer_len = behind.as_ref().map_or(primer.len(), |(tokens, _)| *tokens);
        let endpoint_len = primer_len + body.len();
        let sentinel =
            crate::kvlink::BpeValidPagePadder::sentinel_token(frontend, body.last().copied());
        let mut tokens = Vec::with_capacity(endpoint_len + 1);
        tokens.extend_from_slice(&primer);
        tokens.extend_from_slice(&body);
        tokens.push(sentinel);
        if endpoint_len + 2 > self.config.limits.max_sequence_tokens {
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
        if behind.is_some() {
            message_boundaries.push(body.len()); // counted from the end of the joined bricks, as in a question
        } else {
            if primer_len > 0 && primer_len < endpoint_len {
                message_boundaries.push(primer_len);
            }
            message_boundaries.push(endpoint_len);
        }
        let data = crate::model::PromptData {
            positions: if self.config.contract.frontend.position_dimensions > 0 {
                (0..tokens.len()).map(|i| [i as i64; 3]).collect()
            } else {
                Vec::new()
            },
            vision_token_indices: if self.config.contract.vision.enabled() {
                vec![-1; tokens.len()]
            } else {
                Vec::new()
            },
            spans: Vec::new(),
            ..Default::default()
        };
        let mut prepared_input = crate::model::PreparedInput {
            tokens,
            token_expansions: Vec::new(),
            data,
            conditioning: Vec::new(),
            conditioned_inputs: Vec::new(),
        };
        if let Some(audio_spans) = request
            .audio_embeds_spans
            .as_deref()
            .filter(|s| !s.is_empty())
        {
            if audio_spans.iter().any(|s| s.placeholder_tag.is_some()) {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "kv/extract audio_embeds_spans requires explicit start_idx offsets",
                ));
            }
            crate::audio_embeds::apply_audio_embed_spans(
                &mut prepared_input,
                None,
                None,
                audio_spans,
                self.config.vision_feature_hidden_size,
                self.config.contract.vision.features_per_request,
                self.config.contract.vocabulary,
                self.config.contract.frontend.position_dimensions,
            )?;
            // Ensure spliced spans stay strictly inside the extracted brick body (before sentinel).
            if prepared_input
                .data
                .vision_token_indices
                .last()
                .is_some_and(|&idx| idx >= 0)
            {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "kv/extract audio_embeds_spans cannot cover the trailing sentinel token",
                ));
            }
        }
        let prompt = Prompt {
            tokens: prepared_input.tokens,
            message_boundaries,
            data: prepared_input.data,
            conditioned_inputs: prepared_input.conditioned_inputs,
            conditioning: prepared_input.conditioning,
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
            tml_guard: None,
            ignore_eos: true,
            cache_salt: None,
            logprobs: false,
            internal_logprobs: false,
            logprob_token_ids: Vec::new(),
            prompt_logprobs: false,
            preserve_message_anchor: false,
            force_boundary_snapshots: true,
            skip_host_prefix_offload: true,
            include_loop_telemetry: false,
            loop_telemetry_output: None,
            kvlink_checkpoint_id: behind.as_ref().map(|(_, view)| view.handle.clone()),
            kvlink_agent_id: None,
            kvlink_tail_only: behind.is_some(),
            kvlink_tail_cache: behind.is_some(),
            explicit_output_limit: false,
            max_speculative_width: None,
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
        crate::kvlink::validate_gamma_gdn(request.gamma_gdn)
            .map_err(|e| e.admission_context(AdmissionError::Invalid))?;
        request
            .resolve_keystone_config()
            .map_err(|e| e.admission_context(AdmissionError::Invalid))?;
        if request.wait_seconds.is_some_and(|seconds| !seconds.is_finite() || seconds < 0.0) {
            return Err(Error::admission(AdmissionError::Invalid, crate::kvlink::WAIT_SECONDS_ERROR));
        }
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
        let mut copy = CopyOnItsWay { reply: reply_rx, sender: self.kv_sender.clone(), ephemeral, cache_manifest };
        (&mut copy.reply).await.map_err(|_| {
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
        _frontend: &crate::frontend::Frontend,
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
        // Nothing reads the text of a patch into its new pages: they would be joined with whatever lay in them before,
        // text of others too.
        if request.replacement_brick_id.is_none() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "kv/patch requires replacement_brick_id: store the text with /v1/kv/extract first",
            ));
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.send_kv_command(KvControlCommand::Patch {
            request,
            core_parameters,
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
    ) -> Result<KvMoved<crate::kvlink::KvOffloadResponse>> {
        let started = std::time::Instant::now();
        if request.brick_ids.is_empty() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "brick_ids must be nonempty",
            ));
        }
        let target = crate::kvlink::BrickTier::parse_offload_target(&request.target)?;
        if target == crate::kvlink::BrickTier::Nvme {
            let Some(base) = self.kvlink_nvme_offload_dir.as_deref() else {
                return Err(Error::admission(
                    AdmissionError::Forbidden,
                    NVME_DISABLED_ERROR_MSG,
                ));
            };
            if !request.immutable {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "nvme offload requires immutable=true to protect SSD TBW",
                ));
            }
            crate::kvlink::nvme_offload_dir_for_request(base, request.nvme_dir.as_deref())?;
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
    ) -> Result<KvMoved<crate::kvlink::KvReloadResponse>> {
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

    pub async fn kv_active(&self) -> Result<crate::kvlink::KvActiveResponse> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.send_kv_command(KvControlCommand::Active { reply: reply_tx })?;
        reply_rx.await.map_err(|_| {
            Error::execution(
                ExecutionError::Worker,
                "model worker closed before completing kv/active",
            )
        })?
    }

    pub async fn kv_hotswap(
        &self,
        request: crate::kvlink::KvHotSwapRequest,
        frontend: &crate::frontend::Frontend,
    ) -> Result<crate::kvlink::KvHotSwapResponse> {
        let started = std::time::Instant::now();
        if !request.all && request.agent_ids.is_empty() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "kv/hotswap requires agent_ids or all=true",
            ));
        }
        let core_parameters = self
            .config
            .contract
            .resolve_core_parameters(&request.core_parameters)
            .map_err(|e| e.admission_context(AdmissionError::Invalid))?;
        let inject_tokens = match request.inject_text.as_deref() {
            Some(text) if !text.is_empty() => frontend
                .encode_ordinary(text)
                .map_err(|e| e.admission_context(AdmissionError::Invalid))?,
            _ => Vec::new(),
        };
        let (reply_tx, reply_rx) = oneshot::channel();
        self.send_kv_command(KvControlCommand::HotSwap {
            request,
            core_parameters,
            inject_tokens,
            started,
            reply: reply_tx,
        })?;
        reply_rx.await.map_err(|_| {
            Error::execution(
                ExecutionError::Worker,
                "model worker closed before completing kv/hotswap",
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
        self.kvlink.manifest_views = crate::kvlink::ManifestViewCache::with_capacity(
            crate::kvlink::DEFAULT_MAX_CACHED_MANIFEST_VIEWS.max(self.config.limits.max_active),
        );
        #[cfg(feature = "runtime-core")]
        {
            self.kvlink.lora_patcher = lora_patcher;
        }
        self.kvlink
            .bricks
            .set_page_tokens(self.config.contract.cache.page_tokens.max(1));
        self.kvlink.state_layout = geometry
            .as_ref()
            .map(|g| {
                crate::kvlink::StateRowKvLinkLayout::from_geometry_and_contract(
                    g,
                    Some(&self.config.contract),
                )
            })
            .unwrap_or_default();
        self.scheduler
            .set_shifted_mtp_drafter(self.kvlink.state_layout.arch_profile.has_shifted_mtp());
        eprintln!(
            "[kvlink] attached arch={:?} page_tokens={} local_rings={} recurrent_spans={} consumed_tokens_offset={:?}",
            self.kvlink.state_layout.arch_profile,
            self.kvlink.bricks.page_tokens(),
            self.kvlink.state_layout.local_ring_offsets.len(),
            self.kvlink.state_layout.recurrent_spans.len(),
            self.kvlink.state_layout.consumed_tokens_offset,
        );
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
                        derived_cache_salt: None,
                        events,
                        admission: Mutex::new(Some(admission)),
                        first_token: std::cell::Cell::new(Some(first_token)),
                        cancelled,
                        failure,
                        outcome,
                        metrics,
                        observation: None,
                        timings: std::cell::Cell::new(super::RequestTimings::default()),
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
                        one_shot_mask: None,
                        fanout_leader: None,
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
                        initial_kvlink_checkpoint_id: None,
                        initial_prompt_len: None,
                        ephemeral_hotswap_handles: Vec::new(),
                        hotswap_count: 0,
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
                    if let Some(seconds) = request.wait_seconds {
                        let until = std::time::Duration::try_from_secs_f64(seconds)
                            .ok()
                            .and_then(|wait| started.checked_add(wait));
                        // Tried after the questions in the queue, in the same pass: one of them may be about to run.
                        self.kvlink.waiting_mounts.push_back(WaitingMount {
                            request,
                            core_parameters,
                            ephemeral,
                            cache_manifest,
                            started,
                            until,
                            needs: None,
                            place_sought: None,
                            reply,
                        });
                        self.kvlink.waiting_mounts_seen = None;
                        continue;
                    }
                    let result = loop {
                        let result = self.handle_kv_mount_inner(
                            request.clone(),
                            core_parameters.clone(),
                            ephemeral,
                            cache_manifest,
                            started,
                            None,
                        );
                        if !matches!(result, Err(Error::Admission(AdmissionError::Capacity(_)))) || !self.give_way(true)? {
                            break result;
                        }
                    };
                    self.answer_mount(reply, ephemeral, cache_manifest, result);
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
                    started,
                    reply,
                } => {
                    let result =
                        self.handle_kv_patch(request, core_parameters, started);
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
                KvControlCommand::Active { reply } => {
                    let result = self.handle_kv_active();
                    let _ = reply.send(result);
                }
                KvControlCommand::HotSwap {
                    request,
                    core_parameters,
                    inject_tokens,
                    started,
                    reply,
                } => {
                    self.handle_kv_hotswap_start(
                        request,
                        core_parameters,
                        inject_tokens,
                        started,
                        reply,
                    );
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

    /// The joined copies in which a file stood, when it is taken away, stored anew or leaves the card. The old
    /// text does not stay on the card, to be asked for by the copy's name, and the room goes to texts that are
    /// still wanted. A copy that is being read at this moment stays, as before.
    fn invalidate_mounted_views_for_brick(&mut self, brick_id: &str) {
        let stale: Vec<_> = self
            .kvlink
            .mounted_views
            .extract_if(|_, entry| entry.brick_ids.iter().any(|id| id == brick_id))
            .map(|(_, entry)| entry)
            .collect();
        for entry in stale {
            let _ = self.scheduler.try_reclaim_unpinned_checkpoint(entry.checkpoint_id);
            // Its words go too, also when it had left by itself.
            if self.scheduler.cache().checkpoint(entry.checkpoint_id).is_err() {
                self.kvlink.synthetic_tokens.remove(&entry.handle);
                self.kvlink.synthetic_params.remove(&entry.handle);
            }
        }
    }

    fn handle_kv_mount_inner(
        &mut self,
        request: crate::kvlink::KvMountRequest,
        core_parameters: crate::model::CoreParameters,
        ephemeral: bool,
        cache_manifest: bool,
        started: std::time::Instant,
        check: Option<&mut RoomCheck>,
    ) -> Result<crate::kvlink::KvMountResponse> {
        let mode = crate::kvlink::ComposeMode::parse(&request.compose_mode, request.gamma)
            .map_err(|e| e.admission_context(AdmissionError::Invalid))?;
        let lightning_cfg = request
            .resolve_lightning_5m_config()
            .map_err(|e| e.admission_context(AdmissionError::Invalid))?;
        let gamma_gdn = request
            .resolve_effective_gamma_gdn()
            .map_err(|e| e.admission_context(AdmissionError::Invalid))?;
        let mut keystone_cfg = request
            .resolve_keystone_config()
            .map_err(|e| e.admission_context(AdmissionError::Invalid))?;
        if let Some(lcfg) = lightning_cfg.as_ref()
            && lcfg.keystone_boost > 1.0
        {
            match keystone_cfg.as_mut() {
                Some(ks) => {
                    if ks.balance == 1.0 {
                        ks.balance = lcfg.keystone_boost;
                    }
                }
                None => {
                    keystone_cfg = Some(crate::kvlink::KeystoneKvbConfig {
                        balance: lcfg.keystone_boost,
                        anchor_brick: request.keystone_anchor_brick.clone(),
                        ..Default::default()
                    });
                }
            }
        }
        let bricks = self
            .kvlink
            .bricks
            .resolve_for_mount(&request.brick_ids, &core_parameters)?;
        // Fail closed with HTTP 409 Conflict if tail is Stripped under `naive_last` or all
        // bricks are Stripped under `decay_blend` / `naive_zero`.
        crate::kvlink::validate_mount_states(&bricks, mode)?;
        let keystone_slice_summary = match keystone_cfg.as_ref() {
            Some(cfg) => {
                let (_tags, summary) = crate::kvlink::build_keystone_page_slice_tags(&bricks, cfg)
                    .map_err(|e| e.admission_context(AdmissionError::Invalid))?;
                Some(summary)
            }
            None => None,
        };
        let lightning_5m_summary = match lightning_cfg.as_ref() {
            Some(lcfg) => {
                let anchor = keystone_cfg
                    .as_ref()
                    .and_then(|ks| ks.anchor_brick.as_deref())
                    .or(request.keystone_anchor_brick.as_deref());
                let primer_tokens = keystone_cfg.as_ref().map_or(64, |ks| ks.primer_tokens);
                let summary = crate::kvlink::build_lightning_5m_mount_summary(
                    &bricks,
                    lcfg,
                    anchor,
                    primer_tokens,
                )
                .map_err(|e| e.admission_context(AdmissionError::Invalid))?;
                Some(summary)
            }
            None => None,
        };

        let total_pages: usize = bricks.iter().map(|b| b.page_ids.len()).sum();
        let total_tokens: u64 = bricks.iter().map(|b| b.n_tokens).sum();
        if total_tokens as usize > self.config.limits.max_sequence_tokens {
            return Err(Error::admission(
                AdmissionError::Context,
                "mounted brick sequence exceeds model context",
            ));
        }
        let digest = crate::kvlink::core_parameters_digest(&core_parameters);
        let view_key = MountViewKey {
            brick_ids: request.brick_ids.clone(),
            mode_id: mode.mode_id(),
            gamma_bits: mode.gamma().to_bits(),
            gamma_gdn_bits: gamma_gdn.to_bits(),
            lightning_5m_fingerprint: lightning_cfg
                .as_ref()
                .map_or(0, crate::kvlink::Lightning5MConfig::cache_fingerprint),
            params_digest: digest,
        };

        let reads = crate::kvlink::states_read(&bricks, mode, self.keeps_all_states());

        // Level-1 Canonical View Dedup: concurrent agents mounting identical brick lists share
        // ONE `CheckpointId` and 1x physical VRAM pages (0 copies, 0 extra STATE_ROWS slots).
        if !cache_manifest && let Some(entry) = self.kvlink.mounted_views.get_mut(&view_key) {
            let handle = entry.handle.clone();
            let cp_id = entry.checkpoint_id;
            let cached_tokens = entry.total_tokens;
            let cached_pages = entry.n_pages;
            let cached_gamma_gdn = entry.gamma_gdn;
            let cached_keystone = keystone_slice_summary
                .clone()
                .or_else(|| entry.keystone_slice_summary.clone());
            let cached_lightning = lightning_5m_summary
                .clone()
                .or_else(|| entry.lightning_5m_summary.clone());
            let still_live = self
                .scheduler
                .lookup_synthetic_checkpoint(&handle)
                .ok()
                .flatten()
                .is_some();
            if still_live {
                if ephemeral {
                    if self.kvlink.ephemeral_views.register(handle.clone(), cp_id) {
                        if let Err(error) = self.scheduler.pin_checkpoint(cp_id) {
                            let _ = self.kvlink.ephemeral_views.release(&handle);
                            return Err(error);
                        }
                    }
                } else {
                    entry.persistent = true;
                }
                let now_ms = crate::kvlink::unix_now_ms();
                let gdsf_clock = self.kvlink.ram_gdsf_clock;
                for brick in &bricks {
                    if let Some(rec) = self.kvlink.bricks.get_mut(&brick.brick_id) {
                        rec.freq = rec.freq.saturating_add(1);
                        rec.last_used_ms = now_ms;
                        rec.stamp_gdsf_h(gdsf_clock);
                    }
                }
                self.states_leave_after_joining(&request.brick_ids, &reads, &handle);
                return Ok(crate::kvlink::KvMountResponse {
                    checkpoint_id: handle,
                    total_tokens: cached_tokens,
                    n_pages: cached_pages,
                    compose_ms: started.elapsed().as_secs_f64() * 1000.0,
                    shared_pages_reused: cached_pages,
                    allocated_pages: 0,
                    view_cache_hit: true,
                    gamma_gdn: cached_gamma_gdn,
                    keystone_slice_summary: cached_keystone,
                    lightning_5m_summary: cached_lightning,
                });
            } else {
                self.kvlink.mounted_views.remove(&view_key);
                self.kvlink.synthetic_tokens.remove(&handle);
                self.kvlink.synthetic_params.remove(&handle);
            }
        }

        let h_bus = if cache_manifest {
            let h_bus = crate::kvlink::compute_manifest_bus_hash_with_lightning_5m(
                &bricks,
                mode,
                gamma_gdn,
                lightning_cfg.as_ref(),
                &core_parameters,
            );
            if let Some(hit) = self.kvlink.manifest_views.borrow_hit(&h_bus, &bricks) {
                if self
                    .scheduler
                    .lookup_synthetic_checkpoint(&hit.checkpoint_handle)
                    .ok()
                    .flatten()
                    .is_some()
                {
                    self.kvlink.manifest_views.borrowed_by(&hit.checkpoint_handle, request.for_storing, false);
                    let now_ms = crate::kvlink::unix_now_ms();
                    let gdsf_clock = self.kvlink.ram_gdsf_clock;
                    for brick in &bricks {
                        if let Some(rec) = self.kvlink.bricks.get_mut(&brick.brick_id) {
                            rec.freq = rec.freq.saturating_add(1);
                            rec.last_used_ms = now_ms;
                            rec.stamp_gdsf_h(gdsf_clock);
                        }
                    }
                    self.states_leave_after_joining(&request.brick_ids, &reads, &hit.checkpoint_handle);
                    return Ok(crate::kvlink::KvMountResponse {
                        checkpoint_id: hit.checkpoint_handle,
                        total_tokens: hit.total_tokens,
                        n_pages: hit.n_pages,
                        shared_pages_reused: hit.n_pages,
                        allocated_pages: 0,
                        view_cache_hit: true,
                        compose_ms: started.elapsed().as_secs_f64() * 1000.0,
                        gamma_gdn,
                        keystone_slice_summary,
                        lightning_5m_summary,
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
        // `naive_last` (and `gamma_gdn == 1.0`, `lightning_5m` disabled, so neither damping nor
        // virtual MRoPE mutates the source brick) when NOT building a cached `H_bus` manifest root.
        if !cache_manifest
            && mode == crate::kvlink::ComposeMode::NaiveLast
            && gamma_gdn == crate::kvlink::DEFAULT_GDN_DAMPING_GAMMA
            && lightning_cfg.is_none()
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
                shared_pages_reused: total_pages,
                allocated_pages: 0,
                view_cache_hit: false,
                gamma_gdn,
                keystone_slice_summary,
                lightning_5m_summary,
            });
        }

        // Zero-copy per-brick physical `PageId` sharing:
        // Reuse source brick pages directly whenever `delta == 0` (same offset on Qwen4) OR
        // on position-invariant / RelPos architectures (Inkling 2 Mini — even across different
        // offsets!), allocating fresh pages ONLY for bricks that require MRoPE rotation or
        // duplicate page occurrences within the same mount.
        let arch = self.kvlink.state_layout.arch_profile;
        let mut seen_pages: HashSet<crate::cache::PageId> = HashSet::with_capacity(total_pages);
        let mut brick_plan: Vec<(bool, i64)> = Vec::with_capacity(bricks.len());
        let mut copy_needed_pages = 0usize;
        let mut shared_pages_reused = 0usize;
        let mut pos_target = 0i64;
        for (idx, brick) in bricks.iter().enumerate() {
            if idx > 0
                && let Some(lcfg) = lightning_cfg.as_ref()
            {
                pos_target = pos_target.saturating_add(lcfg.brick_gap as i64);
            }
            let delta = pos_target - brick.orig_pos_offset as i64;
            let zero_copy_arch =
                delta == 0 || arch != crate::kvlink::KvArchProfile::QwenMrRope;
            let all_unique_and_owned = brick.checkpoint_id.is_some()
                && brick.page_ids.iter().all(|p| !seen_pages.contains(p));
            let can_share = zero_copy_arch && all_unique_and_owned;
            if can_share {
                for &p in &brick.page_ids {
                    seen_pages.insert(p);
                }
                shared_pages_reused += brick.page_ids.len();
            } else {
                copy_needed_pages += brick.page_ids.len();
            }
            brick_plan.push((can_share, delta));
            pos_target += brick.n_tokens as i64;
        }

        let away = reads.iter().filter(|&&place| bricks[place].state.in_host_memory().is_some()).count();
        if let Some(check) = check {
            let own_tokens = if request.own_tokens_hold_files {
                request.own_tokens.saturating_sub(total_tokens as usize)
            } else {
                request.own_tokens
            };
            let behind = if own_tokens > 0 {
                self.scheduler.pages_behind(total_tokens as usize, own_tokens, request.own_output)
            } else {
                0
            };
            self.look_for_room(check, copy_needed_pages, behind, away)?;
        } else if away > 0 {
            // Nobody waits here. No state moves for a joining that will be refused.
            let (needs, room) = (copy_needed_pages + (away + 1) * self.scheduler.state_page_count(), self.room_pages());
            if room < needs {
                return Err(Error::admission(
                    AdmissionError::Capacity,
                    format!("{needs} KV pages needed to join the files, with {away} states from host memory; {room} can be had"),
                ));
            }
        }
        // What this joining reads comes back to the card, and what it does not read is not looked at: with a mode that
        // weighs the states, those that are left weigh so much more that all add up to one.
        let mut done_with = Vec::new();
        for &place in &reads {
            done_with.extend(self.bring_state_back(&request.brick_ids[place])?);
        }
        if !done_with.is_empty() {
            self.free_beside(done_with); // not before the last one is there: both want the same lock of the system
        }
        let mut bricks = bricks;
        for (place, brick) in bricks.iter_mut().enumerate() {
            brick.state = if reads.contains(&place) {
                self.kvlink.bricks.get(&brick.brick_id).map_or(crate::kvlink::BrickState::Stripped, |now| now.state.clone())
            } else {
                crate::kvlink::BrickState::Stripped
            };
        }
        #[cfg(test)]
        {
            let mark = |brick: &crate::kvlink::BrickRecord| self.kvlink.state_marks.get(&brick.state.slot()?.0).copied();
            self.kvlink.marks_joined = bricks.iter().map(mark).collect();
            // In every test: what is joined is the state of that very text, wherever it has been meanwhile.
            for (brick, mark) in bricks.iter().zip(&self.kvlink.marks_joined) {
                assert!(mark.is_none() || brick.front_end.is_none() || *mark == Some(brick.state_mark()), "a wrong state for {}", brick.brick_id);
            }
            for &place in &reads {
                assert!(bricks[place].state.slot().is_some(), "the state of {} was left out", bricks[place].brick_id);
            }
        }
        let (fresh_pages, dst_snaps) =
            self.allocate_kvlink_storage_with_view_eviction(copy_needed_pages, 1)?;
        let dst_snap = dst_snaps[0];
        let dst_slot = self.scheduler.snapshot_slot(dst_snap);
        let mut final_pages = Vec::with_capacity(total_pages);
        let mut copy_ops: Vec<(crate::cache::PageId, crate::cache::PageId, i64)> =
            Vec::with_capacity(copy_needed_pages);
        let mut fresh_cursor = 0usize;
        for (brick, &(can_share, delta)) in bricks.iter().zip(brick_plan.iter()) {
            if can_share {
                final_pages.extend_from_slice(&brick.page_ids);
            } else {
                for &src_p in &brick.page_ids {
                    let dst_p = fresh_pages[fresh_cursor];
                    fresh_cursor += 1;
                    final_pages.push(dst_p);
                    copy_ops.push((src_p, dst_p, delta));
                }
            }
        }
        if let (Some(geometry), Some(composer)) =
            (&self.kvlink.geometry, &mut self.kvlink.composer)
        {
            if let Err(error) = unsafe {
                composer.compose_bricks_gpu_selective_with_damping(
                    geometry,
                    &self.kvlink.state_layout,
                    &bricks,
                    &copy_ops,
                    dst_slot,
                    mode,
                    gamma_gdn,
                )
            } {
                self.scheduler
                    .release_kvlink_storage(fresh_pages, vec![dst_snap]);
                return Err(error);
            }
        }
        let (cp_id, handle) = match self.scheduler.publish_synthetic_checkpoint(
            None,
            &final_pages,
            crate::cache::StateSnapshot {
                id: dst_snap,
                consumed_tokens: total_tokens,
            },
            digest,
        ) {
            Ok(published) => published,
            Err(error) => {
                self.scheduler
                    .release_kvlink_storage(fresh_pages, vec![dst_snap]);
                return Err(error);
            }
        };
        // To have it again is to join it again, not to read all its text: 5 ms, measured (middle of 295: 5.7),
        // and 5 microseconds a page.
        self.scheduler.set_cost(cp_id, 5_000_000 + 5_000 * copy_needed_pages as u64);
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
            self.kvlink.manifest_views.borrowed_by(&handle, request.for_storing, true);
            self.kvlink.manifest_views.made_from_states_of(&handle, reads.iter().map(|&place| request.brick_ids[place].clone()).collect());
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
        if !cache_manifest {
            self.kvlink.mounted_views.insert(
                view_key,
                MountedViewCacheEntry {
                    checkpoint_id: cp_id,
                    handle: handle.clone(),
                    brick_ids: request.brick_ids.clone(),
                    total_tokens,
                    n_pages: total_pages,
                    persistent: !ephemeral,
                    gamma_gdn,
                    keystone_slice_summary: keystone_slice_summary.clone(),
                    lightning_5m_summary: lightning_5m_summary.clone(),
                },
            );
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
        self.states_leave_after_joining(&request.brick_ids, &reads, &handle);
        self.kvlink.synthetic_tokens.insert(handle.clone(), combined_tokens);
        self.kvlink.synthetic_params.insert(handle.clone(), digest);
        Ok(crate::kvlink::KvMountResponse {
            checkpoint_id: handle,
            total_tokens,
            n_pages: total_pages,
            compose_ms: started.elapsed().as_secs_f64() * 1000.0,
            shared_pages_reused,
            allocated_pages: copy_needed_pages,
            view_cache_hit: false,
            gamma_gdn,
            keystone_slice_summary,
            lightning_5m_summary,
        })
    }

    /// Something waits for room, and nothing that the scheduler may evict is left. What only looks taken gives
    /// way, one thing at a time: a state that is to leave anyway, the text in front of a stored file, the joined copy of an
    /// old question, pages that lie in the way of a state. True if there is something new to try. `bricks`: they may be touched too.
    pub(super) fn give_way(&mut self, bricks: bool) -> Result<bool> {
        if self.scheduler.retirement_pending() {
            return Ok(false); // more is on its way already
        }
        if bricks && (self.let_a_state_go()? || self.let_a_front_go()?) {
            return Ok(true);
        }
        if let Some(victim) = self.kvlink.manifest_views.evict_lru_idle() {
            self.reclaim_manifest_view_entries(vec![victim]);
            return Ok(true);
        }
        Ok(bricks && self.clear_a_place()?)
    }

    /// Separates one stored file from the text in front of it, which becomes ordinary cache. False if none can be.
    fn let_a_front_go(&mut self) -> Result<bool> {
        let holding: Vec<_> =
            self.kvlink.bricks.iter().filter(|b| self.holds_front(b)).map(|b| b.brick_id.clone()).collect();
        for brick_id in holding {
            self.hold_only_own_pages(&brick_id)?;
            if self.kvlink.bricks.get(&brick_id).is_some_and(|brick| !self.holds_front(brick)) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Moves the pages of stored files out of the way of one state.
    fn clear_a_place(&mut self) -> Result<bool> {
        let mut owner = HashMap::new();
        for brick in self.kvlink.bricks.iter() {
            if let Some(id) = brick.checkpoint_id {
                let own: HashSet<_> = brick.page_ids.iter().copied().collect();
                let movable = self.scheduler.movable_pages(id);
                // A checkpoint that holds more than the file: others may know its pages by their old place.
                if movable.iter().all(|page| own.contains(page)) {
                    owner.extend(movable.into_iter().map(|page| (page, (brick.brick_id.clone(), id))));
                }
            }
        }
        let Some(moves) = self.scheduler.pages_in_the_way_of_a_state(&owner.keys().copied().collect()) else {
            return Ok(false);
        };
        if let (Some(geometry), Some(composer)) = (&self.kvlink.geometry, &mut self.kvlink.composer) {
            let (from, to): (Vec<_>, Vec<_>) = moves.iter().copied().unzip();
            unsafe {
                composer.copy_pages_dtod(geometry, &from, &to)?;
            }
            composer.wait_for_copies()?;
        }
        let mut of_file: HashMap<_, Vec<_>> = HashMap::new();
        for pair in moves {
            of_file.entry(owner[&pair.0].clone()).or_default().push(pair);
        }
        for ((brick_id, id), pairs) in of_file {
            self.scheduler.move_pages(id, &pairs)?;
            let places: HashMap<_, _> = pairs.into_iter().collect();
            if let Some(brick) = self.kvlink.bricks.get_mut(&brick_id) {
                for page in &mut brick.page_ids {
                    *page = *places.get(page).unwrap_or(page);
                }
            }
        }
        Ok(true)
    }

    pub(super) fn allocate_kvlink_storage_with_view_eviction(
        &mut self,
        pages: usize,
        snapshots: usize,
    ) -> Result<(Vec<crate::cache::PageId>, Vec<crate::cache::SnapshotId>)> {
        loop {
            match self.scheduler.allocate_kvlink_storage(pages, snapshots) {
                Ok(alloc) => return Ok(alloc),
                // The caller has read where its bricks lie. They stay there.
                Err(err) if matches!(err, Error::Admission(AdmissionError::Capacity(_))) => {
                    if self.give_way(false)? {
                        continue;
                    }
                    return Err(err);
                }
                Err(err) => return Err(err),
            }
        }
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
        self.copy_was_given_back();
    }

    /// Whoever waits for room looks again: a copy that nobody reads gives way, but frees no page before it is asked to.
    fn copy_was_given_back(&mut self) {
        self.kvlink.copies_given_back += 1;
        self.others_look_again();
    }

    /// Changes whenever [`Self::room_pages`] may, while nothing runs.
    pub(super) fn room_changes(&self) -> (u64, u64, usize) {
        (self.scheduler.cache().changes(), self.kvlink.copies_given_back, self.kvlink.manifest_views.borrows().map(|(_, callers)| callers).sum())
    }

    /// Pages that can be had now, see [`crate::scheduler::RequestScheduler::room`].
    pub(super) fn room_pages(&self) -> usize {
        self.scheduler.room(&self.kvlink.manifest_views.idle())
    }

    /// Pages that the answers need which were set aside for want of them. What can be had is for these answers first.
    fn pages_for_answers_set_aside(&self) -> usize {
        let of = |incoming: &Incoming| {
            let copy = incoming.prompt.kvlink_checkpoint_id.as_ref().and_then(|handle| self.kvlink.synthetic_tokens.get(handle));
            let copy = copy.map_or(0, Vec::len).min(incoming.prompt.tokens.len());
            self.scheduler.pages_behind(copy, incoming.prompt.tokens.len() - copy, incoming.prompt.max_new_tokens)
        };
        self.parked.iter().filter(|(_, parked)| parked.swapped.is_some()).map(|(incoming, _)| of(incoming)).sum()
    }

    fn where_places_come_from(&self) -> (usize, usize, u64) {
        (self.scheduler.free_slot_count(), self.kvlink.bricks.len(), self.kvlink.copies_given_back)
    }

    /// Whether an answer that has begun would lack the pages that a joining takes.
    fn answers_come_first(&self, room: usize, needs: usize) -> bool {
        let aside = self.pages_for_answers_set_aside();
        self.scheduler.has_starved_request() || (aside > 0 && room < needs + self.scheduler.state_page_count() + aside)
    }

    /// `behind`: pages that the question itself takes beside the copy. `away`: states that have to come back from host memory.
    fn look_for_room(&self, check: &mut RoomCheck, copy: usize, behind: usize, away: usize) -> Result<()> {
        let one = self.scheduler.state_page_count();
        // With the state of the copy itself, so that none of them moves if they do not all fit.
        let states = if away > 0 { (away + 1) * one } else { 0 };
        let needs = copy + behind + states;
        check.needs = Some(needs);
        let room = *check.room.get_or_insert_with(|| self.room_pages());
        let no_room = |why: &str| {
            Err(Error::admission(
                AdmissionError::Capacity,
                format!("{copy} KV pages needed to join the files, {behind} for the question{} and a place for a state; {room} can be had{why}",
                    if away > 0 { format!(", {} for {away} states from host memory", states - one) } else { String::new() }),
            ))
        };
        check.never = needs > self.config.limits.pages as usize;
        if check.never {
            return no_room(", and the whole card has fewer");
        }
        if room < needs {
            // In the order of `give_way`. How many of the states can really leave is only known when they are asked to.
            let leaving = self.kvlink.states_to_go.len() * one;
            if room + leaving + self.held_front_pages() >= needs {
                check.helps = if leaving > 0 { Helps::LettingStatesGo } else { Helps::LettingFrontsGo };
            }
            return no_room("");
        }
        if self.answers_come_first(room, needs) {
            return no_room(", and an answer that has begun needs them first");
        }
        if !self.scheduler.has_room_for(&self.kvlink.manifest_views.idle(), needs.saturating_sub(if away > 0 { one } else { 0 })) && !check.last {
            check.helps = Helps::MovingPages;
            return no_room(", but no place in a row for the state");
        }
        if self.scheduler.on_its_way(copy) {
            return no_room(", some of them when the card is done with them");
        }
        check.tried = true;
        check.room = None;
        Ok(())
    }

    /// Joins the files, or gives the joining back to wait: there is no room, but there may be before its time is over.
    /// `room`: what was counted for the one before, if nothing has changed since.
    fn try_waiting_mount(&mut self, mut mount: WaitingMount, room: &mut Option<usize>) -> Result<Option<WaitingMount>> {
        use super::super::metrics::JoinWait;
        let waited = mount.started.elapsed();
        if mount.reply.is_closed() {
            self.metrics.join_waited(JoinWait::Gone, waited);
            return Ok(None);
        }
        let over = mount.until.is_some_and(|until| until <= std::time::Instant::now());
        // A question that will be refused in the next pass gives its copy back.
        let in_vain = self.kvlink.in_vain.is_none() && self.nobody_gives_back();
        let mut check = RoomCheck { room: *room, last: over || in_vain, ..Default::default() };
        if let Some((_, needs)) = mount.needs.filter(|&(changes, _)| changes == self.scheduler.cache().changes())
            && !check.last
            && self.kvlink.states_to_go.is_empty()
        {
            let there = *room.get_or_insert_with(|| self.room_pages());
            if there < needs
                || self.answers_come_first(there, needs)
                || mount.place_sought == Some(self.where_places_come_from()) && !self.scheduler.has_room_for(&self.kvlink.manifest_views.idle(), needs)
            {
                return Ok(Some(mount));
            }
            check.room = *room;
        }
        let result = loop {
            check.tried = false;
            check.helps = Helps::Nothing;
            let result = self.handle_kv_mount_inner(
                mount.request.clone(),
                mount.core_parameters.clone(),
                mount.ephemeral,
                mount.cache_manifest,
                mount.started,
                Some(&mut check),
            );
            if !matches!(result, Err(Error::Admission(AdmissionError::Capacity(_)))) {
                break result;
            }
            // Text that stored files hold in front of them is not in the number. It becomes cache when they let go.
            let more = if check.tried {
                self.give_way(true)?
            } else if check.helps == Helps::LettingStatesGo {
                self.let_a_state_go()?;
                true // each time at least one fewer is left to go
            } else if check.helps == Helps::LettingFrontsGo || check.last && !check.never {
                self.let_a_front_go()?
            } else if check.helps == Helps::MovingPages && mount.place_sought != Some(self.where_places_come_from()) {
                let more = self.give_way(true)?;
                if !more && !self.scheduler.retirement_pending() {
                    mount.place_sought = Some(self.where_places_come_from()); // else more is on its way
                }
                more
            } else {
                false
            };
            if !more {
                break result;
            }
            check.room = None;
        };
        mount.needs = check.needs.map(|needs| (self.scheduler.cache().changes(), needs));
        // A copy that was there already and is read again is no room any more.
        *room = check.room.filter(|_| result.is_err());
        let result = match result {
            Err(Error::Admission(AdmissionError::Capacity(short))) => {
                if !check.last && !check.never {
                    return Ok(Some(mount));
                }
                let why = if check.never {
                    "waiting does not help".to_owned()
                } else if in_vain {
                    "nothing that runs will give any back".to_owned()
                } else {
                    format!("waited {:.1} s", waited.as_secs_f64())
                };
                Err(Error::admission(AdmissionError::Capacity, format!("{short}; {why}")))
            }
            result => result,
        };
        let end = match &result {
            Ok(_) => JoinWait::Joined,
            Err(Error::Admission(AdmissionError::Capacity(_))) => JoinWait::Refused,
            Err(_) => JoinWait::Failed,
        };
        self.metrics.join_waited(end, waited);
        self.answer_mount(mount.reply, mount.ephemeral, mount.cache_manifest, result);
        Ok(None)
    }

    /// Tries the joinings that wait, in the order they came, if something has come free or their time is over. One that
    /// fits passes one that does not.
    pub(super) fn try_waiting_mounts(&mut self) -> Result<bool> {
        if self.kvlink.waiting_mounts.is_empty() {
            return Ok(false);
        }
        let come_free = ComeFree {
            completed: self.scheduler.completed(),
            pages: self.scheduler.free_page_count(),
            states: self.scheduler.free_snapshot_count(),
            slots: self.scheduler.free_slot_count(),
            queued: self.pending.len() + self.parked.len(),
            copies_given_back: self.kvlink.copies_given_back,
            leaving: self.kvlink.states_to_go.len(),
        };
        let changed = self.kvlink.waiting_mounts_seen.replace(come_free) != Some(come_free);
        let now = std::time::Instant::now();
        let mut room = None;
        let mut progress = false;
        for mount in std::mem::take(&mut self.kvlink.waiting_mounts) {
            let over = mount.until.is_some_and(|until| until <= now);
            if !changed && !over && !mount.reply.is_closed() {
                self.kvlink.waiting_mounts.push_back(mount);
                continue;
            }
            match self.try_waiting_mount(mount, &mut room)? {
                Some(mount) => self.kvlink.waiting_mounts.push_back(mount),
                None => progress = true,
            }
        }
        // Something in the queue waits for an answer from elsewhere. When it is tried, no count shows it.
        if !self.scheduler.work_in_flight() && !self.all_were_tried() {
            self.kvlink.waiting_mounts_seen = None;
        }
        Ok(progress)
    }

    /// Before sleep: nobody waits through it.
    pub(super) fn refuse_waiting_mounts(&mut self) {
        for mount in std::mem::take(&mut self.kvlink.waiting_mounts) {
            self.metrics.join_waited(super::super::metrics::JoinWait::Failed, mount.started.elapsed());
            let _ = mount.reply.send(Err(Error::admission(AdmissionError::Unavailable, "server is going to sleep")));
        }
    }

    fn answer_mount(
        &mut self,
        reply: oneshot::Sender<Result<crate::kvlink::KvMountResponse>>,
        ephemeral: bool,
        cache_manifest: bool,
        result: Result<crate::kvlink::KvMountResponse>,
    ) {
        // The caller has gone and will not give the copy back.
        if let Err(Ok(copy)) = reply.send(result) {
            if cache_manifest {
                self.handle_kv_release_manifest_view(&copy.checkpoint_id);
            } else if ephemeral {
                self.handle_kv_release_view(&copy.checkpoint_id);
            }
        }
    }

    /// Joined copies that callers hold: the name of the copy and the number of callers.
    pub(super) fn borrowed_copies(&self) -> impl Iterator<Item = (&str, usize)> {
        self.kvlink.manifest_views.borrows().chain(self.kvlink.ephemeral_views.borrows())
    }

    /// Whether every request in the queue was tried with what is there now and found no room. One that was not may run,
    /// and so may one that waits for a place for a stored beginning: when that time is over it reads its text instead.
    fn all_were_tried(&self) -> bool {
        let resources = super::admission_resources(&self.scheduler);
        self.pending.iter().chain(self.parked.iter().map(|(incoming, _)| incoming)).all(|incoming| incoming.restore_wait.retry_at.is_none() && match incoming.blocked {
            Some(super::AdmissionBlock::Capacity(tried)) => tried == resources,
            Some(super::AdmissionBlock::GroupLeader(_)) => true,
            _ => false,
        })
    }

    /// Whether waiting for room is in vain: nothing runs, is on its way or is being copied to a host store, and every
    /// joined copy that somebody holds belongs to a question that waits for room itself.
    fn nobody_gives_back(&self) -> bool {
        if self.scheduler.work_in_flight() {
            return false;
        }
        let bricks = self.kvlink.bricks.iter().filter_map(|brick| brick.checkpoint_id);
        let mut owned = HashMap::new();
        for id in bricks.chain(self.kvlink.manifest_views.kept()).chain(self.kvlink.ephemeral_views.kept()) {
            *owned.entry(id).or_insert(0) += 1;
        }
        if self.scheduler.cache().pinned_beside(&owned) {
            return false;
        }
        if !self.all_were_tried() {
            return false;
        }
        // Several choices of one request share its copy, so there may be more questions for a copy than callers.
        let mut waiting: HashMap<&str, usize> = HashMap::new();
        for incoming in self.pending.iter().chain(self.parked.iter().map(|(incoming, _)| incoming)) {
            for handle in held_copies(incoming) {
                *waiting.entry(handle).or_insert(0) += 1;
            }
        }
        self.borrowed_copies().all(|(handle, callers)| callers <= waiting.get(handle).copied().unwrap_or(0))
    }

    /// Marks one question that has not begun and would wait for ever. The next pass tries it once more and
    /// refuses it then, see [`Self::is_to_be_refused`]. Looked at when all have been tried, and not while one is tried: the last one may be
    /// refused otherwise, or its caller may go, and then nobody would look at the others again.
    /// If questions keep room from each other with their joined copies, one of them learns it alone: the others wait
    /// until its copy is given back. One without a copy lets those that hold one learn it first.
    pub(super) fn find_one_in_vain(&mut self) {
        self.kvlink.in_vain = None;
        let nobody = self.pending.is_empty() && self.parked.iter().all(|(_, parked)| !parked.has_not_begun());
        if nobody || !self.nobody_gives_back() {
            return;
        }
        let borrowed: HashSet<_> = self.borrowed_copies().map(|(handle, _)| handle.to_owned()).collect();
        let parked = self.parked.iter().filter(|(_, parked)| parked.has_not_begun()).map(|(incoming, _)| incoming);
        let one = self
            .pending
            .iter()
            .chain(parked)
            .filter(|incoming| matches!(incoming.blocked, Some(super::AdmissionBlock::Capacity(_))))
            .max_by_key(|incoming| (held_copies(incoming).any(|handle| borrowed.contains(handle)), incoming.arrival_ns));
        let one = one.map(|incoming| incoming.cancelled.clone());
        self.kvlink.in_vain = one;
    }

    pub(super) fn try_the_one_in_vain(&mut self) {
        if self.kvlink.in_vain.is_some() && !self.nobody_gives_back() {
            self.kvlink.in_vain = None; // a copy is on its way back, or somebody new has come
        }
        let Some(one) = &self.kvlink.in_vain else { return };
        for incoming in self.pending.iter_mut().chain(self.parked.iter_mut().map(|(incoming, _)| incoming)) {
            if std::sync::Arc::ptr_eq(one, &incoming.cancelled) && matches!(incoming.blocked, Some(super::AdmissionBlock::Capacity(_))) {
                incoming.blocked = None;
            }
        }
    }

    /// Whether [`Self::find_one_in_vain`] has marked this question, and nothing has begun to run since.
    pub(super) fn is_to_be_refused(&self, incoming: &Incoming) -> bool {
        self.kvlink.in_vain.as_ref().is_some_and(|one| std::sync::Arc::ptr_eq(one, &incoming.cancelled)) && !self.scheduler.work_in_flight()
    }

    /// A question was refused: the others look again, whether it had something to give back or not.
    pub(super) fn others_look_again(&mut self) {
        self.kvlink.waiting_mounts_seen = None;
        for incoming in self.pending.iter_mut().chain(self.parked.iter_mut().map(|(incoming, _)| incoming)) {
            if matches!(incoming.blocked, Some(super::AdmissionBlock::Capacity(_))) {
                incoming.blocked = None;
            }
        }
    }

    fn handle_kv_release_view(&mut self, checkpoint_handle: &str) {
        if let Some(cp_id) = self.kvlink.ephemeral_views.release(checkpoint_handle) {
            let _ = self.scheduler.unpin_checkpoint(cp_id);
            let is_persistent = self
                .kvlink
                .mounted_views
                .values()
                .any(|entry| entry.handle == checkpoint_handle && entry.persistent);
            if !is_persistent {
                let (_, reclaimed) = self
                    .scheduler
                    .try_reclaim_unpinned_checkpoint(cp_id)
                    .unwrap_or((0, false));
                if reclaimed {
                    self.kvlink
                        .mounted_views
                        .retain(|_, entry| entry.handle != checkpoint_handle);
                    self.kvlink.synthetic_tokens.remove(checkpoint_handle);
                    self.kvlink.synthetic_params.remove(checkpoint_handle);
                }
            }
        }
        self.copy_was_given_back();
    }

    fn handle_kv_patch(
        &mut self,
        request: crate::kvlink::KvPatchRequest,
        core_parameters: crate::model::CoreParameters,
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
            (brick, toks)
        } else {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "kv/patch requires replacement_brick_id",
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
        let base_snap = self.scheduler.cache().checkpoint(base_id)?.snapshot().ok_or("this checkpoint only holds pages and has no state")?;
        let base_slot = self.scheduler.snapshot_slot(base_snap);
        self.scheduler.pin_checkpoint(base_id)?;
        let (cow_pages, cow_snaps) =
            match self.allocate_kvlink_storage_with_view_eviction(repl_page_count, 1)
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
                    Some(&repl_brick),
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
        self.drop_fronts(removed.iter().filter_map(|brick| brick.front()).collect(), true);
        for brick in removed {
            self.invalidate_mounted_views_for_brick(&brick.brick_id);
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
        let cap = crate::kvlink::nvme_tbw_24h_cap_bytes(selene_cap);
        (used, cap)
    }

    /// The texts, by name, behind which a storing would go on without reading them again: the cache has the state at their end,
    /// or it would be put together from the files ([`Self::front_from_files`]). Of all texts that stand in front of a file or
    /// end with one. The names are looked up, each once or twice, and nothing is touched.
    pub(super) fn kept_texts(&self) -> HashSet<crate::cache::PrefixKey> {
        let cache = self.scheduler.cache();
        let mut files: Vec<_> = self.kvlink.bricks.iter().filter(|brick| brick.front_end.is_some()).collect();
        files.sort_unstable_by_key(|brick| brick.orig_pos_offset); // a file comes after those that its front is made of
        let names = files.iter().flat_map(|brick| [brick.front_start, brick.front_end]).flatten();
        let mut kept: HashSet<_> = names.filter(|text| cache.ready_by_prefix(text).is_some()).collect();
        if self.scheduler.has_host_pages() {
            for brick in files {
                let front = brick.orig_pos_offset == 0 || brick.front_start.is_some_and(|text| kept.contains(&text));
                if front && brick.checkpoint_id.is_some() && !brick.state_stripped() {
                    kept.extend(brick.front_end);
                }
            }
        }
        kept
    }

    fn handle_kv_bricks(&mut self) -> crate::kvlink::KvBricksInventoryResponse {
        let kept = self.kept_texts();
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
                front_kept: b.front_start.is_some_and(|text| kept.contains(&text)),
                end_kept: b.front_end.is_some_and(|text| kept.contains(&text)),
                vram_bytes: b.vram_bytes,
                ram_bytes: b.ram_bytes,
                disk_bytes: b.disk_bytes,
                state_slot_id: b.state.slot().filter(|_| b.tier == crate::kvlink::BrickTier::Vram).map(|slot| slot.0),
                state_tier: match b.state {
                    crate::kvlink::BrickState::Present(_) => Some(b.tier),
                    crate::kvlink::BrickState::InHostMemory(_) => Some(crate::kvlink::BrickTier::Ram),
                    crate::kvlink::BrickState::Stripped => None,
                },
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
        let ram_offload_bytes: u64 = bricks.iter().map(|b| b.ram_bytes).sum(); // of a brick on the card: its state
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
                room_pages: self.room_pages(),
                obtainable_pages: self.room_pages(),
                prefix_cached_pages: sched_stats.cached_pages.saturating_sub(kvlink_brick_pages),
                snapshot_backing_pages: self.scheduler.snapshot_backing_pages_count(),
                kvlink_brick_pages,
                kvlink_brick_count: bricks.len(),
                states_in_host_memory: self.kvlink.bricks.iter().filter(|b| b.state.in_host_memory().is_some()).count(),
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

    /// Gives the host memory of a file or a state that is on the card again back to the system, on a thread of its own: for a file of
    /// 120 MB that takes about 10 ms, as long as its transfer. One file after the other, so for a moment after a large
    /// reload `/metrics` can show less room than there is.
    fn free_beside(&mut self, payload: impl Send + 'static) {
        let before = self.kvlink.freeing.take();
        let free = move || {
            if let Some(before) = before {
                let _ = before.join();
            }
            drop(payload);
        };
        // Without a thread it is freed here.
        self.kvlink.freeing = std::thread::Builder::new().name("flare-kv-free".into()).spawn(free).ok();
    }

    /// The room for files in host memory. What is still being given back is waited for, or files that fit would be refused
    /// and others would leave for them.
    fn ram_offload_room(&mut self) -> Result<crate::kvlink::RamOffloadRoom> {
        if let Some(freeing) = self.kvlink.freeing.take() {
            let _ = freeing.join();
        }
        #[cfg(test)]
        if let Some(all) = self.kvlink.ram_for_bricks {
            let used: u64 = self.kvlink.bricks.iter().map(|brick| brick.ram_bytes).sum();
            let available = all.saturating_sub(used);
            return Ok(crate::kvlink::RamOffloadRoom { available, reserve: 0, process_room: u64::MAX, process_limit: u64::MAX });
        }
        crate::kvlink::RamOffloadRoom::read()
    }

    fn handle_kv_offload(
        &mut self,
        request: crate::kvlink::KvOffloadRequest,
        started: std::time::Instant,
    ) -> Result<KvMoved<crate::kvlink::KvOffloadResponse>> {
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
            let dir = crate::kvlink::nvme_offload_dir_for_request(
                &configured_dir,
                request.nvme_dir.as_deref(),
            )?;
            Some(crate::kvlink::create_nvme_offload_dir(&configured_dir, &dir)?)
        } else {
            None
        };

        let mut offloaded = Vec::new();
        let mut displaced = Vec::new();
        let (mut first_error, mut kept) = (None, 0);
        let mut results = Vec::with_capacity(request.brick_ids.len());
        // What cannot be moved stays on the card, and the others go. The caller hears of each.
        let mut stays = |results: &mut Vec<_>, brick_id: &String, err: Error| {
            results.push(crate::kvlink::KvOffloadBrickResult {
                brick_id: brick_id.clone(),
                status: crate::kvlink::move_failure_status(&err),
                tier: crate::kvlink::BrickTier::Vram,
                reason: Some(err.to_string()),
            });
            first_error.get_or_insert(err);
            kept += 1;
        };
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
            // Its state is in host memory already. The text joins it there, or both go on to the disk.
            let state_there = snapshot.state.in_host_memory().filter(|_| !strip_state).cloned();
            let est_bytes = if let Some(geometry) = &self.kvlink.geometry {
                let (pb, rb) = crate::kvlink::brick_geometry_bytes(geometry, snapshot.n_pages);
                let state_comes = !strip_state && (state_there.is_none() || target == crate::kvlink::BrickTier::Nvme);
                if state_comes { pb.saturating_add(rb) } else { pb }
            } else {
                snapshot.vram_bytes.max((snapshot.n_pages as u64) * 64)
            };
            self.pin_the_way_out(est_bytes);
            if target == crate::kvlink::BrickTier::Ram {
                self.states_make_room(brick_id, est_bytes);
            }

            if target == crate::kvlink::BrickTier::Ram {
                // As `MemAvailable`, but not more than the cgroup limits of this process leave.
                let room = self.ram_offload_room().and_then(|room| {
                    crate::kvlink::make_ram_room(
                        &mut self.kvlink.bricks,
                        &mut self.kvlink.ram_gdsf_clock,
                        brick_id,
                        est_bytes,
                        &room,
                        &request.brick_ids,
                    )
                });
                match room {
                    Ok(left) => displaced.extend(left),
                    Err(err) => {
                        stays(&mut results, brick_id, err);
                        continue;
                    }
                }
            } else {
                let selene_daily = self
                    .store
                    .as_ref()
                    .map(|s| s.stats().daily_bytes_written)
                    .unwrap_or(0);
                let cap = crate::kvlink::nvme_tbw_24h_cap_bytes(
                    self.store
                        .as_ref()
                        .and_then(|s| s.stats().daily_write_budget_bytes),
                );
                if let Err(err) = self.kvlink.tbw.check_budget(
                    selene_daily,
                    est_bytes.saturating_add(4096),
                    cap,
                ) {
                    stays(&mut results, brick_id, err);
                    continue;
                }
            }

            let payload = if let (Some(geometry), Some(composer)) =
                (&self.kvlink.geometry, &mut self.kvlink.composer)
            {
                let fetched = unsafe {
                    composer.offload_brick_gpu(
                        geometry,
                        &snapshot.page_ids,
                        snapshot.state.slot(),
                        strip_state || state_there.is_some(),
                    )
                };
                match fetched {
                    Ok(payload) => payload,
                    Err(err) => {
                        stays(&mut results, brick_id, err);
                        continue;
                    }
                }
            } else {
                crate::kvlink::OffloadedBrickPayload {
                    pages_blob: vec![0u8; snapshot.n_pages * 64],
                    state_row_blob: Arc::new(if strip_state { Vec::new() } else { self.state_without_a_card(&snapshot.state) }),
                    plane_unit_bytes: vec![64],
                    row_unit_bytes: if strip_state { 0 } else { 64 },
                    state_stripped: strip_state,
                }
            };
            let left_the_card = snapshot.vram_bytes.max(payload.byte_len());
            let payload = match state_there {
                Some(state) => crate::kvlink::OffloadedBrickPayload {
                    row_unit_bytes: state.len() as u64,
                    state_row_blob: state,
                    state_stripped: false,
                    ..payload
                },
                None => payload,
            };
            let payload_bytes = payload.byte_len();

            let mut updated = snapshot.clone();
            self.invalidate_mounted_views_for_brick(brick_id);
            updated.tier = target;
            updated.immutable |= request.immutable || target == crate::kvlink::BrickTier::Nvme;
            // From here on its state is with its pages, wherever these are.
            updated.state = if strip_state {
                crate::kvlink::BrickState::Stripped
            } else {
                crate::kvlink::BrickState::Present(updated.state_slot_id)
            };
            updated.joined = false;
            updated.vram_bytes = 0;
            updated.page_ids.clear();
            updated.checkpoint_id = None;
            updated.checkpoint_handle = None;
            updated.front_checkpoint = snapshot.front().map(|(id, _)| id); // to know it when the file is taken away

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
                let (path, written) =
                    match crate::kvlink::write_kvb2_offload_atomic(dir, &updated, &payload) {
                        Ok(written) => written,
                        Err(err) => {
                            stays(&mut results, brick_id, err);
                            continue;
                        }
                    };
                self.kvlink.tbw.record(written.bytes);
                updated.ram_bytes = 0;
                updated.disk_bytes = written.bytes;
                updated.nvme_written = Some(written);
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
                stays(&mut results, brick_id, err);
                continue;
            }
            self.invalidate_manifest_views_for_bricks(std::slice::from_ref(brick_id));

            self.drop_fronts(snapshot.front().into_iter().collect(), false);
            if let Some(cp_id) = snapshot.checkpoint_id {
                let _ = self.scheduler.unpin_checkpoint(cp_id);
                let _ = self.scheduler.try_reclaim_unpinned_checkpoint(cp_id);
            } else if !snapshot.page_ids.is_empty() {
                self.scheduler
                    .release_kvlink_storage(snapshot.page_ids, Vec::new());
            }

            reclaimed_vram_bytes =
                reclaimed_vram_bytes.saturating_add(left_the_card);
            reclaimed_pages = reclaimed_pages.saturating_add(snapshot.n_pages);
            offloaded.push(brick_id.clone());
            results.push(crate::kvlink::KvOffloadBrickResult {
                brick_id: brick_id.clone(),
                status: "ok".to_owned(),
                tier: target,
                reason: None,
            });
        }

        if first_error.is_some() || !displaced.is_empty() {
            let why = first_error.as_ref().map(|err| format!(" ({err})")).unwrap_or_default();
            eprintln!(
                "[kvlink] kv/offload to {}: {} bricks moved, {kept} could not and stay on the card{why}; {}",
                target.as_str(),
                offloaded.len(),
                crate::kvlink::displaced_names(&displaced),
            );
        }
        // If one of them could go, the request is no error.
        let error = first_error.filter(|_| offloaded.is_empty());
        let (tbw_24h_bytes, tbw_24h_cap_bytes) = self.tbw_snapshot();
        let response = crate::kvlink::KvOffloadResponse {
            offloaded,
            target: target.as_str().to_owned(),
            reclaimed_vram_bytes,
            reclaimed_pages,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            results,
            tbw_24h_bytes,
            tbw_24h_cap_bytes,
            displaced,
        };
        Ok((response, error))
    }

    fn handle_kv_reload(
        &mut self,
        request: crate::kvlink::KvReloadRequest,
        started: std::time::Instant,
    ) -> Result<KvMoved<crate::kvlink::KvReloadResponse>> {
        let mut reloaded = Vec::new();
        let mut restored_vram_bytes = 0u64;
        let mut restored_pages = 0usize;
        let mut results = Vec::with_capacity(request.brick_ids.len());
        let mut first_error = None;

        // One that cannot come back does not keep the others away, and the caller hears of each.
        for brick_id in &request.brick_ids {
            let known = self.kvlink.bricks.get(brick_id).is_some();
            let (status, reason) = match self.reload_brick(brick_id) {
                Ok(Some((bytes, pages))) => {
                    restored_vram_bytes = restored_vram_bytes.saturating_add(bytes);
                    restored_pages = restored_pages.saturating_add(pages);
                    reloaded.push(brick_id.clone());
                    ("ok".to_owned(), None)
                }
                Ok(None) => ("skipped".to_owned(), Some("already on the card".to_owned())),
                Err(err) => {
                    let status =
                        if known { crate::kvlink::move_failure_status(&err) } else { "unknown".to_owned() };
                    let reason = err.to_string();
                    first_error.get_or_insert(err);
                    (status, Some(reason))
                }
            };
            results.push(crate::kvlink::KvReloadBrickResult {
                brick_id: brick_id.clone(),
                status,
                tier: self.kvlink.bricks.get(brick_id).map(|brick| brick.tier),
                reason,
            });
        }
        if let Some(err) = &first_error {
            eprintln!(
                "[kvlink] kv/reload: {} of {} bricks are not on the card ({err})",
                results.iter().filter(|brick| brick.tier != Some(crate::kvlink::BrickTier::Vram)).count(),
                results.len(),
            );
        }

        let response = crate::kvlink::KvReloadResponse {
            reloaded,
            restored_vram_bytes,
            restored_pages,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            results,
        };
        Ok((response, first_error))
    }

    /// Brings a brick back from host memory or from the disk. Returns its bytes and pages, None if it was on the card. If it
    /// cannot, the brick stays where it lies.
    fn reload_brick(&mut self, brick_id: &String) -> Result<Option<(u64, usize)>> {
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
            return Ok(None);
        }

        if snapshot.tier == crate::kvlink::BrickTier::Nvme {
            // Reading takes long, and nobody is answered meanwhile. So the card is asked for the room before it.
            let states = usize::from(!snapshot.state_stripped());
            let (pages, places) = self.allocate_kvlink_storage_with_view_eviction(snapshot.n_pages, states)?;
            self.scheduler.release_kvlink_storage(pages, places);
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
                Arc::new(crate::kvlink::load_offloaded_brick_from_disk(&snapshot)?)
            }
            crate::kvlink::BrickTier::Vram => unreachable!(),
        };

        // A state that lies in host memory stays there until a joining reads it.
        let state_stays = snapshot.tier == crate::kvlink::BrickTier::Ram && !payload.state_stripped && !self.keeps_all_states();
        let needed_snaps = usize::from(!payload.state_stripped && !state_stays);
        let (dst_pages, dst_snaps) =
            self.allocate_kvlink_storage_with_view_eviction(snapshot.n_pages, needed_snaps)?;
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

        #[cfg(test)]
        if let (Some(slot), Some(mark)) = (reload_slot, payload.state_row_blob.first_chunk::<4>()) {
            self.kvlink.state_marks.insert(slot.0, u32::from_le_bytes(*mark));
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
        } else if state_stays {
            match self.scheduler.hold_pages(&dst_pages) {
                Ok(id) => (Some(id), None),
                Err(err) => {
                    self.scheduler.release_kvlink_storage(dst_pages, Vec::new());
                    return Err(err);
                }
            }
        } else {
            // `BrickState::Stripped`: 0 STATE_ROWS snapshot slots reserved (~62 MiB saved);
            // `dst_pages` are owned directly by `BrickRecord` and released symmetrically on
            // evict/offload/overwrite.
            (None, None)
        };

        let vram_bytes = if let Some(geometry) = &self.kvlink.geometry {
            let (pb, rb) = crate::kvlink::brick_geometry_bytes(geometry, snapshot.n_pages);
            if payload.state_stripped || state_stays {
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
        } else if state_stays {
            crate::kvlink::BrickState::InHostMemory(payload.state_row_blob.clone())
        } else {
            crate::kvlink::BrickState::Present(dst_slot)
        };
        updated.checkpoint_id = cp_id;
        updated.checkpoint_handle = cp_handle;
        updated.vram_bytes = vram_bytes;
        updated.ram_bytes = if state_stays { payload.state_row_blob.len() as u64 } else { 0 };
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

        self.free_beside(payload);
        if reload_slot.is_some() {
            self.states_leave_after_storing();
        }
        Ok(Some((vram_bytes, snapshot.n_pages)))
    }

    fn handle_kv_register_kvb3(
        &mut self,
        request: crate::kvlink::KvRegisterKvb3Request,
        core_parameters: crate::model::CoreParameters,
    ) -> Result<crate::kvlink::KvRegisterKvb3Response> {
        let room = self.ram_offload_room()?;
        let (resp, replaced_vram) = crate::kvlink::register_kvb3_into_registry(
            &mut self.kvlink.bricks,
            &mut self.kvlink.ram_gdsf_clock,
            self.kvlink.geometry.as_ref(),
            &request,
            core_parameters,
            &room,
        )?;
        self.invalidate_mounted_views_for_brick(&request.brick_id);
        self.invalidate_manifest_views_for_bricks(std::slice::from_ref(&request.brick_id));
        if let Some(old_vram) = replaced_vram {
            self.drop_fronts(old_vram.front().into_iter().collect(), true);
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
        conditioning: &[crate::cache::ConditioningEvent],
        view: Option<&str>,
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
        let prefix_conditioning: Vec<_> = conditioning
            .iter()
            .filter(|e| (e.position as usize) < endpoint_len)
            .copied()
            .collect();
        let history = if let Some(view) = view {
            // Behind joined bricks: the cache knows their view by its name, not by their tokens.
            let root = self
                .scheduler
                .cache()
                .synthetic_checkpoint_id(view)
                .ok_or("the joined bricks left while a text was read behind them")?;
            let root = self.scheduler.cache().checkpoint(root)?.prefix();
            let mut history = crate::cache::PrefixHistory::with_synthetic_root(
                self.config.identity,
                root,
                &prefix_slice[..primer_len],
            )?;
            history.append(&prefix_slice[primer_len..], &prefix_conditioning)?;
            history
        } else {
            let mut history =
                crate::cache::PrefixHistory::with_core_parameters(self.config.identity, param_values);
            history.append(prefix_slice, &prefix_conditioning)?;
            history
        };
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
        let replaced_front = self.kvlink.bricks.get(&brick_id).and_then(|b| b.front());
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
        .with_page_tokens(page_tokens)
        .with_vram_bytes(vram_bytes)
        .with_immutable(immutable)
        .with_build_ms(extract_ms);
        record.front_end = history.key_at(endpoint_len as u64);
        record.front_start = if view.is_none() && primer_len > 0 { history.key_at(primer_len as u64) } else { None };
        #[cfg(test)]
        self.kvlink.state_marks.insert(state_slot.0, record.state_mark());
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
        let brick_id_for_inval = record.brick_id.clone();
        if let Err(err) = self.kvlink.bricks.register(record) {
            let _ = self.scheduler.unpin_checkpoint(cp_id);
            if let Some(h) = registered_handle {
                self.kvlink.synthetic_tokens.remove(&h);
                self.kvlink.synthetic_params.remove(&h);
            }
            return Err(err);
        }
        self.invalidate_mounted_views_for_brick(&brick_id_for_inval);
        self.invalidate_manifest_views_for_bricks(std::slice::from_ref(&brick_id));
        self.kvlink.states_to_go.retain(|gone| *gone != brick_id); // that was said of the old text
        if replaced_cp == Some(cp_id) {
            // The same text behind the same primer again: the checkpoint is pinned twice now, and
            // evicting the brick lets go of one pin only. Its pages would stay taken for good.
            let _ = self.scheduler.unpin_checkpoint(cp_id);
        } else if let Some(old_cp) = replaced_cp {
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
        self.drop_fronts(replaced_front.filter(|&(front, _)| front != cp_id).into_iter().collect(), true);
        Ok(crate::kvlink::KvExtractResponse {
            brick_id,
            orig_pos_offset: primer_len as u64,
            n_tokens,
            n_pages,
            extract_ms,
        })
    }

    /// A file that was stored behind others holds the text of all of them, because its checkpoint ends
    /// there. Joining and answering read only its own pages and its state, so it gets a checkpoint over
    /// just those. The old one becomes ordinary cache.
    pub(super) fn hold_only_own_pages(&mut self, brick_id: &str) -> Result<()> {
        let Some(brick) = self.kvlink.bricks.get(brick_id) else { return Ok(()) };
        let (Some(whole), Some(from)) = (brick.checkpoint_id, brick.state.slot()) else { return Ok(()) };
        if !self.holds_front(brick) {
            return Ok(());
        }
        let (pages, consumed_tokens) = (brick.page_ids.clone(), brick.n_tokens);
        let digest = brick.core_parameters_digest;
        let id = match self.scheduler.allocate_kvlink_storage(0, 1) {
            Ok((_, places)) => {
                let slot = self.scheduler.snapshot_slot(places[0]);
                if let Err(error) = self.copy_state(from, slot) {
                    self.scheduler.release_kvlink_storage(Vec::new(), places);
                    return Err(error);
                }
                self.scheduler.unpin_checkpoint(whole)?;
                places[0]
            }
            // Not one place more on the card: the file takes over the state it has. Its front is not kept then.
            Err(Error::Admission(AdmissionError::Capacity(_))) => {
                let place = self.scheduler.cache().checkpoint(whole)?.snapshot().ok_or("this checkpoint only holds pages and has no state")?;
                self.scheduler.unpin_checkpoint(whole)?;
                if !self.scheduler.take_over_kvlink_storage(whole, &pages, place)? {
                    return self.scheduler.pin_checkpoint(whole);
                }
                place
            }
            Err(error) => return Err(error),
        };
        self.scheduler.mark_front_of_files(whole, true);
        let state = crate::cache::StateSnapshot { id, consumed_tokens };
        let (own, _) = self.scheduler.publish_synthetic_checkpoint(None, &pages, state, digest)?;
        self.scheduler.pin_checkpoint(own)?;
        let slot = self.scheduler.snapshot_slot(id);
        if let Some(brick) = self.kvlink.bricks.get_mut(brick_id) {
            brick.checkpoint_id = Some(own);
            brick.front_checkpoint = Some(whole);
            brick.state_slot_id = slot;
            brick.state = crate::kvlink::BrickState::Present(slot);
        }
        Ok(())
    }

    /// A file that was read behind joined files: the state behind that view and this text is of no use to anybody. The
    /// view leaves soon, and the file has the same state itself.
    pub(super) fn drop_end_behind_view(&mut self, brick_id: &str) -> Result<()> {
        if let Some(end) = self.kvlink.bricks.get_mut(brick_id).and_then(|brick| brick.front_checkpoint.take()) {
            self.scheduler.try_reclaim_unpinned_checkpoint(end)?;
        }
        Ok(())
    }

    /// The caller of a storing went away and gave its view back while the text was still read behind it. The view could
    /// not leave then. Nobody asks for it by its name any more.
    pub(super) fn drop_view_left_behind(&mut self, view: &str) -> Result<()> {
        if self.kvlink.manifest_views.holds(view) {
            return Ok(());
        }
        if let Some(id) = self.scheduler.cache().synthetic_checkpoint_id(view) {
            self.scheduler.try_reclaim_unpinned_checkpoint(id)?;
        }
        if self.scheduler.cache().synthetic_checkpoint_id(view).is_none() {
            self.kvlink.synthetic_tokens.remove(view);
            self.kvlink.synthetic_params.remove(view);
        }
        Ok(())
    }

    /// Copies one state on the card.
    fn copy_state(&mut self, from: flare_selene::StateSlotId, to: flare_selene::StateSlotId) -> Result<()> {
        #[cfg(test)]
        if let Some(&mark) = self.kvlink.state_marks.get(&from.0) {
            self.kvlink.state_marks.insert(to.0, mark);
        }
        if let (Some(geometry), Some(composer)) = (&self.kvlink.geometry, &mut self.kvlink.composer) {
            unsafe { composer.copy_state_dtod(geometry, from, to)? };
        }
        Ok(())
    }

    /// Brings a state from host memory into a free place on the card and waits until it is there.
    fn state_to_the_card(&mut self, bytes: &Arc<Vec<u8>>, to: flare_selene::StateSlotId) -> Result<()> {
        #[cfg(test)]
        if let Some(mark) = bytes.first_chunk::<4>() {
            self.kvlink.state_marks.insert(to.0, u32::from_le_bytes(*mark));
        }
        if let (Some(geometry), Some(composer)) = (&self.kvlink.geometry, &mut self.kvlink.composer) {
            let only_the_state = crate::kvlink::OffloadedBrickPayload {
                pages_blob: Vec::new(),
                state_row_blob: bytes.clone(),
                plane_unit_bytes: geometry.planes.iter().map(|plane| plane.unit_bytes).collect(),
                row_unit_bytes: bytes.len() as u64,
                state_stripped: false,
            };
            unsafe { composer.reload_brick_gpu(geometry, &only_the_state, &[], Some(to))? };
        }
        Ok(())
    }

    /// What stands for a state where there is no card: in tests its mark.
    fn state_without_a_card(&self, state: &crate::kvlink::BrickState) -> Vec<u8> {
        #[cfg_attr(not(test), allow(unused_mut))]
        let mut bytes = vec![0u8; 64];
        #[cfg(test)]
        if let Some(mark) = state.slot().and_then(|slot| self.kvlink.state_marks.get(&slot.0)) {
            bytes[..4].copy_from_slice(&mark.to_le_bytes());
        }
        let _ = state;
        bytes
    }

    /// A model whose state holds the last text itself (local rings): joining may read the state of any file.
    fn keeps_all_states(&self) -> bool {
        !self.kvlink.state_layout.local_ring_offsets.is_empty()
    }

    /// Files and states leave the card through a fixed piece of pinned memory. It is taken with the first one, if it has room
    /// beside its `bytes`: nobody else leaves for it, and from then on it counts as used.
    fn pin_the_way_out(&mut self, bytes: u64) {
        let lacks = self.kvlink.geometry.is_some()
            && self.kvlink.composer.as_ref().is_some_and(|composer| composer.lacks_out_buffer());
        if lacks
            && self.ram_offload_room().is_ok_and(|room| {
                room.missing_bytes(bytes.saturating_add(crate::kvlink::OUT_BUFFER_BYTES)) == 0
            })
            && let Some(composer) = &mut self.kvlink.composer
            && let Err(err) = composer.pin_out_buffer()
        {
            eprintln!("[kvlink] no pinned memory for files that leave the card, so they leave more slowly: {err}");
        }
    }

    /// A file or a list of files is stored: of those that nobody has asked about yet, the ones stored last keep their states on
    /// the card, because a joining reads the states of the last ones. So does one at the beginning of all text, which every
    /// joining reads.
    pub(super) fn states_leave_after_storing(&mut self) {
        if self.keeps_all_states() {
            return;
        }
        let mut new: Vec<_> = self
            .kvlink
            .bricks
            .iter()
            .filter(|brick| {
                brick.tier == crate::kvlink::BrickTier::Vram
                    && !brick.joined
                    && brick.orig_pos_offset > 0
                    && brick.state.slot().is_some()
            })
            .map(|brick| (brick.revision, brick.brick_id.clone()))
            .collect();
        new.sort_unstable();
        new.truncate(new.len().saturating_sub(crate::kvlink::STATES_OF_THE_LAST));
        for (_, brick_id) in new {
            self.state_is_to_go(brick_id);
        }
    }

    /// Files were joined to `copy`, now or before, and the states at `reads` are in it. Those of the others are not needed for
    /// this list.
    fn states_leave_after_joining(&mut self, brick_ids: &[String], reads: &[usize], copy: &str) {
        self.kvlink.joined_last = Some(copy.to_owned());
        let read: HashSet<_> = reads.iter().map(|&place| &brick_ids[place]).collect();
        self.kvlink.states_to_go.retain(|brick_id| !read.contains(brick_id));
        for brick_id in brick_ids {
            let Some(brick) = self.kvlink.bricks.get_mut(brick_id) else { continue };
            brick.joined = true;
            if !read.contains(brick_id) && brick.state.slot().is_some() {
                self.state_is_to_go(brick_id.clone());
            }
        }
    }

    fn state_is_to_go(&mut self, brick_id: String) {
        if !self.kvlink.states_to_go.contains(&brick_id) {
            self.kvlink.states_to_go.push_back(brick_id);
        }
    }

    /// Called once for each pass of the worker, so that running answers wait for one state at most and not for all. While the
    /// question behind the copy that was joined last has no word of its answer yet, none leaves: four would cost it 45 ms.
    /// If somebody wants the room meanwhile, [`Self::give_way`] lets them go.
    pub(super) fn states_go_beside_answers(&mut self) -> Result<bool> {
        if let Some(copy) = &self.kvlink.joined_last {
            let held = self.kvlink.ephemeral_views.holds(copy)
                || self.kvlink.manifest_views.borrows().any(|(handle, callers)| handle == copy && callers > 0);
            let asks = |incoming: &Incoming| incoming.prompt.kvlink_checkpoint_id.as_ref() == Some(copy);
            let mut asked = self.active.iter().flatten().filter(|request| asks(&request.incoming)).peekable();
            // Another question can have the same copy and speak already.
            let speaks = asked.peek().is_some() && asked.all(|request| request.last_token.is_some());
            if held && (!speaks || self.pending.iter().any(asks)) {
                return Ok(false);
            }
            self.kvlink.joined_last = None;
        }
        self.let_a_state_go()
    }

    /// Moves one state that is not needed on the card to host memory, if there is one.
    pub(super) fn let_a_state_go(&mut self) -> Result<bool> {
        while let Some(brick_id) = self.kvlink.states_to_go.pop_front() {
            // An agent whose answer is being written asks again soon, mostly with one file more.
            if !self.kvlink.manifest_views.state_is_in_use(&brick_id) && self.state_to_host_memory(&brick_id)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Moves the state of a file on the card to host memory. The file keeps its pages, and others can go on sharing them.
    /// False: it stays, because there is no room for it without somebody leaving, or because the card failed.
    fn state_to_host_memory(&mut self, brick_id: &str) -> Result<bool> {
        let Some(brick) = self.kvlink.bricks.get(brick_id) else { return Ok(false) };
        let (Some(slot), Some(old)) = (brick.state.slot(), brick.checkpoint_id) else { return Ok(false) };
        if brick.tier != crate::kvlink::BrickTier::Vram || !self.scheduler.state_is_on_the_card(slot) {
            return Ok(false);
        }
        let (pages, state, front) = (brick.page_ids.clone(), brick.state.clone(), brick.front().map(|(id, _)| id));
        let (whole, handle) = (self.holds_front(brick), brick.checkpoint_handle.clone());
        let bytes = self.kvlink.geometry.as_ref().map_or(64, |geometry| geometry.row.unit_bytes);
        self.pin_the_way_out(bytes);
        if self.ram_offload_room().map_or(true, |room| room.missing_bytes(bytes) > 0) {
            return Ok(false);
        }
        let bytes = if let (Some(geometry), Some(composer)) = (&self.kvlink.geometry, &mut self.kvlink.composer) {
            match unsafe { composer.offload_brick_gpu(geometry, &[], Some(slot), false) } {
                Ok(payload) => payload.state_row_blob,
                Err(err) => {
                    eprintln!("[kvlink] the state of {brick_id:?} stays on the card: {err}");
                    return Ok(false);
                }
            }
        } else {
            Arc::new(self.state_without_a_card(&state))
        };
        let held = self.scheduler.hold_pages(&pages)?;
        self.scheduler.unpin_checkpoint(old)?;
        // Text that goes on from it, or the text in front of it, is ordinary cache from now on and leaves when room is needed.
        let ends_here = !whole && self.scheduler.cache().checkpoint(old).is_ok_and(|node| node.child_count() == 0);
        if !ends_here {
            self.scheduler.mark_front_of_files(old, true);
        } else if self.scheduler.try_reclaim_unpinned_checkpoint(old)?.1 && let Some(handle) = handle {
            self.kvlink.synthetic_tokens.remove(&handle);
            self.kvlink.synthetic_params.remove(&handle);
        }
        let state_bytes = bytes.len() as u64;
        if let Some(brick) = self.kvlink.bricks.get_mut(brick_id) {
            brick.front_checkpoint = front;
            brick.checkpoint_id = Some(held);
            brick.checkpoint_handle = None;
            brick.vram_bytes = brick.vram_bytes.saturating_sub(state_bytes);
            brick.ram_bytes = state_bytes;
            brick.state = crate::kvlink::BrickState::InHostMemory(bytes);
        }
        Ok(true)
    }

    /// Brings the state of a file back from host memory, if it lies there, and gives what lay there to the caller to free.
    /// Without a place on the card it is refused like any joining without room, and the state stays where it is.
    fn bring_state_back(&mut self, brick_id: &str) -> Result<Option<Arc<Vec<u8>>>> {
        let Some(brick) = self.kvlink.bricks.get(brick_id) else { return Ok(None) };
        let (Some(bytes), Some(held)) = (brick.state.in_host_memory().cloned(), brick.checkpoint_id) else { return Ok(None) };
        let (_, places) = self.allocate_kvlink_storage_with_view_eviction(0, 1)?;
        let slot = self.scheduler.snapshot_slot(places[0]);
        if let Err(error) = self.state_to_the_card(&bytes, slot) {
            self.scheduler.release_kvlink_storage(Vec::new(), places);
            return Err(error);
        }
        let Some(brick) = self.kvlink.bricks.get(brick_id) else { return Ok(None) };
        let state = crate::cache::StateSnapshot { id: places[0], consumed_tokens: brick.n_tokens };
        let (own, handle) = match self.scheduler.publish_synthetic_checkpoint(None, &brick.page_ids, state, brick.core_parameters_digest) {
            Ok(published) => published,
            Err(error) => {
                self.scheduler.release_kvlink_storage(Vec::new(), places);
                return Err(error);
            }
        };
        self.scheduler.pin_checkpoint(own)?;
        self.scheduler.unpin_checkpoint(held)?;
        self.scheduler.try_reclaim_unpinned_checkpoint(held)?;
        if let Some(brick) = self.kvlink.bricks.get_mut(brick_id) {
            brick.checkpoint_id = Some(own);
            // Under this name a question can go on from the file alone, but only if it stood at the beginning when it was read.
            brick.checkpoint_handle = (brick.orig_pos_offset == 0).then(|| handle.clone());
            if brick.orig_pos_offset == 0 {
                self.kvlink.synthetic_tokens.insert(handle.clone(), brick.tokens.clone());
                self.kvlink.synthetic_params.insert(handle, brick.core_parameters_digest);
            }
            brick.state_slot_id = slot;
            brick.state = crate::kvlink::BrickState::Present(slot);
            brick.vram_bytes = brick.vram_bytes.saturating_add(bytes.len() as u64);
            brick.ram_bytes = 0;
        }
        Ok(Some(bytes))
    }

    /// `bytes` of `brick_id` want to go to host memory. Before other files are given up for them, states of files on the card go
    /// back there, as many as it takes, if that is enough and as long as they find a place.
    fn states_make_room(&mut self, brick_id: &str, bytes: u64) {
        let there: Vec<_> = self
            .kvlink
            .bricks
            .iter()
            .filter(|brick| brick.brick_id != brick_id && brick.state.in_host_memory().is_some())
            .map(|brick| (brick.brick_id.clone(), brick.ram_bytes))
            .collect();
        // Only if fewer bytes come back to the card than leave it, or moving the file would make the card fuller.
        let one = there.iter().map(|(_, bytes)| *bytes).max().unwrap_or(0);
        for (at, (other, _)) in there.iter().enumerate() {
            let missing = self.ram_offload_room().map_or(0, |room| room.missing_bytes(bytes));
            let back = missing.div_ceil(one.max(1));
            if missing == 0 || back > (there.len() - at) as u64 || back * one >= bytes {
                return;
            }
            let Ok(done_with) = self.bring_state_back(other) else { return };
            self.free_beside(done_with);
        }
    }

    /// With the computer's memory behind the card: the state behind a file is kept twice, once with the file and once as
    /// the end of the text that the next one is stored behind. In the middle of a chain the second one is of no use any
    /// more, because [`Self::front_from_files`] makes it again from the first.
    pub(super) fn keep_one_state(&mut self, brick_id: &str) -> Result<()> {
        if !self.scheduler.has_host_pages() {
            return Ok(());
        }
        let front = self.kvlink.bricks.get(brick_id).and_then(|brick| brick.front_checkpoint);
        let mut at = front.and_then(|id| self.scheduler.cache().checkpoint(id).ok()?.parent());
        while let Some(id) = at {
            let node = self.scheduler.cache().checkpoint(id)?;
            let (parent, of_files, end) = (node.parent(), node.is_front_of_files(), node.prefix());
            // Only if a file on hand has the same state.
            let again = of_files
                && self.kvlink.bricks.iter().any(|brick| {
                    brick.front_end == Some(end) && brick.checkpoint_id.is_some() && !brick.state_stripped()
                });
            if again {
                self.scheduler.drop_state_in_the_middle(id)?;
            }
            at = parent;
        }
        Ok(())
    }

    /// A file is to be stored, and the text in front of it is not in the cache any more, or not all of it, although the
    /// files it is made of are here with all their pages, and with the state behind the last of them. Then the front is
    /// put together from them, for the price of copying one state, and not read again. Bit for bit what was read: the
    /// name of each file's end contains all text in front of it. True if there is more in the cache now than before.
    pub(super) fn front_from_files(&mut self, incoming: &Incoming) -> Result<bool> {
        let Some(extract) = incoming.pending_extract.as_ref() else { return Ok(false) };
        let prompt = &incoming.prompt;
        if extract.primer_len == 0
            || !self.scheduler.has_host_pages()
            || prompt.kvlink_checkpoint_id.is_some() // it is read behind joined files, not behind its front
            || !prompt.conditioning.is_empty()
            || extract.primer_len > prompt.tokens.len()
        {
            return Ok(false);
        }
        let parameters = self
            .config
            .contract
            .core_parameters
            .iter()
            .filter_map(|p| extract.core_parameters.get(&p.name).map(|&v| (p.name.as_str(), v)));
        let mut history = crate::cache::PrefixHistory::with_core_parameters(self.config.identity, parameters);
        history.append(&prompt.tokens[..extract.primer_len], &[])?;
        let found = self.scheduler.cache().lookup(&history)?;
        let mut at = found.consumed_tokens;
        let (mut pages, mut best) = (Vec::new(), None);
        while at < extract.primer_len as u64 {
            let next = self.kvlink.bricks.iter().find(|brick| {
                brick.orig_pos_offset == at
                    && brick.n_tokens > 0
                    && brick.checkpoint_id.is_some()
                    && brick.front_end.is_some()
                    && brick.front_end == history.key_at(at + brick.n_tokens)
            });
            let Some(brick) = next else { break };
            pages.extend_from_slice(&brick.page_ids);
            at += brick.n_tokens;
            if !brick.state_stripped() {
                best = Some((at, pages.len(), brick.state.clone(), brick.brick_id.clone()));
            }
        }
        let Some((end, count, from, brick_id)) = best else { return Ok(false) };
        pages.truncate(count);
        if let Some(id) = found.checkpoint {
            self.scheduler.pin_checkpoint(id)?; // making room must not take it away
        }
        let made = self.publish_front(&history, found.checkpoint, &pages, end, &from);
        if let Some(id) = found.checkpoint {
            self.scheduler.unpin_checkpoint(id)?;
        }
        let id = match made {
            Ok(id) => id,
            // No place for one state. Then it is as it was before: what is missing is read.
            Err(Error::Admission(AdmissionError::Capacity(_))) => return Ok(false),
            Err(error) => return Err(error),
        };
        if let Some(brick) = self.kvlink.bricks.get_mut(&brick_id)
            && brick.orig_pos_offset > 0
        {
            brick.front_checkpoint = Some(id);
        }
        Ok(true)
    }

    fn publish_front(
        &mut self,
        history: &crate::cache::PrefixHistory,
        parent: Option<crate::cache::CheckpointId>,
        pages: &[crate::cache::PageId],
        consumed_tokens: u64,
        from: &crate::kvlink::BrickState,
    ) -> Result<crate::cache::CheckpointId> {
        let (_, places) = self.allocate_kvlink_storage_with_view_eviction(0, 1)?;
        let to = self.scheduler.snapshot_slot(places[0]);
        let there = match from {
            crate::kvlink::BrickState::Present(slot) => self.copy_state(*slot, to),
            crate::kvlink::BrickState::InHostMemory(bytes) => self.state_to_the_card(bytes, to),
            crate::kvlink::BrickState::Stripped => Err("a front cannot be made from a file without a state".into()),
        };
        if let Err(error) = there {
            self.scheduler.release_kvlink_storage(Vec::new(), places);
            return Err(error);
        }
        let state = crate::cache::StateSnapshot { id: places[0], consumed_tokens };
        let made = self.scheduler.publish_front_of_files(history, parent, pages, state);
        if made.is_err() {
            self.scheduler.release_kvlink_storage(Vec::new(), places);
        }
        made
    }

    fn holds_front(&self, brick: &crate::kvlink::BrickRecord) -> bool {
        brick.orig_pos_offset > 0
            && brick
                .checkpoint_id
                .and_then(|id| self.scheduler.cache().checkpoint(id).ok())
                .is_some_and(|node| node.prefix().consumed_tokens > brick.n_tokens)
    }

    /// Pages that stay taken only because stored files hold the text in front of them.
    pub(super) fn held_front_pages(&self) -> usize {
        let bricks = || self.kvlink.bricks.iter().filter(|brick| brick.checkpoint_id.is_some());
        let holding: Vec<_> = bricks().filter(|brick| self.holds_front(brick)).collect();
        if holding.is_empty() {
            return 0;
        }
        let mut pages: HashSet<_> = holding
            .into_iter()
            .filter_map(|brick| self.scheduler.cache().page_chain(brick.checkpoint_id?).ok())
            .flatten()
            .collect();
        bricks().flat_map(|brick| &brick.page_ids).for_each(|page| {
            pages.remove(page);
        });
        pages.len()
    }

    /// The text of files that are taken away does not stay behind in the cache, unless another text goes on
    /// from it. Then every state behind it loses the mark that kept it dear, and leaves as soon as room is
    /// needed. What another stored file has too (the same text behind the same front) stays as it is.
    /// A file that only leaves the card (`for_good` false) is still wanted, and so is what stands behind it.
    pub(super) fn drop_fronts(&mut self, mut gone: Vec<(crate::cache::CheckpointId, Option<crate::cache::PageId>)>, for_good: bool) {
        let fronts = |on_card: bool| -> HashSet<_> {
            let bricks = self.kvlink.bricks.iter().filter(|brick| !on_card || brick.tier == crate::kvlink::BrickTier::Vram);
            bricks.filter_map(|brick| brick.front()).map(|(id, _)| id).collect()
        };
        let (held, stored) = (fronts(true), fronts(false));
        gone.retain(|(id, _)| !held.contains(id));
        // The longest text first, so that a chain leaves from its end.
        gone.sort_by_key(|&(id, _)| {
            std::cmp::Reverse(self.scheduler.cache().checkpoint(id).map_or(0, |node| node.prefix().consumed_tokens))
        });
        let mut pages = HashSet::new();
        for (id, page) in gone {
            if for_good {
                self.scheduler.mark_front_of_files(id, false);
            }
            match self.scheduler.cache().checkpoint(id).map(|node| (node.child_count(), node.tail_pages().last().copied())) {
                Ok((0, _)) => {
                    let _ = self.scheduler.try_reclaim_unpinned_checkpoint(id);
                }
                Ok((_, last)) => pages.extend(last),
                Err(_) => pages.extend(page), // its own state has left; the text can still be in one behind it
            }
        }
        if pages.is_empty() || !for_good {
            return;
        }
        // Whether a state stands behind one of them. Each state is looked at once.
        let mut behind: HashMap<_, bool> = HashMap::new();
        for front in stored {
            let (mut path, mut at, mut found) = (Vec::new(), Some(front), false);
            while let Some(node) = at.and_then(|id| self.scheduler.cache().checkpoint(id).ok()) {
                if let Some(&known) = behind.get(&node.id()) {
                    found = known;
                    break;
                }
                path.push((node.id(), node.tail_pages().iter().any(|page| pages.contains(page))));
                at = node.parent();
            }
            for (id, own) in path.into_iter().rev() {
                found |= own;
                behind.insert(id, found);
            }
        }
        for (id, _) in behind.into_iter().filter(|&(_, found)| found) {
            self.scheduler.mark_front_of_files(id, false);
        }
    }

    /// Gives back the state behind the one-token sentinel of a finished `/v1/kv/extract`. Nothing
    /// ever reads it, and it takes as many pages as the state of the brick itself.
    pub(super) fn drop_extract_sentinel(&mut self, brick_id: &str) {
        if let Some(cp_id) = self.kvlink.bricks.get(brick_id).and_then(|b| b.checkpoint_id) {
            let _ = self.scheduler.reclaim_leaf_child_within(cp_id, 1);
        }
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
            self.park_with_tokens_inner(
                slot,
                tokens,
                None,
                park.emitted,
                remaining,
                false,
                close_grammar.then_some(false),
                drop_reasoning,
                false,
                None,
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
            None,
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
            None,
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
        self.park_with_tokens_inner(
            slot,
            tokens,
            None,
            park.emitted,
            park.remaining,
            publish_terminal,
            None,
            false,
            false,
            None,
        )
    }

    fn handle_kv_active(&self) -> Result<crate::kvlink::KvActiveResponse> {
        let mut active_list = Vec::new();
        for (slot, entry) in self.active.iter().enumerate() {
            let Some(active) = entry.as_ref() else {
                continue;
            };
            if active.incoming.pending_extract.is_some() {
                continue;
            }
            let Ok(live) = self.scheduler.request(active.request) else {
                continue;
            };
            let agent_id = active
                .incoming
                .prompt
                .kvlink_agent_id
                .clone()
                .unwrap_or_else(|| format!("slot-{slot}"));
            let thinking_open = active
                .reasoning
                .as_ref()
                .is_some_and(|reasoning| reasoning.reasoning_open());
            active_list.push(crate::kvlink::KvActiveRequestInfo {
                agent_id,
                slot,
                phase: format!("{:?}", live.phase),
                prompt_tokens: live.prompt_tokens,
                consumed_tokens: live.consumed_tokens,
                generated_tokens: active.carried.generated_tokens + live.generated_tokens,
                thinking_open,
                checkpoint_id: active.incoming.prompt.kvlink_checkpoint_id.clone(),
                shared_pages_count: live.shared_pages_count(),
                private_pages_count: live.private_pages_count(),
                hotswap_count: active.incoming.hotswap_count,
            });
        }
        Ok(crate::kvlink::KvActiveResponse {
            active: active_list,
        })
    }

    fn handle_kv_hotswap_start(
        &mut self,
        request: crate::kvlink::KvHotSwapRequest,
        core_parameters: crate::model::CoreParameters,
        inject_tokens: Vec<u32>,
        started: std::time::Instant,
        reply: oneshot::Sender<Result<crate::kvlink::KvHotSwapResponse>>,
    ) {
        let excise_mode = match request.excise_think_mode.as_deref() {
            None | Some("") | Some("none") => HotSwapExciseMode::None,
            Some("rewind_to_prompt") => HotSwapExciseMode::RewindToPrompt,
            Some("splice_pages") => match (request.excise_page_start, request.excise_page_end) {
                (Some(s), Some(e)) if s < e => HotSwapExciseMode::SplicePages {
                    start_page: s,
                    end_page: e,
                },
                _ => {
                    let _ = reply.send(Err(Error::admission(
                        AdmissionError::Invalid,
                        "excise_think_mode=\"splice_pages\" requires excise_page_start < excise_page_end",
                    )));
                    return;
                }
            },
            Some(other) => {
                let _ = reply.send(Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "unsupported excise_think_mode {other:?} (expected \"none\", \"rewind_to_prompt\", or \"splice_pages\")"
                    ),
                )));
                return;
            }
        };

        if let Some(brick_id) = request.replacement_brick_id.as_deref() {
            // The copy of the piece would be written and read in one go, and what is cut out of it would belong to nobody.
            if matches!(excise_mode, HotSwapExciseMode::SplicePages { start_page, .. } if request.page_end > start_page) {
                let _ = reply.send(Err(Error::admission(
                    AdmissionError::Invalid,
                    "a replacement and splice_pages go together only if the replacement ends before the cut",
                )));
                return;
            }
            let resolved = match self
                .kvlink
                .bricks
                .resolve_for_mount(std::slice::from_ref(&brick_id.to_owned()), &core_parameters)
            {
                Ok(r) => r,
                Err(err) => {
                    let _ = reply.send(Err(err));
                    return;
                }
            };
            let repl = &resolved[0];
            if request.page_start > request.page_end {
                let _ = reply.send(Err(Error::admission(
                    AdmissionError::Invalid,
                    "kv/hotswap requires page_start <= page_end",
                )));
                return;
            }
            let expected_pages = request.page_end - request.page_start;
            if repl.page_ids.len() != expected_pages {
                let _ = reply.send(Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "live kv/hotswap requires padded-bucket delta_L == 0: replacement brick {brick_id:?} has {} pages, but [{}..{}) expects {expected_pages} pages",
                        repl.page_ids.len(),
                        request.page_start,
                        request.page_end
                    ),
                )));
                return;
            }
        }

        let mut target_slots: Vec<(usize, String, RequestHandle)> = Vec::new();
        for (slot, entry) in self.active.iter().enumerate() {
            let Some(active) = entry.as_ref() else {
                continue;
            };
            if active.incoming.pending_extract.is_some() {
                continue;
            }
            let agent_id = active
                .incoming
                .prompt
                .kvlink_agent_id
                .clone()
                .unwrap_or_else(|| format!("slot-{slot}"));
            let matched = request.all || request.agent_ids.iter().any(|id| id == &agent_id);
            if !matched {
                continue;
            }
            if active.pending_grammar_park.is_some()
                || active.pending_loop_break.is_some()
                || active.pending_hotswap.is_some()
                || active.pending_wait_fork_park.is_some()
                || active.pending_one_shot_park.is_some()
            {
                continue;
            }
            target_slots.push((slot, agent_id, active.request));
        }

        if target_slots.is_empty() {
            let _ = reply.send(Ok(crate::kvlink::KvHotSwapResponse {
                results: Vec::new(),
                total_ms: started.elapsed().as_secs_f64() * 1000.0,
            }));
            return;
        }

        let batch_id = self.kvlink.next_hotswap_batch_id;
        self.kvlink.next_hotswap_batch_id = self.kvlink.next_hotswap_batch_id.wrapping_add(1);
        let mut scheduled_count = 0usize;
        let mut immediate_results = Vec::new();

        for (slot, agent_id, handle) in target_slots {
            let live_state = match self.scheduler.request(handle) {
                Ok(live) => (live.pending(), live.phase, live.consumed_tokens, live.generated_tokens),
                Err(_) => continue,
            };
            let (pending, phase, consumed, generated) = live_state;
            if matches!(phase, RequestPhase::Inbound) {
                immediate_results.push(crate::kvlink::KvHotSwapAgentResult {
                    agent_id,
                    status: "skipped_inbound".to_owned(),
                    paused_at_consumed_tokens: consumed,
                    paused_at_generated_tokens: generated,
                    new_checkpoint_id: None,
                    new_consumed_tokens: consumed,
                    injected_tokens: 0,
                    excised_pages: 0,
                    shared_pages_reused: 0,
                    allocated_pages: 0,
                    hotswap_ms: started.elapsed().as_secs_f64() * 1000.0,
                    error: Some("request still in Inbound host restore".to_owned()),
                });
                continue;
            }
            // The text after a swap is counted anew, without the places of its pictures.
            let pictures = self.active[slot].as_ref().is_some_and(|active| {
                let prompt = &active.incoming.prompt;
                !prompt.conditioned_inputs.is_empty() || prompt.data.vision_token_indices.iter().any(|&index| index >= 0)
            });
            let transition_res = if pictures {
                Err(Error::admission(AdmissionError::Invalid, "a request with pictures cannot be hot swapped"))
            } else if pending > 0 {
                self.scheduler.pause_for_park(handle)
            } else if matches!(excise_mode, HotSwapExciseMode::RewindToPrompt) {
                self.scheduler.finish_for_park(handle)
            } else {
                self.scheduler.finish_for_hotswap(handle)
            };
            if let Err(err) = transition_res {
                immediate_results.push(crate::kvlink::KvHotSwapAgentResult {
                    agent_id,
                    status: "error".to_owned(),
                    paused_at_consumed_tokens: consumed,
                    paused_at_generated_tokens: generated,
                    new_checkpoint_id: None,
                    new_consumed_tokens: consumed,
                    injected_tokens: 0,
                    excised_pages: 0,
                    shared_pages_reused: 0,
                    allocated_pages: 0,
                    hotswap_ms: started.elapsed().as_secs_f64() * 1000.0,
                    error: Some(err.to_string()),
                });
                continue;
            }
            if let Some(active) = self.active[slot].as_mut() {
                active.pending_hotswap = Some(HotSwapPark {
                    terminal_seen: false,
                    batch_id,
                    agent_id,
                    page_start: request.page_start,
                    page_end: request.page_end,
                    replacement_brick_id: request.replacement_brick_id.clone(),
                    inject_tokens: inject_tokens.clone(),
                    excise_mode: excise_mode.clone(),
                    core_parameters: core_parameters.clone(),
                    started,
                });
                scheduled_count += 1;
            }
        }

        if scheduled_count == 0 {
            let _ = reply.send(Ok(crate::kvlink::KvHotSwapResponse {
                results: immediate_results,
                total_ms: started.elapsed().as_secs_f64() * 1000.0,
            }));
            return;
        }

        self.kvlink.hotswap_batches.insert(
            batch_id,
            PendingHotSwapBatch {
                started,
                remaining: scheduled_count,
                results: immediate_results,
                shared_shifted_v2: None,
                reply: Some(reply),
            },
        );
    }

    pub(super) fn advance_paused_hotswap(
        &mut self,
        slot: usize,
        handle: RequestHandle,
    ) -> Result<()> {
        let Some(active) = self.active[slot].as_ref() else {
            return Ok(());
        };
        let Some(park) = active.pending_hotswap.as_ref() else {
            return Ok(());
        };
        let live = self.scheduler.request(handle)?;
        if live.error_code.is_some()
            || matches!(park.excise_mode, HotSwapExciseMode::RewindToPrompt)
        {
            self.scheduler.finish_for_park(handle)
        } else {
            self.scheduler.finish_for_hotswap(handle)
        }
    }

    fn record_hotswap_result(
        &mut self,
        batch_id: u64,
        result: crate::kvlink::KvHotSwapAgentResult,
    ) {
        let finish_batch = if let Some(batch) = self.kvlink.hotswap_batches.get_mut(&batch_id) {
            batch.results.push(result);
            batch.remaining = batch.remaining.saturating_sub(1);
            batch.remaining == 0
        } else {
            false
        };
        if finish_batch && let Some(mut batch) = self.kvlink.hotswap_batches.remove(&batch_id) {
            if let Some((_, shared_handle, _)) = batch.shared_shifted_v2.take() {
                self.handle_kv_release_view(&shared_handle);
            }
            if let Some(reply) = batch.reply.take() {
                let _ = reply.send(Ok(crate::kvlink::KvHotSwapResponse {
                    results: batch.results,
                    total_ms: batch.started.elapsed().as_secs_f64() * 1000.0,
                }));
            }
        }
    }

    pub(super) fn release_incoming_views(&mut self, incoming: &mut Incoming) {
        if let Some(handle) = incoming.parked_synthetic_handle.take() {
            let _ = self.scheduler.reclaim_transient_synthetic_park_by_handle(&handle);
        }
        for handle in std::mem::take(&mut incoming.ephemeral_hotswap_handles) {
            self.handle_kv_release_view(&handle);
        }
    }

    // A grammar transition owns the continuation. Resolve the displaced
    // command before moving its incoming request out of the active slot.
    pub(super) fn yield_swap_to_grammar(&mut self, slot: usize) -> Result<()> {
        self.yield_swap(slot, "skipped_grammar_transition")
    }

    /// Something else takes the answer out of its slot: whoever asked for the swap is told, and does not wait for ever.
    pub(super) fn yield_swap(&mut self, slot: usize, status: &str) -> Result<()> {
        let Some(active) = self.active[slot].as_mut() else { return Ok(()) };
        let Some(park) = active.pending_hotswap.take() else { return Ok(()) };
        let live = self.scheduler.request(active.request)?;
        let consumed = live.consumed_tokens;
        let generated = active.carried.generated_tokens + live.generated_tokens;
        self.record_hotswap_result(park.batch_id, crate::kvlink::KvHotSwapAgentResult {
            agent_id: park.agent_id,
            status: status.to_owned(),
            paused_at_consumed_tokens: consumed,
            paused_at_generated_tokens: generated,
            new_checkpoint_id: None,
            new_consumed_tokens: consumed,
            injected_tokens: 0,
            excised_pages: 0,
            shared_pages_reused: 0,
            allocated_pages: 0,
            hotswap_ms: park.started.elapsed().as_secs_f64() * 1000.0,
            error: None,
        });
        Ok(())
    }

    /// The answer is over, or leaves its slot, before its swap: whoever asked for it is told.
    pub(super) fn end_pending_swap(&mut self, active: &mut Active<'a>) {
        if let Some(park) = active.pending_hotswap.take() {
            self.record_hotswap_result(
                park.batch_id,
                crate::kvlink::KvHotSwapAgentResult {
                    agent_id: park.agent_id,
                    status: "completed_before_hotswap".to_owned(),
                    paused_at_consumed_tokens: 0,
                    paused_at_generated_tokens: active.carried.generated_tokens,
                    new_checkpoint_id: None,
                    new_consumed_tokens: 0,
                    injected_tokens: 0,
                    excised_pages: 0,
                    shared_pages_reused: 0,
                    allocated_pages: 0,
                    hotswap_ms: park.started.elapsed().as_secs_f64() * 1000.0,
                    error: None,
                },
            );
        }
    }

    pub(super) fn cleanup_terminated_hotswap_state(&mut self, mut active: Active<'a>) {
        self.end_pending_swap(&mut active);
        self.release_incoming_views(&mut active.incoming);
    }

    /// Executes a pending hot-swap / `<think>` excision once the paused request has completed
    /// its GPU drain (and `GraphKind::Snapshot` for in-place/splice modes). Returns `Ok(true)`
    /// when the request was re-parked on the hot-swapped checkpoint, or `Ok(false)` to let
    /// normal terminal completion proceed (e.g. if the request hit EOS or a device error first).
    /// Swaps, or says in the result of the batch why not. Without room, or with a piece that does not fit, this one swap
    /// is refused and nothing has changed; its answer ends as after every other refused swap.
    pub(super) fn finalize_pending_hotswap(&mut self, slot: usize) -> Result<bool> {
        let Some(active) = self.active[slot].as_mut() else {
            return Ok(false);
        };
        let Some(park) = active.pending_hotswap.take() else {
            return Ok(false);
        };
        let carried = active.carried.generated_tokens;
        let live = self.scheduler.request(active.request)?;
        let (consumed, generated) = (live.consumed_tokens, carried + live.generated_tokens);
        // `rewind_to_prompt` goes back to the pages of this one. Without a pin, making room for the new state could give
        // them to somebody else first.
        let base = matches!(park.excise_mode, HotSwapExciseMode::RewindToPrompt)
            .then(|| active.incoming.initial_kvlink_checkpoint_id.clone())
            .flatten()
            .and_then(|handle| self.scheduler.cache().synthetic_checkpoint_id(&handle).map(|id| (id, handle)));
        let mut own_view = false;
        if let Some((base, handle)) = &base {
            self.scheduler.pin_checkpoint(*base)?;
            own_view = self.kvlink.ephemeral_views.acquire(handle);
        }
        let (batch_id, agent_id, started) = (park.batch_id, park.agent_id.clone(), park.started);
        let swapped = self.swap_now(slot, park);
        if let Some((base, handle)) = base {
            self.scheduler.unpin_checkpoint(base)?;
            if own_view {
                self.handle_kv_release_view(&handle); // thrown out here if the swap let it go
            }
        }
        let Err(Error::Admission(error)) = swapped else { return swapped };
        self.record_hotswap_result(
            batch_id,
            crate::kvlink::KvHotSwapAgentResult {
                agent_id,
                status: "error".to_owned(),
                paused_at_consumed_tokens: consumed,
                paused_at_generated_tokens: generated,
                new_checkpoint_id: None,
                new_consumed_tokens: consumed,
                injected_tokens: 0,
                excised_pages: 0,
                shared_pages_reused: 0,
                allocated_pages: 0,
                hotswap_ms: started.elapsed().as_secs_f64() * 1000.0,
                error: Some(Error::Admission(error).to_string()),
            },
        );
        Ok(false)
    }

    /// Whether `brick` can take the place `[start..end)` of `pages`: it has to be as long, and may have been stored anew since
    /// the swap was asked for. `itself`: its own pages go in and no copy, and no page may stand twice in one text.
    pub(super) fn piece_fits(
        brick: &crate::kvlink::BrickRecord,
        start: usize,
        end: usize,
        pages: &[crate::cache::PageId],
        itself: bool,
    ) -> Result<()> {
        if start > end || end > pages.len() || brick.page_ids.len() != end - start {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("the replacement has {} pages, the place [{start}..{end}) of {} pages does not fit it", brick.page_ids.len(), pages.len()),
            ));
        }
        let own: HashSet<_> = brick.page_ids.iter().collect();
        if itself && pages[..start].iter().chain(&pages[end..]).any(|page| own.contains(page)) {
            return Err(Error::admission(AdmissionError::Invalid, "the replacement is in this answer already"));
        }
        Ok(())
    }

    /// An admission error is returned only while nothing has changed yet.
    fn swap_now(&mut self, slot: usize, park: HotSwapPark) -> Result<bool> {
        let Some(active_ref) = self.active[slot].as_mut() else {
            return Ok(false);
        };
        let handle = active_ref.request;
        let carried_generated = active_ref.carried.generated_tokens;
        let cancelled = active_ref.incoming.cancelled.load(Ordering::Acquire);
        let live = self.scheduler.request(handle)?;
        let paused_consumed = live.consumed_tokens;
        let paused_generated = carried_generated + live.generated_tokens;
        if cancelled || live.error_code.is_some() || park.terminal_seen {
            let completed = park.terminal_seen && !cancelled && live.error_code.is_none();
            self.record_hotswap_result(
                park.batch_id,
                crate::kvlink::KvHotSwapAgentResult {
                    agent_id: park.agent_id,
                    status: if completed {
                        "completed_before_hotswap"
                    } else {
                        "aborted_error_or_cancelled"
                    }.to_owned(),
                    paused_at_consumed_tokens: paused_consumed,
                    paused_at_generated_tokens: paused_generated,
                    new_checkpoint_id: None,
                    new_consumed_tokens: paused_consumed,
                    injected_tokens: 0,
                    excised_pages: 0,
                    shared_pages_reused: 0,
                    allocated_pages: 0,
                    hotswap_ms: park.started.elapsed().as_secs_f64() * 1000.0,
                    error: live.error_code.map(|c| format!("device error {c}")),
                },
            );
            return Ok(false);
        }

        let page_tokens = self.config.contract.cache.page_tokens.max(1);
        let digest = crate::kvlink::core_parameters_digest(&park.core_parameters);
        let arch = self.kvlink.state_layout.arch_profile;

        let repl_brick = if let Some(brick_id) = &park.replacement_brick_id {
            match self
                .kvlink
                .bricks
                .resolve_for_mount(std::slice::from_ref(brick_id), &park.core_parameters)
            {
                Ok(mut list) => Some(list.remove(0)),
                Err(err) => {
                    self.record_hotswap_result(
                        park.batch_id,
                        crate::kvlink::KvHotSwapAgentResult {
                            agent_id: park.agent_id,
                            status: "error".to_owned(),
                            paused_at_consumed_tokens: paused_consumed,
                            paused_at_generated_tokens: paused_generated,
                            new_checkpoint_id: None,
                            new_consumed_tokens: paused_consumed,
                            injected_tokens: 0,
                            excised_pages: 0,
                            shared_pages_reused: 0,
                            allocated_pages: 0,
                            hotswap_ms: park.started.elapsed().as_secs_f64() * 1000.0,
                            error: Some(err.to_string()),
                        },
                    );
                    return Ok(false);
                }
            }
        } else {
            None
        };

        // Branch 1: `rewind_to_prompt` — drop ALL wasted `<think>` pages, CoW-patch the clean
        // pre-`<think>` checkpoint with `v2` (0 new KV pages when delta==0), and restart with
        // the compact `<kv_update>` / capsule!
        if matches!(park.excise_mode, HotSwapExciseMode::RewindToPrompt) {
            let live = self.scheduler.request(handle)?;
            let generated = live.generated_tokens;
            let prompt_tokens = live.prompt_tokens;
            let reused = live.reused_prompt_tokens();
            let checkpoint_accounting = live.checkpoint_accounting();
            let live_last_output_ns = live.accounting().last_output_ns;
            let initial_len = self.active[slot]
                .as_ref()
                .and_then(|a| a.incoming.initial_prompt_len)
                .unwrap_or(prompt_tokens);
            let mut init_tokens = live.tokens()[..initial_len.min(live.tokens().len())].to_vec();
            // If the model emitted its reasoning-open delimiter right after `initial_len`
            // (e.g., WARMIND/Gemma `<ctrl94>thought` as token #0 while the SSE client is already
            // inside `reasoning_content`), preserve that opening delimiter so `inject_tokens` lands
            // inside the open thought block and the model later emits the matching close delimiter.
            if let Some(rp) = self.config.contract.frontend.reasoning.as_ref()
                && !rp.open.is_empty()
                && let Ok(open_toks) = self.frontend.encode(&rp.open, false)
                && !open_toks.is_empty()
                && live.tokens().len() >= initial_len + open_toks.len()
                && live.tokens()[initial_len..initial_len + open_toks.len()] == open_toks[..]
            {
                init_tokens.extend_from_slice(&open_toks);
            }
            let initial_handle = self.active[slot]
                .as_ref()
                .and_then(|a| a.incoming.initial_kvlink_checkpoint_id.clone());

            let Some(base_handle) = initial_handle else {
                self.record_hotswap_result(
                    park.batch_id,
                    crate::kvlink::KvHotSwapAgentResult {
                        agent_id: park.agent_id,
                        status: "error".to_owned(),
                        paused_at_consumed_tokens: paused_consumed,
                        paused_at_generated_tokens: paused_generated,
                        new_checkpoint_id: None,
                        new_consumed_tokens: paused_consumed,
                        injected_tokens: 0,
                        excised_pages: 0,
                        shared_pages_reused: 0,
                        allocated_pages: 0,
                        hotswap_ms: park.started.elapsed().as_secs_f64() * 1000.0,
                        error: Some(
                            "rewind_to_prompt requires a request admitted on a synthetic kvlink checkpoint"
                                .to_owned(),
                        ),
                    },
                );
                return Ok(false);
            };
            let Some(base_id) = self.scheduler.cache().synthetic_checkpoint_id(&base_handle) else {
                self.record_hotswap_result(
                    park.batch_id,
                    crate::kvlink::KvHotSwapAgentResult {
                        agent_id: park.agent_id,
                        status: "error".to_owned(),
                        paused_at_consumed_tokens: paused_consumed,
                        paused_at_generated_tokens: paused_generated,
                        new_checkpoint_id: None,
                        new_consumed_tokens: paused_consumed,
                        injected_tokens: 0,
                        excised_pages: 0,
                        shared_pages_reused: 0,
                        allocated_pages: 0,
                        hotswap_ms: park.started.elapsed().as_secs_f64() * 1000.0,
                        error: Some(format!("initial checkpoint {base_handle:?} no longer resident")),
                    },
                );
                return Ok(false);
            };

            let excised_pages = live.private_pages_count();
            let base_chain = self.scheduler.cache().page_chain(base_id)?;
            let base_consumed = self.scheduler.cache().checkpoint(base_id)?.prefix().consumed_tokens;
            let base_snap = self.scheduler.cache().checkpoint(base_id)?.snapshot().ok_or("this checkpoint only holds pages and has no state")?;
            let base_slot = self.scheduler.snapshot_slot(base_snap);

            let mut patched_pages = base_chain.clone();
            let mut copy_ops = Vec::new();
            let mut fresh_pages = Vec::new();
            let mut allocated_pages = 0usize;
            let mut shared_reused = base_chain.len();
            let mut created_shared_v2: Option<Vec<crate::cache::PageId>> = None;

            if let Some(brick) = &repl_brick {
                if park.page_end > patched_pages.len() {
                    self.record_hotswap_result(
                        park.batch_id,
                        crate::kvlink::KvHotSwapAgentResult {
                            agent_id: park.agent_id,
                            status: "error".to_owned(),
                            paused_at_consumed_tokens: paused_consumed,
                            paused_at_generated_tokens: paused_generated,
                            new_checkpoint_id: None,
                            new_consumed_tokens: paused_consumed,
                            injected_tokens: 0,
                            excised_pages: 0,
                            shared_pages_reused: 0,
                            allocated_pages: 0,
                            hotswap_ms: park.started.elapsed().as_secs_f64() * 1000.0,
                            error: Some("page_end exceeds initial checkpoint pages".to_owned()),
                        },
                    );
                    return Ok(false);
                }
                let delta = (park.page_start * page_tokens) as i64 - brick.orig_pos_offset as i64;
                let batch_cached_v2 = self
                    .kvlink
                    .hotswap_batches
                    .get(&park.batch_id)
                    .and_then(|b| b.shared_shifted_v2.as_ref().filter(|(_, _, of)| *of == brick.revision).map(|(ps, _, _)| ps.clone()));
                let itself = (delta == 0 || arch != crate::kvlink::KvArchProfile::QwenMrRope) && brick.checkpoint_id.is_some();
                Self::piece_fits(brick, park.page_start, park.page_end, &patched_pages, itself)?;
                if itself {
                    patched_pages[park.page_start..park.page_end]
                        .copy_from_slice(&brick.page_ids);
                } else if let Some(cached_pages) = batch_cached_v2 {
                    patched_pages[park.page_start..park.page_end]
                        .copy_from_slice(&cached_pages);
                } else {
                    let (fp, _) = self
                        .scheduler
                        .allocate_kvlink_storage(brick.page_ids.len(), 0)?;
                    for (&src_p, &dst_p) in brick.page_ids.iter().zip(fp.iter()) {
                        copy_ops.push((src_p, dst_p, delta));
                    }
                    patched_pages[park.page_start..park.page_end].copy_from_slice(&fp);
                    allocated_pages = fp.len();
                    shared_reused = patched_pages.len().saturating_sub(allocated_pages);
                    created_shared_v2 = Some(fp.clone());
                    fresh_pages = fp;
                }
                let start_tok = (park.page_start * page_tokens).min(init_tokens.len());
                let end_tok = (park.page_end * page_tokens).min(init_tokens.len());
                if end_tok - start_tok == brick.tokens.len() {
                    init_tokens[start_tok..end_tok].copy_from_slice(&brick.tokens);
                }
            }

            let (_, cow_snaps) = match self.scheduler.allocate_kvlink_storage(0, 1) {
                Ok(s) => s,
                Err(err) => {
                    self.scheduler.release_kvlink_storage(fresh_pages, Vec::new());
                    return Err(err);
                }
            };
            let cow_snap = cow_snaps[0];
            let cow_slot = self.scheduler.snapshot_slot(cow_snap);

            let effective_base_slot = if let Some(brick) = &repl_brick
                && park.page_end == patched_pages.len()
                && let Some(repl_slot) = brick.state.slot()
            {
                repl_slot
            } else {
                base_slot
            };

            if let (Some(geometry), Some(composer)) =
                (&self.kvlink.geometry, &mut self.kvlink.composer)
            {
                if let Err(err) = unsafe {
                    composer.hotswap_pages_gpu(
                        geometry,
                        &self.kvlink.state_layout,
                        effective_base_slot,
                        cow_slot,
                        &copy_ops,
                        &[],
                        base_consumed,
                        false,
                    )
                } {
                    self.scheduler
                        .release_kvlink_storage(fresh_pages, vec![cow_snap]);
                    return Err(err);
                }
            }

            let (new_cp_id, new_handle) = match self.scheduler.publish_synthetic_checkpoint(
                None,
                &patched_pages,
                crate::cache::StateSnapshot {
                    id: cow_snap,
                    consumed_tokens: base_consumed,
                },
                digest,
            ) {
                Ok(pub_cp) => pub_cp,
                Err(err) => {
                    self.scheduler
                        .release_kvlink_storage(fresh_pages, vec![cow_snap]);
                    return Err(err);
                }
            };

            if self
                .kvlink
                .ephemeral_views
                .register(new_handle.clone(), new_cp_id)
            {
                self.scheduler.pin_checkpoint(new_cp_id)?;
            }
            if let Some(v2_pages) = created_shared_v2
                && let Some(batch) = self.kvlink.hotswap_batches.get_mut(&park.batch_id)
                && batch.shared_shifted_v2.is_none()
            {
                self.kvlink.ephemeral_views.acquire(&new_handle);
                batch.shared_shifted_v2 = Some((v2_pages, new_handle.clone(), repl_brick.as_ref().map_or(0, |brick| brick.revision)));
            }
            self.kvlink.synthetic_params.insert(new_handle.clone(), digest);

            init_tokens.extend_from_slice(&park.inject_tokens);

            // Cancel the old active slot (reclaiming ALL wasted `<think>` private pages!) and
            // re-park on the clean patched initial repo checkpoint.
            self.scheduler.cancel(handle)?;
            let active = self.clear_active_slot(slot).unwrap();
            let last_output_ns = live_last_output_ns
                .into_iter()
                .chain(active.carried.last_output_ns)
                .max();
            let remaining = active
                .incoming
                .prompt
                .max_new_tokens
                .saturating_sub(generated);
            let mut incoming = active.incoming;
            crate::model::prompt_metadata(&mut incoming.prompt.data)
                .resize_text(init_tokens.len())?;
            incoming.prompt.tokens = init_tokens;
            incoming.prompt.kvlink_checkpoint_id = Some(new_handle.clone());
            // Advance clean base checkpoint so multi-hop rewinds never revert earlier swaps!
            incoming.initial_kvlink_checkpoint_id = Some(new_handle.clone());
            incoming.prompt.max_new_tokens = remaining;
            // Release superseded intermediate hotswap checkpoint handles to avoid SnapshotId pinning leaks.
            let old_handles = std::mem::take(&mut incoming.ephemeral_hotswap_handles);
            for old_h in old_handles {
                if old_h != new_handle {
                    self.handle_kv_release_view(&old_h);
                }
            }
            incoming.ephemeral_hotswap_handles.push(new_handle.clone());
            incoming.hotswap_count = incoming.hotswap_count.saturating_add(1);
            incoming.readmitted = true;
            incoming.host_lookup = false;
            incoming.blocked = None;
            incoming.clear_pool_lookup();
            incoming.restore_wait = RestoreWait::default();
            let seed = active.carried.seed.unwrap_or(incoming.prompt.sampling.seed);
            let total_generated = active.carried.generated_tokens + generated;
            incoming.prompt.sampling.seed = continuation_seed(seed, total_generated);
            let parked = Parked {
                swapped: None,
                checkpoint_accounting,
                last_token: active.last_token,
                stops: active.stops,
                text_stops: active.text_stops,
                held_logprobs: active.held_logprobs,
                reasoning: active.reasoning,
                loop_detector: active.loop_detector,
                entropy: active.entropy,
                carried: Carried {
                    prompt_tokens: Some(active.carried.prompt_tokens.unwrap_or(prompt_tokens)),
                    reused_prompt_tokens: Some(active.carried.reused_prompt_tokens.unwrap_or(reused)),
                    generated_tokens: total_generated,
                    seed: Some(seed),
                    last_output_ns,
                },
            };
            self.parked.push_back((incoming, parked));
            self.record_hotswap_result(
                park.batch_id,
                crate::kvlink::KvHotSwapAgentResult {
                    agent_id: park.agent_id,
                    status: "rewound_and_patched".to_owned(),
                    paused_at_consumed_tokens: paused_consumed,
                    paused_at_generated_tokens: total_generated,
                    new_checkpoint_id: Some(new_handle),
                    new_consumed_tokens: base_consumed,
                    injected_tokens: park.inject_tokens.len(),
                    excised_pages,
                    shared_pages_reused: shared_reused,
                    allocated_pages,
                    hotswap_ms: park.started.elapsed().as_secs_f64() * 1000.0,
                    error: None,
                },
            );
            return Ok(true);
        }

        // Branch 2 & 3: Live in-place snapshot hot-swap (`None`) or middle-span `<think>`
        // excision (`SplicePages`), preserving `<think>` KV in VRAM with ZERO 48k re-prefill!
        let info = match self.scheduler.hotswap_snapshot_info(handle) {
            Ok(info) => info,
            Err(err) => {
                self.record_hotswap_result(
                    park.batch_id,
                    crate::kvlink::KvHotSwapAgentResult {
                        agent_id: park.agent_id,
                        status: "completed_before_snapshot".to_owned(),
                        paused_at_consumed_tokens: paused_consumed,
                        paused_at_generated_tokens: paused_generated,
                        new_checkpoint_id: None,
                        new_consumed_tokens: paused_consumed,
                        injected_tokens: 0,
                        excised_pages: 0,
                        shared_pages_reused: 0,
                        allocated_pages: 0,
                        hotswap_ms: park.started.elapsed().as_secs_f64() * 1000.0,
                        error: Some(err.to_string()),
                    },
                );
                return Ok(false);
            }
        };

        let mut full_pages =
            Vec::with_capacity(info.shared_pages.len() + info.complete_private_pages.len());
        full_pages.extend_from_slice(&info.shared_pages);
        full_pages.extend_from_slice(&info.complete_private_pages);

        let live = self.scheduler.request(handle)?;
        let mut live_tokens = live.tokens().to_vec();
        let generated = live.generated_tokens;
        let prompt_tokens = live.prompt_tokens;
        let reused = live.reused_prompt_tokens();
        let checkpoint_accounting = live.checkpoint_accounting();
        let live_last_output_ns = live.accounting().last_output_ns;

        let mut copy_ops: Vec<(crate::cache::PageId, crate::cache::PageId, i64)> = Vec::new();
        let mut allocated_fresh: Vec<crate::cache::PageId> = Vec::new();
        let mut created_shared_v2: Option<Vec<crate::cache::PageId>> = None;

        // Step 1: Apply optional padded-bucket `v1 -> v2` brick hot-swap at `[page_start..page_end)`.
        if let Some(brick) = &repl_brick {
            if park.page_end > full_pages.len() {
                self.record_hotswap_result(
                    park.batch_id,
                    crate::kvlink::KvHotSwapAgentResult {
                        agent_id: park.agent_id,
                        status: "error".to_owned(),
                        paused_at_consumed_tokens: paused_consumed,
                        paused_at_generated_tokens: paused_generated,
                        new_checkpoint_id: None,
                        new_consumed_tokens: paused_consumed,
                        injected_tokens: 0,
                        excised_pages: 0,
                        shared_pages_reused: 0,
                        allocated_pages: 0,
                        hotswap_ms: park.started.elapsed().as_secs_f64() * 1000.0,
                        error: Some(format!(
                            "page_end {} exceeds live snapshot complete page count {}",
                            park.page_end,
                            full_pages.len()
                        )),
                    },
                );
                return Ok(false);
            }
            let delta = (park.page_start * page_tokens) as i64 - brick.orig_pos_offset as i64;
            let batch_cached_v2 = self
                .kvlink
                .hotswap_batches
                .get(&park.batch_id)
                .and_then(|b| b.shared_shifted_v2.as_ref().filter(|(_, _, of)| *of == brick.revision).map(|(ps, _, _)| ps.clone()));
            let itself = (delta == 0 || arch != crate::kvlink::KvArchProfile::QwenMrRope) && brick.checkpoint_id.is_some();
            Self::piece_fits(brick, park.page_start, park.page_end, &full_pages, itself)?;
            if itself {
                full_pages[park.page_start..park.page_end].copy_from_slice(&brick.page_ids);
            } else if let Some(cached_pages) = batch_cached_v2 {
                full_pages[park.page_start..park.page_end].copy_from_slice(&cached_pages);
            } else {
                let (fp, _) = self
                    .scheduler
                    .allocate_kvlink_storage(brick.page_ids.len(), 0)?;
                for (&src_p, &dst_p) in brick.page_ids.iter().zip(fp.iter()) {
                    copy_ops.push((src_p, dst_p, delta));
                }
                full_pages[park.page_start..park.page_end].copy_from_slice(&fp);
                created_shared_v2 = Some(fp.clone());
                allocated_fresh.extend_from_slice(&fp);
            }
            let start_tok = (park.page_start * page_tokens).min(live_tokens.len());
            let end_tok = (park.page_end * page_tokens).min(live_tokens.len());
            if end_tok - start_tok == brick.tokens.len() {
                live_tokens[start_tok..end_tok].copy_from_slice(&brick.tokens);
            }
        }

        // Step 2: Apply optional middle-span `<think>` excision (`SplicePages`).
        let mut excised_pages = 0usize;
        let mut splice_bounds: Option<(usize, usize, usize)> = None;
        let (final_pages, final_consumed_tokens, preserve_live_state, final_tokens) =
            match park.excise_mode {
                HotSwapExciseMode::SplicePages {
                    start_page,
                    end_page,
                } => {
                    let old_total_pages = full_pages.len();
                    let s_p = start_page.min(old_total_pages);
                    let e_p = end_page.min(old_total_pages);
                    if s_p >= e_p {
                        self.scheduler
                            .release_kvlink_storage(allocated_fresh, Vec::new());
                        self.record_hotswap_result(
                            park.batch_id,
                            crate::kvlink::KvHotSwapAgentResult {
                                agent_id: park.agent_id,
                                status: "error".to_owned(),
                                paused_at_consumed_tokens: paused_consumed,
                                paused_at_generated_tokens: paused_generated,
                                new_checkpoint_id: None,
                                new_consumed_tokens: paused_consumed,
                                injected_tokens: 0,
                                excised_pages: 0,
                                shared_pages_reused: 0,
                                allocated_pages: 0,
                                hotswap_ms: park.started.elapsed().as_secs_f64() * 1000.0,
                                error: Some(format!(
                                    "excise range [{start_page}..{end_page}) empty against {} complete pages",
                                    full_pages.len()
                                )),
                            },
                        );
                        return Ok(false);
                    }
                    excised_pages = e_p - s_p;
                    splice_bounds = Some((old_total_pages, s_p, e_p));
                    let excised_tokens = excised_pages * page_tokens;
                    let tail_src = &full_pages[e_p..];
                    let mut spliced_pages = Vec::with_capacity(s_p + tail_src.len());
                    spliced_pages.extend_from_slice(&full_pages[..s_p]);
                    if tail_src.is_empty() || arch != crate::kvlink::KvArchProfile::QwenMrRope {
                        spliced_pages.extend_from_slice(tail_src);
                    } else {
                        let (tail_dst, _) = match self
                            .scheduler
                            .allocate_kvlink_storage(tail_src.len(), 0)
                        {
                            Ok(s) => s,
                            Err(err) => {
                                self.scheduler
                                    .release_kvlink_storage(allocated_fresh, Vec::new());
                                return Err(err);
                            }
                        };
                        let neg_delta = -(excised_tokens as i64);
                        for (&src_p, &dst_p) in tail_src.iter().zip(tail_dst.iter()) {
                            copy_ops.push((src_p, dst_p, neg_delta));
                        }
                        spliced_pages.extend_from_slice(&tail_dst);
                        allocated_fresh.extend_from_slice(&tail_dst);
                    }
                    let new_consumed = (spliced_pages.len() * page_tokens) as u64;
                    let s_tok = (s_p * page_tokens).min(live_tokens.len());
                    let e_tok = (e_p * page_tokens).min(live_tokens.len());
                    let mut new_toks = Vec::with_capacity(
                        live_tokens.len().saturating_sub(e_tok - s_tok) + park.inject_tokens.len(),
                    );
                    new_toks.extend_from_slice(&live_tokens[..s_tok]);
                    new_toks.extend_from_slice(&live_tokens[e_tok..]);
                    new_toks.extend_from_slice(&park.inject_tokens);
                    (spliced_pages, new_consumed, false, new_toks)
                }
                _ => {
                    live_tokens.extend_from_slice(&park.inject_tokens);
                    (full_pages, info.consumed_tokens, true, live_tokens)
                }
            };

        let allocated_pages = allocated_fresh.len();
        let shared_reused = final_pages.len().saturating_sub(allocated_pages);

        // Execute batched SM120 GPU copy/MRoPE shift (0 launches when `copy_ops` is empty and
        // `preserve_live_state == true`!). When `SplicePages` changes `consumed_tokens` on
        // `Inkling2RelPos`, also roll all `local_ring_offsets` (`page % ring_pages`) via a
        // scratch `STATE_ROWS` slot so the 40 local sliding-window layers stay 100% aligned.
        if let (Some(geometry), Some(composer)) =
            (&self.kvlink.geometry, &mut self.kvlink.composer)
        {
            let ring_pages = self.kvlink.state_layout.local_ring_pages as usize;
            let need_ring_roll = !self.kvlink.state_layout.local_ring_offsets.is_empty()
                && ring_pages > 0
                && excised_pages > 0
                && splice_bounds.is_some();
            if need_ring_roll {
                let (old_total_pages, s_p, _e_p) = splice_bounds.unwrap();
                let new_total_pages = final_pages.len();
                let row_bytes = geometry.row.unit_bytes;
                let src_row_addr = geometry
                    .row
                    .address
                    .checked_add(u64::from(info.snapshot_slot.0) * row_bytes)
                    .ok_or("splice local ring source row overflow")?;
                let mut local_ring_copies: Vec<(u64, u32, u32)> = Vec::new();
                let old_win_start = old_total_pages.saturating_sub(ring_pages);
                let new_win_start = new_total_pages.saturating_sub(ring_pages);
                for new_p in new_win_start..new_total_pages {
                    let old_p = if new_p < s_p {
                        new_p
                    } else {
                        new_p + excised_pages
                    };
                    if old_p >= old_win_start && old_p < old_total_pages {
                        local_ring_copies.push((
                            src_row_addr,
                            (old_p % ring_pages) as u32,
                            (new_p % ring_pages) as u32,
                        ));
                    }
                }
                let (_, scratch_snaps) = match self.scheduler.allocate_kvlink_storage(0, 1) {
                    Ok(s) => s,
                    Err(err) => {
                        self.scheduler
                            .release_kvlink_storage(allocated_fresh, Vec::new());
                        return Err(err);
                    }
                };
                let scratch_snap = scratch_snaps[0];
                let scratch_slot = self.scheduler.snapshot_slot(scratch_snap);
                let gpu_res = unsafe {
                    composer
                        .hotswap_pages_gpu(
                            geometry,
                            &self.kvlink.state_layout,
                            info.snapshot_slot,
                            scratch_slot,
                            &copy_ops,
                            &local_ring_copies,
                            final_consumed_tokens,
                            false,
                        )
                        .and_then(|_| {
                            composer.hotswap_pages_gpu(
                                geometry,
                                &self.kvlink.state_layout,
                                scratch_slot,
                                info.snapshot_slot,
                                &[],
                                &[],
                                final_consumed_tokens,
                                true,
                            )
                        })
                };
                self.scheduler
                    .release_kvlink_storage(Vec::new(), vec![scratch_snap]);
                if let Err(err) = gpu_res {
                    self.scheduler
                        .release_kvlink_storage(allocated_fresh, Vec::new());
                    return Err(err);
                }
            } else if let Err(err) = unsafe {
                composer.hotswap_pages_gpu(
                    geometry,
                    &self.kvlink.state_layout,
                    info.snapshot_slot,
                    info.snapshot_slot,
                    &copy_ops,
                    &[],
                    final_consumed_tokens,
                    preserve_live_state,
                )
            } {
                self.scheduler
                    .release_kvlink_storage(allocated_fresh, Vec::new());
                return Err(err);
            }
        }

        let (new_cp_id, new_handle) = match self.scheduler.finish_as_synthetic_hotswap(
            handle,
            &final_pages,
            final_consumed_tokens,
            digest,
        ) {
            Ok(published) => published,
            Err(err) => {
                self.scheduler
                    .release_kvlink_storage(allocated_fresh, Vec::new());
                return Err(err);
            }
        };

        if self
            .kvlink
            .ephemeral_views
            .register(new_handle.clone(), new_cp_id)
        {
            self.scheduler.pin_checkpoint(new_cp_id)?;
        }
        if let Some(v2_pages) = created_shared_v2
            && let Some(batch) = self.kvlink.hotswap_batches.get_mut(&park.batch_id)
            && batch.shared_shifted_v2.is_none()
        {
            self.kvlink.ephemeral_views.acquire(&new_handle);
            batch.shared_shifted_v2 = Some((v2_pages, new_handle.clone(), repl_brick.as_ref().map_or(0, |brick| brick.revision)));
        }
        self.kvlink.synthetic_params.insert(new_handle.clone(), digest);

        let active = self.clear_active_slot(slot).unwrap();
        let last_output_ns = live_last_output_ns
            .into_iter()
            .chain(active.carried.last_output_ns)
            .max();
        let remaining = active
            .incoming
            .prompt
            .max_new_tokens
            .saturating_sub(generated);
        let mut incoming = active.incoming;
        crate::model::prompt_metadata(&mut incoming.prompt.data)
            .resize_text(final_tokens.len())?;
        incoming.prompt.tokens = final_tokens;
        // A live snapshot may end inside a hash block. Restore its exact cursor
        // directly in that case, retaining the partial page and pending sample.
        incoming.prompt.kvlink_tail_cache &=
            final_consumed_tokens.is_multiple_of(crate::cache::HASH_BLOCK_TOKENS as u64);
        incoming.prompt.kvlink_checkpoint_id = Some(new_handle.clone());
        incoming.prompt.max_new_tokens = remaining;
        // Release superseded intermediate hotswap checkpoint handles (keep initial base + new_handle).
        let base_keep = incoming.initial_kvlink_checkpoint_id.clone();
        let old_handles = std::mem::take(&mut incoming.ephemeral_hotswap_handles);
        for old_h in old_handles {
            if old_h != new_handle && base_keep.as_deref() != Some(old_h.as_str()) {
                self.handle_kv_release_view(&old_h);
            }
        }
        incoming.ephemeral_hotswap_handles.push(new_handle.clone());
        incoming.hotswap_count = incoming.hotswap_count.saturating_add(1);
        incoming.readmitted = true;
        incoming.host_lookup = false;
        incoming.blocked = None;
        incoming.clear_pool_lookup();
        incoming.restore_wait = RestoreWait::default();
        let seed = active.carried.seed.unwrap_or(incoming.prompt.sampling.seed);
        let total_generated = active.carried.generated_tokens + generated;
        incoming.prompt.sampling.seed = continuation_seed(seed, total_generated);
        let parked = Parked {
            swapped: None,
            checkpoint_accounting,
            last_token: active.last_token,
            stops: active.stops,
            text_stops: active.text_stops,
            held_logprobs: active.held_logprobs,
            reasoning: active.reasoning,
            loop_detector: active.loop_detector,
            entropy: active.entropy,
            carried: Carried {
                prompt_tokens: Some(active.carried.prompt_tokens.unwrap_or(prompt_tokens)),
                reused_prompt_tokens: Some(active.carried.reused_prompt_tokens.unwrap_or(reused)),
                generated_tokens: total_generated,
                seed: Some(seed),
                last_output_ns,
            },
        };
        self.parked.push_back((incoming, parked));
        let status = if excised_pages > 0 {
            "hotswapped_and_excised"
        } else {
            "hotswapped"
        };
        self.record_hotswap_result(
            park.batch_id,
            crate::kvlink::KvHotSwapAgentResult {
                agent_id: park.agent_id,
                status: status.to_owned(),
                paused_at_consumed_tokens: paused_consumed,
                paused_at_generated_tokens: total_generated,
                new_checkpoint_id: Some(new_handle),
                new_consumed_tokens: final_consumed_tokens,
                injected_tokens: park.inject_tokens.len(),
                excised_pages,
                shared_pages_reused: shared_reused,
                allocated_pages,
                hotswap_ms: park.started.elapsed().as_secs_f64() * 1000.0,
                error: None,
            },
        );
        Ok(true)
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
        if prompt.data.external_embeds.is_some() && prompt.conditioned_inputs.is_empty() {
            let end = i64::try_from(combined.len())
                .map_err(|_| "kvlink external-embed splice length exceeds position range")?;
            if !prompt.data.positions.is_empty() {
                prompt.data.positions = (0..end).map(|position| [position; 3]).collect();
            }
            if !prompt.data.vision_token_indices.is_empty() {
                let mut shifted = Vec::with_capacity(combined.len());
                shifted.resize(consumed, -1i32);
                shifted.extend_from_slice(&prompt.data.vision_token_indices);
                prompt.data.vision_token_indices = shifted;
            }
            for event in &mut prompt.conditioning {
                event.position = event
                    .position
                    .checked_add(consumed as u64)
                    .ok_or("kvlink conditioning event position overflow")?;
            }
        } else {
            crate::model::prompt_metadata(&mut prompt.data).resize_text(combined.len())?;
        }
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
