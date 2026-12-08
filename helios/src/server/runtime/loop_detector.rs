/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Online `<think>` repetition / spiral detection (`DeterministicNgramLoopPolicy` +
//! `LearnedMicroLoopPolicy`), truncated $H_{top20}$ entropy tracking, and pure
//! prefix-rebase / dead-branch rewind token splicing primitives.

use std::collections::{HashMap, VecDeque};

use crate::{AdmissionError, Error, Result};

/// Phase-1 early-warning checkpoint token positions (`2k` and `4k` reasoning tokens).
pub const PHASE1_CHECKPOINT_2K: usize = 2048;
pub const PHASE1_CHECKPOINT_4K: usize = 4096;

/// Live telemetry payload emitted under `"kvlink_loop"` in `/v1/chat/completions` responses
/// and 128-token streaming SSE chunks.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct LoopTelemetrySnapshot {
    pub p_loop: f32,
    pub peak_p_loop: f32,
    pub consec_hits: usize,
    pub triggered: bool,
    pub source: Option<String>,
    pub mode: String,
    #[serde(default)]
    pub profile: String,
    pub reasoning_tokens: usize,
    #[serde(default)]
    pub phase1_nov8_2k: Option<f32>,
    #[serde(default)]
    pub phase1_h20_2k: Option<f32>,
    #[serde(default)]
    pub phase1_nov8_4k: Option<f32>,
    #[serde(default)]
    pub phase1_h20_4k: Option<f32>,
    #[serde(default)]
    pub wait_governor_applied: u64,
    #[serde(default)]
    pub wait_governor_spared_high_conf: u64,
}

/// Configuration for the online `<think>` repetition loop-breaker.
#[derive(Clone)]
pub struct LoopBreaker {
    pub mode: super::super::inference::LoopBreakerMode,
    /// Token sequence injected when a reasoning repetition loop is detected.
    pub inject: Vec<u32>,
    /// Whether `inject` closes reasoning (`</think>`) or keeps it open (`soft_nudge`).
    pub closes_reasoning: bool,
    /// Output framing used to track `reasoning_open()` when neither `reasoning_cut`
    /// nor `grammar_reasoning` already initialized a decoder.
    pub output: Option<crate::output::OutputConfig>,
}

/// Default n-gram length for the hardened online `<think>` severe-loop detector.
pub const LOOP_BREAKER_NGRAM: usize = 24;
/// Minimum non-overlapping occurrences of any n-gram in the trailing window required to trigger.
pub const LOOP_BREAKER_MIN_REPS: usize = 6;
/// Trailing reasoning token window inspected by the repetition detector.
pub const LOOP_BREAKER_WINDOW: usize = 1024;
/// Minimum reasoning tokens generated before running the deterministic `24×6` verbatim fallback
/// (raised from `8192` -> `24576` after Stage 29 `ood28` validation eliminated early code-quoting
/// false alarms while `LearnedMicroLoopPolicy` maintains `100%` precision from `12288+`).
pub const LOOP_BREAKER_MIN_TOKENS: usize = 24_576;
/// Check cadence (in reasoning tokens) once `LOOP_BREAKER_MIN_TOKENS` is reached.
pub const LOOP_BREAKER_CHECK_STRIDE: usize = 16;

/// Returns `true` if any contiguous `ngram`-token subsequence occurs at least `min_reps`
/// **non-overlapping** times within the trailing `window` tokens of `tokens`.
///
/// Tracking `last_end_idx` per n-gram key (`idx >= last_end_idx`, updating `last_end_idx =
/// idx + ngram`) prevents whitespace, indentation, or single-token runs from self-overlapping
/// into false positives.
pub fn has_token_ngram_loop(
    tokens: &[u32],
    ngram: usize,
    min_reps: usize,
    window: usize,
) -> bool {
    if ngram == 0 || min_reps <= 1 || window < ngram {
        return false;
    }
    let start = tokens.len().saturating_sub(window);
    let tail = &tokens[start..];
    if tail.len() < ngram.saturating_mul(min_reps) {
        return false;
    }
    let mut state: HashMap<&[u32], (usize, usize)> =
        HashMap::with_capacity(tail.len() - ngram + 1);
    for (idx, gram) in tail.windows(ngram).enumerate() {
        let entry = state.entry(gram).or_insert((0, 0));
        if idx >= entry.1 {
            entry.0 += 1;
            entry.1 = idx + ngram;
            if entry.0 >= min_reps {
                return true;
            }
        }
    }
    false
}

/// Snapshot of online reasoning telemetry supplied to a [`ReasoningLoopPolicy`].
#[derive(Clone, Copy, Debug)]
pub struct LoopPolicyContext<'a> {
    /// Trailing sliding window of `<think>` tokens (up to `LOOP_BREAKER_WINDOW`).
    pub window: &'a [u32],
    /// Total reasoning tokens emitted so far in this request.
    pub reasoning_tokens: usize,
    /// Rolling mean truncated Shannon entropy $H_{top20}$ across recent reasoning steps (if tracked).
    pub rolling_entropy: Option<f32>,
    /// Peak $H_{top20}$ observed in the reasoning trace so far (if tracked).
    pub peak_entropy: Option<f32>,
}

/// Pluggable online reasoning loop-detection policy seam.
pub trait ReasoningLoopPolicy: Send + Sync {
    /// Returns `true` when the active `<think>` stream has entered a degenerate loop and should
    /// trigger the request's configured `LoopBreakerMode` (`soft_nudge` or `nudge_close_think`).
    fn should_break(&self, ctx: &LoopPolicyContext<'_>) -> bool;
}

/// Hardened deterministic severe-loop safety net implementing [`ReasoningLoopPolicy`].
#[derive(Clone, Copy, Debug)]
pub struct DeterministicNgramLoopPolicy {
    pub ngram: usize,
    pub min_reps: usize,
    pub window: usize,
    pub min_tokens: usize,
    pub check_stride: usize,
}

impl Default for DeterministicNgramLoopPolicy {
    fn default() -> Self {
        Self {
            ngram: LOOP_BREAKER_NGRAM,
            min_reps: LOOP_BREAKER_MIN_REPS,
            window: LOOP_BREAKER_WINDOW,
            min_tokens: LOOP_BREAKER_MIN_TOKENS,
            check_stride: LOOP_BREAKER_CHECK_STRIDE,
        }
    }
}

impl ReasoningLoopPolicy for DeterministicNgramLoopPolicy {
    fn should_break(&self, ctx: &LoopPolicyContext<'_>) -> bool {
        if ctx.reasoning_tokens < self.min_tokens
            || self.check_stride == 0
            || ctx.reasoning_tokens % self.check_stride != 0
        {
            return false;
        }
        has_token_ngram_loop(ctx.window, self.ngram, self.min_reps, self.window)
    }
}

/// Lightweight ring-buffer `<think>` repetition & spiral detector.
///
/// Combines two complementary policies behind the [`ReasoningLoopPolicy`] seam, firing at most
/// once per request:
/// 1. [`DeterministicNgramLoopPolicy`] (`24×6` non-overlapping repeats over the trailing `1024`
///    tokens after `24576` tokens, stride `16`) — hard verbatim safety net active even when
///    logprobs are unavailable.
/// 2. [`super::super::loop_policy::LearnedMicroLoopPolicy`] (`5.25 KB` `24->32->16->1`
///    tokenizer-agnostic MLP over the trailing `2048`-token window +
///    `(H_top20, chosen_lp, top1_p, top1_gap)` telemetry, evaluated every `128` tokens starting at
///    `12288`, requiring `12` consecutive hits >= `0.90`).
#[derive(Clone, Debug)]
pub struct ThinkLoopDetector {
    ring: VecDeque<u32>,
    h20: VecDeque<f32>,
    chosen_lp: VecDeque<f32>,
    top1_p: VecDeque<f32>,
    top1_gap: VecDeque<f32>,
    peak_h20: f32,
    reasoning_tokens: usize,
    triggered: bool,
    policy: DeterministicNgramLoopPolicy,
    micro_policy: super::super::loop_policy::LearnedMicroLoopPolicy,
    micro_consec_hits: usize,
    last_trigger_source: Option<&'static str>,
    last_micro_prob: f32,
    peak_micro_prob: f32,
    phase1_nov8_2k: Option<f32>,
    phase1_h20_2k: Option<f32>,
    phase1_nov8_4k: Option<f32>,
    phase1_h20_4k: Option<f32>,
    wait_governor: Option<super::super::loop_policy::WaitForkGovernor>,
}

impl Default for ThinkLoopDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl ThinkLoopDetector {
    pub fn new() -> Self {
        Self::for_profile(super::super::loop_policy::LoopBreakerProfile::default())
    }

    pub fn for_profile(profile: super::super::loop_policy::LoopBreakerProfile) -> Self {
        Self::with_policies(
            DeterministicNgramLoopPolicy::default(),
            super::super::loop_policy::LearnedMicroLoopPolicy::for_profile(profile),
        )
    }

    pub fn with_policy(policy: DeterministicNgramLoopPolicy) -> Self {
        Self::with_policies(
            policy,
            super::super::loop_policy::LearnedMicroLoopPolicy::default(),
        )
    }

    pub fn with_policies(
        policy: DeterministicNgramLoopPolicy,
        micro_policy: super::super::loop_policy::LearnedMicroLoopPolicy,
    ) -> Self {
        let cap = policy
            .window
            .max(super::super::loop_policy::LOOP_MICRO_WINDOW)
            .max(1);
        Self {
            ring: VecDeque::with_capacity(cap),
            h20: VecDeque::with_capacity(super::super::loop_policy::LOOP_MICRO_WINDOW),
            chosen_lp: VecDeque::with_capacity(super::super::loop_policy::LOOP_MICRO_WINDOW),
            top1_p: VecDeque::with_capacity(super::super::loop_policy::LOOP_MICRO_WINDOW),
            top1_gap: VecDeque::with_capacity(super::super::loop_policy::LOOP_MICRO_WINDOW),
            peak_h20: 0.0,
            reasoning_tokens: 0,
            triggered: false,
            policy,
            micro_policy,
            micro_consec_hits: 0,
            last_trigger_source: None,
            last_micro_prob: 0.0,
            peak_micro_prob: 0.0,
            phase1_nov8_2k: None,
            phase1_h20_2k: None,
            phase1_nov8_4k: None,
            phase1_h20_4k: None,
            wait_governor: None,
        }
    }

    pub fn attach_wait_governor(&mut self, governor: super::super::loop_policy::WaitForkGovernor) {
        self.wait_governor = Some(governor);
    }

    pub fn has_wait_governor(&self) -> bool {
        self.wait_governor
            .as_ref()
            .is_some_and(|g| g.config().enabled)
    }

    pub fn wait_governor(&self) -> Option<&super::super::loop_policy::WaitForkGovernor> {
        self.wait_governor.as_ref()
    }

    pub fn wait_governor_mut(&mut self) -> Option<&mut super::super::loop_policy::WaitForkGovernor> {
        self.wait_governor.as_mut()
    }

    pub fn evaluate_wait_fork(
        &mut self,
        chosen_token: u32,
        logprobs: Option<&crate::execution::TokenLogprobs>,
        in_think: bool,
        temperature: f32,
        seed: u64,
    ) -> super::super::loop_policy::WaitForkDecision {
        let t = self.reasoning_tokens;
        match self.wait_governor.as_mut() {
            Some(gov) => gov.evaluate_top_logprobs(chosen_token, logprobs, in_think, t, temperature, seed),
            None => super::super::loop_policy::WaitForkDecision::Pass,
        }
    }

    pub fn record_wait_governor_token(&mut self, token: u32, frontend: &crate::frontend::Frontend) {
        if let Some(gov) = self.wait_governor.as_mut() {
            gov.record_emitted_token_with_frontend(token, frontend);
        }
    }

    /// Records one token emitted strictly while `reasoning_open()` is true.
    /// Returns `true` on the single step where a severe loop is first detected.
    pub fn push_reasoning_token(&mut self, token: u32) -> bool {
        self.push_reasoning_token_with_telemetry(token, None)
    }

    /// Records one reasoning token along with optional summary $H_{top20}$ entropy telemetry
    /// (preserves backward compatibility with callers without full 4-tuple step stats).
    pub fn push_reasoning_token_with_entropy(
        &mut self,
        token: u32,
        rolling_entropy: Option<f32>,
        peak_entropy: Option<f32>,
    ) -> bool {
        if self.triggered {
            return false;
        }
        let ring_cap = self
            .policy
            .window
            .max(super::super::loop_policy::LOOP_MICRO_WINDOW)
            .max(1);
        if self.ring.len() == ring_cap {
            self.ring.pop_front();
        }
        self.ring.push_back(token);
        self.reasoning_tokens += 1;
        let slice = self.ring.make_contiguous();
        let det_start = slice.len().saturating_sub(self.policy.window);
        let ctx = LoopPolicyContext {
            window: &slice[det_start..],
            reasoning_tokens: self.reasoning_tokens,
            rolling_entropy,
            peak_entropy,
        };
        if self.policy.should_break(&ctx) {
            self.triggered = true;
            self.last_trigger_source = Some("deterministic_ngram");
            return true;
        }
        false
    }

    /// Records one reasoning token together with optional per-step logprob stats
    /// `(h20, chosen_lp, top1_p, top1_gap)` from `compute_logprob_step_stats`, evaluating both
    /// the deterministic `24×6` verbatim safety net and the embedded `LearnedMicroLoopPolicy`.
    pub fn push_reasoning_token_with_telemetry(
        &mut self,
        token: u32,
        stats: Option<(f32, f32, f32, f32)>,
    ) -> bool {
        self.observe_reasoning_token_with_telemetry(token, stats, true)
            .0
    }

    /// Records one reasoning token with optional per-step logprob stats and returns
    /// `(triggered_now, evaluated_micro_mlp)`. When `allow_trigger == false` (observe-only
    /// sensor mode with `loop_breaker_mode == "off"`), `p_loop`, `peak_p_loop`, and
    /// `consec_hits` still update every `128` reasoning tokens without triggering a break.
    pub fn observe_reasoning_token_with_telemetry(
        &mut self,
        token: u32,
        stats: Option<(f32, f32, f32, f32)>,
        allow_trigger: bool,
    ) -> (bool, bool) {
        if self.triggered {
            return (false, false);
        }
        let ring_cap = self
            .policy
            .window
            .max(super::super::loop_policy::LOOP_MICRO_WINDOW)
            .max(1);
        if self.ring.len() == ring_cap {
            self.ring.pop_front();
        }
        self.ring.push_back(token);

        let micro_cap = super::super::loop_policy::LOOP_MICRO_WINDOW;
        if let Some((h, clp, t1p, gap)) = stats {
            if self.h20.len() == micro_cap {
                self.h20.pop_front();
                self.chosen_lp.pop_front();
                self.top1_p.pop_front();
                self.top1_gap.pop_front();
            }
            self.h20.push_back(h);
            self.chosen_lp.push_back(clp);
            self.top1_p.push_back(t1p);
            self.top1_gap.push_back(gap);
            if h.is_finite() && h > self.peak_h20 {
                self.peak_h20 = h;
            }
        }
        self.reasoning_tokens += 1;

        let ring_slice = self.ring.make_contiguous();
        if self.reasoning_tokens == PHASE1_CHECKPOINT_2K
            || self.reasoning_tokens == PHASE1_CHECKPOINT_4K
        {
            let tok_start = ring_slice.len().saturating_sub(micro_cap);
            let h20_slice = self.h20.make_contiguous();
            let (nov8, h20_mean) = super::super::loop_policy::compute_phase1_nov8_and_h20(
                &ring_slice[tok_start..],
                h20_slice,
            );
            if self.reasoning_tokens == PHASE1_CHECKPOINT_2K {
                self.phase1_nov8_2k = Some(nov8);
                self.phase1_h20_2k = h20_mean;
            } else {
                self.phase1_nov8_4k = Some(nov8);
                self.phase1_h20_4k = h20_mean;
            }
        }
        if allow_trigger {
            let det_start = ring_slice.len().saturating_sub(self.policy.window);
            let ctx = LoopPolicyContext {
                window: &ring_slice[det_start..],
                reasoning_tokens: self.reasoning_tokens,
                rolling_entropy: None,
                peak_entropy: (self.peak_h20 > 0.0).then_some(self.peak_h20),
            };
            if self.policy.should_break(&ctx) {
                self.triggered = true;
                self.last_trigger_source = Some("deterministic_ngram");
                return (true, false);
            }
        }

        if stats.is_some()
            && self.micro_policy.should_evaluate(self.reasoning_tokens)
            && self.h20.len() == ring_slice.len().min(micro_cap)
        {
            let tok_start = ring_slice.len().saturating_sub(micro_cap);
            let h20_slice = self.h20.make_contiguous();
            let clp_slice = self.chosen_lp.make_contiguous();
            let t1p_slice = self.top1_p.make_contiguous();
            let gap_slice = self.top1_gap.make_contiguous();
            let (prob, is_hit) = self.micro_policy.evaluate_window(
                &ring_slice[tok_start..],
                h20_slice,
                clp_slice,
                t1p_slice,
                gap_slice,
                self.reasoning_tokens,
                self.peak_h20,
            );
            self.last_micro_prob = prob;
            if prob.is_finite() && prob > self.peak_micro_prob {
                self.peak_micro_prob = prob;
            }
            if is_hit {
                self.micro_consec_hits += 1;
                if allow_trigger && self.micro_consec_hits >= self.micro_policy.consec_k.max(1) {
                    self.triggered = true;
                    self.last_trigger_source = Some("learned_micro_mlp");
                    return (true, true);
                }
            } else {
                self.micro_consec_hits = 0;
            }
            return (false, true);
        }
        (false, false)
    }

    pub fn triggered(&self) -> bool {
        self.triggered
    }

    pub fn reasoning_tokens(&self) -> usize {
        self.reasoning_tokens
    }

    pub fn window_len(&self) -> usize {
        self.ring.len().min(self.policy.window)
    }

    pub fn telemetry_window_len(&self) -> usize {
        self.ring.len()
    }

    pub fn micro_consec_hits(&self) -> usize {
        self.micro_consec_hits
    }

    pub fn last_trigger_source(&self) -> Option<&'static str> {
        self.last_trigger_source
    }

    pub fn last_micro_prob(&self) -> f32 {
        self.last_micro_prob
    }

    pub fn peak_micro_prob(&self) -> f32 {
        self.peak_micro_prob
    }

    pub fn profile(&self) -> super::super::loop_policy::LoopBreakerProfile {
        self.micro_policy.profile
    }

    pub fn telemetry_snapshot(
        &self,
        mode: super::super::inference::LoopBreakerMode,
    ) -> LoopTelemetrySnapshot {
        LoopTelemetrySnapshot {
            p_loop: self.last_micro_prob,
            peak_p_loop: self.peak_micro_prob,
            consec_hits: self.micro_consec_hits,
            triggered: self.triggered,
            source: self.last_trigger_source.map(str::to_owned),
            mode: mode.as_str().to_owned(),
            profile: self.micro_policy.profile.as_str().to_owned(),
            reasoning_tokens: self.reasoning_tokens,
            phase1_nov8_2k: self.phase1_nov8_2k,
            phase1_h20_2k: self.phase1_h20_2k,
            phase1_nov8_4k: self.phase1_nov8_4k,
            phase1_h20_4k: self.phase1_h20_4k,
            wait_governor_applied: self.wait_governor.as_ref().map_or(0, |g| g.applied()),
            wait_governor_spared_high_conf: self
                .wait_governor
                .as_ref()
                .map_or(0, |g| g.spared_high_conf()),
        }
    }
}

/// Computes per-step truncated Shannon entropy `H_top20 = -sum(p_i * ln(p_i))` in nats
/// from a token's top-20 natural log-probabilities.
pub fn truncated_shannon_entropy_top20(logprobs: &crate::execution::TokenLogprobs) -> f32 {
    let mut h = 0.0f64;
    for &(_, lp) in logprobs.top.iter().take(20) {
        if !lp.is_finite() {
            continue;
        }
        let lp = f64::from(lp).min(0.0);
        let p = lp.exp();
        if p > 0.0 {
            h -= p * lp;
        }
    }
    if h.is_finite() && h > 0.0 {
        h as f32
    } else {
        0.0
    }
}

/// Per-request peak and rolling-window logit entropy (`H_top20`) telemetry.
#[derive(Clone, Debug)]
pub struct EntropyTracker {
    window: VecDeque<f32>,
    window_cap: usize,
    window_sum: f64,
    pub last: Option<f32>,
    pub peak: f32,
    pub samples: u64,
}

impl Default for EntropyTracker {
    fn default() -> Self {
        Self::new(32)
    }
}

impl EntropyTracker {
    pub fn new(window_cap: usize) -> Self {
        let cap = window_cap.max(1);
        Self {
            window: VecDeque::with_capacity(cap),
            window_cap: cap,
            window_sum: 0.0,
            last: None,
            peak: 0.0,
            samples: 0,
        }
    }

    pub fn observe(&mut self, entropy: f32) {
        if !entropy.is_finite() {
            return;
        }
        let entropy = entropy.max(0.0);
        if self.window.len() == self.window_cap
            && let Some(evicted) = self.window.pop_front()
        {
            self.window_sum = (self.window_sum - f64::from(evicted)).max(0.0);
        }
        self.window.push_back(entropy);
        self.window_sum += f64::from(entropy);
        self.last = Some(entropy);
        if entropy > self.peak {
            self.peak = entropy;
        }
        self.samples += 1;
    }

    pub fn rolling_mean(&self) -> f32 {
        if self.window.is_empty() {
            0.0
        } else {
            (self.window_sum / self.window.len() as f64) as f32
        }
    }
}

/// Result of splicing a new golden prefix in front of a live sequence's generated suffix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RebasedTokens {
    pub tokens: Vec<u32>,
    pub new_prompt_len: usize,
    pub preserved_suffix_len: usize,
}

/// Swaps `live_tokens[..old_prefix_len]` for `golden_prefix_tokens` while keeping
/// the generated suffix `live_tokens[old_prefix_len..]` intact.
pub fn splice_rebased_prefix_tokens(
    live_tokens: &[u32],
    old_prefix_len: usize,
    golden_prefix_tokens: &[u32],
    max_sequence_tokens: usize,
) -> Result<RebasedTokens> {
    if golden_prefix_tokens.is_empty() {
        return Err("golden prefix tokens must be nonempty".into());
    }
    if old_prefix_len > live_tokens.len() {
        return Err(format!(
            "old prefix length {old_prefix_len} exceeds live token count {}",
            live_tokens.len()
        )
        .into());
    }
    let suffix = &live_tokens[old_prefix_len..];
    let total = golden_prefix_tokens
        .len()
        .checked_add(suffix.len())
        .ok_or("rebased sequence length overflow")?;
    if total > max_sequence_tokens {
        return Err(Error::admission(
            AdmissionError::Context,
            "rebased sequence exceeds model context",
        ));
    }
    let mut tokens = Vec::with_capacity(total);
    tokens.extend_from_slice(golden_prefix_tokens);
    tokens.extend_from_slice(suffix);
    Ok(RebasedTokens {
        tokens,
        new_prompt_len: golden_prefix_tokens.len(),
        preserved_suffix_len: suffix.len(),
    })
}

/// Recomputes sorted message boundaries after swapping `[0..old_prefix_len)` for a new
/// prefix of length `new_prefix_len`.
pub fn rebase_message_boundaries(
    old_boundaries: &[usize],
    old_prefix_len: usize,
    new_prefix_len: usize,
    golden_boundaries: Option<&[usize]>,
) -> Vec<usize> {
    let mut out = Vec::new();
    if let Some(golden) = golden_boundaries {
        out.extend(
            golden
                .iter()
                .copied()
                .filter(|&b| b > 0 && b <= new_prefix_len),
        );
    }
    for &b in old_boundaries {
        if b > old_prefix_len {
            let shifted = (b - old_prefix_len).saturating_add(new_prefix_len);
            out.push(shifted);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Result of truncating a live sequence back to an earlier `<think>` token offset
/// and appending a `[RULED_OUT: ...]` marker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RewoundTokens {
    pub tokens: Vec<u32>,
    pub truncated_to: usize,
    pub discarded_tokens: usize,
    pub appended_tokens: usize,
}

/// Formats a canonical dead-branch marker injected on `<think>` rewind.
pub fn format_ruled_out_marker(summary: &str) -> String {
    let trimmed = summary.trim();
    if trimmed.is_empty() {
        "\n[RULED_OUT: dead branch pruned]\n".to_owned()
    } else {
        format!("\n[RULED_OUT: {trimmed}]\n")
    }
}

/// Truncates `live_tokens` to `rewind_offset` (within `prompt_tokens..=live_tokens.len()`)
/// and appends `ruled_out_tokens`, validating the result fits within `max_sequence_tokens`.
pub fn splice_rewind_dead_branch_tokens(
    live_tokens: &[u32],
    prompt_tokens: usize,
    rewind_offset: usize,
    ruled_out_tokens: &[u32],
    max_sequence_tokens: usize,
) -> Result<RewoundTokens> {
    if prompt_tokens > live_tokens.len() {
        return Err("prompt token count exceeds live token history".into());
    }
    if rewind_offset < prompt_tokens {
        return Err(format!(
            "dead-branch rewind offset {rewind_offset} precedes prompt boundary {prompt_tokens}"
        )
        .into());
    }
    if rewind_offset > live_tokens.len() {
        return Err(format!(
            "dead-branch rewind offset {rewind_offset} exceeds live token count {}",
            live_tokens.len()
        )
        .into());
    }
    let total = rewind_offset
        .checked_add(ruled_out_tokens.len())
        .ok_or("rewound sequence length overflow")?;
    if total > max_sequence_tokens {
        return Err(Error::admission(
            AdmissionError::Context,
            "rewound sequence exceeds model context",
        ));
    }
    let mut tokens = Vec::with_capacity(total);
    tokens.extend_from_slice(&live_tokens[..rewind_offset]);
    tokens.extend_from_slice(ruled_out_tokens);
    Ok(RewoundTokens {
        tokens,
        truncated_to: rewind_offset,
        discarded_tokens: live_tokens.len() - rewind_offset,
        appended_tokens: ruled_out_tokens.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_ngram_loop_detector_zero_fp_and_immediate_catch() {
        let clean: Vec<u32> = (1000..2200).collect();
        assert!(!has_token_ngram_loop(
            &clean,
            LOOP_BREAKER_NGRAM,
            LOOP_BREAKER_MIN_REPS,
            LOOP_BREAKER_WINDOW,
        ));
        let mut clean_detector = ThinkLoopDetector::new();
        for &tok in &clean {
            assert!(!clean_detector.push_reasoning_token(tok));
        }
        assert!(!clean_detector.triggered());
        assert_eq!(clean_detector.window_len(), LOOP_BREAKER_WINDOW);

        let spaces = vec![42u32; 100];
        assert!(!has_token_ngram_loop(
            &spaces,
            LOOP_BREAKER_NGRAM,
            LOOP_BREAKER_MIN_REPS,
            LOOP_BREAKER_WINDOW,
        ));

        let phrase: Vec<u32> = (10..34).collect();
        let five_reps: Vec<u32> = phrase.iter().copied().cycle().take(24 * 5).collect();
        assert!(!has_token_ngram_loop(
            &five_reps,
            LOOP_BREAKER_NGRAM,
            LOOP_BREAKER_MIN_REPS,
            LOOP_BREAKER_WINDOW,
        ));

        let six_reps: Vec<u32> = phrase.iter().copied().cycle().take(24 * 6).collect();
        assert!(has_token_ngram_loop(
            &six_reps,
            LOOP_BREAKER_NGRAM,
            LOOP_BREAKER_MIN_REPS,
            LOOP_BREAKER_WINDOW,
        ));

        // Detector enforces tok >= 24576, check stride 16, and max 1 trigger per request.
        assert_eq!(LOOP_BREAKER_MIN_TOKENS, 24_576);
        let mut detector = ThinkLoopDetector::new();
        let mut triggers = Vec::new();
        for step in 1..=(LOOP_BREAKER_MIN_TOKENS + 64) {
            let tok = phrase[(step - 1) % phrase.len()];
            if detector.push_reasoning_token(tok) {
                triggers.push(step);
            }
        }
        assert_eq!(triggers, vec![LOOP_BREAKER_MIN_TOKENS]);
        assert!(detector.triggered());
    }

    #[test]
    fn truncated_shannon_entropy_top20_and_tracker() {
        use crate::execution::TokenLogprobs;

        let det = TokenLogprobs {
            token: 1,
            logprob: 0.0,
            top: vec![(1, 0.0)],
        };
        assert!(truncated_shannon_entropy_top20(&det).abs() < 1e-6);

        let ln2 = std::f32::consts::LN_2;
        let binary = TokenLogprobs {
            token: 1,
            logprob: -ln2,
            top: vec![(1, -ln2), (2, -ln2)],
        };
        assert!((truncated_shannon_entropy_top20(&binary) - ln2).abs() < 1e-5);

        let lp20 = -(20.0f32).ln();
        let mut top21: Vec<(u32, f32)> = (0..20).map(|i| (i, lp20)).collect();
        top21.push((99, -0.5));
        let uniform20 = TokenLogprobs {
            token: 0,
            logprob: lp20,
            top: top21,
        };
        assert!((truncated_shannon_entropy_top20(&uniform20) - (20.0f32).ln()).abs() < 1e-4);

        let mut tracker = EntropyTracker::new(2);
        tracker.observe(0.5);
        tracker.observe(2.0);
        tracker.observe(1.0);
        assert_eq!(tracker.samples, 3);
        assert_eq!(tracker.last, Some(1.0));
        assert!((tracker.peak - 2.0).abs() < 1e-6);
        assert!((tracker.rolling_mean() - 1.5).abs() < 1e-6);
    }

    #[test]
    fn rebase_and_rewind_token_splicing_and_boundaries() {
        let live = vec![1, 2, 3, 4, 100, 101, 102];
        let rebased = splice_rebased_prefix_tokens(&live, 4, &[90, 91], 64).unwrap();
        assert_eq!(rebased.tokens, vec![90, 91, 100, 101, 102]);
        assert_eq!(rebased.new_prompt_len, 2);
        assert_eq!(rebased.preserved_suffix_len, 3);

        let rebased_grow =
            splice_rebased_prefix_tokens(&live, 4, &[80, 81, 82, 83, 84], 64).unwrap();
        assert_eq!(rebased_grow.tokens, vec![80, 81, 82, 83, 84, 100, 101, 102]);
        let boundaries = rebase_message_boundaries(&[2, 4, 6], 4, 5, Some(&[3, 5]));
        assert_eq!(boundaries, vec![3, 5, 7]);

        assert!(splice_rebased_prefix_tokens(&live, 4, &[], 64).is_err());
        assert!(splice_rebased_prefix_tokens(&live, 8, &[90], 64).is_err());
        assert!(splice_rebased_prefix_tokens(&live, 4, &[90, 91], 4).is_err());

        let rewound = splice_rewind_dead_branch_tokens(&live, 4, 5, &[500, 501], 64).unwrap();
        assert_eq!(rewound.tokens, vec![1, 2, 3, 4, 100, 500, 501]);
        assert_eq!(rewound.truncated_to, 5);
        assert_eq!(rewound.discarded_tokens, 2);
        assert_eq!(rewound.appended_tokens, 2);
        assert_eq!(
            format_ruled_out_marker("wrong hypothesis"),
            "\n[RULED_OUT: wrong hypothesis]\n"
        );

        assert!(splice_rewind_dead_branch_tokens(&live, 4, 3, &[500], 64).is_err());
        assert!(splice_rewind_dead_branch_tokens(&live, 4, 8, &[500], 64).is_err());
        assert!(splice_rewind_dead_branch_tokens(&live, 4, 5, &[500, 501], 6).is_err());
    }
}
