/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! 5.25 KB (`1,345`-param) 100% tokenizer-agnostic learned `<think>` loop-detector micro-MLP
//! (`24 -> 32 (ReLU) -> 16 (ReLU) -> 1 (sigmoid)`), wired behind Helios's `ReasoningLoopPolicy`
//! seam alongside the hardened deterministic `24×6` verbatim safety net.
//!
//! Trained strictly on `196` eval-disjoint multi-repo trajectories (`54` tasks across `django`,
//! `sympy`, `requests`):
//! - 54-fold LOTO: `0/109 (0.00%)` Pass FP, `13/16` cutoffs caught, `207,816` wasted tokens saved.
//! - Zero-shot held-out `eval12` (`32` runs): `0/20 (0.00%)` Pass FP, `2/2 (100%)` cutoffs caught.

use std::collections::{HashMap, HashSet};

use crate::execution::TokenLogprobs;

/// Trailing token/telemetry ring capacity required by the 24-dim feature extractor.
pub const LOOP_MICRO_WINDOW: usize = 2048;
/// Default minimum reasoning tokens before evaluating the learned micro-MLP.
pub const LOOP_MICRO_MIN_FIRE_T: usize = 12_288;
/// Default evaluation cadence (in reasoning tokens) once `LOOP_MICRO_MIN_FIRE_T` is reached.
pub const LOOP_MICRO_EVAL_STRIDE: usize = 128;
/// Default sigmoid probability threshold for a positive micro-MLP hit.
pub const LOOP_MICRO_THRESHOLD: f32 = 0.90;
/// Default consecutive positive hits required before firing (`12 * 128 = 1,536` reasoning tokens).
pub const LOOP_MICRO_CONSEC_K: usize = 12;

/// Number of input features consumed by the micro-MLP.
pub const LOOP_MICRO_FEATURE_DIM: usize = 24;

const NGRAM_HASH_MULT: u64 = 0x9E37_79B9_7F4A_7C15;
const NGRAM_HASH_ADD: u64 = 0x517C_C1B7_2722_0A95;

/// Computes `(h20, chosen_lp, top1_p, top1_gap)` from a single Helios [`TokenLogprobs`] record
/// with bit-exact parity to `harvest_think_entropy_traces.py::compute_h_top20_and_stats`.
pub fn compute_logprob_step_stats(value: &TokenLogprobs) -> (f32, f32, f32, f32) {
    let chosen_lp = if value.logprob.is_finite() {
        value.logprob
    } else {
        0.0
    };
    let mut h = 0.0f64;
    let mut top_lps = [0.0f64; 20];
    let mut n_top = 0usize;
    for &(_, lp) in value.top.iter().take(20) {
        if !lp.is_finite() {
            continue;
        }
        let lp_clamped = f64::from(lp).min(0.0);
        top_lps[n_top] = lp_clamped;
        n_top += 1;
        let p = lp_clamped.exp();
        if p > 0.0 {
            h -= p * lp_clamped;
        }
    }
    if !(h.is_finite() && h > 0.0) {
        h = 0.0;
    }
    let (top1_p, top1_gap) = if n_top > 0 {
        let mut max1 = f64::NEG_INFINITY;
        let mut max2 = f64::NEG_INFINITY;
        for &lp in &top_lps[..n_top] {
            if lp >= max1 {
                max2 = max1;
                max1 = lp;
            } else if lp > max2 {
                max2 = lp;
            }
        }
        let gap = if n_top >= 2 { max1 - max2 } else { 10.0 };
        (max1.exp(), gap)
    } else {
        let p = if chosen_lp.is_finite() {
            f64::from(chosen_lp).min(0.0).exp()
        } else {
            0.0
        };
        (p, 0.0)
    };
    (h as f32, chosen_lp, top1_p as f32, top1_gap as f32)
}

/// Deterministic 64-bit wrapping polynomial n-gram hash matching Python `_pack_ngrams` bit-for-bit.
pub fn pack_ngrams(arr: &[u32], n: usize) -> Vec<u64> {
    if n == 0 || arr.len() < n {
        return Vec::new();
    }
    let count = arr.len() - n + 1;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let mut h = 0u64;
        for k in 0..n {
            h = h.wrapping_mul(NGRAM_HASH_MULT)
                ^ u64::from(arr[i + k]).wrapping_add(NGRAM_HASH_ADD);
        }
        out.push(h);
    }
    out
}

/// Greedy non-overlapping repetition counter matching Python `_max_nonoverlap_reps` bit-for-bit.
pub fn max_nonoverlap_reps(hashes: &[u64], n: usize) -> usize {
    if n == 0 || hashes.len() < n {
        return 0;
    }
    let mut seen: HashMap<u64, (usize, usize)> = HashMap::with_capacity(hashes.len());
    let mut best = 1usize;
    for (idx, &hv) in hashes.iter().enumerate() {
        match seen.get_mut(&hv) {
            None => {
                seen.insert(hv, (1, idx + n));
            }
            Some(entry) => {
                if idx >= entry.1 {
                    entry.0 += 1;
                    entry.1 = idx + n;
                    if entry.0 > best {
                        best = entry.0;
                    }
                }
            }
        }
    }
    best
}

fn jaccard_u32(a: &HashSet<u32>, b: &HashSet<u32>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 0.0;
    }
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let inter = small.iter().filter(|x| large.contains(x)).count();
    let union = a.len() + b.len() - inter;
    if union > 0 {
        inter as f64 / union as f64
    } else {
        0.0
    }
}

fn jaccard_u64(a: &HashSet<u64>, b: &HashSet<u64>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 0.0;
    }
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let inter = small.iter().filter(|x| large.contains(x)).count();
    let union = a.len() + b.len() - inter;
    if union > 0 {
        inter as f64 / union as f64
    } else {
        0.0
    }
}

fn tail_slice<T>(slice: &[T], max_len: usize) -> &[T] {
    let start = slice.len().saturating_sub(max_len);
    &slice[start..]
}

fn mean_f64(slice: &[f32]) -> f64 {
    if slice.is_empty() {
        return 0.0;
    }
    let sum: f64 = slice.iter().map(|&v| f64::from(v)).sum();
    sum / slice.len() as f64
}

fn pop_std_f64(slice: &[f32], mean: f64) -> f64 {
    if slice.is_empty() {
        return 0.0;
    }
    let var: f64 = slice
        .iter()
        .map(|&v| {
            let d = f64::from(v) - mean;
            d * d
        })
        .sum::<f64>()
        / slice.len() as f64;
    var.max(0.0).sqrt()
}

/// Extracts the exact 24-dim tokenizer-agnostic feature vector matching
/// `analyze_and_train_loop_detector.py::extract_features_at` bit-for-bit.
pub fn extract_loop_features(
    toks: &[u32],
    h20: &[f32],
    chosen_lp: &[f32],
    top1_p: &[f32],
    top1_gap: &[f32],
    reasoning_tokens: usize,
    peak_h20: f32,
) -> [f32; LOOP_MICRO_FEATURE_DIM] {
    let tok = tail_slice(toks, LOOP_MICRO_WINDOW);
    let h = tail_slice(h20, LOOP_MICRO_WINDOW);
    let clp = tail_slice(chosen_lp, LOOP_MICRO_WINDOW);
    let t1p = tail_slice(top1_p, LOOP_MICRO_WINDOW);
    let gap = tail_slice(top1_gap, LOOP_MICRO_WINDOW);
    let w = tok.len();

    // A. Scale
    let log2_t = ((reasoning_tokens.max(1024) as f64) / 1024.0).log2();
    let frac_64k = (reasoning_tokens as f64) / 65_536.0;

    // B. Multi-scale novelty & non-overlapping repetition
    let tok512 = tail_slice(tok, 512);
    let tok1024 = tail_slice(tok, 1024);

    let uniq1_512 = {
        let set: HashSet<u32> = tok512.iter().copied().collect();
        set.len() as f64 / tok512.len().max(1) as f64
    };
    let uniq1_2048 = {
        let set: HashSet<u32> = tok.iter().copied().collect();
        set.len() as f64 / w.max(1) as f64
    };

    let h4_1024 = pack_ngrams(tok1024, 4);
    let uniq4_1024 = {
        let set: HashSet<u64> = h4_1024.iter().copied().collect();
        set.len() as f64 / h4_1024.len().max(1) as f64
    };

    let h8_2048 = pack_ngrams(tok, 8);
    let uniq8_2048 = {
        let set: HashSet<u64> = h8_2048.iter().copied().collect();
        set.len() as f64 / h8_2048.len().max(1) as f64
    };

    let h8_1024 = pack_ngrams(tok1024, 8);
    let max_rep8_1024 = (max_nonoverlap_reps(&h8_1024, 8) as f64).ln_1p();

    let h16_2048 = pack_ngrams(tok, 16);
    let max_rep16_2048 = (max_nonoverlap_reps(&h16_2048, 16) as f64).ln_1p();

    let h24_2048 = pack_ngrams(tok, 24);
    let max_rep24_2048 = (max_nonoverlap_reps(&h24_2048, 24) as f64).ln_1p();

    // C. 256-token block paraphrase orbit & novelty rate (sliced from the right)
    let n_blocks = w / 256;
    let (jacc1_adj, jacc1_max_past, jacc4_adj, jacc4_max_past, new_tok_rate_256) = if n_blocks >= 2
    {
        let mut blocks: Vec<&[u32]> = Vec::with_capacity(n_blocks);
        let mut s1: Vec<HashSet<u32>> = Vec::with_capacity(n_blocks);
        let mut s4: Vec<HashSet<u64>> = Vec::with_capacity(n_blocks);
        for i in 0..n_blocks {
            let start = w - (n_blocks - i) * 256;
            let end = w - (n_blocks - 1 - i) * 256;
            let b = &tok[start..end];
            blocks.push(b);
            s1.push(b.iter().copied().collect());
            s4.push(pack_ngrams(b, 4).into_iter().collect());
        }
        let last = n_blocks - 1;
        let j1_adj = jaccard_u32(&s1[last], &s1[last - 1]);
        let mut j1_max = 0.0f64;
        let j4_adj = jaccard_u64(&s4[last], &s4[last - 1]);
        let mut j4_max = 0.0f64;
        let mut prev_union: HashSet<u32> = HashSet::new();
        for i in 0..last {
            j1_max = j1_max.max(jaccard_u32(&s1[last], &s1[i]));
            j4_max = j4_max.max(jaccard_u64(&s4[last], &s4[i]));
            prev_union.extend(s1[i].iter().copied());
        }
        let new_count = blocks[last]
            .iter()
            .filter(|x| !prev_union.contains(x))
            .count();
        (j1_adj, j1_max, j4_adj, j4_max, new_count as f64 / 256.0)
    } else {
        (0.0, 0.0, 0.0, 0.0, 1.0)
    };

    // D. Live H_top20 & confidence dynamics
    let h64 = tail_slice(h, 64);
    let h256 = tail_slice(h, 256);
    let h1024 = tail_slice(h, 1024);

    let h20_mean_64 = mean_f64(h64);
    let h20_mean_256 = mean_f64(h256);
    let h20_mean_1024 = mean_f64(h1024);
    let h20_std_256 = pop_std_f64(h256, h20_mean_256);
    let h20_slope = h20_mean_256 - h20_mean_1024;
    let h20_rel_peak = h20_mean_256 / f64::from(peak_h20).max(0.1);
    let h20_high_frac_256 = if h256.is_empty() {
        0.0
    } else {
        h256.iter().filter(|&&v| f64::from(v) > 1.0).count() as f64 / h256.len() as f64
    };
    let clp_mean_256 = mean_f64(tail_slice(clp, 256));
    let top1p_mean_256 = mean_f64(tail_slice(t1p, 256));
    let gap256 = tail_slice(gap, 256);
    let gap_mean_256 = if gap256.is_empty() {
        0.0
    } else {
        gap256
            .iter()
            .map(|&v| f64::from(v).clamp(0.0, 10.0))
            .sum::<f64>()
            / gap256.len() as f64
    };

    [
        log2_t as f32,
        frac_64k as f32,
        uniq1_512 as f32,
        uniq1_2048 as f32,
        uniq4_1024 as f32,
        uniq8_2048 as f32,
        max_rep8_1024 as f32,
        max_rep16_2048 as f32,
        max_rep24_2048 as f32,
        jacc1_adj as f32,
        jacc1_max_past as f32,
        jacc4_adj as f32,
        jacc4_max_past as f32,
        new_tok_rate_256 as f32,
        h20_mean_64 as f32,
        h20_mean_256 as f32,
        h20_mean_1024 as f32,
        h20_std_256 as f32,
        h20_slope as f32,
        h20_rel_peak as f32,
        h20_high_frac_256 as f32,
        clp_mean_256 as f32,
        top1p_mean_256 as f32,
        gap_mean_256 as f32,
    ]
}

/// Evaluates the embedded 5.25 KB (`24 -> 32 -> 16 -> 1`) micro-MLP on stack arrays
/// with zero heap allocations, returning `sigmoid(logit) in [0.0, 1.0]`.
pub fn score_loop_micro_mlp(features: &[f32; LOOP_MICRO_FEATURE_DIM]) -> f32 {
    let mut x = [0.0f32; 24];
    for j in 0..24 {
        x[j] = (features[j] - MLP_MU[j]) / MLP_SD[j];
    }

    let mut h1 = [0.0f32; 32];
    for i in 0..32 {
        let mut acc = MLP_B1[i];
        let row = &MLP_W1[i];
        for j in 0..24 {
            acc += row[j] * x[j];
        }
        h1[i] = acc.max(0.0);
    }

    let mut h2 = [0.0f32; 16];
    for i in 0..16 {
        let mut acc = MLP_B2[i];
        let row = &MLP_W2[i];
        for j in 0..32 {
            acc += row[j] * h1[j];
        }
        h2[i] = acc.max(0.0);
    }

    let mut logit = MLP_B3;
    for j in 0..16 {
        logit += MLP_W3[j] * h2[j];
    }

    if logit >= 0.0 {
        1.0 / (1.0 + (-logit).exp())
    } else {
        let e = logit.exp();
        e / (1.0 + e)
    }
}

/// Configuration for the embedded 5.25 KB tokenizer-agnostic loop-detector micro-MLP.
#[derive(Clone, Copy, Debug)]
pub struct LearnedMicroLoopPolicy {
    pub threshold: f32,
    pub min_fire_t: usize,
    pub eval_stride: usize,
    pub consec_k: usize,
}

impl Default for LearnedMicroLoopPolicy {
    fn default() -> Self {
        Self {
            threshold: LOOP_MICRO_THRESHOLD,
            min_fire_t: LOOP_MICRO_MIN_FIRE_T,
            eval_stride: LOOP_MICRO_EVAL_STRIDE,
            consec_k: LOOP_MICRO_CONSEC_K,
        }
    }
}

impl LearnedMicroLoopPolicy {
    /// Returns `true` when `reasoning_tokens` sits on a scheduled evaluation boundary.
    pub fn should_evaluate(&self, reasoning_tokens: usize) -> bool {
        self.eval_stride > 0
            && reasoning_tokens >= self.min_fire_t
            && reasoning_tokens.is_multiple_of(self.eval_stride)
    }

    /// Computes `(prob, is_hit)` for the current trailing 2048-token telemetry window.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_window(
        &self,
        toks: &[u32],
        h20: &[f32],
        chosen_lp: &[f32],
        top1_p: &[f32],
        top1_gap: &[f32],
        reasoning_tokens: usize,
        peak_h20: f32,
    ) -> (f32, bool) {
        let features = extract_loop_features(
            toks,
            h20,
            chosen_lp,
            top1_p,
            top1_gap,
            reasoning_tokens,
            peak_h20,
        );
        let prob = score_loop_micro_mlp(&features);
        (prob, prob >= self.threshold)
    }
}

// ============================================================================
// Phase-1 Early-Warning Checkpoint (`t = 2k / 4k`) & Conditional Wait-Fork Governor
// ============================================================================

/// Default minimum reasoning tokens before activating the conditional `\n\n -> Wait` governor.
pub const DEFAULT_WAIT_FORK_MIN_TOKENS: usize = 2048;
/// Default maximum raw softmax probability for suppressing a newline-boundary `Wait` fork
/// (genuine high-conviction error catches with `p_raw >= 0.80` are spared untouched).
pub const DEFAULT_WAIT_FORK_MAX_RAW_PROB: f32 = 0.80;
/// Default additive logit bias applied to low-conviction `\n\n -> Wait` forks.
pub const DEFAULT_WAIT_FORK_LOGIT_BIAS: f32 = -2.0;

const DEFAULT_WAIT_TARGET_STRINGS: &[&str] = &["Wait", " Wait", "Hold", " Hold", "wait", " wait"];
const DEFAULT_NEWLINE_STRINGS: &[&str] = &[
    "\n", "\n\n", "\n\n\n", ".\n", ".\n\n", ":\n", ":\n\n", "?\n", "?\n\n", "!\n", "!\n\n",
    ";\n", ";\n\n", ")\n", ")\n\n", "]\n", "]\n\n", "}\n", ",\n", " \n", " \n\n", "\r\n",
];

fn default_wait_min_tokens() -> usize {
    DEFAULT_WAIT_FORK_MIN_TOKENS
}
fn default_wait_max_raw_prob() -> f32 {
    DEFAULT_WAIT_FORK_MAX_RAW_PROB
}
fn default_wait_logit_bias() -> f32 {
    DEFAULT_WAIT_FORK_LOGIT_BIAS
}

/// Computes Phase-1 early-warning checkpoint metrics `(nov8, h20_mean_256)` from the trailing
/// reasoning token window and optional `H_top20` trace using the exact same estimators as
/// `extract_loop_features` (`uniq8_2048` and `h20_mean_256`).
pub fn compute_phase1_nov8_and_h20(tok: &[u32], h20: &[f32]) -> (f32, Option<f32>) {
    let h8 = pack_ngrams(tok, 8);
    let nov8 = if h8.is_empty() {
        1.0
    } else {
        let uniq: HashSet<u64> = h8.iter().copied().collect();
        (uniq.len() as f64 / h8.len() as f64) as f32
    };
    let h20_mean = if h20.is_empty() {
        None
    } else {
        Some(mean_f64(tail_slice(h20, 256)) as f32)
    };
    (nov8, h20_mean)
}

/// Opt-in request configuration for the conditional `\n\n -> Wait` paragraph-boundary governor.
///
/// Default is disabled (`None` on request options, `enabled: false` on `Default`).
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct WaitForkGovernorConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_wait_min_tokens")]
    pub min_tokens: usize,
    #[serde(default = "default_wait_max_raw_prob")]
    pub max_raw_prob: f32,
    #[serde(default = "default_wait_logit_bias")]
    pub logit_bias: f32,
    /// Optional custom trigger strings (defaults to `["Wait", " Wait", "Hold", " Hold", "wait", " wait"]`).
    #[serde(default)]
    pub target_tokens: Option<Vec<String>>,
}

impl Default for WaitForkGovernorConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            min_tokens: DEFAULT_WAIT_FORK_MIN_TOKENS,
            max_raw_prob: DEFAULT_WAIT_FORK_MAX_RAW_PROB,
            logit_bias: DEFAULT_WAIT_FORK_LOGIT_BIAS,
            target_tokens: None,
        }
    }
}

impl WaitForkGovernorConfig {
    pub fn validate(&self) -> crate::Result<()> {
        if !self.max_raw_prob.is_finite() || !(0.0..=1.0).contains(&self.max_raw_prob) {
            return Err("wait_fork_governor.max_raw_prob must be a finite float in [0.0, 1.0]".into());
        }
        if !self.logit_bias.is_finite() {
            return Err("wait_fork_governor.logit_bias must be a finite float".into());
        }
        if let Some(tokens) = &self.target_tokens {
            if tokens.is_empty() || tokens.iter().any(|s| s.is_empty()) {
                return Err(
                    "wait_fork_governor.target_tokens must be a nonempty array of nonempty strings"
                        .into(),
                );
            }
        }
        Ok(())
    }
}

/// Outcome of evaluating a candidate `<think>` token under [`WaitForkGovernor`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WaitForkDecision {
    /// Gate not triggered (disabled, outside `<think>`, previous token did not end with `\n`,
    /// `reasoning_tokens < min_tokens`, or candidate is not a target Wait/Hold token).
    Pass,
    /// Candidate was a newline-boundary target token with `p_raw >= max_raw_prob`: genuine
    /// high-conviction error catch spared with `0` bias.
    SparedHighConfidence { raw_prob: f32 },
    /// Candidate was a low-conviction (`p_raw < max_raw_prob`) newline-boundary target token;
    /// `logit_bias` was applied across target tokens in the top-K distribution.
    Biased {
        raw_prob: f32,
        biased_prob: f32,
        replacement: Option<u32>,
    },
}

/// Tokenizer-agnostic runtime state for the conditional `\n\n -> Wait` fork governor.
///
/// Helios's compiled `.safetensors` CUDA graphs do not expose a dynamic per-step `logit_bias`
/// tensor or copy full-vocabulary logits to CPU. Instead, this governor operates cleanly via
/// Helios's existing GPU top-20 `TokenLogprobs` + `park_with_tokens` rollback seam (zero CUDA
/// kernel edits, zero overhead on the `>99%` of tokens that are not low-conviction newline
/// `Wait` forks), while also exposing [`Self::apply_to_logits`] for direct logit-slice callers
/// and offline testing.
#[derive(Clone, Debug)]
pub struct WaitForkGovernor {
    config: WaitForkGovernorConfig,
    target_token_ids: HashSet<u32>,
    newline_token_ids: HashSet<u32>,
    prev_was_newline: bool,
    applied: u64,
    spared_high_conf: u64,
    replaced: u64,
}

impl WaitForkGovernor {
    /// Constructs a governor with explicitly resolved token-ID sets (ideal for unit tests).
    pub fn new(
        config: WaitForkGovernorConfig,
        target_token_ids: HashSet<u32>,
        newline_token_ids: HashSet<u32>,
    ) -> Self {
        Self {
            config,
            target_token_ids,
            newline_token_ids,
            prev_was_newline: false,
            applied: 0,
            spared_high_conf: 0,
            replaced: 0,
        }
    }

    /// Dynamically resolves target (`Wait`/`Hold`) and newline-ending token IDs from the model's
    /// live [`crate::frontend::Frontend`] tokenizer with zero hardcoded token IDs.
    pub fn from_frontend(
        config: WaitForkGovernorConfig,
        frontend: &crate::frontend::Frontend,
    ) -> Self {
        let mut target_token_ids = HashSet::new();
        let owned_defaults;
        let targets: &[String] = match &config.target_tokens {
            Some(custom) => custom.as_slice(),
            None => {
                owned_defaults = DEFAULT_WAIT_TARGET_STRINGS
                    .iter()
                    .map(|s| (*s).to_owned())
                    .collect::<Vec<_>>();
                &owned_defaults
            }
        };
        for s in targets {
            if let Ok(ids) = frontend.encode_ordinary(s)
                && ids.len() == 1
            {
                target_token_ids.insert(ids[0]);
            }
            if let Some(id) = frontend.tokenizer().token_to_id(s) {
                target_token_ids.insert(id);
            }
        }

        let mut newline_token_ids = HashSet::new();
        for s in DEFAULT_NEWLINE_STRINGS {
            if let Ok(ids) = frontend.encode_ordinary(s)
                && ids.len() == 1
            {
                newline_token_ids.insert(ids[0]);
            }
            if let Some(id) = frontend.tokenizer().token_to_id(s) {
                newline_token_ids.insert(id);
            }
        }

        Self::new(config, target_token_ids, newline_token_ids)
    }

    pub fn config(&self) -> &WaitForkGovernorConfig {
        &self.config
    }

    pub fn target_token_ids(&self) -> &HashSet<u32> {
        &self.target_token_ids
    }

    pub fn newline_token_ids(&self) -> &HashSet<u32> {
        &self.newline_token_ids
    }

    pub fn prev_was_newline(&self) -> bool {
        self.prev_was_newline
    }

    pub fn applied(&self) -> u64 {
        self.applied
    }

    pub fn spared_high_conf(&self) -> u64 {
        self.spared_high_conf
    }

    pub fn replaced(&self) -> u64 {
        self.replaced
    }

    /// Updates `prev_was_newline` using the pre-resolved `newline_token_ids` set.
    pub fn record_emitted_token(&mut self, token: u32) {
        self.prev_was_newline = self.newline_token_ids.contains(&token);
    }

    /// Updates `prev_was_newline` using both the pre-resolved set and the O(1) tokenizer
    /// `token_bytes` table so every vocabulary token ending in `'\n'` (e.g. `".\n\n"`,
    /// `":\n"`, `")\n"`) is detected across any tokenizer.
    pub fn record_emitted_token_with_frontend(
        &mut self,
        token: u32,
        frontend: &crate::frontend::Frontend,
    ) {
        self.prev_was_newline = self.newline_token_ids.contains(&token)
            || frontend
                .token_bytes(token)
                .ok()
                .is_some_and(|bytes| bytes.ends_with(b"\n"));
    }

    /// Directly applies conditional `logit_bias` to a mutable full-vocab logit vector:
    /// adds `config.logit_bias` to each `tid` in `target_token_ids` ONLY when
    /// `enabled && in_think && prev_was_newline && reasoning_tokens >= min_tokens`
    /// and `raw_softmax_prob(tid) < max_raw_prob`.
    ///
    /// Returns `true` if at least one target logit was modified.
    pub fn apply_to_logits(
        &mut self,
        logits: &mut [f32],
        in_think: bool,
        reasoning_tokens: usize,
    ) -> bool {
        if !self.config.enabled
            || !in_think
            || !self.prev_was_newline
            || reasoning_tokens < self.config.min_tokens
            || self.target_token_ids.is_empty()
            || logits.is_empty()
        {
            return false;
        }
        let max_logit = logits
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        if !max_logit.is_finite() {
            return false;
        }
        let denom: f64 = logits
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .map(|v| f64::from(v - max_logit).exp())
            .sum();
        if !(denom.is_finite() && denom > 0.0) {
            return false;
        }
        let mut any_applied = false;
        let mut any_spared = false;
        for &tid in &self.target_token_ids {
            let idx = tid as usize;
            if idx >= logits.len() || !logits[idx].is_finite() {
                continue;
            }
            let p_raw = (f64::from(logits[idx] - max_logit).exp() / denom) as f32;
            if p_raw >= self.config.max_raw_prob {
                any_spared = true;
            } else {
                logits[idx] += self.config.logit_bias;
                any_applied = true;
            }
        }
        if any_applied {
            self.applied += 1;
        } else if any_spared {
            self.spared_high_conf += 1;
        }
        any_applied
    }

    /// Evaluates a GPU-sampled `<think>` token against its exact top-K `TokenLogprobs`
    /// distribution, applying conditional `logit_bias` when `in_think && prev_was_newline
    /// && reasoning_tokens >= min_tokens && target_token_ids.contains(chosen_token)
    /// && p_raw(chosen_token) < max_raw_prob`.
    pub fn evaluate_top_logprobs(
        &mut self,
        chosen_token: u32,
        logprobs: Option<&TokenLogprobs>,
        in_think: bool,
        reasoning_tokens: usize,
        temperature: f32,
        seed: u64,
    ) -> WaitForkDecision {
        if !self.config.enabled
            || !in_think
            || !self.prev_was_newline
            || reasoning_tokens < self.config.min_tokens
            || !self.target_token_ids.contains(&chosen_token)
        {
            return WaitForkDecision::Pass;
        }
        let Some(lp) = logprobs else {
            return WaitForkDecision::Pass;
        };
        let chosen_raw_lp = if lp.logprob.is_finite() {
            lp.logprob
        } else if let Some(&(_, found)) = lp.top.iter().find(|&&(id, _)| id == chosen_token) {
            found
        } else {
            return WaitForkDecision::Pass;
        };
        let raw_prob = f64::from(chosen_raw_lp).min(0.0).exp() as f32;
        if raw_prob >= self.config.max_raw_prob {
            self.spared_high_conf += 1;
            return WaitForkDecision::SparedHighConfidence { raw_prob };
        }

        // Collect unique top-K candidates (ensuring `chosen_token` is present) and add
        // `config.logit_bias` to every Wait/Hold target token in log-probability space.
        let mut candidates: Vec<(u32, f64)> = Vec::with_capacity(lp.top.len() + 1);
        let mut has_chosen = false;
        for &(tid, raw_lp) in &lp.top {
            if !raw_lp.is_finite() {
                continue;
            }
            if candidates.iter().any(|&(id, _)| id == tid) {
                continue;
            }
            let bias = if self.target_token_ids.contains(&tid) {
                f64::from(self.config.logit_bias)
            } else {
                0.0
            };
            if tid == chosen_token {
                has_chosen = true;
            }
            candidates.push((tid, f64::from(raw_lp) + bias));
        }
        if !has_chosen {
            candidates.push((
                chosen_token,
                f64::from(chosen_raw_lp) + f64::from(self.config.logit_bias),
            ));
        }

        // Compute unit-temperature biased probability of `chosen_token` for telemetry.
        let max_adj = candidates
            .iter()
            .map(|&(_, v)| v)
            .fold(f64::NEG_INFINITY, f64::max);
        let denom_unit: f64 = candidates.iter().map(|&(_, v)| (v - max_adj).exp()).sum();
        let chosen_adj = candidates
            .iter()
            .find(|&&(id, _)| id == chosen_token)
            .map_or(f64::NEG_INFINITY, |&(_, v)| v);
        let biased_prob = if denom_unit.is_finite() && denom_unit > 0.0 {
            ((chosen_adj - max_adj).exp() / denom_unit) as f32
        } else {
            raw_prob
        };

        // Re-sample from the biased top-K distribution (greedy when temperature <= 0).
        let selected = if !temperature.is_finite() || temperature <= 0.0 || candidates.len() == 1 {
            candidates
                .iter()
                .copied()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map_or(chosen_token, |(id, _)| id)
        } else {
            let inv_t = 1.0 / f64::from(temperature);
            let max_scaled = candidates
                .iter()
                .map(|&(_, v)| v * inv_t)
                .fold(f64::NEG_INFINITY, f64::max);
            let mut weights = Vec::with_capacity(candidates.len());
            let mut total = 0.0f64;
            for &(tid, v) in &candidates {
                let w = (v * inv_t - max_scaled).exp();
                total += w;
                weights.push((tid, w));
            }
            if !(total.is_finite() && total > 0.0) {
                chosen_token
            } else {
                let u = splitmix64_unit_f64(
                    seed ^ (reasoning_tokens as u64).wrapping_mul(NGRAM_HASH_MULT)
                        ^ u64::from(chosen_token).wrapping_mul(NGRAM_HASH_ADD),
                );
                let target = u * total;
                let mut acc = 0.0f64;
                let mut pick = weights.last().map_or(chosen_token, |&(id, _)| id);
                for &(tid, w) in &weights {
                    acc += w;
                    if acc >= target {
                        pick = tid;
                        break;
                    }
                }
                pick
            }
        };

        self.applied += 1;
        let replacement = if selected != chosen_token {
            self.replaced += 1;
            Some(selected)
        } else {
            None
        };
        WaitForkDecision::Biased {
            raw_prob,
            biased_prob,
            replacement,
        }
    }
}

fn splitmix64_unit_f64(mut x: u64) -> f64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    // Uniform in [0.0, 1.0) using the top 53 bits.
    ((x >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

// ============================================================================
// Embedded Static FP32 Weights (`loop_micro_mlp_196.json`, 1,345 params, 5.25 KB)
// ============================================================================
const MLP_MU: [f32; 24] = [
    3.950971841812134, 0.36050987243652344, 0.4140908718109131, 0.24971631169319153, 0.8534000515937805, 0.9179071187973022,
    1.453492522239685, 1.3177729845046997, 1.1328601837158203, 0.23709169030189514, 0.2924676239490509, 0.038523297756910324,
    0.07565771788358688, 0.18673710525035858, 0.45519500970840454, 0.4541023373603821, 0.45419472455978394, 0.5568454265594482,
    -9.410693019162863e-05, 0.17573654651641846, 0.19690868258476257, -0.3974360227584839, 0.8414593935012817, 5.220245838165283,
];

const MLP_SD: [f32; 24] = [
    1.489274024963379, 0.2640634775161743, 0.06053963303565979, 0.03192112222313881, 0.07501348853111267, 0.06785711646080017,
    0.3408973813056946, 0.3572591543197632, 0.36284294724464417, 0.07134199142456055, 0.08161471039056778, 0.0535302571952343,
    0.08412612229585648, 0.07593978941440582, 0.24476397037506104, 0.17215676605701447, 0.10963867604732513, 0.11236711591482162,
    0.13837432861328125, 0.06704246252775192, 0.08659054338932037, 0.1576927751302719, 0.05925656855106354, 1.3400208950042725,
];

const MLP_W1: [[f32; 24]; 32] = [
    [
        -0.13172464072704315, -0.12175450474023819, -0.1068584993481636, 0.15633144974708557, -0.1623014509677887, -0.01611180603504181,
        -0.2892438471317291, 0.2877419888973236, 0.27873775362968445, -0.12441972643136978, 0.2687806785106659, -0.08385459333658218,
        0.11362950503826141, -0.17987656593322754, 0.03339041769504547, -0.1071813628077507, 0.22620698809623718, -0.06405211985111237,
        -0.24490542709827423, -0.10669020563364029, -0.2298496812582016, 0.06810636073350906, 0.09169909358024597, 0.10875599831342697,
    ],
    [
        -0.43816903233528137, -0.32963240146636963, 0.0019320128485560417, -0.032802172005176544, -0.03029601275920868, -0.04161878675222397,
        0.06175261363387108, -0.2090400755405426, 0.05637219920754433, 0.12612886726856232, -0.0805678591132164, 0.3603542447090149,
        0.0757129117846489, 0.07615725696086884, 0.013983423821628094, -0.1281774342060089, -0.0015178786125034094, 0.04377999156713486,
        0.03702203929424286, 0.23256157338619232, 0.046811044216156006, -0.006293669808655977, 0.1312842071056366, 0.14099609851837158,
    ],
    [
        -0.2842731177806854, -0.5875177383422852, -0.16514275968074799, 0.19043302536010742, 0.18792113661766052, 0.4284449517726898,
        0.1312396228313446, 0.0635712742805481, 0.14450131356716156, -0.02010243758559227, 0.1052311584353447, -0.04750223085284233,
        0.08313512802124023, -0.022374825552105904, 0.023612622171640396, 0.007030063308775425, 0.051673807203769684, -0.012832078151404858,
        0.26527976989746094, -0.14354972541332245, -0.12203219532966614, -0.10114041715860367, 0.15943901240825653, -0.023940451443195343,
    ],
    [
        0.006968442816287279, -0.3259533643722534, -0.1736813336610794, -0.07236473262310028, -0.07080861926078796, 0.23284876346588135,
        0.03832896798849106, 0.20689766108989716, -0.05437328293919563, -0.16296914219856262, 0.09441462904214859, 0.026341138407588005,
        0.01789897494018078, -0.18418407440185547, 0.2666485905647278, -0.08770061284303665, 0.19481639564037323, 0.17486357688903809,
        -0.04261009022593498, 0.200472891330719, 0.1375708132982254, 0.049043234437704086, -0.2722361981868744, -0.4057093858718872,
    ],
    [
        -0.05315380543470383, -0.30818209052085876, -0.2692582607269287, -0.857141375541687, -0.037481579929590225, -0.06443347781896591,
        0.3726627826690674, -0.6892513036727905, -0.032323047518730164, -0.0872441902756691, 0.2212057113647461, -0.3001888394355774,
        -0.18093161284923553, 0.1198609247803688, 0.06217510998249054, -0.07112566381692886, -0.024370701983571053, -0.1860203593969345,
        -0.23486506938934326, 0.02821364253759384, -0.07834448665380478, -0.19670835137367249, -0.061124976724386215, 0.03871627151966095,
    ],
    [
        0.1282256543636322, -0.14833790063858032, 0.016372768208384514, -0.0867193415760994, 0.09495819360017776, 0.08870603144168854,
        -0.1098129078745842, -0.3299427628517151, 0.13753148913383484, 0.026211749762296677, 0.22022601962089539, -0.02565867453813553,
        -0.040702130645513535, 0.1356821358203888, 0.07963105291128159, -0.6530283689498901, -0.1429218351840973, -0.1868942230939865,
        -0.4859849810600281, 0.9273928999900818, 0.15097622573375702, -0.11313784122467041, 0.029774723574519157, -0.33541253209114075,
    ],
    [
        -0.440918505191803, -0.34499362111091614, -0.10085723549127579, 0.23784476518630981, 0.10428474098443985, -0.1633434146642685,
        0.11093630641698837, 0.2251686453819275, -0.0583229586482048, -0.027826553210616112, -0.02438884600996971, -0.031701359897851944,
        0.06818296015262604, 0.01087881624698639, -0.11636246740818024, -0.19054853916168213, 0.1757969707250595, 0.1909431368112564,
        -0.017080863937735558, 0.21422524750232697, -0.11628682911396027, 0.0121354591101408, -0.14586548507213593, 0.25761011242866516,
    ],
    [
        -0.1769283264875412, -0.32840588688850403, -0.0831751823425293, -0.10974641144275665, 0.13139158487319946, 0.09722818434238434,
        -0.2742083966732025, -0.27946537733078003, -0.055230043828487396, -0.018354743719100952, 0.3064194619655609, -0.2558523714542389,
        0.0783432200551033, 0.011759214103221893, 0.005732756108045578, -0.07395491003990173, 0.11183683574199677, 0.15555374324321747,
        0.06415104866027832, 0.002921678125858307, -0.0705656111240387, 0.027238084003329277, -0.03520451486110687, -0.12311401218175888,
    ],
    [
        -0.10930466651916504, -0.08819231390953064, -0.05623484030365944, -0.2478250116109848, -0.008501310832798481, -0.07805881649255753,
        -0.09567034989595413, 0.0554187148809433, -0.15032997727394104, -0.10262954980134964, 0.22495165467262268, 0.14191588759422302,
        0.07175996154546738, -0.230996236205101, -0.1564382165670395, -0.15984101593494415, -0.007168573327362537, 0.13151226937770844,
        0.10472225397825241, 0.10418643057346344, -0.15523935854434967, -0.1362825632095337, -0.033974166959524155, 0.15981940925121307,
    ],
    [
        -0.23693706095218658, -0.1925860196352005, 0.155699223279953, 0.09413270652294159, -0.38911619782447815, 0.24395976960659027,
        0.007713206112384796, 0.14799188077449799, -0.1872749626636505, -0.09172665327787399, -0.01682492159307003, 0.2742672860622406,
        -0.40791642665863037, -0.08109201490879059, 0.010196078568696976, -0.03880065307021141, -0.03745631128549576, 0.2560291290283203,
        -0.10685911774635315, 0.12617672979831696, -0.24926185607910156, -0.1282343715429306, -0.00044043693924322724, -0.15268829464912415,
    ],
    [
        0.11158090084791183, -0.20422567427158356, -0.11240793764591217, -0.024537768214941025, 0.1688869446516037, 0.15919317305088043,
        -0.05889282003045082, -0.24725966155529022, 0.15650445222854614, -0.12064220011234283, 0.047451287508010864, -0.10264033824205399,
        0.012511517852544785, -0.12082567065954208, -0.1297721564769745, -0.6841187477111816, -0.06667042523622513, 0.00158242741599679,
        -0.2586522102355957, 0.8810219168663025, -0.008084902539849281, 0.0231007169932127, -0.07748213410377502, -0.020331252366304398,
    ],
    [
        0.056799691170454025, 0.4412258267402649, 0.07741869986057281, -0.002533542923629284, 0.06591690331697464, -0.5354381203651428,
        0.3080510199069977, -0.21645262837409973, -0.060146551579236984, 0.14500844478607178, 0.12749293446540833, -0.15437059104442596,
        -0.1476096361875534, -0.1496063619852066, 0.003605617443099618, -0.051713064312934875, 0.2570335268974304, 0.032958537340164185,
        -0.09403569996356964, -0.29068857431411743, 0.05704239383339882, -0.028858613222837448, -0.03081446886062622, -0.14996230602264404,
    ],
    [
        -0.21884597837924957, -0.6046795845031738, 0.06134756654500961, -0.12243788689374924, 0.005204728804528713, 0.25736552476882935,
        -0.12228018045425415, -0.2282624989748001, -0.02269120328128338, 0.013788353651762009, -0.08543355762958527, -0.07502271980047226,
        -0.10923293977975845, -0.11118245869874954, 0.01265146303921938, 0.21085770428180695, 0.3298717439174652, -0.0007097212364897132,
        -0.17916862666606903, -0.11068139970302582, -0.07105587422847748, -0.11114701628684998, 0.10601018369197845, -0.17179299890995026,
    ],
    [
        -0.6431311368942261, -0.33898624777793884, 0.13191910088062286, -0.11325947940349579, 0.0008172400994226336, 0.05741290748119354,
        -0.05165451765060425, 0.029664020985364914, 0.04580105468630791, 0.08689045161008835, 0.010281559079885483, -0.0130933728069067,
        -0.06212253496050835, -0.10533995181322098, -0.02792154811322689, -0.2847912907600403, -0.06334470212459564, 0.156535342335701,
        -0.0018958351574838161, 0.2998085916042328, 0.04390119016170502, -0.09396084398031235, 0.1957482546567917, 0.0914001315832138,
    ],
    [
        -0.2696482539176941, -0.1469656229019165, -0.19334466755390167, -0.018530188128352165, -0.15603354573249817, -0.008201571181416512,
        0.015263346023857594, -0.050332434475421906, 0.09455050528049469, -0.222243532538414, 0.26725324988365173, -0.1262628734111786,
        -0.08649881929159164, -0.09387245029211044, 0.03265782818198204, 0.07209538668394089, 0.2954970896244049, 0.20886102318763733,
        -0.40607544779777527, 0.05275378376245499, 0.06711213290691376, 0.003477677935734391, -0.10938341170549393, 0.10742877423763275,
    ],
    [
        -0.6969462633132935, -0.6169950366020203, -0.03121030516922474, 0.03494783490896225, -0.11694000661373138, 0.12320196628570557,
        -0.01813180185854435, -0.08223600685596466, 0.030578425154089928, -0.0012148916721343994, 0.05636105313897133, 0.021530883386731148,
        -0.0063840970396995544, 0.029109377413988113, -0.011096733622252941, -0.1829860359430313, 0.1232047975063324, 0.07125099003314972,
        0.07768139243125916, 0.06462718546390533, -0.11616986244916916, 0.047114402055740356, 0.07379963994026184, -0.16118554770946503,
    ],
    [
        -0.23649360239505768, -0.09444274008274078, 0.1651286482810974, -0.1117655411362648, 0.43430066108703613, -0.048524096608161926,
        -0.40985190868377686, 0.061531372368335724, 0.28904518485069275, -0.07391543686389923, -0.028038544580340385, -0.35962939262390137,
        -0.24553170800209045, -0.16330429911613464, 0.15367883443832397, -0.06675369292497635, 0.07025300711393356, 0.2372024953365326,
        -0.014422157779335976, 0.016117725521326065, -0.05481526628136635, -0.1784718632698059, -0.2074902504682541, -0.108282171189785,
    ],
    [
        -0.4109762907028198, -0.2608097493648529, -0.01984277367591858, -0.09335637837648392, 0.07427650690078735, 0.07546959072351456,
        0.5342614054679871, -0.19609643518924713, 0.09289383143186569, -0.014993914403021336, -0.4027969241142273, -0.11355989426374435,
        0.395768404006958, -0.047478895634412766, -0.050322845578193665, 0.12511754035949707, 0.3056143522262573, 0.15663199126720428,
        -0.11849551647901535, -0.06714334338903427, -0.12306210398674011, 0.08795814961194992, 0.1033376082777977, -0.1837577372789383,
    ],
    [
        -0.2793513834476471, 0.002910478273406625, -0.2238793671131134, -0.16001516580581665, -0.21278591454029083, -0.10240504145622253,
        -0.2077450454235077, 0.5526325702667236, 0.383806973695755, -0.05303243547677994, 0.05964743345975876, 0.3099154531955719,
        0.27563488483428955, 0.18217505514621735, -0.07693511992692947, 0.10976741462945938, 0.16623106598854065, -0.14112739264965057,
        -0.05341930314898491, 0.009329923428595066, -0.13483785092830658, 0.08778715878725052, -0.07341580837965012, 0.1611834317445755,
    ],
    [
        -0.30804726481437683, -0.07515494525432587, 0.01765640825033188, -0.38891077041625977, -0.26651281118392944, -0.10921432822942734,
        0.23647449910640717, -0.09057630598545074, 0.13139688968658447, -0.06149306148290634, -0.10458040982484818, -0.13108378648757935,
        0.23203663527965546, 0.13089938461780548, 0.1531733125448227, 0.10270588099956512, 0.1642817258834839, -0.031669408082962036,
        -0.14531558752059937, 0.15462203323841095, -0.1199520006775856, -0.1136215552687645, -0.052580028772354126, 0.022091278806328773,
    ],
    [
        -0.19579628109931946, -0.48360055685043335, 0.044584888964891434, -0.1283569186925888, -0.15467578172683716, -0.2126130759716034,
        0.16457928717136383, 0.09361118078231812, 0.3840793967247009, -0.007157705258578062, -0.039154306054115295, 0.12216396629810333,
        0.14524148404598236, 0.11199453473091125, -0.2234588861465454, 0.010131251066923141, 0.13128922879695892, 0.34037697315216064,
        -0.11316141486167908, -0.17946235835552216, -0.013401652686297894, -0.0010914118029177189, 0.1252250075340271, 0.06283721327781677,
    ],
    [
        -0.046239327639341354, -0.1234978660941124, -0.3723016679286957, -0.13402333855628967, 0.011419621296226978, 0.04639571160078049,
        -0.1427454650402069, -0.11201134324073792, 0.18503211438655853, -0.40820273756980896, -0.176529660820961, -0.2975764870643616,
        0.18434536457061768, -0.3057042062282562, 0.13935765624046326, -0.003030857304111123, 0.05947012081742287, 0.20175355672836304,
        -0.06590720266103745, 0.19451789557933807, 0.15116140246391296, -0.17475652694702148, 0.0660194382071495, -0.024367013946175575,
    ],
    [
        -0.21949553489685059, -0.2217528223991394, 0.12345385551452637, -0.22260752320289612, -0.12949219346046448, 0.1941508948802948,
        0.20127132534980774, 0.15081149339675903, -0.08263040333986282, -0.029091687873005867, -0.1279674768447876, 0.2552177906036377,
        -0.1326024830341339, -0.2551829516887665, -0.009864680469036102, 0.06129246950149536, 0.27935513854026794, 0.10417716950178146,
        0.0888054296374321, 0.23619353771209717, 0.16674017906188965, -0.10523222386837006, -0.0720519870519638, 0.005368503741919994,
    ],
    [
        -0.19452880322933197, -0.09470266848802567, 0.13616546988487244, 0.1763184666633606, 0.29627957940101624, -0.04425184801220894,
        -0.19262893497943878, 0.289040207862854, 0.24745380878448486, -0.09216081351041794, -0.3773408830165863, -0.24357177317142487,
        -0.3210068643093109, -0.011791202239692211, 0.08439133316278458, -0.14376604557037354, -0.15623311698436737, 0.03517404571175575,
        -0.18913263082504272, 0.12186997383832932, 0.054108068346977234, 0.0203184112906456, 0.09393668919801712, 0.024159757420420647,
    ],
    [
        -0.43624624609947205, -0.004267596639692783, -0.3477422893047333, 0.16198797523975372, 0.3769855201244354, -0.39918798208236694,
        0.1375386267900467, 0.10847809910774231, -0.13914358615875244, -0.13643324375152588, -0.11689707636833191, 0.03115677647292614,
        0.02476639673113823, -0.030607441440224648, 0.027861231938004494, -0.008370641618967056, -0.3172006905078888, 0.13563495874404907,
        -0.21149271726608276, 0.3743184804916382, -0.3171967566013336, -0.21015247702598572, -0.046614427119493484, 0.19657714664936066,
    ],
    [
        -0.3837747871875763, -0.1715528666973114, -0.35636618733406067, -0.03247728943824768, 0.1248193234205246, -0.07588145136833191,
        -0.14893002808094025, -0.04037678241729736, 0.19773432612419128, 0.1676006317138672, 0.14404508471488953, -0.07420861721038818,
        -0.03979773819446564, 0.09400948137044907, 0.06425995379686356, 0.02379419095814228, 0.15373595058918, -0.03151152655482292,
        -0.11830949783325195, 0.2756563425064087, -0.009448370896279812, -0.04256502166390419, -0.1784856617450714, -0.17158927023410797,
    ],
    [
        -0.13325847685337067, -0.20545440912246704, -0.10246386379003525, 0.133537158370018, -0.48936396837234497, 0.02731032855808735,
        -0.13706545531749725, -0.007086454425007105, -0.004228638019412756, 0.14971132576465607, -0.5082289576530457, -0.06831160932779312,
        -0.5256003141403198, -0.248964324593544, -0.2102125883102417, -0.1132393553853035, -0.0421435721218586, 0.020967595279216766,
        0.15154148638248444, 0.3770546317100525, -0.24736657738685608, -0.0486447699368, 0.036431048065423965, -0.28043967485427856,
    ],
    [
        -0.9233968257904053, -0.8926668763160706, 0.030010443180799484, 0.29404282569885254, 0.17889714241027832, -0.031398266553878784,
        -0.07503621280193329, 0.16075623035430908, -0.1032356396317482, -0.03136656433343887, 0.04789481312036514, 0.017582062631845474,
        -0.037641510367393494, 0.01609978638589382, 0.02376813068985939, 0.023495463654398918, -0.0429946593940258, -0.2121041715145111,
        0.05672692507505417, 0.21929889917373657, 0.09056956321001053, -0.0935046598315239, 0.16627098619937897, 0.12272979319095612,
    ],
    [
        -0.054422520101070404, -0.13504032790660858, -0.27466174960136414, 0.5518456697463989, -0.06052388250827789, 0.2208295315504074,
        -0.15716493129730225, 0.03951555863022804, 0.07626190036535263, -0.15807019174098969, 0.0053005823865532875, -0.14419230818748474,
        -0.36541301012039185, 0.4593476355075836, -0.14368073642253876, -0.0827435627579689, -0.3444058895111084, -0.29353347420692444,
        0.16227886080741882, -0.03198385611176491, -0.17948512732982635, 0.18006402254104614, 0.13819573819637299, -0.09787395596504211,
    ],
    [
        0.23280777037143707, 0.5857407450675964, 0.13994258642196655, 0.3236927092075348, 0.05006761476397514, -0.058673277497291565,
        -0.37165358662605286, -0.2840176820755005, 0.08836162090301514, -0.12408941239118576, 0.22978618741035461, 0.26497775316238403,
        0.018380410969257355, 0.18949025869369507, 0.0065264226868748665, 0.30962303280830383, 0.5897930264472961, 0.017507797107100487,
        0.1548389345407486, -0.2937324643135071, 0.16296611726284027, -0.13557426631450653, -0.004573820158839226, 0.15602374076843262,
    ],
    [
        -0.3091925084590912, -0.14594091475009918, -0.009973377920687199, 0.28379255533218384, -0.2901301085948944, 0.26256585121154785,
        0.6183025240898132, -0.1320173591375351, -0.051647577434778214, -0.36440327763557434, -0.06336510926485062, -0.1766139715909958,
        -0.37691807746887207, 0.0755515918135643, 0.062260352075099945, 0.24552850425243378, 0.0750582367181778, 0.04696480184793472,
        0.0745478942990303, 0.08787515014410019, 0.10865504294633865, 0.11901895701885223, 0.053086817264556885, 0.15332049131393433,
    ],
    [
        -0.21394190192222595, -0.1508132517337799, 0.4252516031265259, 0.07274200767278671, -0.7570238709449768, 0.30134692788124084,
        0.025780582800507545, 0.15641461312770844, -0.23674966394901276, -0.15758691728115082, -0.08499493449926376, -0.06864653527736664,
        0.034032031893730164, 0.27448955178260803, 0.1408926248550415, 0.030774559825658798, -0.043002523481845856, 0.04906079173088074,
        -0.2691043019294739, 0.28203141689300537, -0.20409277081489563, 0.1117241308093071, 0.014380081556737423, -0.23717841506004333,
    ],
];

const MLP_B1: [f32; 32] = [
    0.0743042528629303, 0.30262258648872375, 0.432136595249176, 0.27848827838897705, 0.0926528126001358, 0.17275169491767883,
    0.10159697383642197, 0.13889187574386597, -0.06180465221405029, -0.07416770607233047, 0.679611086845398, -0.08746962994337082,
    0.3963713049888611, 0.1264718472957611, 0.25585654377937317, -0.0016281635034829378, 0.03797182813286781, 0.09612535685300827,
    0.2880273163318634, 0.16698186099529266, 0.014123933389782906, 0.34623435139656067, 0.061507027596235275, 0.3789329528808594,
    0.11637412756681442, -0.002469305880367756, 0.474044531583786, -0.1837807148694992, 0.13835158944129944, 0.08895882964134216,
    -0.02072858437895775, 0.5555194616317749,
];

const MLP_W2: [[f32; 32]; 16] = [
    [
        0.03741838410496712, 0.19589769840240479, -0.057643041014671326, 0.21108569204807281, 0.05014272406697273, 0.03682031109929085,
        0.21454676985740662, 0.2123575210571289, 0.13418161869049072, -0.015097079798579216, 0.172248974442482, -0.02528424933552742,
        0.130695641040802, 0.29114291071891785, 0.23229897022247314, 0.18609875440597534, 0.15976877510547638, 0.3585623800754547,
        0.07180353999137878, 0.19920746982097626, 0.15360228717327118, 0.2348850816488266, -0.011966795660555363, -0.008324979804456234,
        0.06806885451078415, 0.1141808032989502, 0.2834271490573883, 0.08873484283685684, 0.1257476657629013, -0.13138063251972198,
        0.15943022072315216, 0.17923052608966827,
    ],
    [
        -0.13017486035823822, -0.12473755329847336, -0.15807731449604034, 0.03876425325870514, -0.21634460985660553, -0.053706757724285126,
        0.014657769352197647, -0.1975276917219162, 0.0230721328407526, -0.11139319092035294, -0.10913200676441193, -0.18102334439754486,
        -0.08566150069236755, -0.10737943649291992, -0.04160112515091896, -0.07443419843912125, 0.17992159724235535, 0.12214919924736023,
        0.04747874662280083, -0.015479928813874722, -0.17208635807037354, 0.14597490429878235, -0.374978631734848, 0.061595331877470016,
        0.09112703800201416, 0.010134970769286156, 0.17085812985897064, 0.07721758633852005, 0.03376256674528122, -0.545815110206604,
        0.3322288393974304, -0.09986189752817154,
    ],
    [
        -0.01008540764451027, 0.27080971002578735, 0.22770725190639496, 0.16256366670131683, 0.11436770856380463, -0.0051346723921597,
        0.1585777848958969, 0.294116735458374, 0.030280113220214844, 0.10315431654453278, 0.2032146453857422, -0.11876340210437775,
        0.18173345923423767, 0.23231610655784607, 0.24917559325695038, 0.18538199365139008, 0.1384454369544983, 0.29508325457572937,
        0.13420937955379486, 0.18447329103946686, 0.17704515159130096, 0.24198219180107117, 0.21793663501739502, 0.026370834559202194,
        -0.03854309767484665, 0.13656216859817505, 0.17508439719676971, 0.13018856942653656, 0.008861619047820568, -0.11719862371683121,
        0.17553751170635223, 0.23008845746517181,
    ],
    [
        -0.11597105115652084, -0.09847018122673035, -0.07966006547212601, -0.09596976637840271, 0.061530742794275284, 0.06628099828958511,
        0.12102435529232025, -0.029708852991461754, -0.03703154996037483, 0.031515151262283325, -0.21606075763702393, -0.058253947645425797,
        -0.04779105260968208, -0.13598300516605377, -0.16267885267734528, 0.1168937087059021, 0.09387128800153732, 0.04110199213027954,
        0.125968337059021, -0.1115734800696373, -0.06559636443853378, 0.02349439635872841, -0.05624404549598694, -0.07467756420373917,
        -0.18685968220233917, 0.017576681450009346, -0.1361396163702011, -0.043534643948078156, 0.04146497696638107, -0.08445268869400024,
        -0.08175492286682129, 0.0760134756565094,
    ],
    [
        0.7033555507659912, -0.5786582231521606, 1.4881105422973633, -0.23077194392681122, -1.1029083728790283, -0.677291750907898,
        -0.6248427033424377, 0.2570883333683014, -0.13608258962631226, -0.5678273439407349, -0.9638874530792236, 1.12993586063385,
        1.3662396669387817, -0.732079029083252, -0.24046805500984192, -1.3929344415664673, -0.3426356911659241, 0.8542249798774719,
        -0.6054596900939941, -0.9337584972381592, -0.4716731607913971, 0.26246991753578186, -0.38550877571105957, -0.9293215274810791,
        -0.21850091218948364, 0.18807877600193024, 0.18237414956092834, -1.5698388814926147, 0.816569983959198, 0.6272252798080444,
        1.0765897035598755, -0.5473633408546448,
    ],
    [
        -0.196300208568573, -0.04778134450316429, -0.17993803322315216, -0.08159298449754715, -0.1230311319231987, 0.0882963016629219,
        0.006297544110566378, -0.0822836384177208, -0.031039228662848473, -0.08924096822738647, 0.008185462094843388, 0.02509612776339054,
        0.010393603704869747, -0.12064783275127411, 0.09964396804571152, -0.07281843572854996, -0.08183460682630539, 0.06449577212333679,
        0.08997705578804016, 0.12714409828186035, 0.007017088588327169, -0.10484887659549713, 0.03575585037469864, 0.11228366941213608,
        -0.2158011496067047, -0.065455362200737, -0.17184124886989594, -0.011850785464048386, 0.08473505824804306, -0.10850775241851807,
        -0.05283265560865402, 0.03129233792424202,
    ],
    [
        0.054820433259010315, 0.10340163111686707, 0.23494572937488556, 0.07694888114929199, 0.15660758316516876, 0.668596625328064,
        0.5299222469329834, 0.09160330146551132, 0.04814551770687103, 0.22948653995990753, 0.4636571407318115, 0.0022386820055544376,
        -0.014783142134547234, 0.30036333203315735, 0.3136630952358246, 0.39733412861824036, -0.1331493854522705, 0.3344368636608124,
        0.223565936088562, -0.09975709021091461, -0.08721257001161575, 0.052999816834926605, 0.1161217913031578, 0.18008561432361603,
        0.2834520637989044, 0.20455150306224823, 0.4215894341468811, 1.1821683645248413, 0.0006627223338000476, -0.22649841010570526,
        -0.0005072476342320442, 0.2572230398654938,
    ],
    [
        0.0757809653878212, -0.00494413310661912, 0.10931899398565292, -0.11768615990877151, 0.4759358763694763, -0.2740614414215088,
        -0.023816032335162163, 0.033710237592458725, 0.03773490712046623, -0.5317762494087219, -0.4057847261428833, 0.22459262609481812,
        0.12898729741573334, -0.23412257432937622, -0.19514262676239014, -0.1689118593931198, 0.5398887395858765, 0.03074202872812748,
        -0.04101136699318886, 0.2627003788948059, 0.08180637657642365, 0.04423925653100014, 0.36625730991363525, 0.04271823540329933,
        -0.030985424295067787, -0.010582168586552143, 0.05945426598191261, -0.5998783111572266, -0.14992451667785645, 0.6727811098098755,
        0.43902161717414856, -0.05588724836707115,
    ],
    [
        0.14073948562145233, -0.10292195528745651, -0.019210118800401688, -0.4045846164226532, -0.18675273656845093, -0.0937211662530899,
        0.1080114021897316, 0.09258260577917099, 0.07880920171737671, 0.033639706671237946, -0.4683103859424591, 0.8236416578292847,
        0.37599512934684753, 0.05911107361316681, 0.07281742244958878, 0.005553015042096376, -0.051900532096624374, 0.15002456307411194,
        -0.16527803242206573, -0.09053144603967667, -0.36169007420539856, -0.09765787422657013, -0.22018513083457947, -0.08205253630876541,
        -0.4647730886936188, -0.0009108401136472821, -0.2709300220012665, -0.34105509519577026, 0.2753738760948181, 0.5512695908546448,
        0.29778045415878296, 0.0028017940931022167,
    ],
    [
        -0.11569206416606903, 0.023327181115746498, 0.16718733310699463, 0.24017047882080078, -0.043057847768068314, 0.5935910940170288,
        0.6787044405937195, 0.18204176425933838, -0.257998526096344, 0.2987247705459595, 0.6607093214988708, -0.03949356824159622,
        -0.04399457946419716, 0.483171671628952, 0.12454734742641449, 0.6289427280426025, -0.0646442100405693, 0.47025561332702637,
        0.15011027455329895, 0.09906583279371262, -0.023066358640789986, 0.13567152619361877, 0.0022758995182812214, -0.06876791268587112,
        0.27157917618751526, 0.2532292902469635, 0.22397619485855103, 0.8428694605827332, 0.024177230894565582, -0.07717210054397583,
        0.11597136408090591, 0.37485888600349426,
    ],
    [
        0.20868273079395294, -0.12198921293020248, 0.7157151103019714, 0.13639423251152039, 0.4038234353065491, -1.277993083000183,
        -0.34597066044807434, 0.20618633925914764, 0.542900800704956, -0.007259496953338385, -0.8605502843856812, 0.6048799753189087,
        0.8695747256278992, -0.8760991096496582, 0.02422144077718258, -0.5799520611763, 0.34218499064445496, -0.2013416439294815,
        -0.4552804231643677, 0.005034636240452528, 1.286793828010559, 0.170215904712677, 0.10823274403810501, 0.3015774190425873,
        -1.0156491994857788, 0.08804557472467422, -0.04769529029726982, -0.8554715514183044, 0.3686404824256897, 0.5094022154808044,
        0.06499802321195602, -0.008623999543488026,
    ],
    [
        0.12337839603424072, 0.16772235929965973, -0.0038378965109586716, 0.14251458644866943, 0.2717684507369995, 0.28951752185821533,
        0.1057300865650177, 0.29303857684135437, -0.011301401071250439, 0.17819873988628387, 0.4185842275619507, 0.07363805174827576,
        -0.052370812743902206, 0.3982754647731781, 0.03535846620798111, 0.26685208082199097, -0.06328799575567245, 0.21482428908348083,
        0.11355375498533249, 0.05300877243280411, 0.036836039274930954, 0.09505695104598999, 0.2553476393222809, 0.17291654646396637,
        0.22096212208271027, 0.17682012915611267, 0.3258083462715149, 0.21609380841255188, 0.04831640049815178, -0.08827867358922958,
        -0.10043653845787048, 0.06581895798444748,
    ],
    [
        0.09011394530534744, 0.09849509596824646, 0.10411340743303299, 0.09559501707553864, 0.13688328862190247, 0.4338308870792389,
        0.3546963334083557, 0.28717970848083496, 0.11243638396263123, 0.0028746319003403187, 0.33130398392677307, -0.12977172434329987,
        -0.0046452805399894714, 0.24363857507705688, 0.1827465146780014, 0.333396852016449, -0.04964198172092438, 0.25808823108673096,
        0.12637312710285187, 0.2312447875738144, -0.03012089431285858, -0.042430128902196884, 0.1525992453098297, 0.07461883127689362,
        0.34772053360939026, 0.22156549990177155, 0.393494188785553, 0.4581681489944458, 0.14577588438987732, -0.0134931905195117,
        -0.040969446301460266, 0.4242670238018036,
    ],
    [
        0.20385302603244781, 0.1636122614145279, 0.17916244268417358, 0.06645514070987701, -0.02388191781938076, 0.2730131447315216,
        0.34237605333328247, 0.05326779559254646, 0.06572815030813217, 0.014091484248638153, 0.5248733758926392, 0.10945723205804825,
        0.1277400404214859, 0.17734761536121368, 0.28628191351890564, 0.3376121520996094, 0.08720982819795609, 0.3301488161087036,
        0.25177592039108276, 0.0057175662368535995, 0.023154564201831818, 0.13218681514263153, 0.11432204395532608, 0.21069389581680298,
        0.06159054487943649, 0.11264219135046005, 0.2614239752292633, 0.6923772692680359, 0.1649492383003235, -0.10224553197622299,
        -0.0706600546836853, 0.2144603431224823,
    ],
    [
        -0.13859684765338898, -0.030670713633298874, -0.06220538169145584, -0.21618269383907318, -0.08795931935310364, -0.06354133784770966,
        -0.09708177298307419, 0.10377813130617142, -0.11359953135251999, 0.06461559981107712, -0.0010570567101240158, -0.19218550622463226,
        0.0002245414798380807, 0.08500323444604874, -0.15909038484096527, -0.15727616846561432, 0.11532310396432877, 0.08516701310873032,
        -0.14220356941223145, 0.04445362091064453, -0.06347715854644775, -0.22015967965126038, -0.04369369521737099, 0.0076746707782149315,
        -0.10694719851016998, 0.008573423139750957, -0.1962141990661621, 0.07381331920623779, 0.04803651571273804, 0.024759836494922638,
        -0.04578123614192009, 0.012587293982505798,
    ],
    [
        -0.16002005338668823, -0.09434471279382706, -0.07039883732795715, -0.15442916750907898, -0.20821793377399445, 0.05382159352302551,
        0.07381034642457962, -0.2200852632522583, 0.017274511978030205, 0.023249845951795578, 0.09776214510202408, 0.09865078330039978,
        0.11076613515615463, -0.12678469717502594, 0.07219623029232025, 0.08259595185518265, -0.20969755947589874, -0.18543781340122223,
        -0.01911160536110401, 0.029658252373337746, -0.14002732932567596, -0.03401637077331543, -0.05309181660413742, -0.00802979152649641,
        -0.14393869042396545, 0.044424764811992645, 0.043117959052324295, -0.16656185686588287, -0.015049006789922714, -0.00045276994933374226,
        0.03667709603905678, 0.10028130561113358,
    ],
];

const MLP_B2: [f32; 16] = [
    0.13212460279464722, -0.04674792289733887, 0.22884847223758698, -0.11068207770586014, 0.5915997624397278, -0.02867669053375721,
    0.1538240909576416, 0.02560005709528923, -0.06913185864686966, 0.10692612826824188, 0.0743446797132492, 0.10138846933841705,
    0.007867889478802681, -0.024290356785058975, 0.016100198030471802, 0.10426689684391022,
];

const MLP_W3: [f32; 16] = [
    -0.35592249035835266, 0.13903973996639252, -0.29834499955177307, -0.017442388460040092, 1.5045088529586792, 0.1578911989927292,
    -0.664837121963501, 0.4569219648838043, 0.49736687541007996, -0.24520756304264069, 1.2085063457489014, -0.2502957284450531,
    -0.28766390681266785, -0.325318306684494, 0.0035257732961326838, 0.02946879342198372,
];

const MLP_B3: f32 = -0.054305899888277054;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logprob_step_stats_matches_python_reference() {
        let lp2 = -std::f32::consts::LN_2;
        let rec = TokenLogprobs {
            token: 1,
            logprob: lp2,
            top: vec![(1, lp2), (2, lp2)],
        };
        let (h, clp, t1p, gap) = compute_logprob_step_stats(&rec);
        assert!((h - std::f32::consts::LN_2).abs() < 1e-5);
        assert!((clp - lp2).abs() < 1e-6);
        assert!((t1p - 0.5).abs() < 1e-5);
        assert!(gap.abs() < 1e-5);

        // Single top entry -> gap defaults to 10.0.
        let single = TokenLogprobs {
            token: 7,
            logprob: -0.01,
            top: vec![(7, -0.01)],
        };
        let (_, _, _, gap_single) = compute_logprob_step_stats(&single);
        assert!((gap_single - 10.0).abs() < 1e-5);
    }

    #[test]
    fn micro_mlp_synthetic_productive_vs_degenerate_separation() {
        // Productive unique reasoning stream at t=4096 -> very low loop probability.
        let prod_toks: Vec<u32> = (1000..3048).collect();
        let prod_h20 = vec![0.45f32; 2048];
        let prod_clp = vec![-0.35f32; 2048];
        let prod_t1p = vec![0.75f32; 2048];
        let prod_gap = vec![1.2f32; 2048];
        let f_prod = extract_loop_features(
            &prod_toks, &prod_h20, &prod_clp, &prod_t1p, &prod_gap, 4096, 2.2,
        );
        let p_prod = score_loop_micro_mlp(&f_prod);
        assert!(p_prod < 0.1, "productive stream prob too high: {p_prod}");

        // Late 256-token paraphrase orbit at t=50000 (recurring 12-token anchors + shared 220-token
        // orbit vocab, zero verbatim 24-gram repeats) -> high loop probability (>= 0.90).
        let mut lcg: u64 = 0x9E37_79B9_7F4A_7C15;
        let loop_toks: Vec<u32> = (0..2048)
            .map(|i| {
                let p = i % 256;
                if p < 12 {
                    20 + p as u32
                } else if (64..76).contains(&p) {
                    40 + (p - 64) as u32
                } else if (128..140).contains(&p) {
                    60 + (p - 128) as u32
                } else if (192..204).contains(&p) {
                    80 + (p - 192) as u32
                } else {
                    lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    100 + ((lcg >> 33) as u32 % 220)
                }
            })
            .collect();
        let loop_h20: Vec<f32> = (0..2048).map(|i| if i % 2 == 0 { 0.04 } else { 0.72 }).collect();
        let loop_clp: Vec<f32> = (0..2048).map(|i| if i % 2 == 0 { -0.02 } else { -0.58 }).collect();
        let loop_t1p: Vec<f32> = (0..2048).map(|i| if i % 2 == 0 { 0.98 } else { 0.78 }).collect();
        let loop_gap: Vec<f32> = (0..2048).map(|i| if i % 2 == 0 { 8.0 } else { 3.2 }).collect();
        let f_loop = extract_loop_features(
            &loop_toks, &loop_h20, &loop_clp, &loop_t1p, &loop_gap, 50_000, 2.6,
        );
        let p_loop = score_loop_micro_mlp(&f_loop);
        assert!(p_loop >= 0.90, "paraphrase spiral prob too low: {p_loop}");
    }

    #[test]
    fn golden_vectors_python_to_rust_parity() {
        let path = std::path::Path::new(
            "/mnt/weights/ai/kvlink/traces/flare_h20_swebench_train54_disjoint/rust_parity_golden_vectors.json",
        );
        if !path.exists() {
            return;
        }
        let text = std::fs::read_to_string(path).unwrap();
        let vectors: Vec<serde_json::Value> = serde_json::from_str(&text).unwrap();
        assert_eq!(vectors.len(), 4);
        for v in vectors {
            let run_id = v["run_id"].as_str().unwrap();
            let t = v["t"].as_u64().unwrap() as usize;
            let peak_h20 = v["peak_h20"].as_f64().unwrap() as f32;
            let to_u32 = |arr: &serde_json::Value| -> Vec<u32> {
                arr.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_u64().unwrap() as u32)
                    .collect()
            };
            let to_f32 = |arr: &serde_json::Value| -> Vec<f32> {
                arr.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap() as f32)
                    .collect()
            };
            let toks = to_u32(&v["tok_ids"]);
            let h20 = to_f32(&v["h20"]);
            let clp = to_f32(&v["chosen_lp"]);
            let t1p = to_f32(&v["top1_p"]);
            let gap = to_f32(&v["top1_gap"]);
            let py_f = to_f32(&v["expected_features"]);
            let py_p = v["expected_prob"].as_f64().unwrap() as f32;

            let rust_f = extract_loop_features(&toks, &h20, &clp, &t1p, &gap, t, peak_h20);
            for i in 0..LOOP_MICRO_FEATURE_DIM {
                let diff = (rust_f[i] - py_f[i]).abs();
                assert!(
                    diff < 1e-4,
                    "{run_id} feature[{i}] mismatch: rust={} py={} diff={diff}",
                    rust_f[i],
                    py_f[i]
                );
            }
            let rust_p = score_loop_micro_mlp(&rust_f);
            let p_diff = (rust_p - py_p).abs();
            assert!(
                p_diff < 1e-4,
                "{run_id} prob mismatch: rust={rust_p} py={py_p} diff={p_diff}"
            );
        }
    }
}
