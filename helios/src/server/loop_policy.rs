/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! 5.25 KB (`1,345`-param) 100% tokenizer-agnostic learned `<think>` loop-detector micro-MLP
//! (`24 -> 32 (ReLU) -> 16 (ReLU) -> 1 (sigmoid)`), wired behind Helios's `ReasoningLoopPolicy`
//! seam alongside the hardened deterministic `24×6` verbatim safety net (`VERBATIM_MIN_TOKENS = 24576`).
//!
//! Embeds Stage 30 multi-language detector pack heads (`pooled_multilang` default, `python`,
//! `rust`, `javascript`) plus the legacy `v1` (`196`-trace SWE-bench) head:
//! - `pooled_multilang` (**default**): `min_fire_t=12288, consec_k=4, threshold=0.65` (`0/35 = 0.00%` Pass FP across Rust/JS/Python).
//! - `python` (`specialist_python_combined`): `min_fire_t=12288, consec_k=6, threshold=0.65` (`0/18` Pass FP, `1/1` cutoff, `4/8` spirals, `85,542` tok saved).
//! - `rust` (`specialist_rust`): `min_fire_t=12288, consec_k=4, threshold=0.65`.
//! - `javascript` (`specialist_javascript`): `min_fire_t=12288, consec_k=4, threshold=0.65`.
//! - `v1`: original `196`-trace SWE-bench head (`min_fire_t=12288, consec_k=12, threshold=0.90`).

use std::collections::{HashMap, HashSet};

use crate::execution::TokenLogprobs;

#[path = "loop_policy_weights.rs"]
mod weights;

/// Trailing token/telemetry ring capacity required by the 24-dim feature extractor.
pub const LOOP_MICRO_WINDOW: usize = 2048;
/// Default minimum reasoning tokens before evaluating the learned micro-MLP.
pub const LOOP_MICRO_MIN_FIRE_T: usize = 12_288;
/// Default evaluation cadence (in reasoning tokens) once `LOOP_MICRO_MIN_FIRE_T` is reached.
pub const LOOP_MICRO_EVAL_STRIDE: usize = 128;
/// Legacy `v1` sigmoid probability threshold (preserved for backward compatibility).
pub const LOOP_MICRO_THRESHOLD: f32 = 0.90;
/// Legacy `v1` consecutive positive hits required before firing (`12 * 128 = 1,536` reasoning tokens).
pub const LOOP_MICRO_CONSEC_K: usize = 12;
/// Stage 30 sigmoid probability threshold shared across `pooled_multilang` and specialist heads.
pub const LOOP_MICRO_STAGE30_THRESHOLD: f32 = 0.65;
/// Stage 30 default consecutive hits (`pooled_multilang` / `rust` / `javascript`: `4 * 128 = 512` tokens).
pub const LOOP_MICRO_STAGE30_CONSEC_K: usize = 4;
/// Stage 30 Python specialist consecutive hits (`6 * 128 = 768` tokens).
pub const LOOP_MICRO_STAGE30_PYTHON_CONSEC_K: usize = 6;

/// Selectable learned MicroLoop MLP profile (`5.25 KB` embedded head + calibrated threshold/hysteresis).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LoopBreakerProfile {
    /// Stage 30 pooled multi-language head (`0/35 = 0.00%` Pass FP across Rust/JS/Python;
    /// `min_fire_t=12288, consec_k=4, threshold=0.65`) — default when omitted.
    #[default]
    PooledMultilang,
    /// Stage 30 Python specialist head (`specialist_python_combined`; `min_fire_t=12288, consec_k=6, threshold=0.65`).
    Python,
    /// Stage 30 Rust specialist head (`specialist_rust`; `min_fire_t=12288, consec_k=4, threshold=0.65`).
    Rust,
    /// Stage 30 JavaScript specialist head (`specialist_javascript`; `min_fire_t=12288, consec_k=4, threshold=0.65`).
    Javascript,
    /// Original 196-trace SWE-bench v1 head (`min_fire_t=12288, consec_k=12, threshold=0.90`).
    V1,
}

impl LoopBreakerProfile {
    pub fn parse(value: &str) -> crate::Result<Self> {
        match value {
            "pooled_multilang" => Ok(Self::PooledMultilang),
            "python" | "specialist_python_combined" => Ok(Self::Python),
            "rust" | "specialist_rust" => Ok(Self::Rust),
            "javascript" | "js" | "specialist_javascript" => Ok(Self::Javascript),
            "v1" => Ok(Self::V1),
            _ => Err(
                "loop_breaker_profile must be \"pooled_multilang\", \"python\", \"rust\", \"javascript\", or \"v1\""
                    .into(),
            ),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::PooledMultilang => "pooled_multilang",
            Self::Python => "python",
            Self::Rust => "rust",
            Self::Javascript => "javascript",
            Self::V1 => "v1",
        }
    }

    pub const fn threshold(self) -> f32 {
        match self {
            Self::V1 => LOOP_MICRO_THRESHOLD,
            Self::PooledMultilang | Self::Python | Self::Rust | Self::Javascript => {
                LOOP_MICRO_STAGE30_THRESHOLD
            }
        }
    }

    pub const fn consec_k(self) -> usize {
        match self {
            Self::V1 => LOOP_MICRO_CONSEC_K,
            Self::Python => LOOP_MICRO_STAGE30_PYTHON_CONSEC_K,
            Self::PooledMultilang | Self::Rust | Self::Javascript => LOOP_MICRO_STAGE30_CONSEC_K,
        }
    }

    pub const fn min_fire_t(self) -> usize {
        LOOP_MICRO_MIN_FIRE_T
    }

    pub const fn eval_stride(self) -> usize {
        LOOP_MICRO_EVAL_STRIDE
    }

    const fn weights(self) -> &'static weights::MicroLoopMlpWeights {
        match self {
            Self::PooledMultilang => &weights::WEIGHTS_POOLED_MULTILANG,
            Self::Python => &weights::WEIGHTS_PYTHON,
            Self::Rust => &weights::WEIGHTS_RUST,
            Self::Javascript => &weights::WEIGHTS_JAVASCRIPT,
            Self::V1 => &weights::WEIGHTS_V1,
        }
    }
}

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

/// Evaluates the selected embedded 5.25 KB (`24 -> 32 -> 16 -> 1`) micro-MLP profile on stack
/// arrays with zero heap allocations, returning `sigmoid(logit) in [0.0, 1.0]`.
pub fn score_loop_micro_mlp_profile(
    profile: LoopBreakerProfile,
    features: &[f32; LOOP_MICRO_FEATURE_DIM],
) -> f32 {
    let w = profile.weights();
    let mut x = [0.0f32; 24];
    for j in 0..24 {
        x[j] = (features[j] - w.mu[j]) / w.sd[j];
    }

    let mut h1 = [0.0f32; 32];
    for i in 0..32 {
        let mut acc = w.b1[i];
        let row = &w.w1[i];
        for j in 0..24 {
            acc += row[j] * x[j];
        }
        h1[i] = acc.max(0.0);
    }

    let mut h2 = [0.0f32; 16];
    for i in 0..16 {
        let mut acc = w.b2[i];
        let row = &w.w2[i];
        for j in 0..32 {
            acc += row[j] * h1[j];
        }
        h2[i] = acc.max(0.0);
    }

    let mut logit = w.b3;
    for j in 0..16 {
        logit += w.w3[j] * h2[j];
    }

    if logit >= 0.0 {
        1.0 / (1.0 + (-logit).exp())
    } else {
        let e = logit.exp();
        e / (1.0 + e)
    }
}

/// Evaluates the legacy `v1` (`196`-trace SWE-bench) embedded micro-MLP head on stack arrays.
/// Use [`score_loop_micro_mlp_profile`] to score a specific Stage 30 or legacy profile.
pub fn score_loop_micro_mlp(features: &[f32; LOOP_MICRO_FEATURE_DIM]) -> f32 {
    score_loop_micro_mlp_profile(LoopBreakerProfile::V1, features)
}

/// Configuration for the embedded 5.25 KB tokenizer-agnostic loop-detector micro-MLP.
#[derive(Clone, Copy, Debug)]
pub struct LearnedMicroLoopPolicy {
    pub profile: LoopBreakerProfile,
    pub threshold: f32,
    pub min_fire_t: usize,
    pub eval_stride: usize,
    pub consec_k: usize,
}

impl Default for LearnedMicroLoopPolicy {
    fn default() -> Self {
        Self::for_profile(LoopBreakerProfile::default())
    }
}

impl LearnedMicroLoopPolicy {
    /// Builds a calibrated policy for `profile` (`pooled_multilang` default, `python`, `rust`,
    /// `javascript`, or legacy `v1`).
    pub const fn for_profile(profile: LoopBreakerProfile) -> Self {
        Self {
            profile,
            threshold: profile.threshold(),
            min_fire_t: profile.min_fire_t(),
            eval_stride: profile.eval_stride(),
            consec_k: profile.consec_k(),
        }
    }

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
        let prob = score_loop_micro_mlp_profile(self.profile, &features);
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
    fn micro_mlp_separates_productive_from_degenerate_reasoning() {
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

        // Features of four recorded reasoning streams, and what the scorer of the training code says to
        // them. A loop made up by hand does not do here: its token mix is unlike all the head was trained
        // on (a vocabulary 3.7 standard deviations too small), and it gets 0.61.
        let recorded: [([f32; LOOP_MICRO_FEATURE_DIM], f32); 4] = [
            // 53632 tokens in: a loop
            (
                [
                    5.7108064, 0.8183594, 0.47070312, 0.28466797, 0.93633693, 0.9823616,
                    1.0986123, 1.0986123, 0.6931472, 0.2033195, 0.21076234, 0.018556701,
                    0.025641026, 0.19140625, 0.0032263594, 0.028482893, 0.37477988, 0.140915,
                    -0.346297, 0.010850626, 0.00390625, -0.026204422, 0.98993874, 9.439453,
                ],
                0.98826104,
            ),
            // 47488 tokens in: a loop
            (
                [
                    5.5352755, 0.7246094, 0.43554688, 0.29541016, 0.9236043, 0.9862812,
                    1.3862944, 0.6931472, 0.6931472, 0.30044842, 0.30044842, 0.06223176,
                    0.06223176, 0.26953125, 0.66345036, 0.42034265, 0.4990616, 0.5411446,
                    -0.07871895, 0.15801427, 0.16015625, -0.35919312, 0.85431147, 5.1730957,
                ],
                0.97459215,
            ),
            // 40960 tokens in: none
            (
                [
                    5.321928, 0.625, 0.38476562, 0.26416016, 0.95200783, 0.9735424,
                    1.0986123, 1.0986123, 1.0986123, 0.2284264, 0.2284264, 0.008403362,
                    0.008403362, 0.14453125, 0.30035335, 0.3310947, 0.49356613, 0.42945015,
                    -0.16247141, 0.12940495, 0.08984375, -0.3181969, 0.8723469, 5.090088,
                ],
                0.13639696,
            ),
            // 3456 tokens in: none
            (
                [
                    1.7548875, 0.052734375, 0.46484375, 0.24365234, 0.88148874, 0.8167565,
                    1.3862944, 1.7917595, 1.3862944, 0.21428572, 0.31944445, 0.014583333,
                    0.16267942, 0.19921875, 0.87686664, 0.50451463, 0.3998381, 0.64424884,
                    0.104676515, 0.19392754, 0.25, -0.43331248, 0.82011986, 5.2036133,
                ],
                2.5370398e-06,
            ),
        ];
        for (index, (features, expected)) in recorded.iter().enumerate() {
            let prob = score_loop_micro_mlp(features);
            assert!((prob - expected).abs() < 1e-4, "stream {index}: {prob}, reference {expected}");
            assert_eq!(prob >= LOOP_MICRO_THRESHOLD, index < 2, "stream {index}: {prob}");
        }
    }

    #[test]
    #[ignore = "requires FLARE_KVLINK_TEST_VECTORS (JSON file of the four recorded streams)"]
    fn golden_vectors_python_to_rust_parity() {
        let path = std::env::var_os("FLARE_KVLINK_TEST_VECTORS").unwrap();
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
