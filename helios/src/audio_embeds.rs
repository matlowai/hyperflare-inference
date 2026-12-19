/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Continuous BF16 audio/external embedding splice support over compiled `VisionFeatureState.arena`.
//!
//! When `audio_embeds_spans` is absent or empty on a request, callers bypass this module
//! completely so text-only execution remains bit-identical to stock Flare.

use std::sync::Arc;

use crate::{AdmissionError, Error, Result};

/// Default Qwen4 placeholder token ID (`<|endoftext|>`) used across spliced continuous spans
/// so Layer-1 PLE `_shift_right_ignore_eos` resets n-gram state cleanly at the audio boundary.
pub const DEFAULT_AUDIO_PLACEHOLDER_TOKEN_ID: u32 = 248_044;

/// Hard upper bound on continuous feature tokens per request (compiled `VisionFeatureState`
/// arena window is 16,384 tokens per feature slot).
pub const MAX_AUDIO_EMBED_TOKENS: usize = 16_384;

/// Resolved GPU memory layout of a compiled core's `VisionFeatureState` arena and metadata.
///
/// Populated during core loading from either explicit `execution_buffers` entries or by
/// cross-verifying the compiled `_inject` and `_injection_validate` CUDA graph kernel arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "server", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct VisionFeatureArenaLayout {
    /// Device base address of `VisionFeatureState.arena` (`bf16[feature_slots, features_per_request, hidden_size]`).
    pub arena_address: u64,
    /// Total validated byte capacity of the arena allocation starting at `arena_address`.
    pub arena_nbytes: usize,
    /// Device base address of `VisionFeatureState.generation` (`int64[max_active]`, indexed by request slot).
    pub feature_generation_address: u64,
    /// Device base address of `VisionFeatureState.count` (`int32[max_active]`, indexed by request slot).
    pub feature_count_address: u64,
    /// Number of concurrent feature slots (`image_concurrency`, e.g. `4`).
    pub feature_slots: usize,
    /// Maximum continuous feature tokens per slot (`16384`).
    pub features_per_request: usize,
    /// Hidden dimension width (`2048` for Qwen4-35B-A3B).
    pub hidden_size: usize,
    /// Maximum concurrent request slots (`max_active`, e.g. `8`).
    pub max_active: usize,
}

impl VisionFeatureArenaLayout {
    /// Byte stride between consecutive feature slots in `arena`.
    pub fn slot_stride_bytes(&self) -> Option<usize> {
        self.features_per_request
            .checked_mul(self.hidden_size)?
            .checked_mul(2)
    }

    /// Total required arena bytes across all `feature_slots`.
    pub fn required_arena_bytes(&self) -> Option<usize> {
        self.slot_stride_bytes()?.checked_mul(self.feature_slots)
    }

    /// Compute and bounds-check the target device addresses for staging `(request_slot, image_slot, bf16_bytes)`.
    pub fn staging_addresses(
        &self,
        request_slot: usize,
        image_slot: usize,
        num_tokens: usize,
        bf16_bytes_len: usize,
    ) -> Result<(u64, u64, u64)> {
        if request_slot >= self.max_active {
            return Err(format!(
                "external embed request slot {request_slot} exceeds max_active {}",
                self.max_active
            )
            .into());
        }
        if image_slot >= self.feature_slots {
            return Err(format!(
                "external embed image slot {image_slot} exceeds feature_slots {}",
                self.feature_slots
            )
            .into());
        }
        if num_tokens == 0 || num_tokens > self.features_per_request {
            return Err(format!(
                "external embed token count {num_tokens} outside 1..={}",
                self.features_per_request
            )
            .into());
        }
        let expected_bytes = num_tokens
            .checked_mul(self.hidden_size)
            .and_then(|v| v.checked_mul(2))
            .ok_or("external embed byte size overflow")?;
        if bf16_bytes_len != expected_bytes {
            return Err(format!(
                "external embed payload length {bf16_bytes_len} does not match expected {expected_bytes} bytes"
            )
            .into());
        }
        let slot_stride = self
            .slot_stride_bytes()
            .ok_or("vision feature arena stride overflow")?;
        let slot_offset = image_slot
            .checked_mul(slot_stride)
            .ok_or("vision feature arena slot offset overflow")?;
        let end_offset = slot_offset
            .checked_add(bf16_bytes_len)
            .ok_or("vision feature arena end offset overflow")?;
        if end_offset > self.arena_nbytes {
            return Err(format!(
                "external embed write [{slot_offset}..{end_offset}) exceeds arena capacity {}",
                self.arena_nbytes
            )
            .into());
        }
        let arena_dst = self
            .arena_address
            .checked_add(slot_offset as u64)
            .ok_or("vision feature arena address overflow")?;
        let gen_dst = self
            .feature_generation_address
            .checked_add((request_slot * std::mem::size_of::<i64>()) as u64)
            .ok_or("vision feature generation address overflow")?;
        let count_dst = self
            .feature_count_address
            .checked_add((request_slot * std::mem::size_of::<i32>()) as u64)
            .ok_or("vision feature count address overflow")?;
        Ok((arena_dst, gen_dst, count_dst))
    }
}

/// Wire DTO for one continuous BF16 audio/external embedding span in JSON requests
/// (`/v1/chat/completions`, `/v1/completions`, `/v1/kv/extract`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "server", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "server", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct AudioEmbedSpanInput {
    /// Explicit start token index into the prompt token array (mutually exclusive with `placeholder_tag`).
    #[cfg_attr(
        any(feature = "server", feature = "runtime-core"),
        serde(default, alias = "start_token_idx")
    )]
    pub start_idx: Option<usize>,
    /// Literal placeholder tag inside the rendered prompt text to expand into `num_tokens` slots
    /// (mutually exclusive with `start_idx`), e.g. `"<|chimera_audio_0|>"`.
    #[cfg_attr(any(feature = "server", feature = "runtime-core"), serde(default))]
    pub placeholder_tag: Option<String>,
    /// Number of continuous embedding vectors `T` in this span (`1 <= T <= features_per_request`).
    #[cfg_attr(
        any(feature = "server", feature = "runtime-core"),
        serde(alias = "n_tokens")
    )]
    pub num_tokens: usize,
    /// Hidden width per vector (must strictly equal the loaded core's `hidden_size`, e.g. `2048`).
    pub hidden_size: usize,
    /// Wire element dtype (strictly `"bf16"`).
    pub dtype: String,
    /// Base64-encoded raw little-endian row-major `[num_tokens, hidden_size]` BF16 bytes.
    #[cfg_attr(any(feature = "server", feature = "runtime-core"), serde(default))]
    pub data_b64: Option<String>,
    /// Optional loopback `/dev/shm/...` path containing raw little-endian `[num_tokens, hidden_size]` BF16 bytes.
    #[cfg_attr(any(feature = "server", feature = "runtime-core"), serde(default))]
    pub shm_path: Option<String>,
    /// Token ID written across the spliced span.
    /// - In `placeholder_tag` mode, defaults to `248044` (`<|endoftext|>`).
    /// - In explicit `start_idx` mode, `Some(id)` overwrites `tokens[start..end]`, while `None`
    ///   preserves the caller's existing token IDs (required for exact text-embedding identity equivalence).
    #[cfg_attr(any(feature = "server", feature = "runtime-core"), serde(default))]
    pub placeholder_token_id: Option<u32>,
}

/// Validated, contiguous BF16 embeddings ready for zero-copy HtoD DMA into `VisionFeatureState.arena`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedExternalEmbeds {
    pub num_tokens: usize,
    pub hidden_size: usize,
    pub bf16_bytes: Arc<Vec<u8>>,
    pub content_digest: [u8; 32],
}

fn invalid_audio(message: impl Into<String>) -> Error {
    Error::admission(AdmissionError::Invalid, message.into())
}

/// Validate that every 2-byte little-endian BF16 value in `bytes` is finite (neither NaN nor ±Inf).
pub fn validate_bf16_finite(bytes: &[u8]) -> Result<()> {
    if !bytes.len().is_multiple_of(2) {
        return Err(invalid_audio("BF16 payload byte length must be even"));
    }
    for (idx, chunk) in bytes.chunks_exact(2).enumerate() {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        // IEEE-754 bfloat16: exponent is bits [14:7] (mask 0x7F80). All-1s exponent => Inf or NaN.
        if (bits & 0x7F80) == 0x7F80 {
            let kind = if (bits & 0x007F) == 0 { "Inf" } else { "NaN" };
            return Err(invalid_audio(format!(
                "audio_embeds_spans BF16 payload contains non-finite value ({kind}, bits=0x{bits:04x}) at element {idx}"
            )));
        }
    }
    Ok(())
}

/// Decode and strictly validate a single `AudioEmbedSpanInput`'s raw BF16 payload bytes.
#[cfg(feature = "server")]
pub fn decode_span_bytes(
    span: &AudioEmbedSpanInput,
    expected_hidden_size: usize,
    max_feature_tokens: usize,
) -> Result<Vec<u8>> {
    use base64::Engine as _;

    if span.num_tokens == 0 {
        return Err(invalid_audio("audio_embeds_spans entry must have num_tokens >= 1"));
    }
    let cap = max_feature_tokens.min(MAX_AUDIO_EMBED_TOKENS);
    if span.num_tokens > cap {
        return Err(invalid_audio(format!(
            "audio_embeds_spans num_tokens {} exceeds arena capacity {cap}",
            span.num_tokens
        )));
    }
    if span.hidden_size != expected_hidden_size {
        return Err(invalid_audio(format!(
            "audio_embeds_spans hidden_size {} does not match model hidden_size {expected_hidden_size}",
            span.hidden_size
        )));
    }
    if span.dtype != "bf16" {
        return Err(invalid_audio(format!(
            "audio_embeds_spans dtype {:?} is unsupported; expected \"bf16\"",
            span.dtype
        )));
    }
    let expected_bytes = span
        .num_tokens
        .checked_mul(expected_hidden_size)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| invalid_audio("audio_embeds_spans byte size overflow"))?;

    let raw = match (&span.data_b64, &span.shm_path) {
        (Some(b64), None) => base64::engine::general_purpose::STANDARD
            .decode(b64.as_bytes())
            .map_err(|e| invalid_audio(format!("invalid audio_embeds_spans data_b64: {e}")))?,
        (None, Some(path)) => {
            if !path.starts_with("/dev/shm/") || path.contains("..") {
                return Err(invalid_audio(
                    "audio_embeds_spans shm_path must be a clean path under /dev/shm/",
                ));
            }
            let meta = std::fs::metadata(path).map_err(|e| {
                invalid_audio(format!("failed to stat audio_embeds_spans shm_path {path:?}: {e}"))
            })?;
            if meta.len() as usize != expected_bytes {
                return Err(invalid_audio(format!(
                    "audio_embeds_spans shm_path length {} does not match expected {expected_bytes} bytes",
                    meta.len()
                )));
            }
            std::fs::read(path).map_err(|e| {
                invalid_audio(format!("failed to read audio_embeds_spans shm_path {path:?}: {e}"))
            })?
        }
        (Some(_), Some(_)) => {
            return Err(invalid_audio(
                "audio_embeds_spans entry must specify exactly one of data_b64 or shm_path, not both",
            ));
        }
        (None, None) => {
            return Err(invalid_audio(
                "audio_embeds_spans entry must specify data_b64 or shm_path",
            ));
        }
    };

    if raw.len() != expected_bytes {
        return Err(invalid_audio(format!(
            "audio_embeds_spans byte length {} does not match num_tokens({}) * hidden_size({}) * 2 = {expected_bytes}",
            raw.len(),
            span.num_tokens,
            expected_hidden_size
        )));
    }
    validate_bf16_finite(&raw)?;
    Ok(raw)
}

#[cfg(feature = "server")]
fn span_conditioning_identity(
    span_start: usize,
    num_tokens: usize,
    hidden_size: usize,
    bf16_bytes: &[u8],
) -> [u8; 32] {
    use sha2::{Digest, Sha256};

    let mut hasher = Sha256::new();
    hasher.update(b"flare-chimera-audio-embeds-v1\0");
    hasher.update((span_start as u64).to_le_bytes());
    hasher.update((num_tokens as u64).to_le_bytes());
    hasher.update((hidden_size as u64).to_le_bytes());
    hasher.update(bf16_bytes);
    hasher.finalize().into()
}

/// Find the first non-overlapping occurrence of `needle` inside `haystack` starting at `from`.
#[cfg(feature = "server")]
fn find_token_subsequence(haystack: &[u32], needle: &[u32], from: usize) -> Option<usize> {
    if needle.is_empty() || from + needle.len() > haystack.len() {
        return None;
    }
    haystack[from..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|rel| from + rel)
}

/// Splice validated `audio_embeds_spans` into a `PreparedInput` (used by `/v1/chat/completions`,
/// `/v1/completions`, and `/v1/kv/extract`).
///
/// Guarantees:
/// - Empty `spans` is an immediate no-op (zero allocation, bit-exact stock path).
/// - Fail-closed `AdmissionError::Invalid` (`HTTP 400`) on non-vision-arena models, bad shape,
///   bad dtype, non-finite BF16, out-of-bounds indices, overlapping spans, missing placeholder
///   tags, arena overflow (`total_tokens > max_feature_tokens`), or image+audio collision.
/// - Emits domain-separated SHA-256 `ConditioningEvent`s at each span start so prefix caching
///   never aliases text-only or differently-conditioned prompts.
#[cfg(feature = "server")]
pub fn apply_audio_embed_spans(
    prepared: &mut crate::model::PreparedInput,
    rendered_text: Option<&str>,
    encode_fn: Option<&dyn Fn(&str, bool) -> Result<Vec<u32>>>,
    spans: &[AudioEmbedSpanInput],
    expected_hidden_size: Option<usize>,
    max_feature_tokens: usize,
    vocabulary: usize,
    position_dimensions: usize,
) -> Result<()> {
    use sha2::{Digest, Sha256};

    if spans.is_empty() {
        return Ok(());
    }
    let expected_hidden = expected_hidden_size.ok_or_else(|| {
        invalid_audio(
            "audio_embeds_spans is not supported by this model core (no compiled vision feature arena)",
        )
    })?;
    if max_feature_tokens == 0 {
        return Err(invalid_audio(
            "audio_embeds_spans requires a model core with compiled vision feature arena slots",
        ));
    }
    if !prepared.conditioned_inputs.is_empty()
        || prepared.data.vision_token_indices.iter().any(|&v| v >= 0)
    {
        return Err(invalid_audio(
            "audio_embeds_spans cannot be combined with image inputs in the same request",
        ));
    }

    let feature_cap = max_feature_tokens.min(MAX_AUDIO_EMBED_TOKENS);
    let mut total_tokens = 0usize;
    let mut decoded_spans: Vec<(&AudioEmbedSpanInput, Vec<u8>)> = Vec::with_capacity(spans.len());
    let mut has_tag_mode = false;
    let mut has_idx_mode = false;
    for span in spans {
        match (&span.start_idx, &span.placeholder_tag) {
            (Some(_), Some(_)) => {
                return Err(invalid_audio(
                    "audio_embeds_spans entry cannot specify both start_idx and placeholder_tag",
                ));
            }
            (None, None) => {
                return Err(invalid_audio(
                    "audio_embeds_spans entry must specify either start_idx or placeholder_tag",
                ));
            }
            (Some(_), None) => has_idx_mode = true,
            (None, Some(tag)) => {
                if tag.is_empty() {
                    return Err(invalid_audio(
                        "audio_embeds_spans placeholder_tag must be nonempty",
                    ));
                }
                has_tag_mode = true;
            }
        }
        if let Some(tok_id) = span.placeholder_token_id {
            if tok_id as usize >= vocabulary {
                return Err(invalid_audio(format!(
                    "audio_embeds_spans placeholder_token_id {tok_id} exceeds model vocabulary {vocabulary}"
                )));
            }
        }
        total_tokens = total_tokens
            .checked_add(span.num_tokens)
            .ok_or_else(|| invalid_audio("audio_embeds_spans total token count overflow"))?;
        if total_tokens > feature_cap {
            return Err(invalid_audio(format!(
                "audio_embeds_spans total tokens {total_tokens} exceeds arena capacity {feature_cap}"
            )));
        }
        let bytes = decode_span_bytes(span, expected_hidden, feature_cap)?;
        decoded_spans.push((span, bytes));
    }

    if has_tag_mode && has_idx_mode {
        return Err(invalid_audio(
            "audio_embeds_spans cannot mix start_idx and placeholder_tag modes in one request",
        ));
    }

    // Track (span_start, num_tokens, bytes) after expansion/placement.
    let mut placed_spans: Vec<(usize, usize, Vec<u8>)> = Vec::with_capacity(decoded_spans.len());

    if has_idx_mode {
        // Explicit token-index overwrite mode (Probe 1 & Probe 2).
        let prompt_len = prepared.tokens.len();
        let mut ordered: Vec<(usize, &AudioEmbedSpanInput, Vec<u8>)> = decoded_spans
            .into_iter()
            .map(|(s, b)| (s.start_idx.unwrap(), s, b))
            .collect();
        ordered.sort_by_key(|(start, _, _)| *start);

        let mut prev_end = 0usize;
        for (start, span, bytes) in ordered {
            let end = start
                .checked_add(span.num_tokens)
                .ok_or_else(|| invalid_audio("audio_embeds_spans start_idx + num_tokens overflow"))?;
            if end > prompt_len {
                return Err(invalid_audio(format!(
                    "audio_embeds_spans range [{start}..{end}) exceeds prompt length {prompt_len}"
                )));
            }
            if start < prev_end {
                return Err(invalid_audio(format!(
                    "audio_embeds_spans ranges overlap at token index {start} (previous span ended at {prev_end})"
                )));
            }
            prev_end = end;
            if let Some(tok_id) = span.placeholder_token_id {
                for tok in &mut prepared.tokens[start..end] {
                    *tok = tok_id;
                }
            }
            placed_spans.push((start, span.num_tokens, bytes));
        }
    } else {
        // Placeholder tag expansion mode (ChatML / text prompts with e.g. "<|chimera_audio_0|>").
        let encode = encode_fn.ok_or_else(|| {
            invalid_audio("placeholder_tag mode requires a tokenizer frontend")
        })?;
        // First attempt token-space replacement; if BPE merged a tag boundary with surrounding text,
        // fall back to splitting `rendered_text` cleanly on each tag and re-encoding around it.
        let mut token_space_matches: Option<Vec<(usize, usize)>> = Some(Vec::with_capacity(decoded_spans.len()));
        let mut cursor = 0usize;
        for (span, _) in &decoded_spans {
            let tag = span.placeholder_tag.as_deref().unwrap();
            let tag_tokens = encode(tag, false)?;
            if let Some(pos) = find_token_subsequence(&prepared.tokens, &tag_tokens, cursor) {
                if let Some(matches) = token_space_matches.as_mut() {
                    matches.push((pos, tag_tokens.len()));
                }
                cursor = pos + tag_tokens.len();
            } else {
                token_space_matches = None;
                break;
            }
        }

        if let Some(matches) = token_space_matches {
            let mut new_tokens = Vec::with_capacity(prepared.tokens.len() + total_tokens);
            let mut new_expansions = Vec::with_capacity(decoded_spans.len());
            let mut src_pos = 0usize;
            for ((orig_pos, orig_len), (span, bytes)) in matches.into_iter().zip(decoded_spans) {
                new_tokens.extend_from_slice(&prepared.tokens[src_pos..orig_pos]);
                let dst_start = new_tokens.len();
                let fill_id = span
                    .placeholder_token_id
                    .unwrap_or(DEFAULT_AUDIO_PLACEHOLDER_TOKEN_ID);
                if fill_id as usize >= vocabulary {
                    return Err(invalid_audio(format!(
                        "audio_embeds_spans placeholder_token_id {fill_id} exceeds model vocabulary {vocabulary}"
                    )));
                }
                new_tokens.resize(dst_start + span.num_tokens, fill_id);
                if span.num_tokens >= orig_len {
                    new_expansions.push((orig_pos, span.num_tokens - orig_len));
                }
                placed_spans.push((dst_start, span.num_tokens, bytes));
                src_pos = orig_pos + orig_len;
            }
            new_tokens.extend_from_slice(&prepared.tokens[src_pos..]);
            prepared.tokens = new_tokens;
            prepared.token_expansions.extend(new_expansions);
        } else {
            // Text-space split fallback when BPE merges tag delimiters with adjacent whitespace.
            let text = rendered_text.ok_or_else(|| {
                invalid_audio("audio_embeds_spans placeholder_tag not found in prompt")
            })?;
            let mut new_tokens = Vec::with_capacity(prepared.tokens.len() + total_tokens);
            let mut byte_cursor = 0usize;
            for (span, bytes) in decoded_spans {
                let tag = span.placeholder_tag.as_deref().unwrap();
                let rel = text[byte_cursor..].find(tag).ok_or_else(|| {
                    invalid_audio(format!(
                        "audio_embeds_spans placeholder_tag {tag:?} not found in rendered prompt"
                    ))
                })?;
                let abs_pos = byte_cursor + rel;
                if abs_pos > byte_cursor {
                    new_tokens.extend(encode(&text[byte_cursor..abs_pos], true)?);
                }
                let dst_start = new_tokens.len();
                let fill_id = span
                    .placeholder_token_id
                    .unwrap_or(DEFAULT_AUDIO_PLACEHOLDER_TOKEN_ID);
                if fill_id as usize >= vocabulary {
                    return Err(invalid_audio(format!(
                        "audio_embeds_spans placeholder_token_id {fill_id} exceeds model vocabulary {vocabulary}"
                    )));
                }
                new_tokens.resize(dst_start + span.num_tokens, fill_id);
                placed_spans.push((dst_start, span.num_tokens, bytes));
                byte_cursor = abs_pos + tag.len();
            }
            if byte_cursor < text.len() {
                new_tokens.extend(encode(&text[byte_cursor..], true)?);
            }
            prepared.tokens = new_tokens;
        }
    }

    // Build contiguous BF16 arena buffer, vision_token_indices, 1D sequential positions, and
    // prefix-cache ConditioningEvents.
    let final_len = prepared.tokens.len();
    if position_dimensions > 0 {
        prepared.data.positions = (0..final_len).map(|p| [p as i64; 3]).collect();
    }
    prepared.data.vision_token_indices = vec![-1i32; final_len];

    let total_bytes = total_tokens
        .checked_mul(expected_hidden)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| invalid_audio("audio_embeds_spans total byte size overflow"))?;
    let mut contiguous = Vec::with_capacity(total_bytes);
    let mut overall_hasher = Sha256::new();
    overall_hasher.update(b"flare-chimera-audio-embeds-bundle-v1\0");

    let mut feature_cursor = 0i32;
    for (span_start, span_len, bytes) in placed_spans {
        let identity = span_conditioning_identity(span_start, span_len, expected_hidden, &bytes);
        overall_hasher.update(identity);
        prepared.conditioning.push(crate::cache::ConditioningEvent {
            position: span_start as u64,
            identity,
        });
        for offset in 0..span_len {
            prepared.data.vision_token_indices[span_start + offset] = feature_cursor;
            feature_cursor += 1;
        }
        contiguous.extend_from_slice(&bytes);
    }
    prepared.conditioning.sort_by_key(|e| e.position);
    prepared.data.external_embeds = Some(PreparedExternalEmbeds {
        num_tokens: total_tokens,
        hidden_size: expected_hidden,
        bf16_bytes: Arc::new(contiguous),
        content_digest: overall_hasher.finalize().into(),
    });
    Ok(())
}

#[cfg(all(test, feature = "server"))]
mod tests {
    use super::*;
    use base64::Engine as _;

    fn bf16_bytes_from_f32(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * 2);
        for &v in values {
            let bits = (v.to_bits() >> 16) as u16;
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out
    }

    fn make_prepared(tokens: Vec<u32>) -> crate::model::PreparedInput {
        let n = tokens.len();
        crate::model::PreparedInput {
            tokens,
            token_expansions: Vec::new(),
            data: crate::model::PromptData {
                positions: (0..n).map(|p| [p as i64; 3]).collect(),
                vision_token_indices: vec![-1; n],
                spans: Vec::new(),
                ..Default::default()
            },
            conditioning: Vec::new(),
            conditioned_inputs: Vec::new(),
        }
    }

    #[test]
    fn zero_audio_spans_is_bit_exact_noop() {
        let mut prep = make_prepared(vec![10, 20, 30, 40]);
        let before_tokens = prep.tokens.clone();
        let before_pos = prep.data.positions.clone();
        let before_vis = prep.data.vision_token_indices.clone();
        apply_audio_embed_spans(&mut prep, None, None, &[], None, 0, 248_320, 3).unwrap();
        assert_eq!(prep.tokens, before_tokens);
        assert_eq!(prep.data.positions, before_pos);
        assert_eq!(prep.data.vision_token_indices, before_vis);
        assert!(prep.conditioning.is_empty());
        assert!(prep.data.external_embeds.is_none());
    }

    #[test]
    fn json_parse_and_fail_closed_validation() {
        let hidden = 4;
        let good_bytes = bf16_bytes_from_f32(&[0.5, -1.0, 2.25, 0.0, 1.0, 0.25, -0.5, 3.0]);
        let good_b64 = base64::engine::general_purpose::STANDARD.encode(&good_bytes);

        // JSON alias support (n_tokens / start_token_idx)
        let json_str = format!(
            r#"{{"start_token_idx": 1, "n_tokens": 2, "hidden_size": 4, "dtype": "bf16", "data_b64": "{good_b64}"}}"#
        );
        let span: AudioEmbedSpanInput = serde_json::from_str(&json_str).unwrap();
        assert_eq!(span.start_idx, Some(1));
        assert_eq!(span.num_tokens, 2);

        // Good explicit start_idx preserves original token_ids when placeholder_token_id is None
        let mut prep = make_prepared(vec![100, 101, 102, 103]);
        apply_audio_embed_spans(&mut prep, None, None, &[span.clone()], Some(hidden), 16384, 248_320, 3)
            .unwrap();
        assert_eq!(prep.tokens, vec![100, 101, 102, 103]);
        assert_eq!(prep.data.vision_token_indices, vec![-1, 0, 1, -1]);
        assert_eq!(prep.conditioning.len(), 1);
        assert_eq!(prep.conditioning[0].position, 1);
        let embeds = prep.data.external_embeds.as_ref().unwrap();
        assert_eq!(embeds.num_tokens, 2);
        assert_eq!(embeds.hidden_size, hidden);
        assert_eq!(embeds.bf16_bytes.as_slice(), good_bytes.as_slice());

        // Bad hidden_size -> rejected
        let mut bad_hidden = span.clone();
        bad_hidden.hidden_size = 8;
        let err = apply_audio_embed_spans(
            &mut make_prepared(vec![1, 2, 3, 4]),
            None,
            None,
            &[bad_hidden],
            Some(hidden),
            16384,
            248_320,
            3,
        )
        .unwrap_err();
        assert!(err.to_string().contains("hidden_size"), "{err}");

        // Bad dtype -> rejected
        let mut bad_dtype = span.clone();
        bad_dtype.dtype = "fp16".into();
        let err = apply_audio_embed_spans(
            &mut make_prepared(vec![1, 2, 3, 4]),
            None,
            None,
            &[bad_dtype],
            Some(hidden),
            16384,
            248_320,
            3,
        )
        .unwrap_err();
        assert!(err.to_string().contains("dtype"), "{err}");

        // Truncated bytes -> rejected
        let mut bad_len = span.clone();
        bad_len.data_b64 = Some(base64::engine::general_purpose::STANDARD.encode(&good_bytes[..6]));
        let err = apply_audio_embed_spans(
            &mut make_prepared(vec![1, 2, 3, 4]),
            None,
            None,
            &[bad_len],
            Some(hidden),
            16384,
            248_320,
            3,
        )
        .unwrap_err();
        assert!(err.to_string().contains("byte length"), "{err}");

        // NaN BF16 -> rejected
        let mut nan_bytes = good_bytes.clone();
        nan_bytes[2..4].copy_from_slice(&0x7FC0u16.to_le_bytes()); // qNaN
        let mut bad_nan = span.clone();
        bad_nan.data_b64 = Some(base64::engine::general_purpose::STANDARD.encode(&nan_bytes));
        let err = apply_audio_embed_spans(
            &mut make_prepared(vec![1, 2, 3, 4]),
            None,
            None,
            &[bad_nan],
            Some(hidden),
            16384,
            248_320,
            3,
        )
        .unwrap_err();
        assert!(err.to_string().contains("NaN"), "{err}");

        // +Inf BF16 -> rejected
        let mut inf_bytes = good_bytes.clone();
        inf_bytes[4..6].copy_from_slice(&0x7F80u16.to_le_bytes()); // +Inf
        let mut bad_inf = span.clone();
        bad_inf.data_b64 = Some(base64::engine::general_purpose::STANDARD.encode(&inf_bytes));
        let err = apply_audio_embed_spans(
            &mut make_prepared(vec![1, 2, 3, 4]),
            None,
            None,
            &[bad_inf],
            Some(hidden),
            16384,
            248_320,
            3,
        )
        .unwrap_err();
        assert!(err.to_string().contains("Inf"), "{err}");

        // Out-of-bounds start_idx + num_tokens > prompt_len -> rejected
        let mut oob = span.clone();
        oob.start_idx = Some(3);
        let err = apply_audio_embed_spans(
            &mut make_prepared(vec![1, 2, 3, 4]),
            None,
            None,
            &[oob],
            Some(hidden),
            16384,
            248_320,
            3,
        )
        .unwrap_err();
        assert!(err.to_string().contains("exceeds prompt length"), "{err}");

        // Overflow > 16384 -> rejected
        let overflow = AudioEmbedSpanInput {
            start_idx: Some(0),
            placeholder_tag: None,
            num_tokens: MAX_AUDIO_EMBED_TOKENS + 1,
            hidden_size: hidden,
            dtype: "bf16".into(),
            data_b64: Some(good_b64.clone()),
            shm_path: None,
            placeholder_token_id: None,
        };
        let err = apply_audio_embed_spans(
            &mut make_prepared(vec![1; MAX_AUDIO_EMBED_TOKENS + 2]),
            None,
            None,
            &[overflow],
            Some(hidden),
            MAX_AUDIO_EMBED_TOKENS,
            248_320,
            3,
        )
        .unwrap_err();
        assert!(err.to_string().contains("arena capacity"), "{err}");

        // Non-vision-arena model -> rejected
        let err = apply_audio_embed_spans(
            &mut make_prepared(vec![1, 2, 3, 4]),
            None,
            None,
            &[span],
            None,
            0,
            248_320,
            3,
        )
        .unwrap_err();
        assert!(err.to_string().contains("no compiled vision feature arena"), "{err}");
    }

    #[test]
    fn prefix_cache_hash_isolates_same_tokens_with_different_bf16_payloads() {
        let hidden = 4;
        let tokens: Vec<u32> = (10..150).collect();
        let bytes_a = bf16_bytes_from_f32(&[0.1; 16]);
        let bytes_b = bf16_bytes_from_f32(&[0.2; 16]);
        let make_span = |bytes: &[u8]| AudioEmbedSpanInput {
            start_idx: Some(5),
            placeholder_tag: None,
            num_tokens: 4,
            hidden_size: hidden,
            dtype: "bf16".into(),
            data_b64: Some(base64::engine::general_purpose::STANDARD.encode(bytes)),
            shm_path: None,
            placeholder_token_id: None,
        };

        let mut prep_text = make_prepared(tokens.clone());
        let mut prep_a = make_prepared(tokens.clone());
        let mut prep_b = make_prepared(tokens.clone());
        let mut prep_a2 = make_prepared(tokens.clone());

        apply_audio_embed_spans(&mut prep_text, None, None, &[], Some(hidden), 16384, 248_320, 3)
            .unwrap();
        apply_audio_embed_spans(
            &mut prep_a,
            None,
            None,
            &[make_span(&bytes_a)],
            Some(hidden),
            16384,
            248_320,
            3,
        )
        .unwrap();
        apply_audio_embed_spans(
            &mut prep_a2,
            None,
            None,
            &[make_span(&bytes_a)],
            Some(hidden),
            16384,
            248_320,
            3,
        )
        .unwrap();
        apply_audio_embed_spans(
            &mut prep_b,
            None,
            None,
            &[make_span(&bytes_b)],
            Some(hidden),
            16384,
            248_320,
            3,
        )
        .unwrap();

        let id = [42u8; 32];
        let mut h_text = crate::cache::PrefixHistory::new(id);
        let mut h_a = crate::cache::PrefixHistory::new(id);
        let mut h_a2 = crate::cache::PrefixHistory::new(id);
        let mut h_b = crate::cache::PrefixHistory::new(id);
        h_text.append(&prep_text.tokens, &prep_text.conditioning).unwrap();
        h_a.append(&prep_a.tokens, &prep_a.conditioning).unwrap();
        h_a2.append(&prep_a2.tokens, &prep_a2.conditioning).unwrap();
        h_b.append(&prep_b.tokens, &prep_b.conditioning).unwrap();

        // Identical tokens + identical audio payload -> identical cache keys
        assert_eq!(h_a.aligned_boundaries(), h_a2.aligned_boundaries());
        assert_eq!(h_a.key_at(tokens.len() as u64), h_a2.key_at(tokens.len() as u64));

        // Text-only vs audio payload -> strictly DIFFERENT cache keys
        assert_ne!(h_text.aligned_boundaries()[0], h_a.aligned_boundaries()[0]);
        assert_ne!(h_text.key_at(tokens.len() as u64), h_a.key_at(tokens.len() as u64));

        // Same tokens + different BF16 payloads -> strictly DIFFERENT cache keys (zero aliasing!)
        assert_ne!(h_a.aligned_boundaries()[0], h_b.aligned_boundaries()[0]);
        assert_ne!(h_a.aligned_boundaries()[1], h_b.aligned_boundaries()[1]);
        assert_ne!(h_a.key_at(tokens.len() as u64), h_b.key_at(tokens.len() as u64));
    }

    #[test]
    fn placeholder_tag_expansion_updates_tokens_positions_and_indices() {
        let hidden = 4;
        let bytes = bf16_bytes_from_f32(&[0.5; 12]); // 3 tokens * 4 hidden
        let span = AudioEmbedSpanInput {
            start_idx: None,
            placeholder_tag: Some("<|chimera_audio_0|>".into()),
            num_tokens: 3,
            hidden_size: hidden,
            dtype: "bf16".into(),
            data_b64: Some(base64::engine::general_purpose::STANDARD.encode(&bytes)),
            shm_path: None,
            placeholder_token_id: None, // defaults to 248044
        };
        // Simulate tokens where tag encodes to [900, 901]
        let mut prep = make_prepared(vec![1, 2, 900, 901, 3, 4]);
        let fake_encode = |s: &str, _special: bool| -> Result<Vec<u32>> {
            if s == "<|chimera_audio_0|>" {
                Ok(vec![900, 901])
            } else {
                Ok(vec![77])
            }
        };
        apply_audio_embed_spans(
            &mut prep,
            Some("hi<|chimera_audio_0|>bye"),
            Some(&fake_encode),
            &[span],
            Some(hidden),
            16384,
            248_320,
            3,
        )
        .unwrap();
        assert_eq!(
            prep.tokens,
            vec![
                1,
                2,
                DEFAULT_AUDIO_PLACEHOLDER_TOKEN_ID,
                DEFAULT_AUDIO_PLACEHOLDER_TOKEN_ID,
                DEFAULT_AUDIO_PLACEHOLDER_TOKEN_ID,
                3,
                4
            ]
        );
        assert_eq!(prep.data.vision_token_indices, vec![-1, -1, 0, 1, 2, -1, -1]);
        assert_eq!(
            prep.data.positions,
            (0..7).map(|p| [p as i64; 3]).collect::<Vec<_>>()
        );
        assert_eq!(prep.token_expansions, vec![(2, 1)]);
    }

    #[test]
    fn layout_staging_addresses_and_bounds() {
        let layout = VisionFeatureArenaLayout {
            arena_address: 0x1000_0000,
            arena_nbytes: 4 * 16384 * 2048 * 2,
            feature_generation_address: 0x2000_0000,
            feature_count_address: 0x2000_1000,
            feature_slots: 4,
            features_per_request: 16384,
            hidden_size: 2048,
            max_active: 8,
        };
        let (arena, feat_gen, cnt) = layout.staging_addresses(3, 2, 10, 10 * 2048 * 2).unwrap();
        assert_eq!(arena, 0x1000_0000 + (2 * 16384 * 2048 * 2) as u64);
        assert_eq!(feat_gen, 0x2000_0000 + (3 * 8) as u64);
        assert_eq!(cnt, 0x2000_1000 + (3 * 4) as u64);
        assert!(layout.staging_addresses(8, 0, 10, 10 * 2048 * 2).is_err());
        assert!(layout.staging_addresses(0, 4, 10, 10 * 2048 * 2).is_err());
        assert!(layout.staging_addresses(0, 0, 10, 10 * 2048 * 2 - 2).is_err());
    }
}
