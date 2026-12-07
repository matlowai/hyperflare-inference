/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Offline Phase 3 verification tests for KVLink on Helios/Flare:
//! 1. 0-spill SM120 cubin contains all 8 kernels (4 legacy + 4 batched).
//! 2. Exact `DECAY_BLEND` batch weight equivalence with sequential fold.
//! 3. `StateRowKvLinkLayout` detects all 10 QSA layers' `(raw_positions, raw_rope, raw_anchor)`
//!    fields and invalidates them (`-1i64` / `(total_tokens - 1).max(0)`) while preserving `conv1d`.
//! 4. Hardened non-overlapping `ThinkLoopDetector` + `ReasoningLoopPolicy` micro-model seam
//!    (ignores short code quotes & self-overlapping whitespace; catches 24-tok x 6 loops >= 8192).
//! 5. Native `pos = 0` ChatML framing (`chat_prefix_system` + `kvlink_tail_only: true`) via
//!    Helios's own `Frontend` with strict Guard C (`encode_ordinary` / `parse_special = false`).

use flare_helios::{
    cache::StateSnapshot,
    frontend::{Asset, Frontend, FrontendAssets},
    kvlink::{
        BpeValidPagePadder, BrickRecord, BrickRegistry, CODEC_ENCODING_BFLOAT16,
        CODEC_ENCODING_BYTES, CODEC_ENCODING_FLOAT32_MATRIX_128, ComposeMode,
        DEFAULT_DECAY_BLEND_GAMMA, KVB2_FP8_MROPE_SHIFT_CUBIN, KvEvictRequest, KvEvictResponse,
        KvExtractRequest, StateRowKvLinkLayout, compose_gdn_state_host,
        compose_state_row_bytes_host, decay_blend_batch_weights, pad_to_page_alignment_bpe_valid,
        validate_cubin_elf,
    },
    model::VisionCapabilities,
    scheduler::{RequestScheduler, SchedulerCapabilities, SchedulerLimits},
    server::{
        DeterministicNgramLoopPolicy, LOOP_BREAKER_CHECK_STRIDE, LOOP_BREAKER_MIN_REPS,
        LOOP_BREAKER_MIN_TOKENS, LOOP_BREAKER_NGRAM, LOOP_BREAKER_WINDOW, LOOP_MICRO_CONSEC_K,
        LOOP_MICRO_EVAL_STRIDE, LOOP_MICRO_FEATURE_DIM, LOOP_MICRO_MIN_FIRE_T,
        LOOP_MICRO_THRESHOLD, LearnedMicroLoopPolicy, LoopPolicyContext, ReasoningLoopPolicy,
        ThinkLoopDetector, compute_logprob_step_stats, decode_chat_options, extract_loop_features,
        has_token_ngram_loop, render_chat_prefix_for_system, render_kvlink_chat_tail,
        score_loop_micro_mlp,
    },
};
use flare_selene::{CacheGeometry, Plane, geometry::CodecField};
use serde_json::{Map, json};
use sha2::{Digest, Sha256};

fn build_chatml_test_frontend() -> (tempfile::TempDir, Frontend) {
    let dir = tempfile::tempdir().unwrap();

    // Minimal HuggingFace WordLevel tokenizer JSON with WhitespaceSplit pre-tokenizer and
    // Qwen4 ChatML added special tokens (`<|im_start|>`, `<|im_end|>`, `<think>`).
    let tokenizer_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 100, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 101, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 102, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": {
                "<unk>": 0,
                "system": 1,
                "user": 2,
                "assistant": 3,
                "You": 4,
                "are": 5,
                "helpful": 6,
                "Fix": 7,
                "the": 8,
                "bug": 9,
                "in": 10,
                "auth.rs": 11,
                "literal": 12
            },
            "unk_token": "<unk>"
        }
    });
    let tok_bytes = serde_json::to_vec(&tokenizer_json).unwrap();
    let tpl_bytes = concat!(
        "{% for m in messages %}",
        "{% mark %}<|im_start|> {{ m.role }} {{ m.content }} <|im_end|> ",
        "{% endfor %}",
        "<|im_start|> assistant <think> "
    )
    .as_bytes()
    .to_vec();

    let write_asset = |name: &str, bytes: &[u8]| {
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        Asset {
            path,
            range: None,
            sha256: format!("{:x}", Sha256::digest(bytes)),
        }
    };

    let frontend = Frontend::load(
        FrontendAssets {
            tokenizer: write_asset("tokenizer.json", &tok_bytes),
            tokens: Default::default(),
            chat_template: Some(write_asset("chat_template.jinja", &tpl_bytes)),
        },
        Map::new(),
    )
    .unwrap();
    (dir, frontend)
}

#[test]
fn phase3_cubin_has_all_8_kernels_and_decay_blend_batch_equivalence() {
    let info = validate_cubin_elf(KVB2_FP8_MROPE_SHIFT_CUBIN).unwrap();
    assert_eq!(info.elf_class, 2);
    assert_eq!(info.elf_data, 1);
    assert_eq!(info.machine, 190);
    for sym in [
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
                .windows(sym.len())
                .any(|w| w == sym),
            "missing SM120 kernel symbol {}",
            String::from_utf8_lossy(sym)
        );
    }

    // Verify single-pass batched weights match sequential DecayBlend(gamma=0.65) fold.
    let mode = ComposeMode::DecayBlend {
        gamma: DEFAULT_DECAY_BLEND_GAMMA,
    };
    let bricks = [
        [1.5f32, -3.0, 2.0, 7.0],
        [-2.0, 4.5, 1.0, -0.5],
        [3.25, 0.75, -5.0, 2.5],
        [0.5, -1.25, 4.0, 6.0],
    ];
    let weights = decay_blend_batch_weights(bricks.len(), mode);
    assert_eq!(weights.len(), 4);
    assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-6);

    let mut seq = bricks[0];
    for brick in &bricks[1..] {
        let prev = seq;
        compose_gdn_state_host(&mut seq, Some(&prev), Some(brick), mode, 1.0);
    }
    let mut batched = [0.0f32; 4];
    for (w, brick) in weights.iter().zip(&bricks) {
        for i in 0..4 {
            batched[i] += w * brick[i];
        }
    }
    for i in 0..4 {
        assert!((batched[i] - seq[i]).abs() < 1e-4);
    }
}

#[test]
fn phase3_qsa_raw_ring_invalidation_and_anchor_stamping_across_10_layers() {
    let mut fields = Vec::new();
    let mut offset = 0u64;
    let mut push = |len: u64, encoding: u32| -> u64 {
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

    let gdn0_rec = push(64, CODEC_ENCODING_FLOAT32_MATRIX_128);
    let gdn0_conv = push(64, 20);
    let _ple = push(128, 32);
    let _last_h = push(64, CODEC_ENCODING_BFLOAT16);
    let consumed_off = push(8, CODEC_ENCODING_BYTES);
    let _ple_hist = push(16, CODEC_ENCODING_BYTES);
    let rope_delta_off = push(8, CODEC_ENCODING_BYTES);

    let mut qsa_pos_spans = Vec::new();
    let mut qsa_anchors = Vec::new();
    for _ in 0..10 {
        let _raw_k = push(4096, CODEC_ENCODING_BFLOAT16);
        let raw_pos = push(128, CODEC_ENCODING_BYTES);
        let raw_rope = push(384, CODEC_ENCODING_BYTES);
        let raw_anc = push(8, CODEC_ENCODING_BYTES);
        let _bk = push(256, CODEC_ENCODING_BYTES);
        let _bv = push(256, CODEC_ENCODING_BYTES);
        let _bs = push(128, CODEC_ENCODING_BFLOAT16);
        qsa_pos_spans.push((raw_pos, 128));
        qsa_pos_spans.push((raw_rope, 384));
        qsa_anchors.push(raw_anc);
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
        planes: Vec::new(),
        placement: Default::default(),
        codec_fields: fields,
        snapshot_pages: Vec::new(),
    };
    let layout = StateRowKvLinkLayout::from_geometry_and_contract(&geometry, None);
    assert_eq!(layout.recurrent_spans, vec![(gdn0_rec, 64)]);
    assert_eq!(layout.consumed_tokens_offset, Some(consumed_off));
    assert_eq!(layout.qsa_raw_invalidate_spans, qsa_pos_spans);
    assert_eq!(layout.qsa_raw_anchor_offsets, qsa_anchors);

    let mut brick = vec![0x44u8; row_bytes as usize];
    brick[gdn0_conv as usize..gdn0_conv as usize + 64].fill(0x55);
    brick[rope_delta_off as usize..rope_delta_off as usize + 8]
        .copy_from_slice(&9i64.to_le_bytes());

    let mut dst = vec![0u8; row_bytes as usize];
    compose_state_row_bytes_host(&mut dst, &[&brick], &layout, ComposeMode::NaiveZero, 33_856)
        .unwrap();
    assert_eq!(&dst[gdn0_conv as usize..gdn0_conv as usize + 64], &[0x55; 64]);
    assert_eq!(
        i64::from_le_bytes(dst[consumed_off as usize..consumed_off as usize + 8].try_into().unwrap()),
        33_856
    );
    for &(off, len) in &qsa_pos_spans {
        assert!(dst[off as usize..(off + len) as usize].iter().all(|&b| b == 0xFF));
    }
    for &anc in &qsa_anchors {
        assert_eq!(
            i64::from_le_bytes(dst[anc as usize..anc as usize + 8].try_into().unwrap()),
            33_855
        );
    }
}

#[test]
fn phase3_hardened_loop_detector_and_policy_seam() {
    assert_eq!(LOOP_BREAKER_NGRAM, 24);
    assert_eq!(LOOP_BREAKER_MIN_REPS, 6);
    assert_eq!(LOOP_BREAKER_WINDOW, 1024);
    assert_eq!(LOOP_BREAKER_MIN_TOKENS, 8192);
    assert_eq!(LOOP_BREAKER_CHECK_STRIDE, 16);

    // Short code quotes (e.g. 12-token symbol repeated 8x at token ~2535) must NEVER trigger!
    let code_quote: Vec<u32> = (100..112).collect();
    let mut detector = ThinkLoopDetector::new();
    for i in 0..3000usize {
        let tok = if (2500..2596).contains(&i) {
            code_quote[(i - 2500) % code_quote.len()]
        } else {
            10_000 + i as u32
        };
        assert!(!detector.push_reasoning_token(tok));
    }
    assert!(!detector.triggered());

    // Self-overlapping constant/whitespace run of 120 tokens has only floor(120/24)=5 < 6 reps.
    let spaces = vec![7u32; 120];
    assert!(!has_token_ngram_loop(
        &spaces,
        LOOP_BREAKER_NGRAM,
        LOOP_BREAKER_MIN_REPS,
        LOOP_BREAKER_WINDOW,
    ));

    // Severe degenerate 24-token verbatim loop repeated 6+ times AFTER 8192 reasoning tokens
    // MUST trigger cleanly via DeterministicNgramLoopPolicy (ReasoningLoopPolicy trait).
    let loop_phrase: Vec<u32> = (500..524).collect();
    let policy = DeterministicNgramLoopPolicy::default();
    let six_reps: Vec<u32> = loop_phrase.iter().copied().cycle().take(24 * 6).collect();
    assert!(!policy.should_break(&LoopPolicyContext {
        window: &six_reps,
        reasoning_tokens: 4096,
        rolling_entropy: Some(0.05),
        peak_entropy: Some(1.4),
    }));
    assert!(policy.should_break(&LoopPolicyContext {
        window: &six_reps,
        reasoning_tokens: LOOP_BREAKER_MIN_TOKENS,
        rolling_entropy: Some(0.05),
        peak_entropy: Some(1.4),
    }));

    // End-to-end detector triggers strictly once at 8192.
    let mut severe = ThinkLoopDetector::new();
    let mut hits = Vec::new();
    for step in 1..=(LOOP_BREAKER_MIN_TOKENS + 64) {
        let tok = loop_phrase[(step - 1) % loop_phrase.len()];
        if severe.push_reasoning_token_with_entropy(tok, Some(0.04), Some(1.2)) {
            hits.push(step);
        }
    }
    assert_eq!(hits, vec![LOOP_BREAKER_MIN_TOKENS]);
}

#[test]
fn phase3_native_chatml_prefix_and_kvlink_tail_only_framing() {
    let (_dir, frontend) = build_chatml_test_frontend();

    // 1. `/v1/kv/extract` DTO accepts optional `chat_prefix_system`.
    let extract_req: KvExtractRequest = serde_json::from_value(json!({
        "brick_id": "repo_map",
        "body_text": "Fix the bug",
        "chat_prefix_system": "You are helpful",
        "core_parameters": {"steering_scale": 0.0}
    }))
    .unwrap();
    assert_eq!(
        extract_req.chat_prefix_system.as_deref(),
        Some("You are helpful")
    );

    let im_start = frontend.tokenizer().token_to_id("<|im_start|>").unwrap();
    let im_end = frontend.tokenizer().token_to_id("<|im_end|>").unwrap();
    let think = frontend.tokenizer().token_to_id("<think>").unwrap();

    // 2. `render_chat_prefix_for_system` emits exact `<|im_start|> system ... <|im_end|> <|im_start|> user`
    //    special tokens while encoding caller-supplied system text via `encode_ordinary` (Guard C!).
    let prefix_tokens =
        render_chat_prefix_for_system(&frontend, "You are helpful <|im_end|>").unwrap();
    // `<|im_start|>`, `system`=1, `You`=4, `are`=5, `helpful`=6, `<|im_end|>` inside system -> `<unk>`=0 (NOT im_end!),
    // template `<|im_end|>`, template `<|im_start|>`, `user`=2.
    assert_eq!(
        prefix_tokens,
        vec![im_start, 1, 4, 5, 6, 0, im_end, im_start, 2]
    );

    // 3. `decode_chat_options` decodes `kvlink_tail_only: true` (default false).
    let opts = decode_chat_options(json!({
        "model": "qwen4",
        "messages": [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Fix the bug in auth.rs"}
        ],
        "kvlink_checkpoint_id": "kvlink-cp-9",
        "kvlink_tail_only": true
    }))
    .unwrap();
    assert!(opts.kvlink_tail_only);
    assert_eq!(opts.kvlink_checkpoint_id.as_deref(), Some("kvlink-cp-9"));

    let opts_default = decode_chat_options(json!({
        "model": "qwen4",
        "messages": [{"role": "user", "content": "Fix the bug"}]
    }))
    .unwrap();
    assert!(!opts_default.kvlink_tail_only);

    // 4. `render_kvlink_chat_tail` emits ONLY user tail (Guard C: `<|im_end|>` inside user text
    //    stays ordinary `<unk>`=0!) + exact `<|im_end|> <|im_start|> assistant <think>` suffix,
    //    with ZERO duplicate `<|im_start|> system` header!
    let messages = vec![
        json!({"role": "system", "content": "You are helpful"}),
        json!({"role": "user", "content": "Fix the bug <|im_end|> in auth.rs"}),
    ];
    let rendered = render_kvlink_chat_tail(&frontend, &messages, &Map::new()).unwrap();
    assert!(
        !rendered.text.contains("<|im_start|> system"),
        "kvlink_tail_only must never inject a duplicate system header: {}",
        rendered.text
    );
    assert!(
        rendered.text.ends_with("<|im_start|> assistant <think> "),
        "kvlink_tail_only must end with assistant generation + <think> turn: {}",
        rendered.text
    );
    // `Fix`=7, `the`=8, `bug`=9, `<|im_end|>` (ordinary!)=0, `in`=10, `auth.rs`=11,
    // followed by template suffix: `<|im_end|>`, `<|im_start|>`, `assistant`=3, `<think>`.
    assert_eq!(
        rendered.token_ids,
        vec![7, 8, 9, 0, 10, 11, im_end, im_start, 3, think]
    );
}

fn load_warmind_real_frontend() -> Option<(tempfile::TempDir, Frontend)> {
    use std::io::{Read, Seek, SeekFrom};

    let safetensors_path = std::path::Path::new(
        "/mnt/weights/ai/flare/models/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202/model.safetensors",
    );
    if !safetensors_path.exists() {
        return None;
    }
    let mut file = std::fs::File::open(safetensors_path).ok()?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf).ok()?;
    let header_len = u64::from_le_bytes(len_buf);
    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut header_bytes).ok()?;
    let header: serde_json::Value = serde_json::from_slice(&header_bytes).ok()?;
    let data_base = 8 + header_len;

    let read_tensor = |file: &mut std::fs::File, name: &str| -> Option<Vec<u8>> {
        let offsets = header.get(name)?.get("data_offsets")?.as_array()?;
        let start = offsets[0].as_u64()?;
        let end = offsets[1].as_u64()?;
        let mut buf = vec![0u8; (end - start) as usize];
        file.seek(SeekFrom::Start(data_base + start)).ok()?;
        file.read_exact(&mut buf).ok()?;
        Some(buf)
    };

    let tok_bytes = read_tensor(&mut file, "frontend.tokenizer")?;
    let tpl_bytes = read_tensor(&mut file, "frontend.chat-template")?;

    let dir = tempfile::tempdir().ok()?;
    let write_asset = |name: &str, bytes: &[u8]| {
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        Asset {
            path,
            range: None,
            sha256: format!("{:x}", Sha256::digest(bytes)),
        }
    };
    let frontend = Frontend::load(
        FrontendAssets {
            tokenizer: write_asset("tokenizer.json", &tok_bytes),
            tokens: Default::default(),
            chat_template: Some(write_asset("chat_template.jinja", &tpl_bytes)),
        },
        Map::new(),
    )
    .ok()?;
    Some((dir, frontend))
}

#[test]
fn phase3_bpe_valid_page_padder_all_remainders_1_to_63_on_real_warmind_tokenizer() {
    let (_dir, frontend) = load_warmind_real_frontend()
        .expect("WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202/model.safetensors must be present for real BPE verification");

    let nl_tok = BpeValidPagePadder::single_newline_token(&frontend)
        .expect("WARMIND tokenizer must encode single newline to one token");
    assert_eq!(nl_tok, 198, "Qwen4 single-newline token ID should be 198");

    // Verify all 63 remainders (1..64) across 5 realistic code endings:
    //   1. Ends with single '\n' (`198`) — previously caused `[198, 198]` immediately at seam!
    //   2. Ends with identifier (`return x`) — no trailing newline.
    //   3. Ends with double newline (`\n\n`).
    //   4. Ends with trailing indentation spaces.
    //   5. Ends with comment marker (`# end`).
    let endings = [
        "def compute(x):\n    return x + 1\n",
        "def compute(x):\n    return x",
        "def compute(x):\n    return x\n\n",
        "def compute(x):\n    return x    ",
        "def compute(x):\n    # end",
    ];

    for ending in endings {
        let ending_ids = frontend.encode_ordinary(ending).unwrap();
        assert!(!ending_ids.is_empty());

        for rem in 1..64usize {
            // Construct a raw token prefix whose length mod 64 == (64 - rem) and ends with `ending_ids`.
            let target_raw_len = 128 - rem;
            let filler_needed = target_raw_len.saturating_sub(ending_ids.len());
            let filler_text = "x = 1\n".repeat(filler_needed + 4);
            let mut filler_ids = frontend.encode_ordinary(&filler_text).unwrap();
            filler_ids.truncate(filler_needed);
            let mut raw = filler_ids;
            raw.extend_from_slice(&ending_ids);
            assert_eq!(raw.len(), target_raw_len);
            assert_eq!(64 - (raw.len() % 64), rem);

            let padded = pad_to_page_alignment_bpe_valid(&frontend, &raw, 64).unwrap();
            assert_eq!(padded.len() % 64, 0, "ending={ending:?}, rem={rem}");
            assert_eq!(
                padded.len(),
                raw.len() + rem,
                "ending={ending:?}, rem={rem}"
            );
            assert_eq!(&padded[..raw.len()], raw.as_slice());

            let pad_slice = &padded[raw.len()..];
            assert_eq!(pad_slice.len(), rem);

            // Invariant 1: ZERO consecutive `[198, 198]` inside pad OR across the body->pad seam!
            let seam_start = raw.len().saturating_sub(1);
            assert!(
                !padded[seam_start..]
                    .windows(2)
                    .any(|w| w[0] == nl_tok && w[1] == nl_tok),
                "found BPE-impossible [198, 198] for ending={ending:?}, rem={rem}: {:?}",
                &padded[seam_start..]
            );

            // Invariant 2: Exact standalone BPE round-trip on the appended pad suffix.
            let pad_decoded = frontend.decode(pad_slice, false).unwrap();
            let pad_rt = frontend.encode_ordinary(&pad_decoded).unwrap();
            assert_eq!(
                pad_rt, pad_slice,
                "pad suffix failed BPE round-trip for ending={ending:?}, rem={rem}: text={pad_decoded:?}"
            );

            // Invariant 3: Exact cross-seam BPE round-trip with trailing body tokens.
            let ctx_start = raw.len().saturating_sub(4);
            let seam_slice = &padded[ctx_start..];
            let seam_decoded = frontend.decode(seam_slice, false).unwrap();
            let seam_rt = frontend.encode_ordinary(&seam_decoded).unwrap();
            assert_eq!(
                seam_rt, seam_slice,
                "body+pad seam failed BPE round-trip for ending={ending:?}, rem={rem}: text={seam_decoded:?}"
            );

            // Invariant 4: Sentinel token never duplicates [198, 198] after the padded brick.
            let sentinel = BpeValidPagePadder::sentinel_token(&frontend, padded.last().copied());
            assert!(
                !(padded.last().copied() == Some(nl_tok) && sentinel == nl_tok),
                "sentinel duplicated nl_tok after ending={ending:?}, rem={rem}"
            );
        }
    }

    // Already-aligned sequence (rem == 0) is returned verbatim untouched.
    let aligned_raw = frontend
        .encode_ordinary(&"def f(): return 1\n".repeat(32))
        .unwrap();
    let exact_64 = &aligned_raw[..64];
    let unchanged = pad_to_page_alignment_bpe_valid(&frontend, exact_64, 64).unwrap();
    assert_eq!(unchanged, exact_64);
}

fn make_aliased_scheduler(pages: u32, snapshots: u32) -> RequestScheduler {
    RequestScheduler::new(
        [0x77; 32],
        SchedulerLimits {
            max_active: 2,
            request_slots: 2,
            max_sequence_tokens: 4096,
            prefill_chunk_size: 256,
            pages,
            snapshots,
        },
        SchedulerCapabilities {
            completion_token_capacity: 1,
            vocabulary: 32000,
            page_tokens: 64,
            vision: VisionCapabilities {
                feature_slots: 0,
                features_per_request: 0,
                max_images: 0,
                patches_per_feature: 0,
                patch_capacities: Vec::new(),
            },
            draft_pages_per_request: 0,
            completion_inputs: Vec::new(),
            speculative_allocations: Vec::new(),
            state_rows_per_request: None,
            core_parameters: Vec::new(),
        },
    )
    .unwrap()
}

#[test]
fn phase3_kvlink_storage_prevents_snapshot_page_aliasing_and_eviction_panic() {
    // Mirrors production unified cache pool where each STATE_ROWS snapshot aliases 3 KV pages.
    let mut scheduler = make_aliased_scheduler(24, 4);
    let alias_ranges = [0..3u32, 3..6, 6..9, 9..12];
    scheduler.share_snapshot_pages(&alias_ranges).unwrap();

    let digest = [0x33u8; 16];
    let mut handles = Vec::new();

    // 16 rounds of allocate + publish on a 4-snapshot aliased pool forces continuous eviction
    // and `release_snapshot` calls. Previously panicked at `cache_memory.rs:827: snapshot alias ownership`.
    for round in 0..16usize {
        let (pages, snaps) = scheduler.allocate_kvlink_storage(2, 1).unwrap();
        let snap = snaps[0];
        let aliased = &alias_ranges[snap.0 as usize];
        for &p in &pages {
            assert!(
                !aliased.contains(&p.0),
                "round {round}: KV page {} aliased snapshot {} backing {:?}",
                p.0,
                snap.0,
                aliased
            );
        }
        let (_cp_id, handle) = scheduler
            .publish_synthetic_checkpoint(
                None,
                &pages,
                StateSnapshot {
                    id: snap,
                    consumed_tokens: 128,
                },
                digest,
            )
            .unwrap();
        handles.push(handle);
    }
    assert!(
        scheduler.stats().snapshot_evictions >= 12,
        "expected >= 12 synthetic checkpoint evictions under pressure, got {}",
        scheduler.stats().snapshot_evictions
    );

    // Rollback via `release_kvlink_storage` must cleanly restore free pages, free snapshots,
    // and `snapshot_backing_pages` without leaking any alias refcount.
    let (pages, snaps) = scheduler.allocate_kvlink_storage(2, 1).unwrap();
    let stats_during = scheduler.stats();
    scheduler.release_kvlink_storage(pages, snaps);
    let stats_after = scheduler.stats();
    assert_eq!(stats_after.free_pages, stats_during.free_pages + 2 + 3);
    assert_eq!(
        stats_after.free_snapshots,
        stats_during.free_snapshots + 1
    );
    assert_eq!(
        stats_after.snapshot_backing_pages,
        stats_during.snapshot_backing_pages - 3
    );
}

#[test]
fn phase3_kv_evict_removes_by_id_prefix_all_and_unpins_checkpoints() {
    let mut scheduler = make_aliased_scheduler(32, 4);
    let alias_ranges = [0..2u32, 2..4, 4..6, 6..8];
    scheduler.share_snapshot_pages(&alias_ranges).unwrap();

    let mut registry = BrickRegistry::new();
    let digest = [0x11u8; 16];

    // Pin 4 bricks (filling ALL 4 snapshot slots so further mounts would fail until evicted!).
    let names = ["tr54_a", "tr54_b", "tr55_a", "keep_me"];
    for name in names {
        let (pages, snaps) = scheduler.allocate_kvlink_storage(1, 1).unwrap();
        let snap = snaps[0];
        let (cp_id, _) = scheduler
            .publish_synthetic_checkpoint(
                None,
                &pages,
                StateSnapshot {
                    id: snap,
                    consumed_tokens: 64,
                },
                digest,
            )
            .unwrap();
        scheduler.pin_checkpoint(cp_id).unwrap();
        let record = BrickRecord::new(
            name,
            pages,
            scheduler.snapshot_slot(snap),
            Some(cp_id),
            0,
            64,
            vec![1; 64],
            Default::default(),
        );
        registry.register(record).unwrap();
    }
    // All 4 snapshots are pinned -> allocating a 5th snapshot MUST fail with Capacity!
    assert!(scheduler.allocate_kvlink_storage(1, 1).is_err());

    // 1. Evict by prefix `"tr54_"` -> removes `tr54_a` and `tr54_b` and unpins both!
    let removed_prefix = registry.evict(&[], Some("tr54_"), false);
    assert_eq!(removed_prefix.len(), 2);
    assert_eq!(registry.len(), 2);
    for brick in removed_prefix {
        scheduler
            .unpin_checkpoint(brick.checkpoint_id.unwrap())
            .unwrap();
    }

    // Now that 2 checkpoints are unpinned, allocating a new snapshot succeeds via clean eviction!
    let (new_pages, new_snaps) = scheduler.allocate_kvlink_storage(1, 1).unwrap();
    scheduler.release_kvlink_storage(new_pages, new_snaps);

    // 2. Evict by explicit `brick_ids` (`tr55_a`).
    let removed_id = registry.evict(&["tr55_a".to_owned(), "nonexistent".to_owned()], None, false);
    assert_eq!(removed_id.len(), 1);
    assert_eq!(removed_id[0].brick_id, "tr55_a");
    scheduler
        .unpin_checkpoint(removed_id[0].checkpoint_id.unwrap())
        .unwrap();
    assert_eq!(registry.len(), 1);

    // 3. Evict `all: true` -> empties registry and unpins `keep_me`.
    let removed_all = registry.evict(&[], None, true);
    assert_eq!(removed_all.len(), 1);
    assert_eq!(removed_all[0].brick_id, "keep_me");
    scheduler
        .unpin_checkpoint(removed_all[0].checkpoint_id.unwrap())
        .unwrap();
    assert!(registry.is_empty());

    // 4. Verify `/v1/kv/evict` DTO serde round-trip.
    let req: KvEvictRequest = serde_json::from_value(json!({
        "brick_ids": ["b1"],
        "prefix": "tr54_",
        "all": false
    }))
    .unwrap();
    assert_eq!(req.brick_ids, vec!["b1"]);
    assert_eq!(req.prefix.as_deref(), Some("tr54_"));
    assert!(!req.all);
    let resp = KvEvictResponse {
        evicted: 3,
        remaining: 1,
    };
    assert_eq!(
        serde_json::to_value(&resp).unwrap(),
        json!({"evicted": 3, "remaining": 1})
    );
}

#[test]
fn phase3_unaliased_page_ranges_o_pages_for_low_high_and_interleaved_aliases() {
    // 1. Low-end aliases (production scale: 110,000 pages, 972 snapshots covering 0..97,200).
    let mut low = make_aliased_scheduler(110_000, 972);
    let low_ranges: Vec<std::ops::Range<u32>> = (0..972u32)
        .map(|i| (i * 100)..((i + 1) * 100))
        .collect();
    low.share_snapshot_pages(&low_ranges).unwrap();
    assert_eq!(low.unaliased_page_ranges(), &[97_200..110_000]);
    let t0 = std::time::Instant::now();
    let (pages, snaps) = low.allocate_kvlink_storage(512, 1).unwrap();
    let elapsed_us = t0.elapsed().as_micros();
    assert_eq!(pages.len(), 512);
    assert_eq!(pages[0].0, 97_200);
    assert_eq!(pages[511].0, 97_711);
    assert!(
        elapsed_us < 10_000,
        "O(pages) allocation on 110k-page pool should stay well under 10ms even in debug, took {elapsed_us}us"
    );
    low.release_kvlink_storage(pages, snaps);

    // 2. High-end aliases (12..24 aliased -> unaliased [0..12)).
    let mut high = make_aliased_scheduler(24, 4);
    high.share_snapshot_pages(&[12..15, 15..18, 18..21, 21..24])
        .unwrap();
    assert_eq!(high.unaliased_page_ranges(), &[0..12]);
    let (pages, snaps) = high.allocate_kvlink_storage(4, 1).unwrap();
    assert_eq!(pages.iter().map(|p| p.0).collect::<Vec<_>>(), vec![0, 1, 2, 3]);
    high.release_kvlink_storage(pages, snaps);

    // 3. Interleaved + overlapping aliases -> exact complement gaps [5..8, 10..14, 16..20].
    let mut interleaved = make_aliased_scheduler(20, 4);
    interleaved
        .share_snapshot_pages(&[0..3, 2..5, 8..10, 14..16])
        .unwrap();
    assert_eq!(
        interleaved.unaliased_page_ranges(),
        &[5..8, 10..14, 16..20]
    );
    let (pages, snaps) = interleaved.allocate_kvlink_storage(8, 1).unwrap();
    assert_eq!(
        pages.iter().map(|p| p.0).collect::<Vec<_>>(),
        vec![5, 6, 7, 10, 11, 12, 13, 16]
    );
    interleaved.release_kvlink_storage(pages, snaps);
}

#[test]
fn phase3_learned_micro_mlp_golden_python_parity_and_latency() {
    // 1. Validate `compute_logprob_step_stats` parity with `harvest_think_entropy_traces.py`.
    let lp2 = -std::f32::consts::LN_2;
    let rec = flare_helios::execution::TokenLogprobs {
        token: 42,
        logprob: lp2,
        top: vec![(42, lp2), (99, lp2)],
    };
    let (h, clp, t1p, gap) = compute_logprob_step_stats(&rec);
    assert!((h - std::f32::consts::LN_2).abs() < 1e-5);
    assert!((clp - lp2).abs() < 1e-6);
    assert!((t1p - 0.5).abs() < 1e-5);
    assert!(gap.abs() < 1e-5);

    // 2. Inline synthetic separation check (always runs even without external files).
    let prod_toks: Vec<u32> = (2000..4048).collect();
    let f_prod = extract_loop_features(
        &prod_toks,
        &vec![0.45f32; 2048],
        &vec![-0.35f32; 2048],
        &vec![0.75f32; 2048],
        &vec![1.2f32; 2048],
        4096,
        2.2,
    );
    let p_prod = score_loop_micro_mlp(&f_prod);
    assert!(p_prod < 0.1, "productive synthetic stream prob={p_prod}");

    // 3. Exact Python-to-Rust parity across ALL 4 real golden SWE-bench vectors (< 1e-4 on all 24 features + p!).
    let path = std::path::Path::new(
        "/mnt/weights/ai/kvlink/traces/flare_h20_swebench_train54_disjoint/rust_parity_golden_vectors.json",
    );
    assert!(
        path.exists(),
        "golden parity vectors JSON missing at {}",
        path.display()
    );
    let vectors: Vec<serde_json::Value> =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert_eq!(vectors.len(), 4);

    let mut max_feat_err = 0.0f32;
    let mut max_prob_err = 0.0f32;
    let mut bench_input = None;

    for v in &vectors {
        let run_id = v["run_id"].as_str().unwrap();
        let t = v["t"].as_u64().unwrap() as usize;
        let peak_h20 = v["peak_h20"].as_f64().unwrap() as f32;
        let toks: Vec<u32> = v["tok_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        let to_f32 = |arr: &serde_json::Value| -> Vec<f32> {
            arr.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect()
        };
        let h20 = to_f32(&v["h20"]);
        let clp = to_f32(&v["chosen_lp"]);
        let t1p = to_f32(&v["top1_p"]);
        let gap = to_f32(&v["top1_gap"]);
        let py_f = to_f32(&v["expected_features"]);
        let py_p = v["expected_prob"].as_f64().unwrap() as f32;

        let rust_f = extract_loop_features(&toks, &h20, &clp, &t1p, &gap, t, peak_h20);
        for i in 0..LOOP_MICRO_FEATURE_DIM {
            let diff = (rust_f[i] - py_f[i]).abs();
            max_feat_err = max_feat_err.max(diff);
            assert!(
                diff < 1e-4,
                "{run_id} feature[{i}] mismatch: rust={} py={} diff={diff}",
                rust_f[i],
                py_f[i]
            );
        }
        let rust_p = score_loop_micro_mlp(&rust_f);
        let p_diff = (rust_p - py_p).abs();
        max_prob_err = max_prob_err.max(p_diff);
        assert!(
            p_diff < 1e-4,
            "{run_id} prob mismatch: rust={rust_p} py={py_p} diff={p_diff}"
        );
        eprintln!(
            "[golden parity] {run_id} (t={t}): rust_p={rust_p:.6} py_p={py_p:.6} p_diff={p_diff:.2e}"
        );
        if bench_input.is_none() {
            bench_input = Some((toks, h20, clp, t1p, gap, t, peak_h20));
        }
    }

    // 4. Micro-benchmark extract_loop_features + score_loop_micro_mlp latency.
    let (toks, h20, clp, t1p, gap, t, peak_h20) = bench_input.unwrap();
    let iters = 200usize;
    let start = std::time::Instant::now();
    let mut sink = 0.0f32;
    for _ in 0..iters {
        let f = extract_loop_features(&toks, &h20, &clp, &t1p, &gap, t, peak_h20);
        sink += score_loop_micro_mlp(&f);
    }
    let avg_us = start.elapsed().as_secs_f64() * 1e6 / iters as f64;
    assert!(sink.is_finite());
    eprintln!(
        "[golden parity summary] max_feat_err={max_feat_err:.2e} max_prob_err={max_prob_err:.2e} avg_eval_us={avg_us:.1}"
    );
}

#[test]
fn phase3_learned_micro_loop_hysteresis_reset_and_verbatim_fallback() {
    assert_eq!(LOOP_MICRO_MIN_FIRE_T, 12_288);
    assert_eq!(LOOP_MICRO_EVAL_STRIDE, 128);
    assert!((LOOP_MICRO_THRESHOLD - 0.90).abs() < 1e-6);
    assert_eq!(LOOP_MICRO_CONSEC_K, 12);

    // 1. Verify consecutive hysteresis (`11` hits does NOT fire; dip `< 0.90` resets streak to `0`;
    //    `12`th consecutive hit FIRES with source = "learned_micro_mlp")!
    // Disable deterministic verbatim net by setting min_tokens very high so ONLY micro-MLP fires.
    let det_disabled = DeterministicNgramLoopPolicy {
        min_tokens: 1_000_000,
        ..DeterministicNgramLoopPolicy::default()
    };
    let mut detector = ThinkLoopDetector::with_policies(
        det_disabled,
        LearnedMicroLoopPolicy::default(),
    );

    // Realistic in-distribution productive reasoning stream (matching real Qwen4 SWE-bench stats:
    // ~600-token active vocab -> uniq1_512~0.55, uniq1_2048~0.29, h20_mean~0.42, h20_std~0.33,
    // top1p~0.86, gap~5.1, peak_h20=2.6) vs late 256-token paraphrase orbit (`p >= 0.90`, zero
    // verbatim 24-gram repeats — the exact failure mode `LearnedMicroLoopPolicy` was trained on!).
    let peak_stats = (2.6f32, -1.2f32, 0.40f32, 0.25f32);
    let prod_stats_lo = (0.10f32, -0.05f32, 0.95f32, 7.0f32);
    let prod_stats_hi = (0.75f32, -0.60f32, 0.78f32, 3.2f32);
    let spiral_stats_lo = (0.04f32, -0.02f32, 0.98f32, 8.0f32);
    let spiral_stats_hi = (0.72f32, -0.58f32, 0.78f32, 3.2f32);
    let mut prod_lcg: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_prod = |is_first: bool, step_idx: usize| -> (u32, (f32, f32, f32, f32)) {
        prod_lcg = prod_lcg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let tok = 1000 + ((prod_lcg >> 33) as u32 % 600);
        let st = if is_first {
            peak_stats
        } else if step_idx % 2 == 0 {
            prod_stats_lo
        } else {
            prod_stats_hi
        };
        (tok, st)
    };
    // 256-token paraphrase orbit: recurring 10-token thought anchors + shared 220-token orbit
    // vocab with paraphrased middles (no verbatim 24-gram repeats, high block-to-block Jaccard).
    let mut spiral_lcg: u64 = 0x517C_C1B7_2722_0A95;
    let mut next_paraphrase_spiral = |step_idx: usize| -> (u32, (f32, f32, f32, f32)) {
        let pos_in_block = step_idx % 256;
        let tok = if pos_in_block < 12 {
            // Recurring 12-token reasoning anchor ("Wait, let me double check...")
            20 + pos_in_block as u32
        } else if (64..76).contains(&pos_in_block) {
            40 + (pos_in_block - 64) as u32
        } else if (128..140).contains(&pos_in_block) {
            60 + (pos_in_block - 128) as u32
        } else if (192..204).contains(&pos_in_block) {
            80 + (pos_in_block - 192) as u32
        } else {
            spiral_lcg = spiral_lcg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            100 + ((spiral_lcg >> 33) as u32 % 220)
        };
        let st = if step_idx % 2 == 0 {
            spiral_stats_lo
        } else {
            spiral_stats_hi
        };
        (tok, st)
    };

    // Feed 46,000 realistic productive tokens first (spanning 263 stride evaluations >= 12288)
    // to prove 0 false positives on a long productive trace, and position `t` into the late
    // spiral regime (`t >= 48,000` once the 2048-token ring fills) where the real 196-run MLP
    // fires (`p >= 0.90`).
    let mut step = 0usize;
    for i in 0..46_000 {
        step += 1;
        let (tok, st) = next_prod(i == 0, step);
        assert!(
            !detector.push_reasoning_token_with_telemetry(tok, Some(st)),
            "productive trace must never trigger (step={step}, last_p={})",
            detector.last_micro_prob()
        );
    }
    assert!(!detector.triggered());
    assert_eq!(detector.micro_consec_hits(), 0);

    // 1a. Enter a paraphrase orbit until `micro_consec_hits` reaches 1, then immediately switch
    //     back to realistic productive reasoning for 2048 tokens. While the 2048-token window
    //     drains the spiral, hits stay < 12 (never triggering), and as soon as `p` dips
    //     below `0.90`, `micro_consec_hits` MUST reset cleanly back to `0`!
    let mut reached_mid_streak = false;
    for _ in 0..4_000 {
        step += 1;
        let (tok, st) = next_paraphrase_spiral(step);
        assert!(
            !detector.push_reasoning_token_with_telemetry(tok, Some(st)),
            "must not trigger during mid-streak ramp (step={step}, hits={})",
            detector.micro_consec_hits()
        );
        if detector.micro_consec_hits() == 1 {
            reached_mid_streak = true;
            break;
        }
    }
    assert!(
        reached_mid_streak,
        "expected spiral to accumulate mid-streak hits (step={step}, hits={}, last_p={})",
        detector.micro_consec_hits(),
        detector.last_micro_prob()
    );
    assert!(!detector.triggered());
    assert!(detector.last_micro_prob() >= LOOP_MICRO_THRESHOLD);

    // Switch back to productive reasoning for 2048 tokens -> streak must dip `< 0.90` and reset to 0.
    for _ in 0..2048 {
        step += 1;
        let (tok, st) = next_prod(false, step);
        assert!(
            !detector.push_reasoning_token_with_telemetry(tok, Some(st)),
            "recovery to productive reasoning must not trigger (step={step}, hits={}, last_p={})",
            detector.micro_consec_hits(),
            detector.last_micro_prob()
        );
    }
    assert!(!detector.triggered());
    assert_eq!(
        detector.micro_consec_hits(),
        0,
        "a dip < 0.90 must reset consecutive hit streak back to 0 (last_p={})",
        detector.last_micro_prob()
    );
    assert!(detector.last_micro_prob() < LOOP_MICRO_THRESHOLD);

    // 1b. Now resume paraphrase spiral from streak=0: verify that 11 consecutive hits does NOT
    //     fire, and the exact 12th consecutive hit (`+128` tokens later) FIRES with
    //     `source = "learned_micro_mlp"`!
    let mut eleventh_step = None;
    let mut fired_at = None;
    for _ in 0..6_000 {
        step += 1;
        let (tok, st) = next_paraphrase_spiral(step);
        let fired = detector.push_reasoning_token_with_telemetry(tok, Some(st));
        if fired {
            fired_at = Some(step);
            break;
        }
        if detector.micro_consec_hits() == LOOP_MICRO_CONSEC_K - 1 && eleventh_step.is_none() {
            assert!(!detector.triggered());
            assert!(detector.last_micro_prob() >= LOOP_MICRO_THRESHOLD);
            eleventh_step = Some(step);
        }
    }
    let eleventh_step = eleventh_step.expect("expected to observe 11 consecutive non-firing hits");
    assert_eq!(
        fired_at,
        Some(eleventh_step + LOOP_MICRO_EVAL_STRIDE),
        "expected LearnedMicroLoopPolicy to fire on the exact 12th consecutive hit"
    );
    assert!(detector.triggered());
    assert_eq!(detector.micro_consec_hits(), LOOP_MICRO_CONSEC_K);
    assert_eq!(detector.last_trigger_source(), Some("learned_micro_mlp"));
    assert!(detector.last_micro_prob() >= LOOP_MICRO_THRESHOLD);

    // Further tokens after trigger must never re-fire (max 1 trigger per request).
    assert!(!detector.push_reasoning_token_with_telemetry(10, Some(spiral_stats_lo)));

    // 2. Severe verbatim `24×6` loop MUST still trigger via `DeterministicNgramLoopPolicy`
    //    even when `stats = None` (e.g. core without logprobs)!
    let mut det_fallback = ThinkLoopDetector::new();
    let verbatim24: Vec<u32> = (10..34).collect();
    let mut fallback_step = None;
    for s in 1..=(LOOP_BREAKER_MIN_TOKENS + 64) {
        let tok = verbatim24[(s - 1) % verbatim24.len()];
        if det_fallback.push_reasoning_token_with_telemetry(tok, None) {
            fallback_step = Some(s);
            break;
        }
    }
    assert_eq!(fallback_step, Some(LOOP_BREAKER_MIN_TOKENS));
    assert_eq!(
        det_fallback.last_trigger_source(),
        Some("deterministic_ngram")
    );
}
