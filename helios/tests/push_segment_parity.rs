/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#![cfg(feature = "frontend")]

use flare_helios::frontend::{Asset, Frontend, FrontendAssets, TokenizerSettings};
use serde_json::{Map, json};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

const TEMPLATE: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% mark %}{% endfor %}<|im_start|>assistant\n";

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn asset(path: PathBuf) -> Asset {
    let bytes = std::fs::read(&path).unwrap();
    Asset {
        range: None,
        sha256: format!("{:x}", Sha256::digest(&bytes)),
        path,
    }
}

fn build_byte_level_bpe(
    add_prefix_space: bool,
    strip_controls: bool,
    with_lowercase_normalizer: bool,
    extra_lexical: &[&str],
) -> (Frontend, TempDir) {
    static SERIAL: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "flare-push-segment-parity-{}-{}",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();

    let mut alphabet: Vec<_> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .collect();
    alphabet.sort_unstable();
    let mut vocab: tokenizers::models::bpe::Vocab = alphabet
        .into_iter()
        .enumerate()
        .map(|(i, c)| (c.to_string(), i as u32))
        .collect();

    // Add real BPE merges including merges that straddle `<|im_end|>` and spaces.
    let merge_pairs = [
        ("t", "h"),
        ("th", "e"),
        ("Ġ", "the"),
        ("f", "o"),
        ("fo", "o"),
        ("b", "a"),
        ("ba", "r"),
        ("<", "|"),
        ("i", "m"),
        ("_", "e"),
        ("n", "d"),
        ("|", ">"),
        ("foo", "<|"),
        ("|>", "bar"),
    ];
    let mut merges = Vec::new();
    for (a, b) in merge_pairs {
        let merged = format!("{a}{b}");
        if !vocab.contains_key(&merged) {
            vocab.insert(merged, vocab.len() as u32);
        }
        merges.push((a.to_string(), b.to_string()));
    }

    let mut tokenizer = tokenizers::Tokenizer::new(
        tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, merges)
            .build()
            .unwrap(),
    );
    if with_lowercase_normalizer {
        let _ = tokenizer.with_normalizer(Some(tokenizers::normalizers::utils::Lowercase));
    }
    tokenizer.with_pre_tokenizer(Some(
        tokenizers::pre_tokenizers::byte_level::ByteLevel::new(add_prefix_space, false, true),
    ));
    tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));

    let mk_ctrl = |s: &str| {
        tokenizers::AddedToken::from(s, true)
            .lstrip(strip_controls)
            .rstrip(strip_controls)
    };
    let _ = tokenizer.add_special_tokens([mk_ctrl("<|im_start|>"), mk_ctrl("<|im_end|>")]);
    for &lex in extra_lexical {
        let _ = tokenizer.add_tokens([tokenizers::AddedToken::from(lex, false)]);
    }

    let tok_path = dir.join("tokenizer.json");
    tokenizer.save(&tok_path, false).unwrap();
    let tmpl_path = dir.join("chat_template.jinja");
    std::fs::write(&tmpl_path, TEMPLATE).unwrap();
    let tokens: TokenizerSettings = serde_json::from_value(json!({
        "eos_token": "<|im_end|>",
        "additional_special_tokens": {"values": ["<|im_start|>", "<|im_end|>"]}
    }))
    .unwrap();

    let frontend = Frontend::load(
        FrontendAssets {
            tokenizer: asset(tok_path),
            tokens,
            chat_template: Some(asset(tmpl_path)),
        },
        Map::new(),
    )
    .unwrap();
    (frontend, TempDir(dir))
}

fn build_whitespace_bpe() -> (Frontend, TempDir) {
    static SERIAL: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "flare-push-segment-ws-{}-{}",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();

    let mut vocab = tokenizers::models::bpe::Vocab::new();
    for b in 33u8..=126u8 {
        vocab.insert((b as char).to_string(), vocab.len() as u32);
    }
    let merges = vec![
        ("t".to_string(), "h".to_string()),
        ("th".to_string(), "e".to_string()),
        ("<".to_string(), "|".to_string()),
        ("|".to_string(), ">".to_string()),
    ];
    for (a, b) in &merges {
        vocab.insert(format!("{a}{b}"), vocab.len() as u32);
    }

    let mut tokenizer = tokenizers::Tokenizer::new(
        tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, merges)
            .build()
            .unwrap(),
    );
    tokenizer.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::whitespace::Whitespace {}));
    let _ = tokenizer.add_special_tokens([
        tokenizers::AddedToken::from("<|im_start|>", true),
        tokenizers::AddedToken::from("<|im_end|>", true),
    ]);

    let tok_path = dir.join("tokenizer.json");
    tokenizer.save(&tok_path, false).unwrap();
    let tmpl_path = dir.join("chat_template.jinja");
    std::fs::write(&tmpl_path, TEMPLATE).unwrap();
    let tokens: TokenizerSettings = serde_json::from_value(json!({
        "eos_token": "<|im_end|>",
        "additional_special_tokens": {"values": ["<|im_start|>", "<|im_end|>"]}
    }))
    .unwrap();

    let frontend = Frontend::load(
        FrontendAssets {
            tokenizer: asset(tok_path),
            tokens,
            chat_template: Some(asset(tmpl_path)),
        },
        Map::new(),
    )
    .unwrap();
    (frontend, TempDir(dir))
}

fn build_metaspace_never_bpe() -> (Frontend, TempDir) {
    static SERIAL: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "flare-push-segment-metaspace-{}-{}",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();

    let mut vocab = tokenizers::models::bpe::Vocab::new();
    for b in 33u8..=126u8 {
        vocab.insert((b as char).to_string(), vocab.len() as u32);
    }
    vocab.insert("▁".to_string(), vocab.len() as u32);
    vocab.insert("\n".to_string(), vocab.len() as u32);
    let merges = vec![
        ("t".to_string(), "h".to_string()),
        ("th".to_string(), "e".to_string()),
        ("▁".to_string(), "the".to_string()),
        ("<".to_string(), "|".to_string()),
        ("|".to_string(), ">".to_string()),
    ];
    for (a, b) in &merges {
        vocab.insert(format!("{a}{b}"), vocab.len() as u32);
    }

    let mut tokenizer = tokenizers::Tokenizer::new(
        tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, merges)
            .build()
            .unwrap(),
    );
    tokenizer.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::metaspace::Metaspace::new(
        '▁',
        tokenizers::pre_tokenizers::metaspace::PrependScheme::Never,
        true,
    )));
    let _ = tokenizer.add_special_tokens([
        tokenizers::AddedToken::from("<|im_start|>", true),
        tokenizers::AddedToken::from("<|im_end|>", true),
    ]);

    let tok_path = dir.join("tokenizer.json");
    tokenizer.save(&tok_path, false).unwrap();
    let tmpl_path = dir.join("chat_template.jinja");
    std::fs::write(&tmpl_path, TEMPLATE).unwrap();
    let tokens: TokenizerSettings = serde_json::from_value(json!({
        "eos_token": "<|im_end|>",
        "additional_special_tokens": {"values": ["<|im_start|>", "<|im_end|>"]}
    }))
    .unwrap();

    let frontend = Frontend::load(
        FrontendAssets {
            tokenizer: asset(tok_path),
            tokens,
            chat_template: Some(asset(tmpl_path)),
        },
        Map::new(),
    )
    .unwrap();
    (frontend, TempDir(dir))
}

/// Computes the exact expected token IDs for a single user message under `TEMPLATE`
/// (assuming `content` contains no lexical added tokens):
///   <|im_start|> + encode_ordinary("user\n{content}") + <|im_end|> + encode_ordinary("\n")
///   + <|im_start|> + encode_ordinary("assistant\n")
/// When `strip_controls` is true, `<|im_end|>` in the template consumes trailing `\n`,
/// so we check via `expected_from_single_message` only for non-stripping or derive
/// directly from full-region ordinary encoding of each template region.
fn expected_single_user_ids(frontend: &Frontend, content: &str) -> Vec<u32> {
    let im_start = frontend.encode("<|im_start|>", false).unwrap();
    let im_end = frontend.encode("<|im_end|>", false).unwrap();
    assert_eq!(im_start.len(), 1);
    assert_eq!(im_end.len(), 1);

    let mut expected = Vec::new();
    expected.extend_from_slice(&im_start);
    expected.extend(
        frontend
            .encode_ordinary(&format!("user\n{content}"))
            .unwrap(),
    );
    expected.extend_from_slice(&im_end);
    expected.extend(frontend.encode_ordinary("\n").unwrap());
    expected.extend_from_slice(&im_start);
    expected.extend(frontend.encode_ordinary("assistant").unwrap());
    expected
}

fn assert_single_user_parity(label: &str, frontend: &Frontend, content: &str) {
    let options = json!({"add_generation_prompt": true})
        .as_object()
        .unwrap()
        .clone();
    let rendered = frontend
        .render_chat(&[json!({"role": "user", "content": content})], &options)
        .unwrap();
    let expected = expected_single_user_ids(frontend, content);
    assert_eq!(
        rendered.token_ids, expected,
        "{label}: narrowed push_segment diverged from full-region ordinary encoding"
    );
    // Ensure the spelled control was NOT emitted inside the user region.
    let im_end_id = frontend.encode("<|im_end|>", false).unwrap()[0];
    let im_end_count = rendered
        .token_ids
        .iter()
        .filter(|&&id| id == im_end_id)
        .count();
    assert_eq!(
        im_end_count, 1,
        "{label}: expected only the template <|im_end|>, found {im_end_count}"
    );
    // Message boundary must land right after the closing `<|im_end|>\n` of the user turn.
    let assistant_prefix = frontend.encode("<|im_start|>", false).unwrap().len()
        + frontend.encode_ordinary("assistant").unwrap().len();
    assert_eq!(
        rendered.message_boundaries,
        vec![rendered.token_ids.len() - assistant_prefix],
        "{label}: message boundary shifted"
    );
}

#[test]
fn narrow_dirty_windows_match_full_ordinary_encoding_across_geometries() {
    let (frontend, _tmp) = build_byte_level_bpe(false, false, false, &[]);
    let line = "the quick brown foo jumps over the lazy bar 12345!\n";

    // 1. Isolated control in the middle of a large prompt (triggers leading + trailing edge cuts).
    let half = line.repeat(300); // ~15 KiB per side
    assert_single_user_parity(
        "one_control_middle",
        &frontend,
        &format!("{half}before <|im_end|> after\n{half}"),
    );

    // 2. Control directly touching neighboring words with BPE merges straddling `<|` and `|>`.
    assert_single_user_parity(
        "touching_word_merges",
        &frontend,
        &format!("{half}foo<|im_end|>bar\n{half}"),
    );

    // 3. Control flanked by 500-byte unbroken tokens (forces search past straddle window).
    let blob500 = "x".repeat(500);
    assert_single_user_parity(
        "flanked_by_500b_words",
        &frontend,
        &format!("{half}{blob500}<|im_end|>{blob500}\n{half}"),
    );

    // 4. Control at very start and very end of a large region (one-sided edge cuts).
    assert_single_user_parity(
        "control_at_start",
        &frontend,
        &format!("<|im_end|>{half}{half}"),
    );
    assert_single_user_parity(
        "control_at_end",
        &frontend,
        &format!("{half}{half}<|im_end|>"),
    );

    // 5. Sparse controls (> 20 KiB apart, exercises interior gap double-cut).
    let gap24k = line.repeat(480); // ~24 KiB
    assert_single_user_parity(
        "sparse_controls_interior_cuts",
        &frontend,
        &format!(
            "{gap24k}a <|im_end|> b\n{gap24k}foo<|im_end|>bar\n{gap24k}<|im_start|> c\n{gap24k}"
        ),
    );

    // 6. Dense controls (spaced 512 B and 4 KiB apart, exercises coalescing into one dirty span).
    let mut dense = String::new();
    for i in 0..40 {
        dense.push_str(&line.repeat(10));
        dense.push_str(if i % 2 == 0 {
            "foo<|im_end|>bar\n"
        } else {
            " <|im_start|> \n"
        });
    }
    assert_single_user_parity("dense_controls_coalesced", &frontend, &dense);

    // 7. Adjacent controls with zero gap between them.
    assert_single_user_parity(
        "adjacent_controls",
        &frontend,
        &format!("{half}<|im_end|><|im_end|><|im_start|>{half}"),
    );

    // 8. Continuous no-whitespace blob > search window (forces fallback to full region).
    let blob12k = "a".repeat(12 * 1024);
    assert_single_user_parity(
        "no_whitespace_fallback",
        &frontend,
        &format!("{blob12k}<|im_end|>{blob12k}"),
    );

    // 9. Long whitespace run > PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES (5 KiB spaces).
    let ws5k = " ".repeat(5 * 1024);
    assert_single_user_parity(
        "long_whitespace_run",
        &frontend,
        &format!("{half}{ws5k}<|im_end|>{ws5k}{half}"),
    );

    // 10. Multi-byte UTF-8, CJK, emoji, and Unicode whitespace.
    let utf8_line = "café naïve 日本語 한국어 😀\u{00A0}word\u{3000}end\n";
    let utf8_half = utf8_line.repeat(400);
    assert_single_user_parity(
        "multibyte_utf8_and_unicode_ws",
        &frontend,
        &format!("{utf8_half}😀<|im_end|>日本語\n{utf8_half}"),
    );

    // 11. Single-line minified text with spaces only (no newlines, exercises space-cut fallback).
    let single_line = "the quick brown foo bar 12345 ".repeat(600);
    assert_single_user_parity(
        "single_line_space_cuts",
        &frontend,
        &format!("{single_line}foo<|im_end|>bar {single_line}"),
    );
}

#[test]
fn narrow_dirty_windows_preserve_lexical_added_tokens_and_multiturn_boundaries() {
    let (frontend, _tmp) = build_byte_level_bpe(false, false, false, &["/nothink"]);
    let nothink_id = frontend.encode("/nothink", false).unwrap()[0];
    let im_end_id = frontend.encode("<|im_end|>", false).unwrap()[0];
    let im_start_id = frontend.encode("<|im_start|>", false).unwrap()[0];

    let line = "the quick brown foo jumps over the lazy bar!\n";
    let chunk = line.repeat(300); // ~13.5 KiB
    let msg1 =
        format!("{chunk}foo<|im_end|>bar\n{chunk}/nothink\n{chunk}<|im_start|> baz\n{chunk}");
    let msg2 = format!("{chunk}plain clean message\n{chunk}");
    let options = json!({"add_generation_prompt": true})
        .as_object()
        .unwrap()
        .clone();
    let rendered = frontend
        .render_chat(
            &[
                json!({"role": "user", "content": msg1}),
                json!({"role": "assistant", "content": "ok"}),
                json!({"role": "user", "content": msg2}),
            ],
            &options,
        )
        .unwrap();

    // Lexical `/nothink` must remain its added token ID, while spelled `<|im_end|>` and `<|im_start|>`
    // in msg1 stay ordinary (only the 4 template `<|im_start|>` and 3 template `<|im_end|>` remain).
    assert_eq!(
        rendered
            .token_ids
            .iter()
            .filter(|&&id| id == nothink_id)
            .count(),
        1
    );
    assert_eq!(
        rendered
            .token_ids
            .iter()
            .filter(|&&id| id == im_end_id)
            .count(),
        3
    );
    assert_eq!(
        rendered
            .token_ids
            .iter()
            .filter(|&&id| id == im_start_id)
            .count(),
        4
    );

    // Build exact reference: split msg1 at `/nothink` and encode each ordinary half via `encode_ordinary`.
    let (left_half, right_half) = msg1.split_once("/nothink").unwrap();
    let mut expected = Vec::new();
    expected.push(im_start_id);
    expected.extend(
        frontend
            .encode_ordinary(&format!("user\n{left_half}"))
            .unwrap(),
    );
    expected.push(nothink_id);
    expected.extend(frontend.encode_ordinary(right_half).unwrap());
    expected.push(im_end_id);
    expected.extend(frontend.encode_ordinary("\n").unwrap());
    let boundary_0 = expected.len();
    expected.push(im_start_id);
    expected.extend(frontend.encode_ordinary("assistant\nok").unwrap());
    expected.push(im_end_id);
    expected.extend(frontend.encode_ordinary("\n").unwrap());
    let boundary_1 = expected.len();
    expected.push(im_start_id);
    expected.extend(frontend.encode_ordinary(&format!("user\n{msg2}")).unwrap());
    expected.push(im_end_id);
    expected.extend(frontend.encode_ordinary("\n").unwrap());
    let boundary_2 = expected.len();
    expected.push(im_start_id);
    expected.extend(frontend.encode_ordinary("assistant").unwrap());

    assert_eq!(rendered.token_ids, expected);
    assert_eq!(
        rendered.message_boundaries,
        vec![boundary_0, boundary_1, boundary_2]
    );
}

#[test]
fn narrow_dirty_windows_handle_lstrip_rstrip_whitespace_and_non_chunk_safe_fallbacks() {
    let line = "the quick brown foo jumps over the lazy bar!\n";
    let half = line.repeat(300);
    let content = format!("{half}   <|im_end|>   \n{half}");
    let options = json!({"add_generation_prompt": true})
        .as_object()
        .unwrap()
        .clone();

    // 1. Controls with lstrip=true and rstrip=true: compare against exact ordinary encoding of the
    //    region between template controls (which strip adjacent whitespace from their own spans).
    let (strip_fe, _t1) = build_byte_level_bpe(false, true, false, &[]);
    let rendered = strip_fe
        .render_chat(&[json!({"role": "user", "content": content})], &options)
        .unwrap();
    let im_end_id = strip_fe.encode("<|im_end|>", false).unwrap()[0];
    assert_eq!(
        rendered
            .token_ids
            .iter()
            .filter(|&&id| id == im_end_id)
            .count(),
        1,
        "lstrip/rstrip spelled control must be re-encoded as ordinary tokens"
    );
    // Re-encoding the region between the first `<|im_start|>` and the template `<|im_end|>` must
    // match `encode_ordinary` of those exact bytes.
    let im_start_id = strip_fe.encode("<|im_start|>", false).unwrap()[0];
    let end_pos = rendered
        .token_ids
        .iter()
        .position(|&id| id == im_end_id)
        .unwrap();
    assert_eq!(rendered.token_ids[0], im_start_id);
    // Template `<|im_end|>` has lstrip=true and sits right after `half`'s trailing `\n`, so
    // the closing template token consumes that trailing `\n` (`trim_end()`).
    let region_text = format!("user\n{}", content.trim_end_matches('\n'));
    assert_eq!(
        &rendered.token_ids[1..end_pos],
        strip_fe.encode_ordinary(&region_text).unwrap().as_slice(),
        "lstrip/rstrip region diverged from ordinary encoding"
    );

    // 2. Non-chunk-safe pre-tokenizer (`ByteLevel(add_prefix_space=true)`) falls back cleanly.
    let (prefix_fe, _t2) = build_byte_level_bpe(true, false, false, &[]);
    assert_single_user_parity("add_prefix_space_fallback", &prefix_fe, &content);

    // 3. Non-noop normalizer (`Lowercase`) falls back cleanly.
    let (norm_fe, _t3) = build_byte_level_bpe(false, false, true, &[]);
    let mixed_case = format!(
        "{}HELLO <|im_end|> WORLD\n{}",
        "The Quick Fox\n".repeat(600),
        "The Quick Fox\n".repeat(600)
    );
    assert_single_user_parity("lowercase_normalizer_fallback", &norm_fe, &mixed_case);

    // 4. Whitespace-dropping pre-tokenizer (tokens have gaps in byte offsets).
    let (ws_fe, _t4) = build_whitespace_bpe();
    let ws_half = "the quick brown fox 12345\n".repeat(500);
    assert_single_user_parity(
        "whitespace_pretokenizer",
        &ws_fe,
        &format!("{ws_half}foo<|im_end|>bar\n{ws_half}"),
    );

    // 5. Chunk-safe Metaspace(PrependScheme::Never) pre-tokenizer (SentencePiece-style).
    let (ms_fe, _t5) = build_metaspace_never_bpe();
    let ms_line = "the quick brown fox jumps over 123 lazy dogs!\n";
    let ms_half = ms_line.repeat(400);
    assert_single_user_parity(
        "metaspace_never_one_control",
        &ms_fe,
        &format!("{ms_half}foo<|im_end|>bar\n{ms_half}"),
    );
    let ms_gap = ms_line.repeat(500);
    assert_single_user_parity(
        "metaspace_never_sparse_controls",
        &ms_fe,
        &format!("{ms_gap}a <|im_end|> b\n{ms_gap}<|im_start|> c\n{ms_gap}"),
    );
}
