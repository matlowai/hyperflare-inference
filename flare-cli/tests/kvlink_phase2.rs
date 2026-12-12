/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Offline Phase 2 verification tests for KVLink on Helios/Flare:
//! 1. Snag 2: `force_boundary_snapshots` guarantees file-boundary snapshots bypassing work budget.
//! 2. Snag 3: Embedded SM120 `kvb2_fp8_mrope_shift.cubin` ELF validation, `DECAY_BLEND` (`gamma=0.65`)
//!    math, and `BrickRegistry` `core_parameters` manifold isolation (`steering_scale` 0.0 vs 1.0).
//! 3. Snag 1: `PrefixCheckpointCache::publish_synthetic_checkpoint` + CoW patch + scheduler attach
//!    bypassing contiguous token-0 prefix hashing.
//! 4. Snag 4: DFlash2 sliding-window short-tail (`< 16` tokens) refresh clamp (2 decode steps at
//!    width 1, then full 7-draft speculation; immediate full speculation when tail >= 16 tokens).
//! 5. HTTP `/v1/kv/{extract,mount,patch}` DTOs + `/v1/chat/completions` option decoding.

use std::collections::BTreeMap;

use flare_helios::{
    cache::{Fence, PageId, RetentionRole, StateSnapshot},
    execution::{GraphDescriptor, GraphKind, SamplingMode},
    kvlink::{
        BrickRecord, BrickRegistry, CODEC_ENCODING_BYTES, CODEC_ENCODING_FLOAT32_MATRIX_128,
        ComposeMode, DEFAULT_DECAY_BLEND_GAMMA, KVB2_FP8_MROPE_SHIFT_CUBIN, KVLINK_PAGE_TOKENS,
        KvExtractRequest, KvExtractResponse, KvMountRequest, KvMountResponse, KvPatchRequest,
        KvPatchResponse, KvPlaneKind, StateRowKvLinkLayout, classify_kv_plane,
        compose_gdn_state_host, compose_state_row_bytes_host, core_parameters_digest,
        decay_blend_weights, pad_to_page_alignment, validate_cubin_elf,
    },
    model::{CoreParameters, VisionCapabilities},
    scheduler::{
        KVLINK_DFLASH_REFRESH_STEPS, KVLINK_DFLASH_REFRESH_TAIL_THRESHOLD, PolicyConfig,
        RequestScheduler, RequestSpec, SchedulerCapabilities, SchedulerLimits,
        dflash_refresh_steps_for_attach,
    },
    server::{LoopBreakerMode, decode_chat_options},
};
use flare_selene::StateSlotId;
use serde_json::json;

const TEST_IDENTITY: [u8; 32] = [0x5A; 32];

fn make_scheduler(max_snapshots: u32, speculative: bool) -> RequestScheduler {
    let limits = SchedulerLimits {
        max_active: 4,
        request_slots: 4,
        max_sequence_tokens: 4096,
        prefill_chunk_size: 256,
        pages: 64,
        snapshots: max_snapshots,
    };
    let capabilities = SchedulerCapabilities {
        completion_token_capacity: if speculative { 8 } else { 1 },
        vocabulary: 32000,
        page_tokens: 64,
        vision: VisionCapabilities {
            feature_slots: 0,
            features_per_request: 0,
            max_images: 0,
            patches_per_feature: 0,
            patch_capacities: Vec::new(),
        },
        draft_pages_per_request: if speculative { 1 } else { 0 },
        completion_inputs: Vec::new(),
        speculative_allocations: Vec::new(),
        state_rows_per_request: None,
        core_parameters: Vec::new(),
    };
    let mut scheduler = RequestScheduler::new(TEST_IDENTITY, limits, capabilities).unwrap();
    scheduler.prefill_graphs(&[64, 128, 256]).unwrap();
    if speculative {
        scheduler.enable_speculation(&[1, 8]).unwrap();
        scheduler
            .speculative_graphs(&[(1, 1), (1, 8), (4, 1), (4, 8)])
            .unwrap();
    }
    let mut graphs = Vec::new();
    for batch in [1usize, 2, 4] {
        for kind in [
            GraphKind::Init,
            GraphKind::Restore,
            GraphKind::Snapshot,
            GraphKind::Resume,
            GraphKind::Decode,
            GraphKind::Speculative,
        ] {
            let widths: &[usize] = if kind == GraphKind::Speculative {
                &[1, 8]
            } else {
                &[1]
            };
            for &tokens in widths {
                graphs.push(GraphDescriptor {
                    name: format!("{kind:?}-{batch}-{tokens}"),
                    kind,
                    sampling_mode: SamplingMode::General,
                    handle: 1,
                    batch_capacity: batch,
                    token_capacity: tokens,
                    draft_tokens: if kind == GraphKind::Speculative {
                        tokens - 1
                    } else {
                        0
                    },
                    packed_token_capacity: if kind == GraphKind::Speculative {
                        batch * tokens
                    } else {
                        0
                    },
                    prefill_capacity: 0,
                    estimated_duration_ns: 1000,
                    input_bindings: Vec::new(),
                    tuned_bindings: Vec::new(),
                    confidence_width: 0,
                });
            }
        }
    }
    for tokens in [64usize, 128, 256] {
        graphs.push(GraphDescriptor {
            name: format!("Prefill-{tokens}"),
            kind: GraphKind::Prefill,
            sampling_mode: SamplingMode::General,
            handle: 1,
            batch_capacity: 1,
            token_capacity: tokens,
            draft_tokens: 0,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 1000,
            input_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
            confidence_width: 0,
        });
    }
    scheduler.graph_durations(&graphs).unwrap();
    scheduler
}

#[test]
fn snag2_force_boundary_snapshots_bypasses_work_budget() {
    let mut scheduler = make_scheduler(16, false);
    // Explicitly set extra-work fraction to 0.0 (budgeted mode skips intermediate boundaries).
    scheduler
        .configure_policy(PolicyConfig {
            checkpoint_extra_work_fraction: 0.0,
            ..PolicyConfig::default()
        })
        .unwrap();

    let boundaries = vec![64, 128, 192];
    let normal_handle = scheduler
        .admit(RequestSpec {
            prompt: (0..256).collect(),
            message_boundaries: boundaries.clone(),
            conditioning: Vec::new(),
            max_new_tokens: 8,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: true,
            preserve_message_anchor: false,
            force_boundary_snapshots: false,
            skip_host_prefix_offload: false,
            synthetic_checkpoint: None,
            synthetic_tail_cache: false,
        })
        .unwrap();
    let normal_cuts = scheduler.planned_boundary_cuts(normal_handle).unwrap();
    assert!(
        !normal_cuts.contains(&64) && !normal_cuts.contains(&128),
        "default work budget (0.0) should skip intermediate boundaries, got {normal_cuts:?}"
    );

    let forced_handle = scheduler
        .admit(RequestSpec {
            prompt: (1000..1256).collect(),
            message_boundaries: boundaries,
            conditioning: Vec::new(),
            max_new_tokens: 8,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: true,
            preserve_message_anchor: false,
            force_boundary_snapshots: true,
            skip_host_prefix_offload: false,
            synthetic_checkpoint: None,
            synthetic_tail_cache: false,
        })
        .unwrap();
    let forced_cuts = scheduler.planned_boundary_cuts(forced_handle).unwrap();
    assert_eq!(
        forced_cuts,
        vec![64, 128, 192, 256],
        "force_boundary_snapshots=true must schedule every eligible 64-aligned file boundary + endpoint"
    );
}

#[test]
fn snag3_brick_registry_enforces_core_parameters_manifold_isolation() {
    let mut registry = BrickRegistry::new();
    let mut scale_zero: CoreParameters = BTreeMap::new();
    scale_zero.insert("steering_scale".into(), 0.0);
    let mut scale_one: CoreParameters = BTreeMap::new();
    scale_one.insert("steering_scale".into(), 1.0);
    let mut scale_neg_zero: CoreParameters = BTreeMap::new();
    scale_neg_zero.insert("steering_scale".into(), -0.0);

    // Canonicalization: -0.0 == +0.0, while 0.0 != 1.0.
    assert_eq!(
        core_parameters_digest(&scale_zero),
        core_parameters_digest(&scale_neg_zero)
    );
    assert_ne!(
        core_parameters_digest(&scale_zero),
        core_parameters_digest(&scale_one)
    );

    // Page padding aligns cleanly to 64 tokens (kpool = 4).
    let padded = pad_to_page_alignment(&[1, 2, 3], 0, KVLINK_PAGE_TOKENS);
    assert_eq!(padded.len(), 64);
    assert_eq!(&padded[..3], &[1, 2, 3]);
    assert!(padded[3..].iter().all(|&t| t == 0));

    // Register unaligned brick -> rejected.
    let bad_brick = BrickRecord::new(
        "unaligned",
        vec![PageId(0)],
        StateSlotId(1),
        None,
        0,
        65,
        vec![7; 65],
        scale_zero.clone(),
    );
    assert!(registry.register(bad_brick).is_err());

    // Register valid bricks on two distinct steering manifolds (0.0 vs 1.0).
    let brick_a0 = BrickRecord::new(
        "file_a_s0",
        vec![PageId(0), PageId(1)],
        StateSlotId(1),
        None,
        64,
        128,
        vec![10; 128],
        scale_zero.clone(),
    );
    let brick_b0 = BrickRecord::new(
        "file_b_s0",
        vec![PageId(2)],
        StateSlotId(2),
        None,
        64,
        64,
        vec![20; 64],
        scale_zero.clone(),
    );
    let brick_c1 = BrickRecord::new(
        "file_c_s1",
        vec![PageId(3)],
        StateSlotId(3),
        None,
        64,
        64,
        vec![30; 64],
        scale_one.clone(),
    );
    registry.register(brick_a0).unwrap();
    registry.register(brick_b0).unwrap();
    registry.register(brick_c1).unwrap();
    assert_eq!(registry.len(), 3);

    // Same-manifold mount succeeds.
    let ok_s0 = registry
        .resolve_for_mount(&["file_a_s0".into(), "file_b_s0".into()], &scale_zero)
        .unwrap();
    assert_eq!(ok_s0.len(), 2);
    let ok_s1 = registry
        .resolve_for_mount(&["file_c_s1".into()], &scale_one)
        .unwrap();
    assert_eq!(ok_s1.len(), 1);

    // Cross-manifold mounts (0.0 vs 1.0) MUST be rejected!
    let err_cross = registry
        .resolve_for_mount(&["file_a_s0".into(), "file_c_s1".into()], &scale_zero)
        .unwrap_err()
        .to_string();
    assert!(
        err_cross.contains("core_parameters mismatch"),
        "expected cross-manifold rejection, got: {err_cross}"
    );
    assert!(
        registry
            .resolve_for_mount(&["file_a_s0".into()], &scale_one)
            .is_err()
    );
}

#[test]
fn snag3_embedded_sm120_cubin_elf_and_decay_blend_math() {
    // 1. Validate embedded pre-built SM120 cubin ELF header & exported kernel names.
    let info = validate_cubin_elf(KVB2_FP8_MROPE_SHIFT_CUBIN).unwrap();
    assert!(info.size_bytes >= 60_000, "unexpected cubin size {}", info.size_bytes);
    assert_eq!(info.elf_class, 2);
    assert_eq!(info.elf_data, 1);
    assert_eq!(info.machine, 190);
    assert!(info.section_count > 0);
    for kernel in [
        b"kvb2_mount_k_mrope_fp8".as_slice(),
        b"kvb2_shift_compressed_k_mrope".as_slice(),
        b"kvb2_compose_gdn_state".as_slice(),
        b"kvb2_shift_main_k_fp8_inplace".as_slice(),
    ] {
        assert!(
            KVB2_FP8_MROPE_SHIFT_CUBIN
                .windows(kernel.len())
                .any(|w| w == kernel),
            "embedded cubin missing kernel symbol {:?}",
            String::from_utf8_lossy(kernel)
        );
    }

    // 2. Validate ComposeMode parsing & DECAY_BLEND (gamma=0.65) convex normalization math.
    assert_eq!(
        ComposeMode::parse("decay_blend", None).unwrap(),
        ComposeMode::DecayBlend {
            gamma: DEFAULT_DECAY_BLEND_GAMMA
        }
    );
    assert_eq!(
        ComposeMode::parse("naive_zero", None).unwrap(),
        ComposeMode::NaiveZero
    );
    assert_eq!(
        ComposeMode::parse("naive_last", None).unwrap(),
        ComposeMode::NaiveLast
    );
    assert!(ComposeMode::parse("decay_blend", Some(1.5)).is_err());
    assert!(ComposeMode::parse("decay_blend", Some(-0.1)).is_err());
    assert!(ComposeMode::parse("unknown", None).is_err());

    let (w_a, w_b) = decay_blend_weights(0.65, 1.0);
    assert!((w_a - 0.65).abs() < 1e-6);
    assert!((w_b - 0.35).abs() < 1e-6);
    assert!((w_a + w_b - 1.0).abs() < 1e-6);

    let a = [2.0f32, -4.0, 10.0, 0.0];
    let b = [4.0f32, 6.0, 0.0, 8.0];
    let mut dst = [0.0f32; 4];

    compose_gdn_state_host(&mut dst, Some(&a), Some(&b), ComposeMode::NaiveZero, 1.0);
    assert_eq!(dst, [0.0; 4]);

    compose_gdn_state_host(&mut dst, Some(&a), Some(&b), ComposeMode::NaiveLast, 1.0);
    assert_eq!(dst, b);

    compose_gdn_state_host(
        &mut dst,
        Some(&a),
        Some(&b),
        ComposeMode::DecayBlend { gamma: 0.65 },
        1.0,
    );
    for i in 0..4 {
        let expected = 0.65 * a[i] + 0.35 * b[i];
        assert!(
            (dst[i] - expected).abs() < 1e-5,
            "idx {i}: got {}, expected {expected}",
            dst[i]
        );
    }
}

#[test]
fn snag1_synthetic_checkpoint_publish_patch_and_scheduler_attach() {
    let mut scheduler = make_scheduler(16, false);
    let digest = core_parameters_digest(&BTreeMap::new());

    // Allocate 3 pages (192 tokens) + 1 snapshot and publish synthetic checkpoint.
    let (pages, snaps) = scheduler.allocate_kvlink_storage(3, 1).unwrap();
    let (cp_id, handle) = scheduler
        .publish_synthetic_checkpoint(
            None,
            &pages,
            StateSnapshot {
                id: snaps[0],
                consumed_tokens: 192,
            },
            digest,
        )
        .unwrap();
    assert!(handle.starts_with("kvlink-cp-"));

    // Lookup by synthetic handle succeeds and returns exact page chain & snapshot.
    let lookup = scheduler
        .lookup_synthetic_checkpoint(&handle)
        .unwrap()
        .expect("synthetic checkpoint must be lookup-ready");
    assert_eq!(lookup.checkpoint, Some(cp_id));
    assert_eq!(lookup.consumed_tokens, 192);
    assert_eq!(lookup.pages, pages);
    assert_eq!(lookup.snapshot, Some(snaps[0]));

    // Copy-on-write patch page [1..2) with 1 newly allocated CoW page.
    let (cow_pages, cow_snaps) = scheduler.allocate_kvlink_storage(1, 1).unwrap();
    let (patched_id, patched_handle) = scheduler
        .patch_synthetic_checkpoint(
            cp_id,
            1,
            2,
            &cow_pages,
            StateSnapshot {
                id: cow_snaps[0],
                consumed_tokens: 192,
            },
            digest,
            None,
        )
        .unwrap();
    assert_ne!(patched_handle, handle);
    let patched_lookup = scheduler
        .lookup_synthetic_checkpoint(&patched_handle)
        .unwrap()
        .unwrap();
    assert_eq!(patched_lookup.checkpoint, Some(patched_id));
    assert_eq!(
        patched_lookup.pages,
        vec![pages[0], cow_pages[0], pages[2]]
    );
    assert!(scheduler.cache().is_page_shared(pages[0]));
    assert!(scheduler.cache().is_page_shared(pages[2]));
    assert!(!scheduler.cache().is_page_shared(cow_pages[0]));

    // Admit a request attaching directly to `patched_id` with unrelated token IDs
    // (proving contiguous token-0 prefix hashing is bypassed!) + 64-token tail.
    let req_handle = scheduler
        .admit(RequestSpec {
            prompt: (9000..9256).collect(),
            message_boundaries: Vec::new(),
            conditioning: Vec::new(),
            max_new_tokens: 32,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: true,
            preserve_message_anchor: false,
            force_boundary_snapshots: false,
            skip_host_prefix_offload: true,
            synthetic_checkpoint: Some(patched_id),
            synthetic_tail_cache: false,
        })
        .unwrap();
    let live = scheduler.request(req_handle).unwrap();
    assert_eq!(live.reused_prompt_tokens(), 192);
    assert_eq!(live.consumed_tokens, 192);
    assert_eq!(live.dflash_refresh_steps, 0);
}

#[test]
fn snag4_dflash2_short_tail_refresh_clamp_on_synthetic_attach() {
    // Pure helper checks.
    assert_eq!(
        dflash_refresh_steps_for_attach(true, 0),
        KVLINK_DFLASH_REFRESH_STEPS
    );
    assert_eq!(
        dflash_refresh_steps_for_attach(true, KVLINK_DFLASH_REFRESH_TAIL_THRESHOLD - 1),
        KVLINK_DFLASH_REFRESH_STEPS
    );
    assert_eq!(
        dflash_refresh_steps_for_attach(true, KVLINK_DFLASH_REFRESH_TAIL_THRESHOLD),
        0
    );
    assert_eq!(dflash_refresh_steps_for_attach(true, 400), 0);
    assert_eq!(dflash_refresh_steps_for_attach(false, 4), 0);

    // End-to-end scheduler check on speculative core (width = 8 -> 7 draft tokens).
    let mut scheduler = make_scheduler(16, true);
    let digest = core_parameters_digest(&BTreeMap::new());
    let (pages, snaps) = scheduler.allocate_kvlink_storage(2, 1).unwrap();
    let (cp_id, _) = scheduler
        .publish_synthetic_checkpoint(
            None,
            &pages,
            StateSnapshot {
                id: snaps[0],
                consumed_tokens: 128,
            },
            digest,
        )
        .unwrap();

    // Case A: Short tail (8 new tokens < 16) -> clamped to width 1 for 2 decode steps!
    let short_handle = scheduler
        .admit(RequestSpec {
            prompt: (0..136).collect(),
            message_boundaries: Vec::new(),
            conditioning: Vec::new(),
            max_new_tokens: 32,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: true,
            preserve_message_anchor: false,
            force_boundary_snapshots: false,
            skip_host_prefix_offload: true,
            synthetic_checkpoint: Some(cp_id),
            synthetic_tail_cache: false,
        })
        .unwrap();
    assert_eq!(
        scheduler.request(short_handle).unwrap().dflash_refresh_steps,
        2
    );
    assert_eq!(
        scheduler.speculative_limit_for(short_handle, 8).unwrap(),
        1,
        "short-tail synthetic attach must clamp speculative width to 1 for DFlash2 ring refresh"
    );

    // Case B: Long tail (320 new tokens, e.g. Back Join-Table Binder) -> full 7-draft width immediately!
    let long_handle = scheduler
        .admit(RequestSpec {
            prompt: (0..448).collect(),
            message_boundaries: Vec::new(),
            conditioning: Vec::new(),
            max_new_tokens: 32,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: true,
            preserve_message_anchor: false,
            force_boundary_snapshots: false,
            skip_host_prefix_offload: true,
            synthetic_checkpoint: Some(cp_id),
            synthetic_tail_cache: false,
        })
        .unwrap();
    assert_eq!(
        scheduler.request(long_handle).unwrap().dflash_refresh_steps,
        0
    );
    assert_eq!(
        scheduler.speculative_limit_for(long_handle, 8).unwrap(),
        8,
        "Back Join-Table tail (>= 16 tokens) must keep full 7-draft speculation active"
    );

    // Verify committing a Decode/Speculative step decrements dflash_refresh_steps down to 0
    // and restores full width 8.
    let mut seq_scheduler = make_scheduler(16, true);
    let (p2, s2) = seq_scheduler.allocate_kvlink_storage(2, 1).unwrap();
    let (cp2, _) = seq_scheduler
        .publish_synthetic_checkpoint(
            None,
            &p2,
            StateSnapshot {
                id: s2[0],
                consumed_tokens: 128,
            },
            digest,
        )
        .unwrap();
    // 4-token short tail (< 16) after synthetic checkpoint -> Restore -> Prefill -> 2 clamped decode steps -> width 8.
    let h = seq_scheduler
        .admit(RequestSpec {
            prompt: (0..132).collect(),
            message_boundaries: Vec::new(),
            conditioning: Vec::new(),
            max_new_tokens: 16,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: true,
            preserve_message_anchor: false,
            force_boundary_snapshots: false,
            skip_host_prefix_offload: true,
            synthetic_checkpoint: Some(cp2),
            synthetic_tail_cache: false,
        })
        .unwrap();
    assert_eq!(seq_scheduler.speculative_limit_for(h, 8).unwrap(), 1);
    let mut fence = 1u64;
    // Step 1: Restore
    let restore = seq_scheduler.plan().unwrap();
    assert_eq!(restore.kind, GraphKind::Restore);
    seq_scheduler.commit(&restore, Fence(fence)).unwrap();
    let mut rec = vec![flare_helios::execution::CompletionRecord::default(); 4];
    rec[h.slot as usize] = flare_helios::execution::CompletionRecord {
        generation: h.generation as i64,
        submission_sequence: fence as i64,
        consumed_tokens: 128,
        generated_tokens: 0,
        token_id: -1,
        status: 1,
        ..Default::default()
    };
    seq_scheduler
        .complete(Fence(fence), &rec, Default::default())
        .unwrap();
    fence += 1;
    // Restore must NOT have decremented dflash_refresh_steps yet!
    assert_eq!(seq_scheduler.request(h).unwrap().dflash_refresh_steps, 2);

    // Step 2: Prefill the 4-token short tail -> still must NOT decrement dflash_refresh_steps!
    let prefill = seq_scheduler.plan().unwrap();
    assert_eq!(prefill.kind, GraphKind::Prefill);
    seq_scheduler.commit(&prefill, Fence(fence)).unwrap();
    rec[h.slot as usize] = flare_helios::execution::CompletionRecord {
        generation: h.generation as i64,
        submission_sequence: fence as i64,
        consumed_tokens: 132,
        generated_tokens: 1,
        token_id: 99,
        status: 1,
        ..Default::default()
    };
    seq_scheduler
        .complete(Fence(fence), &rec, Default::default())
        .unwrap();
    fence += 1;
    assert_eq!(seq_scheduler.request(h).unwrap().dflash_refresh_steps, 2);

    // Drain any prompt-endpoint Snapshot step (must NOT decrement dflash_refresh_steps!).
    let mut consumed = 132i64;
    let mut generated = 1i64;
    loop {
        let next = seq_scheduler.plan().unwrap();
        if next.kind != GraphKind::Snapshot {
            break;
        }
        seq_scheduler.commit(&next, Fence(fence)).unwrap();
        rec[h.slot as usize] = flare_helios::execution::CompletionRecord {
            generation: h.generation as i64,
            submission_sequence: fence as i64,
            consumed_tokens: consumed,
            generated_tokens: generated,
            token_id: -1,
            status: 1,
            ..Default::default()
        };
        seq_scheduler
            .complete(Fence(fence), &rec, Default::default())
            .unwrap();
        fence += 1;
        assert_eq!(seq_scheduler.request(h).unwrap().dflash_refresh_steps, 2);
    }

    // Next 2 decode/speculative steps must clamp lane tokens to 1 and decrement to 0.
    for expected_after in [1u8, 0u8] {
        let plan = seq_scheduler.plan().unwrap();
        assert!(
            matches!(plan.kind, GraphKind::Decode | GraphKind::Speculative | GraphKind::Resume),
            "expected decode/speculative step, got {:?}",
            plan.kind
        );
        assert_eq!(
            plan.lanes[0].tokens, 1,
            "DFlash2 refresh step must clamp lane tokens to 1"
        );
        seq_scheduler.commit(&plan, Fence(fence)).unwrap();
        assert_eq!(
            seq_scheduler.request(h).unwrap().dflash_refresh_steps,
            expected_after
        );
        consumed += 1;
        generated += 1;
        rec[h.slot as usize] = flare_helios::execution::CompletionRecord {
            generation: h.generation as i64,
            submission_sequence: fence as i64,
            consumed_tokens: consumed,
            generated_tokens: generated,
            token_id: 42,
            status: 1,
            vector: (plan.kind == GraphKind::Speculative).then(|| {
                let mut tokens = vec![-1i64; 8];
                tokens[0] = 42;
                flare_helios::execution::TokenVector {
                    emitted_count: 1,
                    offered_drafts: 0,
                    accepted_drafts: 0,
                    verification_width: 1,
                    tokens,
                    ..Default::default()
                }
            }),
            ..Default::default()
        };
        seq_scheduler
            .complete(Fence(fence), &rec, Default::default())
            .unwrap();
        fence += 1;
    }
    // Step 3+: DFlash2 ring is refreshed -> full speculative width (8) restored!
    assert_eq!(seq_scheduler.speculative_limit_for(h, 8).unwrap(), 8);
    let post_refresh = seq_scheduler.plan().unwrap();
    assert_eq!(
        post_refresh.lanes[0].tokens, 8,
        "after 2 refresh steps, full speculative width (8) must resume"
    );
}

#[test]
fn http_kv_control_plane_dtos_and_chat_options_decoding() {
    // 1. /v1/kv/extract DTO round-trip
    let extract_req: KvExtractRequest = serde_json::from_value(json!({
        "brick_id": "src/auth.rs",
        "primer_text": "# Repo Map\n",
        "body_text": "pub fn verify() -> bool { true }\n",
        "core_parameters": {"steering_scale": 0.0}
    }))
    .unwrap();
    assert_eq!(extract_req.brick_id, "src/auth.rs");
    assert_eq!(extract_req.core_parameters["steering_scale"], 0.0);
    let extract_resp = KvExtractResponse {
        brick_id: "src/auth.rs".into(),
        orig_pos_offset: 64,
        n_tokens: 128,
        n_pages: 2,
        extract_ms: 12.4,
    };
    let extract_json = serde_json::to_value(&extract_resp).unwrap();
    assert_eq!(extract_json["n_pages"], 2);

    // 2. /v1/kv/mount DTO defaults & round-trip
    let mount_req: KvMountRequest = serde_json::from_value(json!({
        "brick_ids": ["b0", "b1"],
        "core_parameters": {"steering_scale": 0.0}
    }))
    .unwrap();
    assert_eq!(mount_req.compose_mode, "decay_blend");
    assert_eq!(mount_req.gamma, None);
    let mount_resp = KvMountResponse {
        shared_pages_reused: 0,
        allocated_pages: 8,
        view_cache_hit: false,
        checkpoint_id: "kvlink-cp-7".into(),
        total_tokens: 512,
        n_pages: 8,
        compose_ms: 3.1,
    };
    assert_eq!(
        serde_json::to_value(&mount_resp).unwrap()["checkpoint_id"],
        "kvlink-cp-7"
    );

    // 3. /v1/kv/patch DTO round-trip
    let patch_req: KvPatchRequest = serde_json::from_value(json!({
        "base_checkpoint_id": "kvlink-cp-7",
        "page_start": 2,
        "page_end": 4,
        "replacement_brick_id": "src/auth_v2.rs",
        "core_parameters": {"steering_scale": 0.0}
    }))
    .unwrap();
    assert_eq!(patch_req.page_start, 2);
    assert_eq!(patch_req.page_end, 4);
    let patch_resp = KvPatchResponse {
        checkpoint_id: "kvlink-cp-8".into(),
        patch_ms: 1.8,
        total_tokens: 512,
    };
    assert_eq!(
        serde_json::to_value(&patch_resp).unwrap()["total_tokens"],
        512
    );

    // 4. /v1/chat/completions decoding for Phase 1 + Phase 2 request extensions
    let opts = decode_chat_options(json!({
        "model": "qwen4",
        "messages": [{"role": "user", "content": "Fix bug"}],
        "max_tokens": 65536,
        "kvlink_checkpoint_id": "kvlink-cp-8",
        "message_boundaries": [192, 64, 128, 64],
        "force_boundary_snapshots": true,
        "loop_breaker_mode": "nudge_close_think",
        "monitor_entropy": true
    }))
    .unwrap();
    assert_eq!(opts.kvlink_checkpoint_id.as_deref(), Some("kvlink-cp-8"));
    assert_eq!(opts.message_boundaries, Some(vec![64, 128, 192]));
    assert!(opts.force_boundary_snapshots);
    assert_eq!(opts.loop_breaker_mode, LoopBreakerMode::NudgeCloseThink);
    assert!(opts.monitor_entropy);

    // Invalid field values rejected cleanly.
    assert!(
        decode_chat_options(json!({
            "model": "qwen4",
            "messages": [{"role": "user", "content": "hi"}],
            "kvlink_checkpoint_id": "   "
        }))
        .is_err()
    );
    assert!(
        decode_chat_options(json!({
            "model": "qwen4",
            "messages": [{"role": "user", "content": "hi"}],
            "message_boundaries": [0]
        }))
        .is_err()
    );
    assert!(
        decode_chat_options(json!({
            "model": "qwen4",
            "messages": [{"role": "user", "content": "hi"}],
            "loop_breaker_mode": "invalid"
        }))
        .is_err()
    );

    // Verify RetentionRole stays constructible & ordered for synthetic checkpoints.
    assert!(RetentionRole::Anchor > RetentionRole::Message);
}

#[test]
fn preflight_state_row_layout_preserves_conv1d_and_stamps_consumed_tokens() {
    use flare_selene::{CacheGeometry, Plane, geometry::CodecField};

    // Synthetic WARMIND-v2-shaped STATE_ROWS layout:
    //   [0..64)     gdn.0.recurrent (FP32, encoding=1)
    //   [64..128)   gdn.0.convolution (BF16, encoding=20)
    //   [128..192)  gdn.1.recurrent (FP32, encoding=1)
    //   [192..256)  gdn.1.convolution (BF16, encoding=20)
    //   [256..320)  ple_convolution (encoding=32)
    //   [320..352)  last_hidden (BF16, encoding=2)
    //   [352..360)  consumed_tokens (i64, encoding=0)
    //   [360..376)  ple_history (2x i64, encoding=0)
    //   [376..384)  rope_delta (i64, encoding=0)
    let row_bytes = 512u64;
    let geometry = CacheGeometry {
        page_tokens: 64,
        page_capacity: 64,
        row_capacity: 16,
        row: Plane {
            name: "continuations".into(),
            address: 0x1000_0000,
            unit_bytes: row_bytes,
        },
        planes: vec![
            Plane {
                name: "kv-3-key".into(),
                address: 0x2000_0000,
                unit_bytes: 32768,
            },
            Plane {
                name: "kv-3-selector".into(),
                address: 0x3000_0000,
                unit_bytes: 4096,
            },
            Plane {
                name: "kv-3-value".into(),
                address: 0x4000_0000,
                unit_bytes: 32768,
            },
        ],
        placement: Default::default(),
        codec_fields: vec![
            CodecField {
                buffer: "continuations".into(),
                offset: 0,
                length: 64,
                encoding: CODEC_ENCODING_FLOAT32_MATRIX_128,
            },
            CodecField {
                buffer: "continuations".into(),
                offset: 64,
                length: 64,
                encoding: 20,
            },
            CodecField {
                buffer: "continuations".into(),
                offset: 128,
                length: 64,
                encoding: CODEC_ENCODING_FLOAT32_MATRIX_128,
            },
            CodecField {
                buffer: "continuations".into(),
                offset: 192,
                length: 64,
                encoding: 20,
            },
            CodecField {
                buffer: "continuations".into(),
                offset: 256,
                length: 64,
                encoding: 32,
            },
            CodecField {
                buffer: "continuations".into(),
                offset: 320,
                length: 32,
                encoding: 2,
            },
            CodecField {
                buffer: "continuations".into(),
                offset: 352,
                length: 8,
                encoding: CODEC_ENCODING_BYTES,
            },
            CodecField {
                buffer: "continuations".into(),
                offset: 360,
                length: 16,
                encoding: CODEC_ENCODING_BYTES,
            },
            CodecField {
                buffer: "continuations".into(),
                offset: 376,
                length: 8,
                encoding: CODEC_ENCODING_BYTES,
            },
        ],
        snapshot_pages: Vec::new(),
    };

    let layout = StateRowKvLinkLayout::from_geometry_and_contract(&geometry, None);
    assert_eq!(layout.recurrent_spans, vec![(0, 64), (128, 64)]);
    assert_eq!(layout.consumed_tokens_offset, Some(352));

    // Build two brick state rows with distinct FP32 recurrent values AND non-zero sentinels
    // in conv1d, ple_convolution, last_hidden, ple_history, and rope_delta.
    let mut brick0 = vec![0x11u8; row_bytes as usize];
    let mut brick1 = vec![0xAAu8; row_bytes as usize];
    for i in 0..16usize {
        let a0 = (i as f32 + 1.0) * 2.0;
        let b0 = (i as f32 + 1.0) * 10.0;
        brick0[i * 4..i * 4 + 4].copy_from_slice(&a0.to_le_bytes());
        brick1[i * 4..i * 4 + 4].copy_from_slice(&b0.to_le_bytes());
        let a1 = -(i as f32 + 2.0);
        let b1 = (i as f32 + 3.0) * 4.0;
        brick0[128 + i * 4..128 + i * 4 + 4].copy_from_slice(&a1.to_le_bytes());
        brick1[128 + i * 4..128 + i * 4 + 4].copy_from_slice(&b1.to_le_bytes());
    }
    // Distinct sentinels in conv1d, ple, consumed_tokens, ple_history, rope_delta on brick1.
    brick1[64..128].fill(0x5B); // gdn.0.convolution
    brick1[192..256].fill(0x6C); // gdn.1.convolution
    brick1[256..320].fill(0x7D); // ple_convolution
    brick1[320..352].fill(0x8E); // last_hidden
    brick1[352..360].copy_from_slice(&128i64.to_le_bytes()); // old brick1 consumed_tokens
    brick1[360..376].copy_from_slice(&[0x99u8; 16]); // ple_history
    brick1[376..384].copy_from_slice(&42i64.to_le_bytes()); // rope_delta

    // 1. NAIVE_ZERO must zero ONLY recurrent spans, NEVER touch conv1d/ple/rope_delta,
    //    and stamp consumed_tokens = 512!
    let mut dst_zero = vec![0xFFu8; row_bytes as usize];
    compose_state_row_bytes_host(
        &mut dst_zero,
        &[&brick0, &brick1],
        &layout,
        ComposeMode::NaiveZero,
        512,
    )
    .unwrap();
    assert!(dst_zero[0..64].iter().all(|&b| b == 0));
    assert!(dst_zero[128..192].iter().all(|&b| b == 0));
    assert_eq!(&dst_zero[64..128], &[0x5Bu8; 64]);
    assert_eq!(&dst_zero[192..256], &[0x6Cu8; 64]);
    assert_eq!(&dst_zero[256..320], &[0x7Du8; 64]);
    assert_eq!(&dst_zero[320..352], &[0x8Eu8; 32]);
    assert_eq!(
        i64::from_le_bytes(dst_zero[352..360].try_into().unwrap()),
        512
    );
    assert_eq!(&dst_zero[360..376], &[0x99u8; 16]);
    assert_eq!(
        i64::from_le_bytes(dst_zero[376..384].try_into().unwrap()),
        42
    );

    // 2. DECAY_BLEND(gamma=0.65) must blend ONLY recurrent spans, preserve conv1d/ple/rope_delta
    //    from brick1 verbatim, and stamp consumed_tokens = 512!
    let mut dst_blend = vec![0xFFu8; row_bytes as usize];
    compose_state_row_bytes_host(
        &mut dst_blend,
        &[&brick0, &brick1],
        &layout,
        ComposeMode::DecayBlend { gamma: 0.65 },
        512,
    )
    .unwrap();
    for i in 0..16usize {
        let got0 = f32::from_le_bytes(dst_blend[i * 4..i * 4 + 4].try_into().unwrap());
        let exp0 = 0.65 * ((i as f32 + 1.0) * 2.0) + 0.35 * ((i as f32 + 1.0) * 10.0);
        assert!((got0 - exp0).abs() < 1e-4, "gdn.0[{i}]: {got0} vs {exp0}");

        let got1 = f32::from_le_bytes(
            dst_blend[128 + i * 4..128 + i * 4 + 4].try_into().unwrap(),
        );
        let exp1 = 0.65 * (-(i as f32 + 2.0)) + 0.35 * ((i as f32 + 3.0) * 4.0);
        assert!((got1 - exp1).abs() < 1e-4, "gdn.1[{i}]: {got1} vs {exp1}");
    }
    assert_eq!(&dst_blend[64..128], &[0x5Bu8; 64]);
    assert_eq!(&dst_blend[192..256], &[0x6Cu8; 64]);
    assert_eq!(&dst_blend[256..320], &[0x7Du8; 64]);
    assert_eq!(&dst_blend[320..352], &[0x8Eu8; 32]);
    assert_eq!(
        i64::from_le_bytes(dst_blend[352..360].try_into().unwrap()),
        512
    );
    assert_eq!(&dst_blend[360..376], &[0x99u8; 16]);
    assert_eq!(
        i64::from_le_bytes(dst_blend[376..384].try_into().unwrap()),
        42
    );
}

#[test]
fn preflight_warmind_v2_plane_classification_main_k_selector_and_value() {
    // Exact WARMIND v2 / qwen38 KV_PAGES allocation names:
    for layer in [3, 7, 11, 15, 19, 23, 27, 31, 35, 39] {
        assert_eq!(
            classify_kv_plane(&format!("kv-{layer}-key")),
            KvPlaneKind::MainKeyFp8
        );
        assert_eq!(
            classify_kv_plane(&format!("kv-{layer}-selector")),
            KvPlaneKind::SelectorKeyBf16
        );
        assert_eq!(
            classify_kv_plane(&format!("kv-{layer}-value")),
            KvPlaneKind::PositionInvariant
        );
    }
    // Generic / buffer-view style names + draft exclusions:
    assert_eq!(
        classify_kv_plane("cache.3.main_k_cache"),
        KvPlaneKind::MainKeyFp8
    );
    assert_eq!(
        classify_kv_plane("cache.3.compressed_k_cache"),
        KvPlaneKind::SelectorKeyBf16
    );
    assert_eq!(
        classify_kv_plane("cache.3.main_v_cache"),
        KvPlaneKind::PositionInvariant
    );
    assert_eq!(
        classify_kv_plane("draft-key"),
        KvPlaneKind::PositionInvariant
    );
    assert_eq!(
        classify_kv_plane("draft-selector"),
        KvPlaneKind::PositionInvariant
    );
}
