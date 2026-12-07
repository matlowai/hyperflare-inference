/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Offline Phase 1 verification tests for KVLink on Helios/Flare:
//! 1. Selene consumer SSD TBW rolling 24h daily write-budget guardrail (`CompositeStore`).
//! 2. Helios per-step logit entropy (`H_top20`) telemetry & online `<think>` loop-breaker.
//! 3. Helios Tier 1 CoW `PrefixCheckpointCache::clone_with_replaced_pages` & mid-decode
//!    rebase / dead-branch rewind token-splicing primitives.

use std::time::{Duration, Instant};

use flare_helios::{
    cache::{
        Fence, PageId, PrefixCheckpointCache, PrefixHistory, Publication, PublishResult,
        RetentionRole, SnapshotId, StateSnapshot,
    },
    execution::TokenLogprobs,
    offload::parse_daily_write_gb,
    server::{
        EntropyTracker, LOOP_BREAKER_MIN_REPS, LOOP_BREAKER_MIN_TOKENS, LOOP_BREAKER_NGRAM,
        LOOP_BREAKER_WINDOW, LoopBreakerMode, ThinkLoopDetector, format_ruled_out_marker,
        has_token_ngram_loop, rebase_message_boundaries, splice_rebased_prefix_tokens,
        splice_rewind_dead_branch_tokens, truncated_shannon_entropy_top20,
    },
};
use flare_selene::{
    CacheGeometry, CheckpointId, History, HostStore, Layout, PublishedCheckpoint, StateSlotId,
    StoreEvent, StoreOutcome, Tier,
    composite::CompositeStore,
    disk::DiskThread,
    disk_store::{DiskStore, Staged},
    memory::MemoryStore,
    slab::SlabPool,
    testing::{self, SimulatedGpu, TestHistory},
};

const IDENTITY: [u8; 32] = [0x42; 32];
const PAGE_TOKENS: u64 = 64;

fn test_geometry() -> CacheGeometry {
    testing::geometry(PAGE_TOKENS, &[("kv", 4096)], 4096)
}

fn make_checkpoint(
    id: u64,
    history: &TestHistory,
    tokens: u64,
    pages: Vec<flare_selene::PageId>,
    slot: u32,
) -> PublishedCheckpoint {
    PublishedCheckpoint {
        id: CheckpointId::new(id),
        key: history.key_at(tokens).unwrap(),
        bucket: history.bucket_at(tokens).unwrap(),
        ancestors: Vec::new(),
        chain_pages: pages.clone(),
        tail_pages: pages.len(),
        slot: StateSlotId(slot),
        capture_role: flare_selene::CaptureRole::Endpoint,
        prefill_saved_ns: 500_000_000,
    }
}

fn poll_store_until(
    store: &mut CompositeStore,
    events: &mut Vec<StoreEvent>,
    done: impl Fn(&CompositeStore, &[StoreEvent]) -> bool,
) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !done(store, events) {
        assert!(
            Instant::now() < deadline,
            "timed out polling CompositeStore; events={events:?}"
        );
        store.poll(events).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn selene_daily_write_budget_normal_spill_then_dram_only_fallback_and_24h_rollover() {
    let dir = tempfile::tempdir().unwrap();
    let geom = vec![test_geometry()];
    let layout = Layout::new(&geom).unwrap();
    let record_slots = layout.record_slots(2, true);
    // Retention holds 1 checkpoint (record_slots) + intake room, so storing a second
    // checkpoint forces the first checkpoint to spill to SSD.
    let pool = SlabPool::new(
        layout.page_record_bytes,
        record_slots * 2 + 2,
        record_slots + 1,
    )
    .unwrap();
    let (mem_copier, _) = SimulatedGpu::shared_mapped(&geom).unwrap();
    let (disk_copier, _) = SimulatedGpu::shared_mapped(&geom).unwrap();
    let memory = MemoryStore::new_flat(IDENTITY, pool.clone(), mem_copier).unwrap();
    let disk = DiskStore::new(
        testing::directory_lock(dir.path()).unwrap(),
        IDENTITY,
        flare_selene::geometry::fingerprint(&geom),
        1 << 30,
        geom,
        Vec::new(),
        Box::new(Staged::new(
            Some(pool),
            disk_copier,
            DiskThread::start("kvlink-phase1-tbw").unwrap(),
        )),
    )
    .unwrap();
    let mut store = CompositeStore::new(memory, disk).unwrap();
    let single_record_bytes = layout.record_bytes_for(2, true);
    let t0 = Instant::now();
    store.set_test_now(Some(t0));
    // Budget allows 1 checkpoint spill (plus header overhead), then blocks subsequent spills.
    store.set_max_write_bytes_per_day(Some(single_record_bytes + 4096));

    // 1. Store cp1 -> lands in DRAM and parks for normal SSD spill.
    let mut h1 = TestHistory::new(IDENTITY);
    let toks1: Vec<u32> = (0..(2 * PAGE_TOKENS) as u32).map(|i| i + 10).collect();
    h1.append(&toks1, &[]).unwrap();
    let cp1 = make_checkpoint(
        1,
        &h1,
        2 * PAGE_TOKENS,
        vec![flare_selene::PageId(0), flare_selene::PageId(1)],
        1,
    );
    assert_eq!(store.store(&cp1).unwrap(), StoreOutcome::Queued);
    let mut events = Vec::new();
    poll_store_until(&mut store, &mut events, |s, _| {
        s.disk().index().contains(&cp1.key)
    });
    assert!(
        !store.is_dram_only(&cp1.key),
        "first checkpoint within daily write budget should not be forced dram_only"
    );

    // 2. Store cp2 -> triggers spill of cp1 to SSD, exhausting the daily budget;
    //    once cp1 finishes spilling, cp2 lands in DRAM and routes to dram_only!
    let mut h2 = TestHistory::new(IDENTITY);
    let toks2: Vec<u32> = (0..(2 * PAGE_TOKENS) as u32)
        .map(|i| i.wrapping_mul(17) + 5)
        .collect();
    h2.append(&toks2, &[]).unwrap();
    let cp2 = make_checkpoint(
        2,
        &h2,
        2 * PAGE_TOKENS,
        vec![flare_selene::PageId(2), flare_selene::PageId(3)],
        2,
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match store.store(&cp2).unwrap() {
            StoreOutcome::Queued => break,
            StoreOutcome::Retry(_) => {
                assert!(Instant::now() < deadline, "cp2 never queued after cp1 spill");
                store.poll(&mut events).unwrap();
                std::thread::sleep(Duration::from_millis(1));
            }
            other => panic!("unexpected outcome for cp2: {other:?}"),
        }
    }
    // Wait for cp1 to be committed on SSD and cp2 to complete DRAM landing.
    events.clear();
    poll_store_until(&mut store, &mut events, |s, _| {
        s.disk().index().complete(&cp1.key) && s.disk().index().contains(&cp2.key)
    });
    let written_after_cp1 = store.daily_disk_bytes_written();
    assert!(
        written_after_cp1 >= single_record_bytes,
        "cp1 spill should be accounted in daily_disk_bytes_written (got {written_after_cp1})"
    );
    assert!(
        store.is_dram_only(&cp2.key),
        "cp2 arriving after daily SSD write budget exhaustion must route to dram_only"
    );
    assert!(store.daily_budget_dram_only_fallbacks() >= 1);
    assert!(
        !store.disk().index().complete(&cp2.key),
        "cp2 must not be written to SSD when budget is exhausted"
    );
    assert_eq!(store.daily_disk_bytes_written(), written_after_cp1);
    assert!(
        store
            .lookup(&h2, 0, u64::MAX)
            .is_some_and(|hit| hit.tier == Tier::Dram),
        "dram_only checkpoint must remain serving hits from DRAM without failing inference"
    );

    // 3. Roll clock forward > 24h: rolling window expires, budget resets, normal spill resumes.
    store.set_test_now(Some(t0 + Duration::from_secs(24 * 60 * 60 + 1)));
    assert_eq!(store.daily_disk_bytes_written(), 0);
    let mut h3 = TestHistory::new(IDENTITY);
    let toks3: Vec<u32> = (0..(2 * PAGE_TOKENS) as u32)
        .map(|i| i.wrapping_mul(31) + 9)
        .collect();
    h3.append(&toks3, &[]).unwrap();
    let cp3 = make_checkpoint(
        3,
        &h3,
        2 * PAGE_TOKENS,
        vec![flare_selene::PageId(4), flare_selene::PageId(5)],
        3,
    );
    assert_eq!(store.store(&cp3).unwrap(), StoreOutcome::Queued);
    events.clear();
    poll_store_until(&mut store, &mut events, |s, _| {
        s.disk().index().contains(&cp3.key)
    });
    assert!(
        !store.is_dram_only(&cp3.key),
        "after 24h rollover, new checkpoints should be eligible for normal SSD spill again"
    );

    store.close().unwrap();
}

#[test]
fn selene_daily_write_budget_zero_never_touches_ssd() {
    let dir = tempfile::tempdir().unwrap();
    let geom = vec![test_geometry()];
    let layout = Layout::new(&geom).unwrap();
    let record_slots = layout.record_slots(2, true);
    let pool = SlabPool::new(
        layout.page_record_bytes,
        record_slots * 2 + 2,
        record_slots + 1,
    )
    .unwrap();
    let (mem_copier, _) = SimulatedGpu::shared_mapped(&geom).unwrap();
    let (disk_copier, _) = SimulatedGpu::shared_mapped(&geom).unwrap();
    let memory = MemoryStore::new_flat(IDENTITY, pool.clone(), mem_copier).unwrap();
    let disk = DiskStore::new(
        testing::directory_lock(dir.path()).unwrap(),
        IDENTITY,
        flare_selene::geometry::fingerprint(&geom),
        1 << 30,
        geom,
        Vec::new(),
        Box::new(Staged::new(
            Some(pool),
            disk_copier,
            DiskThread::start("kvlink-phase1-tbw-zero").unwrap(),
        )),
    )
    .unwrap();
    let mut store = CompositeStore::new(memory, disk).unwrap();
    store.set_max_write_bytes_per_day(Some(0));

    let mut h1 = TestHistory::new(IDENTITY);
    let toks1: Vec<u32> = (0..(2 * PAGE_TOKENS) as u32).map(|i| i + 100).collect();
    h1.append(&toks1, &[]).unwrap();
    let cp1 = make_checkpoint(
        1,
        &h1,
        2 * PAGE_TOKENS,
        vec![flare_selene::PageId(0), flare_selene::PageId(1)],
        1,
    );
    assert_eq!(store.store(&cp1).unwrap(), StoreOutcome::Queued);
    let mut events = Vec::new();
    poll_store_until(&mut store, &mut events, |s, _| {
        s.disk().index().contains(&cp1.key)
    });
    assert!(store.is_dram_only(&cp1.key));
    assert_eq!(store.daily_disk_bytes_written(), 0);
    assert_eq!(store.daily_budget_dram_only_fallbacks(), 1);
    assert!(!store.disk().index().complete(&cp1.key));
    assert_eq!(parse_daily_write_gb("0").unwrap(), 0);
    assert_eq!(parse_daily_write_gb("50").unwrap(), 50u64 << 30);
    assert!(parse_daily_write_gb("-1").is_err());

    store.close().unwrap();
}

#[test]
fn helios_ngram_loop_detector_and_mode_parsing() {
    assert_eq!(LoopBreakerMode::parse("off").unwrap(), LoopBreakerMode::Off);
    assert_eq!(
        LoopBreakerMode::parse("soft_nudge").unwrap(),
        LoopBreakerMode::SoftNudge
    );
    assert_eq!(
        LoopBreakerMode::parse("nudge_close_think").unwrap(),
        LoopBreakerMode::NudgeCloseThink
    );
    assert!(LoopBreakerMode::parse("bogus").is_err());

    // 0 false positives on long non-repeating reasoning sequences.
    let clean: Vec<u32> = (500..2000).collect();
    assert!(!has_token_ngram_loop(
        &clean,
        LOOP_BREAKER_NGRAM,
        LOOP_BREAKER_MIN_REPS,
        LOOP_BREAKER_WINDOW,
    ));
    let mut clean_det = ThinkLoopDetector::new();
    for &tok in &clean {
        assert!(!clean_det.push_reasoning_token(tok));
    }
    assert!(!clean_det.triggered());
    assert_eq!(clean_det.window_len(), LOOP_BREAKER_WINDOW);

    // 5 non-overlapping reps of 24-gram -> below min_reps=6.
    let pattern: Vec<u32> = (10..34).collect();
    let reps5: Vec<u32> = pattern.iter().copied().cycle().take(24 * 5).collect();
    assert!(!has_token_ngram_loop(
        &reps5,
        LOOP_BREAKER_NGRAM,
        LOOP_BREAKER_MIN_REPS,
        LOOP_BREAKER_WINDOW,
    ));

    // 6 non-overlapping reps of 24-gram -> immediate catch.
    let reps6: Vec<u32> = pattern.iter().copied().cycle().take(24 * 6).collect();
    assert!(has_token_ngram_loop(
        &reps6,
        LOOP_BREAKER_NGRAM,
        LOOP_BREAKER_MIN_REPS,
        LOOP_BREAKER_WINDOW,
    ));

    // Ring buffer respects tok >= 24576 (Stage 29), stride 16, and max 1 trigger per request.
    assert_eq!(LOOP_BREAKER_MIN_TOKENS, 24_576);
    let mut det = ThinkLoopDetector::new();
    let mut trigger_steps = Vec::new();
    for step in 1..=(LOOP_BREAKER_MIN_TOKENS + 64) {
        let tok = pattern[(step - 1) % pattern.len()];
        if det.push_reasoning_token(tok) {
            trigger_steps.push(step);
        }
    }
    assert_eq!(trigger_steps, vec![LOOP_BREAKER_MIN_TOKENS]);
    assert!(det.triggered());
    assert_eq!(det.reasoning_tokens(), LOOP_BREAKER_MIN_TOKENS);
}

#[test]
fn helios_truncated_shannon_entropy_top20_accuracy() {
    // Deterministic (p = 1.0) -> H = 0.0 nats.
    let det = TokenLogprobs {
        token: 42,
        logprob: 0.0,
        top: vec![(42, 0.0)],
    };
    assert!(truncated_shannon_entropy_top20(&det).abs() < 1e-6);

    // Uniform binary -> H = ln(2).
    let ln2 = std::f32::consts::LN_2;
    let bin = TokenLogprobs {
        token: 1,
        logprob: -ln2,
        top: vec![(1, -ln2), (2, -ln2)],
    };
    assert!((truncated_shannon_entropy_top20(&bin) - ln2).abs() < 1e-5);

    // Uniform top-20 -> H = ln(20); 21st entry ignored; non-finite entries skipped safely.
    let lp20 = -(20.0f32).ln();
    let mut top = (0..20).map(|i| (i, lp20)).collect::<Vec<_>>();
    top.push((100, -0.1));
    let u20 = TokenLogprobs {
        token: 0,
        logprob: lp20,
        top,
    };
    assert!((truncated_shannon_entropy_top20(&u20) - (20.0f32).ln()).abs() < 1e-4);

    let nan_guard = TokenLogprobs {
        token: 0,
        logprob: -1.0,
        top: vec![(0, f32::NEG_INFINITY), (1, f32::NAN), (2, -ln2)],
    };
    let h = truncated_shannon_entropy_top20(&nan_guard);
    assert!(h.is_finite() && (h - 0.5 * ln2).abs() < 1e-5);

    let mut tracker = EntropyTracker::new(3);
    tracker.observe(0.4);
    tracker.observe(2.2);
    tracker.observe(1.0);
    tracker.observe(1.6);
    assert_eq!(tracker.samples, 4);
    assert!((tracker.peak - 2.2).abs() < 1e-6);
    assert_eq!(tracker.last, Some(1.6));
    assert!((tracker.rolling_mean() - ((2.2 + 1.0 + 1.6) / 3.0)).abs() < 1e-5);
}

#[test]
fn helios_cow_clone_with_replaced_pages_preserves_pinned_and_fence_safety() {
    let mut cache = PrefixCheckpointCache::new([7; 32], 32, 32, 64).unwrap();
    let mut orig_hist = PrefixHistory::new([7; 32]);
    let orig_tokens: Vec<u32> = (0..256).collect();
    orig_hist.append(&orig_tokens, &[]).unwrap();

    let p0 = match cache
        .publish_with_retention(
            &orig_hist,
            &Publication {
                parent: None,
                consumed_tokens: 64,
                tail_pages: vec![PageId(0)],
                snapshot: StateSnapshot {
                    id: SnapshotId(0),
                    consumed_tokens: 64,
                },
                ready_after: Fence(1),
            },
            RetentionRole::Message,
            1,
        )
        .unwrap()
    {
        PublishResult::Created { id, .. } => id,
        other => panic!("unexpected: {other:?}"),
    };
    cache.advance_completed(Fence(1)).unwrap();

    let src = match cache
        .publish_with_retention(
            &orig_hist,
            &Publication {
                parent: Some(p0),
                consumed_tokens: 256,
                tail_pages: vec![PageId(1), PageId(2), PageId(3)],
                snapshot: StateSnapshot {
                    id: SnapshotId(1),
                    consumed_tokens: 256,
                },
                ready_after: Fence(2),
            },
            RetentionRole::Endpoint,
            2,
        )
        .unwrap()
    {
        PublishResult::Created { id, .. } => id,
        other => panic!("unexpected: {other:?}"),
    };
    cache.advance_completed(Fence(2)).unwrap();

    // Pin source checkpoint and mark GPU use through Fence(40).
    cache.pin(src).unwrap();
    cache.mark_used(src, Fence(40)).unwrap();

    // Replace page [1..3) with 1 page (shrinking edit: 4 pages -> 3 pages = 192 tokens)
    // while keeping prefix page 0 and suffix page 3 copy-on-write!
    let mut patched_hist = PrefixHistory::new([7; 32]);
    let mut patched_tokens = Vec::with_capacity(192);
    patched_tokens.extend_from_slice(&orig_tokens[0..64]);
    patched_tokens.extend((10_000..10_064).collect::<Vec<_>>());
    patched_tokens.extend_from_slice(&orig_tokens[192..256]);
    patched_hist.append(&patched_tokens, &[]).unwrap();

    let patched = match cache
        .clone_with_replaced_pages(
            src,
            1,
            3,
            &[PageId(10)],
            &patched_hist,
            StateSnapshot {
                id: SnapshotId(2),
                consumed_tokens: 192,
            },
            Fence(5),
            RetentionRole::Endpoint,
            10,
        )
        .unwrap()
    {
        PublishResult::Created { id, .. } => id,
        other => panic!("unexpected: {other:?}"),
    };
    cache.advance_completed(Fence(5)).unwrap();

    assert_eq!(
        cache.page_chain(src).unwrap(),
        vec![PageId(0), PageId(1), PageId(2), PageId(3)]
    );
    assert_eq!(
        cache.page_chain(patched).unwrap(),
        vec![PageId(0), PageId(10), PageId(3)]
    );
    assert!(cache.is_page_shared(PageId(3)));
    assert_eq!(cache.checkpoint(patched).unwrap().parent(), Some(p0));

    // Pin ancestor p0 as well so evicting src/patched retires them as leaves rather than
    // compacting p0 first, verifying exact CoW page retirement and Fence propagation.
    cache.pin(p0).unwrap();
    // Pin patched, unpin & evict src: shared PageId(3) must NOT retire yet!
    cache.pin(patched).unwrap();
    cache.mark_used(patched, Fence(15)).unwrap();
    cache.unpin(src).unwrap();
    let evict_src = cache.evict(flare_helios::cache::EvictionTarget {
        pages: 1,
        snapshots: 0,
    });
    assert_eq!(evict_src.retired.len(), 1);
    assert_eq!(evict_src.retired[0].pages, vec![PageId(1), PageId(2)]);
    assert_eq!(evict_src.retired[0].retire_after, Fence(40));

    // Unpin & evict patched: PageId(3) inherits max Fence(40) from src!
    cache.unpin(patched).unwrap();
    let evict_patched = cache.evict(flare_helios::cache::EvictionTarget {
        pages: 1,
        snapshots: 0,
    });
    assert_eq!(evict_patched.retired.len(), 1);
    assert_eq!(evict_patched.retired[0].pages, vec![PageId(10), PageId(3)]);
    assert_eq!(evict_patched.retired[0].retire_after, Fence(40));
    cache.unpin(p0).unwrap();

    // Fence 39 releases nothing; Fence 40 releases all retired pages safely.
    assert!(
        cache
            .advance_completed(Fence(39))
            .unwrap()
            .reusable
            .pages
            .is_empty()
    );
    let mut reclaimed = cache.advance_completed(Fence(40)).unwrap().reusable.pages;
    reclaimed.sort_by_key(|p| p.0);
    assert_eq!(
        reclaimed,
        vec![PageId(1), PageId(2), PageId(3), PageId(10)]
    );
}

#[test]
fn helios_rebase_and_rewind_token_splicing_primitives() {
    let live = vec![10, 11, 12, 13, 200, 201, 202, 203];

    // Rebase swaps [0..4) for a longer 6-token golden prefix while preserving <think> suffix.
    let rebased = splice_rebased_prefix_tokens(&live, 4, &[1, 2, 3, 4, 5, 6], 64).unwrap();
    assert_eq!(rebased.tokens, vec![1, 2, 3, 4, 5, 6, 200, 201, 202, 203]);
    assert_eq!(rebased.new_prompt_len, 6);
    assert_eq!(rebased.preserved_suffix_len, 4);

    let shifted = rebase_message_boundaries(&[2, 4, 6, 8], 4, 6, Some(&[3, 6]));
    assert_eq!(shifted, vec![3, 6, 8, 10]);

    // Boundary validation on rebase.
    assert!(splice_rebased_prefix_tokens(&live, 4, &[], 64).is_err());
    assert!(splice_rebased_prefix_tokens(&live, 9, &[1], 64).is_err());
    assert!(splice_rebased_prefix_tokens(&live, 4, &[1, 2, 3, 4, 5, 6], 9).is_err());

    // Dead-branch rewind truncates to offset 6 (within <think> after prompt=4) and appends marker.
    let marker_tokens = vec![900, 901, 902];
    let rewound = splice_rewind_dead_branch_tokens(&live, 4, 6, &marker_tokens, 64).unwrap();
    assert_eq!(rewound.tokens, vec![10, 11, 12, 13, 200, 201, 900, 901, 902]);
    assert_eq!(rewound.truncated_to, 6);
    assert_eq!(rewound.discarded_tokens, 2);
    assert_eq!(rewound.appended_tokens, 3);
    assert_eq!(
        format_ruled_out_marker("branch A fails invariant"),
        "\n[RULED_OUT: branch A fails invariant]\n"
    );

    // Boundary validation on rewind.
    assert!(splice_rewind_dead_branch_tokens(&live, 4, 3, &marker_tokens, 64).is_err());
    assert!(splice_rewind_dead_branch_tokens(&live, 4, 9, &marker_tokens, 64).is_err());
    assert!(splice_rewind_dead_branch_tokens(&live, 4, 6, &marker_tokens, 8).is_err());
}

#[test]
fn cli_exposes_daily_write_budget_flag_and_rejects_negative() {
    let bin = env!("CARGO_BIN_EXE_flare");
    let help = std::process::Command::new(bin)
        .args(["run", "--help"])
        .output()
        .unwrap();
    assert!(help.status.success());
    let stdout = String::from_utf8_lossy(&help.stdout);
    assert!(
        stdout.contains("--prefix-cache-disk-max-write-gb-per-day"),
        "expected --prefix-cache-disk-max-write-gb-per-day in `flare run --help`"
    );

    let bad = std::process::Command::new(bin)
        .args([
            "run",
            "model.safetensors",
            "--prefix-cache-disk-max-write-gb-per-day",
            "-1",
        ])
        .output()
        .unwrap();
    assert!(
        !bad.status.success(),
        "negative daily SSD write budget must be rejected by CLI"
    );
}
