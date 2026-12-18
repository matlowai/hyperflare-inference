/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::{
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    thread,
    time::{Duration, Instant},
};

use super::*;
use crate::{
    execution::{OwnedUpload, rank_stream},
    runtime_core::{NativeResources, test_support},
};

fn thread_cpu_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `CLOCK_THREAD_CPUTIME_ID` is always supported on Linux and `ts` is valid.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    assert_eq!(rc, 0, "clock_gettime(CLOCK_THREAD_CPUTIME_ID) failed");
    (ts.tv_sec as u64) * 1_000_000_000 + (ts.tv_nsec as u64)
}

fn uploads(
    limits: [i32; 4],
    confidence: f32,
    reset: bool,
    terminal: bool,
    slots: [i32; 4],
) -> Vec<OwnedUpload> {
    let mut values = vec![
        (
            "speculative_prefix_limits",
            limits.into_iter().flat_map(i32::to_le_bytes).collect(),
        ),
        (
            "test_confidence",
            [confidence; 12]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        ),
        ("live_rows", 2i32.to_le_bytes().to_vec()),
        ("reset_state", i32::from(reset).to_le_bytes().to_vec()),
        (
            "terminal_after_round",
            i32::from(terminal).to_le_bytes().to_vec(),
        ),
        (
            "row_slot_ids",
            slots.into_iter().flat_map(i32::to_le_bytes).collect(),
        ),
        (
            "row_generations",
            slots
                .into_iter()
                .flat_map(|slot| (11 + i64::from(slot)).to_le_bytes())
                .collect(),
        ),
    ];
    values
        .drain(..)
        .map(|(buffer, bytes)| OwnedUpload {
            buffer: buffer.into(),
            offset: 0,
            bytes,
        })
        .collect()
}

fn borrowed(owned: &[OwnedUpload]) -> Vec<Upload<'_>> {
    owned
        .iter()
        .map(|upload| Upload {
            buffer: &upload.buffer,
            offset: upload.offset,
            bytes: &upload.bytes,
        })
        .collect()
}

fn percentile_us(sorted_ns: &[u64], pct: f64) -> f64 {
    if sorted_ns.is_empty() {
        return 0.0;
    }
    let idx = (((sorted_ns.len() - 1) as f64) * pct).round() as usize;
    sorted_ns[idx.min(sorted_ns.len() - 1)] as f64 / 1_000.0
}

#[test]
#[ignore = "requires four assigned CUDA devices and FLARE_THREADED_TEST_CORE"]
fn four_cuda_ranks_over_tcp_measure_active_pipelined_and_idle_handoff() {
    let root = std::path::PathBuf::from(
        std::env::var_os("FLARE_THREADED_TEST_CORE").expect("FLARE_THREADED_TEST_CORE directory"),
    );
    let owners: Vec<_> = (0..4)
        .map(|rank| unsafe {
            NativeResources::load(
                test_support::authorize(root.join(format!("rank-{rank}/core"))),
                rank,
            )
            .unwrap()
        })
        .collect();
    let mut manifests: Vec<_> = owners
        .iter()
        .map(|owner| owner.execution_manifest().unwrap())
        .collect();
    let root_manifest = manifests.remove(0);

    let mut coord_streams = Vec::with_capacity(3);
    let mut peer_handles = Vec::with_capacity(3);
    let spawn_result = catch_unwind(AssertUnwindSafe(|| -> std::io::Result<()> {
        for (idx, manifest) in manifests.into_iter().enumerate() {
            let rank = idx + 1;
            let (coord_side, peer_side) = rank_stream::test_tcp_pair()?;
            let handle = thread::Builder::new().spawn(move || {
                let cpu_start = thread_cpu_ns();
                let shutdown = unsafe { serve_rank(manifest, peer_side, rank, 4) };
                let cpu_elapsed_ns = thread_cpu_ns().saturating_sub(cpu_start);
                (shutdown, cpu_elapsed_ns)
            })?;
            coord_streams.push(coord_side);
            peer_handles.push(handle);
        }
        Ok(())
    }));
    match spawn_result {
        Ok(Ok(())) => {}
        err => {
            drop(coord_streams);
            let mut all_peers_drained = true;
            for handle in peer_handles {
                match handle.join() {
                    Ok((shutdown, _)) => all_peers_drained &= shutdown.drained,
                    Err(_) => all_peers_drained = false,
                }
            }
            if !all_peers_drained {
                std::mem::forget(owners);
            }
            match err {
                Ok(Err(io_err)) => panic!("failed to spawn peer rank: {io_err}"),
                Err(payload) => resume_unwind(payload),
                Ok(Ok(())) => unreachable!(),
            }
        }
    }

    let mut executor = match unsafe { TensorParallelExecutor::new(root_manifest, coord_streams) } {
        Ok(executor) => executor,
        Err(error) => {
            let mut all_peers_drained = true;
            for handle in peer_handles {
                match handle.join() {
                    Ok((shutdown, _)) => all_peers_drained &= shutdown.drained,
                    Err(_) => all_peers_drained = false,
                }
            }
            if !all_peers_drained {
                std::mem::forget(owners);
            }
            panic!("TensorParallelExecutor::new failed: {error}");
        }
    };

    let body_result = catch_unwind(AssertUnwindSafe(|| {
        let owned_pair = [
            uploads([2, 1, 0, 0], 0.75, true, false, [3, 0, 2, 1]),
            uploads([1, 3, 0, 0], 0.25, false, false, [3, 0, 2, 1]),
        ];

        // Warmup 20 rounds.
        for i in 0..20usize {
            let fence = executor
                .submit(0, &borrowed(&owned_pair[i & 1]), false)
                .unwrap()
                .unwrap();
            loop {
                if let Some(done) = executor.poll().unwrap() {
                    assert_eq!(done.fence, fence);
                    break;
                }
                if !executor.park() {
                    std::hint::spin_loop();
                    thread::yield_now();
                }
            }
        }

        // 1. Active single-frame rounds (200 rounds) + 2-frame pipelined rounds (100 pairs).
        let active_cpu_start = thread_cpu_ns();
        let active_wall_start = Instant::now();
        let mut single_round_ns = Vec::with_capacity(200);
        for i in 0..200usize {
            let t0 = Instant::now();
            let fence = executor
                .submit(0, &borrowed(&owned_pair[i & 1]), false)
                .unwrap()
                .unwrap();
            loop {
                if let Some(done) = executor.poll().unwrap() {
                    assert_eq!(done.fence, fence);
                    single_round_ns.push(t0.elapsed().as_nanos() as u64);
                    break;
                }
                if !executor.park() {
                    std::hint::spin_loop();
                    thread::yield_now();
                }
            }
        }

        let mut pipelined_round_ns = Vec::with_capacity(200);
        let mut overlapped_pairs = 0usize;
        for pair in 0..100usize {
            let t1 = Instant::now();
            let f1 = executor
                .submit(0, &borrowed(&owned_pair[pair & 1]), false)
                .unwrap()
                .unwrap();
            let mut completed_first = false;
            while !executor.can_submit(false) {
                if let Some(done) = executor.poll().unwrap() {
                    assert_eq!(done.fence, f1);
                    pipelined_round_ns.push(t1.elapsed().as_nanos() as u64);
                    completed_first = true;
                    break;
                }
                if !executor.park() {
                    std::hint::spin_loop();
                    thread::yield_now();
                }
            }
            let t2 = Instant::now();
            let f2 = executor
                .submit(0, &borrowed(&owned_pair[(pair + 1) & 1]), false)
                .unwrap()
                .unwrap();
            if !completed_first {
                overlapped_pairs += 1;
                assert_eq!(executor.outstanding(), 2);
                assert!(
                    executor
                        .submit(0, &borrowed(&owned_pair[(pair + 1) & 1]), false)
                        .unwrap()
                        .is_none()
                );
            }
            let remaining: &[(Fence, Instant)] = if completed_first {
                &[(f2, t2)]
            } else {
                &[(f1, t1), (f2, t2)]
            };
            for &(expected, started_at) in remaining {
                loop {
                    if let Some(done) = executor.poll().unwrap() {
                        assert_eq!(done.fence, expected);
                        pipelined_round_ns.push(started_at.elapsed().as_nanos() as u64);
                        break;
                    }
                    if !executor.park() {
                        std::hint::spin_loop();
                        thread::yield_now();
                    }
                }
            }
        }
        let active_wall_ms = active_wall_start.elapsed().as_secs_f64() * 1_000.0;
        let active_coord_cpu_ms =
            thread_cpu_ns().saturating_sub(active_cpu_start) as f64 / 1_000_000.0;

        // 2. Idle window (500 ms with 0 outstanding frames), then resume 20 rounds.
        thread::sleep(Duration::from_millis(500));

        let mut resume_ns = Vec::with_capacity(20);
        for i in 0..20usize {
            let t0 = Instant::now();
            let fence = executor
                .submit(0, &borrowed(&owned_pair[i & 1]), false)
                .unwrap()
                .unwrap();
            loop {
                if let Some(done) = executor.poll().unwrap() {
                    assert_eq!(done.fence, fence);
                    resume_ns.push(t0.elapsed().as_nanos() as u64);
                    break;
                }
                if !executor.park() {
                    std::hint::spin_loop();
                    thread::yield_now();
                }
            }
        }
        (
            overlapped_pairs,
            single_round_ns,
            pipelined_round_ns,
            resume_ns,
            active_wall_ms,
            active_coord_cpu_ms,
        )
    }));

    // Always close coordinator and join every peer BEFORE dropping CUDA owners;
    // retain owners if any rank failed to drain so GPU contexts are never freed while active.
    let coord_shutdown = executor.close();
    let mut peer_results = Vec::with_capacity(peer_handles.len());
    let mut all_peers_drained = true;
    for handle in peer_handles {
        match handle.join() {
            Ok((shutdown, cpu_ns)) => {
                all_peers_drained &= shutdown.drained;
                peer_results.push(Ok((shutdown, cpu_ns)));
            }
            Err(panic_err) => {
                all_peers_drained = false;
                peer_results.push(Err(panic_err));
            }
        }
    }
    if !coord_shutdown.drained || !all_peers_drained {
        std::mem::forget(owners);
    } else {
        drop(owners);
    }

    let (
        overlapped_pairs,
        mut single_round_ns,
        mut pipelined_round_ns,
        mut resume_ns,
        active_wall_ms,
        active_coord_cpu_ms,
    ) = match body_result {
        Ok(stats) => stats,
        Err(payload) => resume_unwind(payload),
    };

    assert!(
        coord_shutdown.drained && coord_shutdown.error.is_none(),
        "coordinator shutdown failed: {:?}",
        coord_shutdown.error
    );
    let mut peer_cpu_ms = Vec::with_capacity(peer_results.len());
    for (idx, result) in peer_results.into_iter().enumerate() {
        let (shutdown, cpu_ns) = result.unwrap_or_else(|_| panic!("peer {} thread panicked", idx + 1));
        assert!(
            shutdown.drained && shutdown.error.is_none(),
            "peer {} shutdown failed: {:?}",
            idx + 1,
            shutdown.error
        );
        peer_cpu_ms.push(cpu_ns as f64 / 1_000_000.0);
    }

    single_round_ns.sort_unstable();
    pipelined_round_ns.sort_unstable();
    resume_ns.sort_unstable();
    eprintln!(
        "TCP_4GPU_HANDOFF_RESULT overlapped_pairs={} single_p50_us={:.1} single_p99_us={:.1} pipelined_p50_us={:.1} pipelined_p99_us={:.1} resume_p50_us={:.1} active_wall_ms={:.2} coord_active_cpu_ms={:.2} peer_total_cpu_ms={:?}",
        overlapped_pairs,
        percentile_us(&single_round_ns, 0.50),
        percentile_us(&single_round_ns, 0.99),
        percentile_us(&pipelined_round_ns, 0.50),
        percentile_us(&pipelined_round_ns, 0.99),
        percentile_us(&resume_ns, 0.50),
        active_wall_ms,
        active_coord_cpu_ms,
        peer_cpu_ms,
    );
}
