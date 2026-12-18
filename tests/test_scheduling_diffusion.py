# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression and optimality tests for diffusion prepared-graph scheduling."""

import pytest

from scripts.scheduling_sim.diffusion import (
    STAGE_DECODE,
    STAGE_DENOISE,
    STAGE_ENCODE,
    DiffusionRequest,
    DiffusionUtilityConfig,
    DiffusionUtilityScheduler,
    NaiveLlmDiffusionScheduler,
    diffusion_catalog,
    run_diffusion,
    solve_diffusion_oracle,
    workload_a_identical_b1_burst,
    workload_b1_mixed_burst,
    workload_b2_starvation_stress,
    workload_c_scaling,
    workload_d_buckets,
)


def _throughput() -> DiffusionUtilityScheduler:
    return DiffusionUtilityScheduler(DiffusionUtilityConfig.throughput())


def _balanced() -> DiffusionUtilityScheduler:
    return DiffusionUtilityScheduler(DiffusionUtilityConfig())


def test_throughput_matches_backward_dp_oracle_on_workload_a_b1_burst():
    requests, catalog = workload_a_identical_b1_burst(count=4, steps=28)
    oracle = solve_diffusion_oracle(requests, catalog)
    result = run_diffusion(requests, catalog, _throughput())

    assert result.summary["unfinished"] == 0
    assert result.summary["mean_ttfc_ms"] == pytest.approx(oracle.mean_ttfc_ms, abs=1e-9)
    assert result.summary["max_ttfc_ms"] == pytest.approx(oracle.max_ttfc_ms, abs=1e-9)
    assert result.summary["weighted_ttfc_sum_ms"] == pytest.approx(
        oracle.weighted_ttfc_sum_ms, abs=1e-9
    )
    assert result.summary["elapsed_ms"] == pytest.approx(oracle.makespan_ms, abs=1e-9)


def test_throughput_matches_backward_dp_oracle_on_workload_b1_mixed_burst():
    requests, catalog = workload_b1_mixed_burst()
    oracle = solve_diffusion_oracle(requests, catalog)
    result = run_diffusion(requests, catalog, _throughput())

    assert result.summary["unfinished"] == 0
    assert result.summary["mean_ttfc_ms"] == pytest.approx(oracle.mean_ttfc_ms, abs=1e-9)
    assert result.summary["max_ttfc_ms"] == pytest.approx(oracle.max_ttfc_ms, abs=1e-9)
    assert result.summary["weighted_ttfc_sum_ms"] == pytest.approx(
        oracle.weighted_ttfc_sum_ms, abs=1e-9
    )

    by_name = {row["name"]: row["completion_ms"] for row in result.requests}
    # Both 6-step requests must complete before either 28-step request finishes.
    assert max(by_name["short-0"], by_name["short-1"]) < min(
        by_name["long-0"], by_name["long-1"]
    )


def test_balanced_delivers_smooth_per_step_cadence_without_p99_regression():
    requests_a, catalog_a = workload_a_identical_b1_burst(count=4, steps=28)
    bal_a = run_diffusion(requests_a, catalog_a, _balanced())
    tp_a = run_diffusion(requests_a, catalog_a, _throughput())

    assert bal_a.summary["unfinished"] == 0
    assert bal_a.summary["max_inter_step_gap_ms"] <= 400.0
    assert bal_a.summary["max_ttfs_ms"] < tp_a.summary["max_ttfs_ms"] * 0.5
    assert bal_a.summary["p99_ttfc_ms"] == pytest.approx(tp_a.summary["p99_ttfc_ms"], abs=1e-9)

    requests_b1, catalog_b1 = workload_b1_mixed_burst()
    bal_b1 = run_diffusion(requests_b1, catalog_b1, _balanced())
    tp_b1 = run_diffusion(requests_b1, catalog_b1, _throughput())

    assert bal_b1.summary["unfinished"] == 0
    assert bal_b1.summary["max_inter_step_gap_ms"] <= 300.0
    assert bal_b1.summary["max_ttfs_ms"] < tp_b1.summary["max_ttfs_ms"] * 0.5
    assert bal_b1.summary["p99_ttfc_ms"] == pytest.approx(tp_b1.summary["p99_ttfc_ms"], abs=1e-9)
    by_name = {row["name"]: row["completion_ms"] for row in bal_b1.requests}
    assert max(by_name["short-0"], by_name["short-1"]) < min(
        by_name["long-0"], by_name["long-1"]
    )


def test_throughput_strictly_dominates_naive_llm_defaults_on_bursts_without_p99_regression():
    for label, workload_fn in (
        ("A", lambda: workload_a_identical_b1_burst(count=4, steps=28)),
        ("B1", workload_b1_mixed_burst),
    ):
        requests, catalog = workload_fn()
        diffusion = run_diffusion(requests, catalog, _throughput())
        naive = run_diffusion(
            requests,
            catalog,
            NaiveLlmDiffusionScheduler(
                token_fairness=16.0,
                delivery_fairness=4.0,
                age_price=0.1,
                adaptation_ms=100.0,
            ),
        )
        assert diffusion.summary["unfinished"] == 0
        assert naive.summary["unfinished"] == 0
        assert diffusion.summary["mean_ttfc_ms"] < naive.summary["mean_ttfc_ms"] * 0.75, (
            f"expected >25% mean TTFC reduction on workload {label}"
        )
        assert diffusion.summary["p99_ttfc_ms"] <= naive.summary["p99_ttfc_ms"]


def test_workload_b2_starvation_stress_prevents_starvation_in_both_policies():
    requests, catalog = workload_b2_starvation_stress(short_count=24, interarrival_ms=500.0)
    throughput = run_diffusion(requests, catalog, _throughput(), horizon_ms=30_000.0)
    balanced = run_diffusion(requests, catalog, _balanced(), horizon_ms=30_000.0)
    naive = run_diffusion(
        requests,
        catalog,
        NaiveLlmDiffusionScheduler(
            token_fairness=16.0,
            delivery_fairness=4.0,
            age_price=0.1,
            adaptation_ms=100.0,
        ),
        horizon_ms=30_000.0,
    )
    pure_srpt = run_diffusion(
        requests,
        catalog,
        DiffusionUtilityScheduler(
            DiffusionUtilityConfig(fairness=0.0, delivery_fairness=0.0, step_age_price=0.0)
        ),
        horizon_ms=30_000.0,
    )

    assert throughput.summary["unfinished"] == 0
    assert balanced.summary["unfinished"] == 0
    assert throughput.summary["mean_ttfc_ms"] < naive.summary["mean_ttfc_ms"] * 0.75
    assert throughput.summary["p99_ttfc_ms"] <= naive.summary["p99_ttfc_ms"]

    diff_longs = [r["ttfc_ms"] for r in throughput.requests if r["steps"] == 28]
    srpt_longs = [r["ttfc_ms"] for r in pure_srpt.requests if r["steps"] == 28]
    assert all(ttfc is not None for ttfc in diff_longs)
    # Unified solo-work-ms ServicePrice finishes 28-step requests far ahead of pure SRPT.
    assert max(diff_longs) < min(srpt_longs)

    # Under overloaded 6-step arrivals (450 ms < 480 ms solo 6-step duration),
    # pure SRPT starves both 28-step jobs past 15 s while throughput finishes both
    # under 8 s and balanced eliminates multi-second inter-step stalls.
    overloaded_reqs, overloaded_cat = workload_b2_starvation_stress(
        short_count=35, interarrival_ms=450.0
    )
    tp_over = run_diffusion(
        overloaded_reqs, overloaded_cat, _throughput(), horizon_ms=20_000.0
    )
    bal_over = run_diffusion(
        overloaded_reqs, overloaded_cat, _balanced(), horizon_ms=20_000.0
    )
    naive_over = run_diffusion(
        overloaded_reqs, overloaded_cat, NaiveLlmDiffusionScheduler(), horizon_ms=20_000.0
    )
    srpt_over = run_diffusion(
        overloaded_reqs,
        overloaded_cat,
        DiffusionUtilityScheduler(
            DiffusionUtilityConfig(fairness=0.0, delivery_fairness=0.0, step_age_price=0.0)
        ),
        horizon_ms=20_000.0,
    )
    tp_over_longs = [r["ttfc_ms"] for r in tp_over.requests if r["steps"] == 28]
    bal_over_longs = [r["ttfc_ms"] for r in bal_over.requests if r["steps"] == 28]
    srpt_over_longs = [r["ttfc_ms"] for r in srpt_over.requests if r["steps"] == 28]
    assert all(ttfc is not None for ttfc in tp_over_longs)
    assert all(ttfc is not None for ttfc in bal_over_longs)
    assert max(tp_over_longs) < 8_000.0
    assert max(bal_over_longs) < 8_000.0
    assert min(srpt_over_longs) > 15_000.0
    assert bal_over.summary["max_inter_step_gap_ms"] < tp_over.summary["max_inter_step_gap_ms"] * 0.25
    assert tp_over.summary["mean_ttfc_ms"] < naive_over.summary["mean_ttfc_ms"]
    assert tp_over.summary["p99_ttfc_ms"] <= naive_over.summary["p99_ttfc_ms"]


def test_workload_c_strong_scaling_coalesces_in_both_policies_and_matches_oracle():
    # Small exact-DP check confirming B=2 coalescing matches the backward-DP oracle.
    small_cat = diffusion_catalog(denoise_ms_by_batch={1: 50.0, 2: 60.0})
    small_reqs = [
        DiffusionRequest("r0", steps=10, arrival_ms=0.0),
        DiffusionRequest("r1", steps=10, arrival_ms=0.0),
    ]
    oracle = solve_diffusion_oracle(small_reqs, small_cat)
    for sched_fn in (_balanced, _throughput):
        small_res = run_diffusion(small_reqs, small_cat, sched_fn())
        assert small_res.summary["mean_denoise_batch"] == pytest.approx(2.0)
        assert small_res.summary["mean_ttfc_ms"] == pytest.approx(oracle.mean_ttfc_ms, abs=1e-9)

    # Full 4-request Workload C strong scaling coalesces to B=4 and beats B=1 serial.
    strong_reqs, strong_cat = workload_c_scaling(strong=True, count=4, steps=28)
    b1_reqs, b1_cat = workload_a_identical_b1_burst(count=4, steps=28)
    b1_res = run_diffusion(b1_reqs, b1_cat, _throughput())
    for sched_fn in (_balanced, _throughput):
        strong_res = run_diffusion(strong_reqs, strong_cat, sched_fn())
        assert strong_res.summary["unfinished"] == 0
        assert strong_res.summary["mean_denoise_batch"] == pytest.approx(4.0)
        assert strong_res.summary["batched_denoise_launches"] == 28
        assert strong_res.summary["mean_ttfc_ms"] < b1_res.summary["mean_ttfc_ms"] * 0.80
        assert strong_res.summary["p99_ttfc_ms"] < b1_res.summary["p99_ttfc_ms"] * 0.55


def test_workload_c_weak_scaling_avoids_harmful_coalescing_in_throughput():
    weak_reqs, weak_cat = workload_c_scaling(strong=False, count=4, steps=28)
    weak_res = run_diffusion(weak_reqs, weak_cat, _throughput())
    b1_reqs, b1_cat = workload_a_identical_b1_burst(count=4, steps=28)
    b1_res = run_diffusion(b1_reqs, b1_cat, _throughput())

    assert weak_res.summary["unfinished"] == 0
    assert weak_res.summary["mean_denoise_batch"] == pytest.approx(1.0)
    assert weak_res.summary["mean_ttfc_ms"] == pytest.approx(
        b1_res.summary["mean_ttfc_ms"], abs=1e-9
    )


def test_workload_d_shared_vs_disjoint_resolution_buckets():
    shared_reqs, shared_cat = workload_d_buckets(shared=True, steps=28)
    disjoint_reqs, disjoint_cat = workload_d_buckets(shared=False, steps=28)

    shared_res = run_diffusion(shared_reqs, shared_cat, _throughput())
    disjoint_res = run_diffusion(disjoint_reqs, disjoint_cat, _throughput())

    assert shared_res.summary["mean_denoise_batch"] == pytest.approx(4.0)
    assert disjoint_res.summary["mean_denoise_batch"] == pytest.approx(1.0)
    assert shared_res.summary["mean_ttfc_ms"] < disjoint_res.summary["mean_ttfc_ms"] * 0.80

    # Disjoint buckets must not trigger speculative pre-encoding of later buckets
    # before the active bucket completes its denoise + decode pipeline in throughput mode.
    first_decode_idx = next(
        idx for idx, event in enumerate(disjoint_res.trace) if event["stage"] == STAGE_DECODE
    )
    encodes_before_first_decode = [
        event for event in disjoint_res.trace[:first_decode_idx] if event["stage"] == STAGE_ENCODE
    ]
    assert len(encodes_before_first_decode) == 1


def test_no_lifo_inversion_under_backlog_in_both_policies():
    staggered_b1 = [
        DiffusionRequest(f"req-{i}", steps=28, arrival_ms=40.0 * i) for i in range(6)
    ]
    _, b1_cat = workload_a_identical_b1_burst(count=1, steps=28)
    b2_cat = diffusion_catalog(denoise_ms_by_batch={1: 50.0, 2: 60.0})

    for sched_fn in (_balanced, _throughput):
        res_b1 = run_diffusion(staggered_b1, b1_cat, sched_fn())
        completions_b1 = [row["completion_ms"] for row in res_b1.requests]
        assert all(c is not None for c in completions_b1)
        assert completions_b1 == sorted(completions_b1)
        assert len(set(completions_b1)) == len(completions_b1)

        res_b2 = run_diffusion(staggered_b1, b2_cat, sched_fn())
        completions_b2 = [row["completion_ms"] for row in res_b2.requests]
        assert all(c is not None for c in completions_b2)
        assert completions_b2 == sorted(completions_b2)


def test_two_frame_pipelining_trailing_barrier_and_d2h_overlap():
    requests, catalog = workload_a_identical_b1_burst(count=2, steps=6)
    for sched_fn in (_balanced, _throughput):
        depth1 = run_diffusion(
            requests,
            catalog,
            sched_fn(),
            pipeline_depth=1,
            launch_gap_ms=5.0,
            d2h_ms=30.0,
        )
        depth2 = run_diffusion(
            requests,
            catalog,
            sched_fn(),
            pipeline_depth=2,
            launch_gap_ms=5.0,
            d2h_ms=30.0,
        )

        assert depth1.summary["unfinished"] == 0
        assert depth2.summary["unfinished"] == 0
        assert depth1.summary["pipelined_launches"] == 0
        assert depth2.summary["pipelined_launches"] > 0
        # Two-frame pipelining hides inter-launch gaps and lowers total elapsed time.
        assert depth2.summary["elapsed_ms"] < depth1.summary["elapsed_ms"]

        # Verify protocol invariants on the pipelined trace:
        # 1. Decode is never pipelined behind another frame.
        # 2. A trailing-barrier Denoise step (step N-1) pipelines only behind a
        #    non-barrier Denoise frame.
        for idx, event in enumerate(depth2.trace):
            if event["stage"] == STAGE_DECODE:
                assert event["barrier"] is True
                assert event["pipelined"] is False
            if event["pipelined"] and event["barrier"]:
                assert idx > 0
                prev = depth2.trace[idx - 1]
                assert event["stage"] == STAGE_DENOISE
                assert prev["stage"] == STAGE_DENOISE
                assert prev["barrier"] is False
