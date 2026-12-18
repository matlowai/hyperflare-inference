# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CLI entry point for running KV prefix-cache eviction policy comparisons."""

from __future__ import annotations

import argparse
from statistics import mean

from .cache import EvictionPolicy
from .simulator import SimulationResult, run_simulation
from .workloads import SCENARIOS


def _aggregate(results: list[SimulationResult]) -> SimulationResult:
    first = results[0]
    return SimulationResult(
        scenario=first.scenario,
        policy=first.policy,
        total_requests=int(round(mean(r.total_requests for r in results))),
        total_recompute_s=mean(r.total_recompute_s for r in results),
        total_restore_s=mean(r.total_restore_s for r in results),
        vram_hit_token_frac=mean(r.vram_hit_token_frac for r in results),
        effective_hit_token_frac=mean(r.effective_hit_token_frac for r in results),
        all_p95_ttft_ms=mean(r.all_p95_ttft_ms for r in results),
        target_p50_ttft_ms=mean(r.target_p50_ttft_ms for r in results),
        target_p95_ttft_ms=mean(r.target_p95_ttft_ms for r in results),
        target_full_prefill_misses=int(round(mean(r.target_full_prefill_misses for r in results))),
        target_turns_after_0=int(round(mean(r.target_turns_after_0 for r in results))),
        abandoned_copyouts=int(round(mean(r.abandoned_copyouts for r in results))),
        leaf_evictions=int(round(mean(r.leaf_evictions for r in results))),
        compactions=int(round(mean(r.compactions for r in results))),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate GPU KV prefix-cache eviction policies.")
    parser.add_argument(
        "--seeds",
        type=int,
        default=8,
        help="Number of random seeds to average per (scenario, policy).",
    )
    parser.add_argument(
        "--scenarios",
        nargs="*",
        default=None,
        help="Optional subset of scenario names to run.",
    )
    args = parser.parse_args()

    selected = (
        [s for s in SCENARIOS if s.name in set(args.scenarios)]
        if args.scenarios
        else SCENARIOS
    )
    policies = list(EvictionPolicy)

    for scenario in selected:
        print(f"\n=== {scenario.name} ({scenario.geometry.name}, offload={scenario.offload.enabled}) ===")
        print(f"    {scenario.description}")
        header = (
            f"{'policy':<24} {'recomp_s':>9} {'rest_s':>7} {'vram%':>6} {'eff%':>6} "
            f"{'all_p95':>8} {'tgt_p50':>8} {'tgt_p95':>8} {'full_miss':>10} {'aband':>6}"
        )
        print(header)
        print("-" * len(header))
        for policy in policies:
            runs = [
                run_simulation(scenario, policy, seed=100 + s)
                for s in range(args.seeds)
            ]
            agg = _aggregate(runs)
            miss_str = f"{agg.target_full_prefill_misses}/{agg.target_turns_after_0}"
            print(
                f"{agg.policy:<24} "
                f"{agg.total_recompute_s:9.1f} "
                f"{agg.total_restore_s:7.1f} "
                f"{agg.vram_hit_token_frac * 100:6.1f} "
                f"{agg.effective_hit_token_frac * 100:6.1f} "
                f"{agg.all_p95_ttft_ms:8.0f} "
                f"{agg.target_p50_ttft_ms:8.0f} "
                f"{agg.target_p95_ttft_ms:8.0f} "
                f"{miss_str:>10} "
                f"{agg.abandoned_copyouts:6d}"
            )


if __name__ == "__main__":
    main()
