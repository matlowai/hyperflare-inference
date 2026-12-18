# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared physical KV/snapshot backing through native Qwen and GLM services.

Uses FLARE_OFFLOAD_TEST_CORE, all assigned CUDA_VISIBLE_DEVICES (matching the
core deployment's tensor-parallel size), the built release flare binary, and
optional FLARE_TEST_MEMORY_LIMIT / FLARE_TEST_PUBLISHER_KEYS /
FLARE_TEST_TRUST_STORE. The core must hold at least four concurrent requests
with adaptive speculative verification graphs and context headroom for
concurrent decode growth.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import time
from typing import NamedTuple
import urllib.error
import urllib.request

import pytest

from ignition.preparation.core_file import read_index
from tests.server.test_prefix_cache_offload import ROOT, pytestmark as _gpu_only, server

_MAX_SEED_ITERATIONS = 512


def _core_limits(core_path, gpus):
    """Return (max_active, max_sequence_tokens) for v1 or v2 prepared cores.

    Reads v1 cores directly from protobuf metadata via ``read_index``. When
    ``read_index`` raises ``ValueError`` (for example on v2 payload cores),
    falls back to ``flare inspect --unverified --json --tensor-parallel``.
    """
    try:
        core, _ = read_index(core_path)
    except ValueError as read_exc:
        try:
            raw_output = subprocess.check_output(
                [
                    str(ROOT / "flare-cli/target/release/flare"),
                    "inspect",
                    "--unverified",
                    "--json",
                    "--tensor-parallel",
                    str(gpus),
                    str(core_path),
                ],
                stderr=subprocess.PIPE,
                timeout=60,
            )
        except (OSError, subprocess.SubprocessError) as inspect_exc:
            raw_stderr = getattr(inspect_exc, "stderr", b"") or b""
            if isinstance(raw_stderr, bytes):
                raw_stderr = raw_stderr.decode("utf-8", errors="replace")
            stderr = raw_stderr.strip()
            if isinstance(inspect_exc, subprocess.TimeoutExpired):
                timeout_msg = f"timed out after {inspect_exc.timeout}s"
                detail = f"{timeout_msg}: {stderr}" if stderr else timeout_msg
            else:
                detail = stderr or str(inspect_exc)
            raise RuntimeError(
                f"failed to inspect core {core_path} for tensor_parallel={gpus} "
                f"after read_index failed ({read_exc}): {detail}"
            ) from read_exc
    else:
        max_active = int(core.ranks[0].execution.max_active)
        max_sequence_tokens = int(core.contract.max_sequence_tokens)
        if max_active <= 0 or max_sequence_tokens <= 0:
            raise ValueError(
                f"malformed v1 core limits for {core_path}: "
                f"max_active={max_active}, max_sequence_tokens={max_sequence_tokens}"
            )
        return max_active, max_sequence_tokens

    try:
        output = raw_output.decode("utf-8") if isinstance(raw_output, bytes) else raw_output
        info = json.loads(output)
    except (UnicodeDecodeError, json.JSONDecodeError) as parse_exc:
        raise ValueError(
            f"malformed flare inspect output for {core_path} (tensor_parallel={gpus}): {parse_exc}"
        ) from parse_exc
    if not isinstance(info, dict):
        raise ValueError(
            f"malformed flare inspect output for {core_path} (tensor_parallel={gpus}): "
            f"expected JSON object, got {type(info).__name__}"
        )
    deployments = info.get("deployments")
    if not isinstance(deployments, list):
        raise ValueError(
            f"malformed flare inspect output for {core_path} (tensor_parallel={gpus}): "
            f"missing deployments list"
        )
    if len(deployments) != 1:
        raise ValueError(
            f"expected 1 deployment for tensor_parallel={gpus} in {core_path}, "
            f"got {len(deployments)}"
        )
    deployment = deployments[0]
    if not isinstance(deployment, dict):
        raise ValueError(
            f"malformed flare inspect output for {core_path} (tensor_parallel={gpus}): "
            f"expected deployment object, got {type(deployment).__name__}"
        )
    parsed = {}
    for field in ("tensor_parallel", "max_active", "max_sequence_tokens"):
        if field not in deployment:
            raise ValueError(
                f"malformed flare inspect output for {core_path} (tensor_parallel={gpus}): "
                f"missing deployment field {field!r}"
            )
        value = deployment[field]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(
                f"malformed flare inspect output for {core_path} (tensor_parallel={gpus}): "
                f"expected positive integer for {field!r}, got {value!r}"
            )
        parsed[field] = value
    if parsed["tensor_parallel"] != gpus:
        raise ValueError(
            f"expected deployment with tensor_parallel={gpus} in {core_path}, "
            f"got tensor_parallel={parsed['tensor_parallel']}"
        )
    return parsed["max_active"], parsed["max_sequence_tokens"]


def _backing_per_checkpoint(snapshot_backing_pages, cached_checkpoints):
    """Return ceiling-rounded average backing pages per cached checkpoint.

    Requires ``cached_checkpoints > 0`` and returns at least 1.
    """
    return max(1, (snapshot_backing_pages + cached_checkpoints - 1) // cached_checkpoints)


def _reservation_plan(
    prompt_pages,
    backing_per_checkpoint,
    concurrency,
    max_output_pages,
    min_seed_prompt_pages=4,
    total_kv_pages=None,
    copy_step_pages=1,
):
    """Compute growable decode length and seeding window for reservation pressure.

    Returns ``(decode_pages, seed_floor, seed_ceiling)`` where:
    - ``seed_floor`` leaves ``margin`` pages above ``admission_pages``
      (``concurrency * (prompt_pages + 2)``).
    - ``seed_ceiling`` sits at ``admission_pages + growth_pages // 2``, so
      total demand including the 2-page admission allowance
      (``admission_pages + growth_pages``) exceeds ``seed_ceiling`` by
      ``(growth_pages + 1) // 2`` pages, and prompt-plus-decode pages alone
      (``concurrency * (prompt_pages + decode_pages)``) exceed ``seed_ceiling``
      by ``(growth_pages + 1) // 2 - 2 * concurrency`` pages.
    - When ``total_kv_pages`` is supplied, ``decode_pages`` is also bounded so
      the synchronized batch (``admission_pages + concurrency * decode_pages``)
      fits within usable physical KV capacity once checkpoint backing is
      reclaimed.
    - ``seed_ceiling - seed_floor`` is at least ``min_window``, which takes the
      maximum of:
      (1) ``2 * backing_per_checkpoint + floor_pages + 4`` (room for two
          checkpoints, one minimum seed prompt, and 4 pages of rounding or
          completion spill on non-evicting steps),
      (2) ``floor_pages + copy_step_pages + 7`` (room so an unclipped
          confirmed refill ``safe_cap = headroom - 4 <= max_seed_pages`` after
          a 1-copy drain retaining up to 4 pages of spill still exceeds
          ``floor_pages + 4`` after ``copy_step_pages - 1`` copy-floor rounding
          and lands inside the window; when ``max_seed_pages`` binds, refill
          steps down until ``headroom - 4 <= max_seed_pages``), and
      (3) ``margin``.
    """
    margin = max(16, concurrency * 4)
    admission_pages = concurrency * (prompt_pages + 2)
    floor_pages = max(1, min_seed_prompt_pages)
    step_pages = max(1, copy_step_pages)
    min_window = max(
        2 * backing_per_checkpoint + floor_pages + 4,
        floor_pages + step_pages + 7,
        margin,
    )
    min_growth_pages = max(concurrency * 32, 2 * (min_window + margin))
    effective_max_output_pages = max_output_pages
    if total_kv_pages is not None:
        physical_max_output_pages = max(0, (total_kv_pages - admission_pages) // concurrency)
        effective_max_output_pages = min(effective_max_output_pages, physical_max_output_pages)
    decode_pages = min(effective_max_output_pages, (min_growth_pages + concurrency - 1) // concurrency)
    growth_pages = concurrency * decode_pages
    seed_floor = admission_pages + margin
    seed_ceiling = admission_pages + growth_pages // 2
    if seed_ceiling - seed_floor < min_window:
        raise ValueError(
            f"insufficient decode capacity: max_output_pages={max_output_pages}, "
            f"total_kv_pages={total_kv_pages}, decode_pages={decode_pages}, "
            f"growth_pages={growth_pages}, min_window={min_window}, margin={margin}"
        )
    return decode_pages, seed_floor, seed_ceiling


def _next_seed_prompt_pages(
    free_pages,
    seed_floor,
    seed_ceiling,
    overhead_pages,
    reserve_pages,
    max_seed_pages,
    min_seed_prompt_pages=4,
    cap_confirmed=False,
    drain_cap=False,
):
    """Return prompt pages for the next checkpoint seed, or None once within window.

    Outside confirmed snapshot-cap replacement (``cap_confirmed is False``):
    - On unconfirmed full-ring probes (``overhead_pages == 0``), send
      ``min(max_seed_pages, max(floor_pages, headroom - reserve_pages - 4))``
      directly so a safe first probe can land inside the window without
      quarter-headroom damping while keeping worst-case non-evicting
      consumption (``seed_pages + reserve_pages + 4``) at or below
      ``headroom`` (when called with ``reserve_pages = 2 *
      backing_per_checkpoint``, ``min_window >= reserve_pages + floor_pages +
      4`` guarantees ``headroom - reserve_pages - 4 >= floor_pages`` whenever
      ``free_pages > seed_ceiling``).
    - On non-cap steps (``overhead_pages > 0``), take a quarter of remaining
      headroom above ``seed_floor`` after subtracting observed non-eviction
      overhead, budgeting ``min_seed_prompt_pages`` explicitly and capping
      prompt pages to ``min((headroom - reserve_pages) // 2,
      headroom - reserve_pages - 4)``.

    Once full-to-full snapshot-cap replacement is confirmed
    (``cap_confirmed is True``), normal steps send
    ``safe_cap = min(max_seed_pages, max(floor_pages, headroom - 4))`` so even
    a zero-prompt-release single-checkpoint eviction with up to 4 pages of
    completion/rounding spill does not undershoot ``seed_floor``. When
    ``drain_cap is True`` (during a single-pass slot-counted ring drain
    triggered after repeated non-progress on sub-``max_seed_pages`` confirmed
    steps or full-ring stagnation), the controller emits minimal
    ``floor_pages`` (1-copy) seeds to flush heterogeneous entries before
    refilling cleanly with ``safe_cap``.
    """
    if free_pages <= seed_ceiling:
        return None
    floor_pages = max(1, min_seed_prompt_pages)
    headroom = free_pages - seed_floor
    if cap_confirmed:
        if drain_cap:
            return floor_pages
        return min(max_seed_pages, max(floor_pages, headroom - 4))
    spill_safe = headroom - reserve_pages - 4
    if overhead_pages == 0:
        return min(max_seed_pages, max(floor_pages, spill_safe))
    safe_cap = min(max_seed_pages, max(floor_pages, min((headroom - reserve_pages) // 2, spill_safe)))
    prompt_pages = (headroom // 4) - overhead_pages
    if prompt_pages < floor_pages:
        return min(floor_pages, max_seed_pages)
    return min(prompt_pages, safe_cap)


def _seed_copies(seed_pages, min_seed_prompt_pages, page_tokens, short, tokens_per_copy):
    """Convert a seed page budget to prompt copies, sending 1 copy at the minimum floor."""
    if seed_pages <= min_seed_prompt_pages:
        return 1
    return max(1, (seed_pages * page_tokens - short) // tokens_per_copy + 10)


def _next_observed_overhead(observed_overhead, reserve_pages, seed_pages, consumed, eviction_churn):
    """Update non-eviction per-seed overhead from the latest seed without monotonic ratcheting."""
    if eviction_churn:
        return observed_overhead
    return max(reserve_pages, consumed - seed_pages)


def _update_seed_progress(
    after_free,
    best_free,
    seed_floor,
    seed_ceiling,
    seed_pages,
    consumed,
    evicted_during_seed,
    stagnant_steps,
    max_stagnant_steps,
):
    """Track free-page progress and fail clearly on stalls or sustained eviction stagnation.

    When no snapshot eviction occurred (``evicted_during_seed is False``), the
    seed must make local progress (``consumed > 0``) regardless of any earlier
    eviction that raised free pages above ``best_free`` (preserving
    ``stagnant_steps`` unless a new strict minimum is set). When an eviction
    occurred, heterogeneous FIFO turnover may temporarily avoid setting a new
    minimum ``best_free``; allow up to ``max_stagnant_steps`` evicting steps
    since the last strict minimum ``after_free < best_free`` before failing.
    """
    if not evicted_during_seed:
        if consumed <= 0:
            raise AssertionError(
                f"seeding made no net free-page progress while above seed_ceiling={seed_ceiling} "
                f"(free_pages={after_free}, best_free={best_free}, seed_floor={seed_floor}, "
                f"seed_pages={seed_pages}, consumed={consumed}, evicted_during_seed=False)"
            )
        if after_free < best_free:
            return after_free, 0
        return best_free, stagnant_steps
    if after_free < best_free:
        return after_free, 0
    next_stagnant = stagnant_steps + 1
    if next_stagnant <= max_stagnant_steps:
        return best_free, next_stagnant
    raise AssertionError(
        f"seeding stagnated without reaching seed_ceiling={seed_ceiling} "
        f"(free_pages={after_free}, best_free={best_free}, seed_floor={seed_floor}, "
        f"seed_pages={seed_pages}, consumed={consumed}, evicted_during_seed=True, "
        f"stagnant_steps={next_stagnant}/{max_stagnant_steps})"
    )


def _seed_until_window(
    metrics_fn,
    ask_fn,
    *,
    seed_floor,
    seed_ceiling,
    reserve_pages,
    max_seed_pages,
    min_seed_prompt_pages,
    page_tokens,
    short,
    tokens_per_copy,
    start_tag=200,
    max_seeds=_MAX_SEED_ITERATIONS,
):
    """Seed checkpoints until free KV pages enter ``[seed_floor, seed_ceiling]``."""
    observed_overhead = reserve_pages
    cap_confirmed = False
    drain_slots_remaining = 0
    drain_steps_remaining = 0
    drained_once = False
    best_free = None
    stagnant_steps = 0
    stagnant_had_submax = False
    last_free = None
    at_snapshot_cap = False
    for seed_tag in range(start_tag, start_tag + max_seeds):
        counters = metrics_fn()
        free_pages = int(counters["flare_free_kv_pages"])
        if best_free is None:
            best_free = free_pages
        snapshot_cap = int(counters["flare_snapshot_capacity"])
        at_snapshot_cap = snapshot_cap > 0 and int(counters["flare_free_snapshots"]) == 0
        use_confirmed = cap_confirmed and at_snapshot_cap
        is_drain = use_confirmed and drain_slots_remaining > 0 and drain_steps_remaining > 0
        seed_pages = _next_seed_prompt_pages(
            free_pages,
            seed_floor,
            seed_ceiling,
            0 if at_snapshot_cap else observed_overhead,
            reserve_pages,
            max_seed_pages,
            min_seed_prompt_pages=min_seed_prompt_pages,
            cap_confirmed=use_confirmed,
            drain_cap=is_drain,
        )
        if seed_pages is None:
            assert seed_floor <= free_pages <= seed_ceiling, (
                f"free_pages={free_pages} outside window [{seed_floor}, {seed_ceiling}] "
                f"before seed_tag={seed_tag}"
            )
            return free_pages
        seed_copies = _seed_copies(
            seed_pages, min_seed_prompt_pages, page_tokens, short, tokens_per_copy,
        )
        ask_fn(seed_tag, seed_copies)
        after_seed = metrics_fn()
        last_free = int(after_seed["flare_free_kv_pages"])
        consumed = free_pages - last_free
        after_at_cap = snapshot_cap > 0 and int(after_seed["flare_free_snapshots"]) == 0
        evicted_delta = int(
            after_seed["flare_snapshot_evictions_total"]
            - counters["flare_snapshot_evictions_total"]
        )
        evicted_during_seed = evicted_delta > 0
        eviction_churn = at_snapshot_cap or after_at_cap or evicted_during_seed
        # Allow full snapshot-ring traversal (with room for drain-and-fill recovery) before stagnation.
        max_stagnant_steps = max(16, snapshot_cap * 2 + 2)
        if last_free <= seed_ceiling:
            assert seed_floor <= last_free <= seed_ceiling, (
                f"seeding undershot seed_floor={seed_floor} on seed_tag={seed_tag} "
                f"(before={free_pages}, after={last_free}, seed_pages={seed_pages}, "
                f"seed_copies={seed_copies}, consumed={consumed}, "
                f"seed_ceiling={seed_ceiling}, at_snapshot_cap={at_snapshot_cap}, "
                f"cap_confirmed={use_confirmed}, is_drain={is_drain}, "
                f"drain_slots_remaining={drain_slots_remaining}, "
                f"drain_steps_remaining={drain_steps_remaining})"
            )
            return last_free
        stayed_at_cap = at_snapshot_cap and after_at_cap and evicted_during_seed
        if is_drain and stayed_at_cap:
            drain_slots_remaining = max(0, drain_slots_remaining - evicted_delta)
            drain_steps_remaining = max(0, drain_steps_remaining - 1)
            if last_free < best_free:
                best_free = last_free
            stagnant_steps = 0
            stagnant_had_submax = False
        else:
            best_free, stagnant_steps = _update_seed_progress(
                last_free,
                best_free,
                seed_floor,
                seed_ceiling,
                seed_pages,
                consumed,
                evicted_during_seed,
                stagnant_steps,
                max_stagnant_steps,
            )
            seeds_left = (start_tag + max_seeds - 1) - seed_tag
            if stayed_at_cap:
                if stagnant_steps == 0:
                    stagnant_had_submax = False
                elif use_confirmed and seed_pages < max_seed_pages and consumed <= 0:
                    stagnant_had_submax = True
                cap_confirmed = True
                ring_entries = max(1, (snapshot_cap + evicted_delta - 1) // evicted_delta)
                submax_trigger = ring_entries if seeds_left > 2 * ring_entries else min(ring_entries, 2)
                if (
                    use_confirmed
                    and not drained_once
                    and seeds_left > ring_entries
                    and (
                        (stagnant_had_submax and stagnant_steps >= submax_trigger)
                        or stagnant_steps >= ring_entries
                    )
                ):
                    drain_slots_remaining = snapshot_cap
                    drain_steps_remaining = min(ring_entries, seeds_left - ring_entries)
                    drained_once = True
                    stagnant_steps = 0
                    stagnant_had_submax = False
            else:
                cap_confirmed = False
                drain_slots_remaining = 0
                drain_steps_remaining = 0
                drained_once = False
                stagnant_had_submax = False
        observed_overhead = _next_observed_overhead(
            observed_overhead,
            reserve_pages,
            seed_pages,
            consumed,
            eviction_churn,
        )
    raise AssertionError(
        f"seeding did not reach window [{seed_floor}, {seed_ceiling}] within {max_seeds} seeds "
        f"(last_free={last_free}, best_free={best_free}, at_snapshot_cap={at_snapshot_cap}, "
        f"drain_slots_remaining={drain_slots_remaining}, "
        f"drain_steps_remaining={drain_steps_remaining})"
    )


class _DecodeReclaimResult(NamedTuple):
    backing_reclaimed: int
    evictions: int
    post_prefill_samples: int
    # True when generation advanced again strictly after the post-prefill re-anchor sample.
    post_anchor_decode_advanced: bool


class _DecodeReclaimTracker:
    """Isolate snapshot backing reclamation after batch prefill has finished.

    Records contiguous segments of samples where all ``concurrency`` requests
    remain active and zero requests have completed since ``before_completed``;
    any ineligible poll breaks the segment so reclamation is never credited
    across an ``active < concurrency`` gap. After the batch ends,
    ``reclaim_after_prefill(final_prefill)`` filters each segment strictly to
    samples where ``flare_prefill_tokens_total == final_prefill``, re-anchors
    once ``flare_generated_tokens_total`` first advances on that plateau, and
    finds the maximum ``(reclaimed, evicted)`` across any single ``(start, end)``
    pair in O(N) time using a monotone two-pointer prefix over both generation
    and eviction counters. Traces where an early prefill-time eviction alone
    satisfied the batch's remaining KV deficit are intentionally rejected.
    """

    def __init__(self, concurrency, before_completed):
        self.concurrency = concurrency
        self.before_completed = before_completed
        self._segments = []
        self._current = None

    def observe(self, counters):
        if (
            counters["flare_active_requests"] != self.concurrency
            or counters["flare_requests_completed_total"] != self.before_completed
        ):
            self._current = None
            return
        if self._current is None:
            self._current = []
            self._segments.append(self._current)
        self._current.append((
            counters["flare_prefill_tokens_total"],
            counters["flare_generated_tokens_total"],
            counters["flare_snapshot_backing_pages"],
            counters["flare_snapshot_evictions_total"],
        ))

    def reclaim_after_prefill(self, final_prefill):
        best = (0, 0)
        total_post_prefill_samples = 0
        post_anchor_decode_advanced = False
        for segment in self._segments:
            post_prefill = [
                (generated, backing, evictions)
                for prefill, generated, backing, evictions in segment
                if prefill == final_prefill
            ]
            total_post_prefill_samples += len(post_prefill)
            if len(post_prefill) < 2:
                continue
            first_gen = post_prefill[0][0]
            decode_samples = []
            started = False
            for sample in post_prefill[1:]:
                if not started:
                    if sample[0] > first_gen:
                        started = True
                        decode_samples.append(sample)
                else:
                    decode_samples.append(sample)
            if len(decode_samples) < 2:
                continue
            if decode_samples[-1][0] > decode_samples[0][0]:
                post_anchor_decode_advanced = True

            # Both generated and evictions are monotone non-decreasing, so for any
            # end sample the eligible start samples form a monotone prefix.
            cursor = 0
            best_start = None
            for end_idx, (end_gen, end_backing, end_evictions) in enumerate(decode_samples):
                while (
                    cursor < end_idx
                    and decode_samples[cursor][0] < end_gen
                    and decode_samples[cursor][2] < end_evictions
                ):
                    candidate = decode_samples[cursor]
                    if (
                        best_start is None
                        or candidate[1] > best_start[1]
                        or (candidate[1] == best_start[1] and candidate[2] < best_start[2])
                    ):
                        best_start = candidate
                    cursor += 1
                if best_start is None:
                    continue
                reclaimed = best_start[1] - end_backing
                evicted = end_evictions - best_start[2]
                if reclaimed > 0 and evicted > 0 and (reclaimed, evicted) > best:
                    best = (reclaimed, evicted)
        return _DecodeReclaimResult(
            best[0], best[1], total_post_prefill_samples, post_anchor_decode_advanced,
        )


def _chat_completion_body(
    model,
    messages,
    *,
    maximum,
    resident_prompts,
    ignore_eos,
    include_reasoning_effort,
):
    body = {
        "model": model,
        "messages": messages,
        "temperature": 1,
        "seed": 1234,
        "max_tokens": maximum,
        "enable_thinking": False,
    }
    if include_reasoning_effort:
        body["chat_template_kwargs"] = {"reasoning_effort": "low"}
    if resident_prompts:
        # Exercise adaptive widths with deterministic token selection during long prefill and restore.
        body["top_k"] = 1
    if ignore_eos:
        body["ignore_eos"] = True
    return body


def _post_chat_completion(
    url,
    model,
    messages,
    *,
    maximum,
    resident_prompts,
    ignore_eos,
    thinking_state,
):
    """Send a chat completion, dropping reasoning_effort once if the template rejects the pair."""
    timeout = max(300, maximum // 8)
    for attempt in range(2):
        body = _chat_completion_body(
            model,
            messages,
            maximum=maximum,
            resident_prompts=resident_prompts,
            ignore_eos=ignore_eos,
            include_reasoning_effort=thinking_state["include_reasoning_effort"],
        )
        request = urllib.request.Request(
            url + "/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if (
                attempt == 0
                and exc.code == 400
                and thinking_state["include_reasoning_effort"]
            ):
                detail = exc.read().decode("utf-8", errors="replace")
                if "Conflicting thinking settings" in detail:
                    thinking_state["include_reasoning_effort"] = False
                    continue
                raise RuntimeError(f"HTTP 400 from {url}/v1/chat/completions: {detail}") from exc
            raise


@_gpu_only
@pytest.mark.parametrize("resident_prompts", [False, True], ids=["reservations", "resident-prompts"])
def test_concurrent_requests_reclaim_checkpoint_backing(tmp_path, resident_prompts):
    gpus = len([d for d in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if d.strip()])
    max_active, max_sequence_tokens = _core_limits(os.environ["FLARE_OFFLOAD_TEST_CORE"], gpus)
    concurrency = min(8, max_active)
    assert concurrency >= 4
    flags = ("--max-concurrency", str(concurrency), "--mtp-adaptive-verification")
    with server(tmp_path, "shared-cache", drafts=None, flags=flags) as service:
        model = json.loads(service.get("/v1/models"))["data"][0]["id"]
        startup = service.metrics()
        page_tokens = int(startup["flare_kv_page_tokens"])
        total_kv_pages = int(startup["flare_free_kv_pages"])
        capacity = total_kv_pages * page_tokens
        thinking_state = {"include_reasoning_effort": True}

        def ask(tag, copies=1, maximum=1024, ignore_eos=False):
            text = f"Reference {tag}. " + "The sum of seventeen and twenty-five is forty-two. " * copies
            messages = [{"role": "user", "content": text + "What is 17 + 25? Reply with only the number."}]
            result = _post_chat_completion(
                service.url,
                model,
                messages,
                maximum=maximum,
                resident_prompts=resident_prompts,
                ignore_eos=ignore_eos,
                thinking_state=thinking_state,
            )
            if ignore_eos:
                assert result["choices"][0]["finish_reason"] == "length", result
                assert result["usage"]["completion_tokens"] == maximum, result
            else:
                assert result["choices"][0]["message"]["content"].strip() == "42", result
                assert result["choices"][0]["finish_reason"] == "stop", result
            return result

        short = ask(100, 10)["usage"]["prompt_tokens"]
        long = ask(100, 20)["usage"]["prompt_tokens"]
        tokens_per_copy = (long - short) // 10
        assert tokens_per_copy > 0

        for tag in range(24):
            ask(tag)

        plan_info = {}
        if resident_prompts:
            target = min(int(capacity * .85) // concurrency, max_sequence_tokens - 2048)
            copies = (target - short) // tokens_per_copy + 10
            maximum = 1024
        else:
            copies = min(200, max(10, (max_sequence_tokens // 8 - short) // tokens_per_copy + 10))
            prompt_tokens_est = short + (copies - 10) * tokens_per_copy
            prompt_pages = (prompt_tokens_est + page_tokens - 1) // page_tokens
            max_output_pages = (max_sequence_tokens - prompt_tokens_est - 2048) // page_tokens
            min_seed_tokens = max(1, short - 9 * tokens_per_copy)
            min_seed_prompt_pages = max(1, (min_seed_tokens + page_tokens - 1) // page_tokens)
            copy_step_pages = max(1, (tokens_per_copy + page_tokens - 1) // page_tokens)
            counters = service.metrics()
            assert counters["flare_cached_checkpoints"] > 0
            assert counters["flare_snapshot_backing_pages"] > 0
            backing_per_checkpoint = _backing_per_checkpoint(
                int(counters["flare_snapshot_backing_pages"]),
                int(counters["flare_cached_checkpoints"]),
            )
            try:
                decode_pages, seed_floor, seed_ceiling = _reservation_plan(
                    prompt_pages,
                    backing_per_checkpoint,
                    concurrency,
                    max_output_pages,
                    min_seed_prompt_pages=min_seed_prompt_pages,
                    total_kv_pages=total_kv_pages,
                    copy_step_pages=copy_step_pages,
                )
            except ValueError as exc:
                pytest.skip(str(exc))
            start_free = int(counters["flare_free_kv_pages"])
            if start_free < seed_floor:
                pytest.skip(
                    f"insufficient free KV pages for growable admission: "
                    f"free_pages={start_free} < seed_floor={seed_floor}"
                )
            maximum = decode_pages * page_tokens
            max_seed_pages = (max_sequence_tokens - 2048) // page_tokens
            _seed_until_window(
                service.metrics,
                ask,
                seed_floor=seed_floor,
                seed_ceiling=seed_ceiling,
                reserve_pages=2 * backing_per_checkpoint,
                max_seed_pages=max_seed_pages,
                min_seed_prompt_pages=min_seed_prompt_pages,
                page_tokens=page_tokens,
                short=short,
                tokens_per_copy=tokens_per_copy,
            )
            plan_info = {
                "decode_pages": decode_pages,
                "seed_floor": seed_floor,
                "seed_ceiling": seed_ceiling,
                "backing_per_checkpoint": backing_per_checkpoint,
            }

        before = service.metrics()
        before_free_pages = int(before["flare_free_kv_pages"])
        assert before["flare_cached_checkpoints"] > 0
        assert before["flare_snapshot_backing_pages"] > 0
        if not resident_prompts:
            assert plan_info["seed_floor"] <= before_free_pages <= plan_info["seed_ceiling"], (
                before_free_pages,
                plan_info,
            )
        peak = 0
        resident_prefill = 0
        least_snapshot_pages = before["flare_snapshot_backing_pages"]
        decode_reclaim = (
            None
            if resident_prompts
            else _DecodeReclaimTracker(concurrency, before["flare_requests_completed_total"])
        )
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [
                pool.submit(ask, 100 + index, copies, maximum, not resident_prompts)
                for index in range(concurrency)
            ]
            while not all(f.done() for f in futures):
                counters = service.metrics()
                peak = max(peak, counters["flare_active_requests"])
                if counters["flare_active_requests"] == concurrency:
                    resident_prefill = max(resident_prefill,
                        counters["flare_prefill_tokens_total"] - before["flare_prefill_tokens_total"])
                least_snapshot_pages = min(least_snapshot_pages, counters["flare_snapshot_backing_pages"])
                if decode_reclaim is not None:
                    decode_reclaim.observe(counters)
                time.sleep(.01)
            results = [future.result() for future in futures]
        after = service.metrics()
        reclaim_result = (
            None
            if decode_reclaim is None
            else decode_reclaim.reclaim_after_prefill(after["flare_prefill_tokens_total"])
        )
        assert peak == concurrency, reclaim_result
        assert least_snapshot_pages < before["flare_snapshot_backing_pages"], reclaim_result
        assert after["flare_snapshot_evictions_total"] > before["flare_snapshot_evictions_total"], reclaim_result
        assert after["flare_active_requests"] == 0, reclaim_result
        decode_reclaim_info = {}
        if resident_prompts:
            assert sum(result["usage"]["prompt_tokens"] for result in results) > capacity * .8
            assert resident_prefill > capacity * .75
        else:
            assert sum(result["usage"]["completion_tokens"] for result in results) == concurrency * maximum, (
                reclaim_result,
            )
            prompt_pages_actual = sum(
                (result["usage"]["prompt_tokens"] + page_tokens - 1) // page_tokens
                for result in results
            )
            # Guard against estimate-vs-actual prompt tokenization drift exceeding margin.
            assert prompt_pages_actual + concurrency * 2 <= before_free_pages, (
                prompt_pages_actual,
                before_free_pages,
                reclaim_result,
            )
            assert prompt_pages_actual + concurrency * plan_info["decode_pages"] > before_free_pages, (
                prompt_pages_actual,
                plan_info,
                before_free_pages,
                reclaim_result,
            )
            assert reclaim_result.backing_reclaimed > 0 and reclaim_result.evictions > 0, (
                "expected joint checkpoint backing reclamation and snapshot evictions "
                "during post-prefill full-concurrency decode",
                reclaim_result,
            )
            decode_reclaim_info = {
                "decode_reclaim_pages": reclaim_result.backing_reclaimed,
                "decode_reclaim_evictions": reclaim_result.evictions,
                "decode_post_prefill_samples": reclaim_result.post_prefill_samples,
                "decode_post_anchor_advanced": reclaim_result.post_anchor_decode_advanced,
            }
        ask(103, copies)
        ask(103, copies)
        assert service.metrics()["flare_cache_reused_tokens_total"] > after["flare_cache_reused_tokens_total"], (
            reclaim_result,
        )
        print({
            "mode": "resident-prompts" if resident_prompts else "reservations",
            "concurrency": concurrency,
            "capacity": capacity,
            "prompt_tokens": sum(result["usage"]["prompt_tokens"] for result in results),
            "completion_tokens": sum(result["usage"]["completion_tokens"] for result in results),
            "resident_prefill": resident_prefill,
            "checkpoint_pages_before": before["flare_snapshot_backing_pages"],
            "checkpoint_pages_under_pressure": least_snapshot_pages,
            "evicted": after["flare_snapshot_evictions_total"] - before["flare_snapshot_evictions_total"],
            **decode_reclaim_info,
            **plan_info,
        })


def test_reservation_plan_converges_into_decode_growth_window():
    assert _backing_per_checkpoint(385, 2) == 193
    assert _backing_per_checkpoint(384, 2) == 192

    decode_pages, seed_floor, seed_ceiling = _reservation_plan(
        prompt_pages=104,
        backing_per_checkpoint=384,
        concurrency=8,
        max_output_pages=3960,
        min_seed_prompt_pages=4,
    )
    assert decode_pages == 202
    assert seed_floor == 880
    assert seed_ceiling == 1656
    # Admission-plus-growth demand (8 * (104 + 2 + 202) = 2464) exceeds seed_ceiling by
    # (growth_pages + 1) // 2 = 808; prompt-plus-decode alone (8 * (104 + 202) = 2448)
    # exceeds seed_ceiling by (growth_pages + 1) // 2 - 2 * 8 = 792.
    assert (8 * (104 + 2 + decode_pages)) - seed_ceiling == 808
    assert (8 * (104 + decode_pages)) - seed_ceiling == 792
    # Odd growth_pages (5 * 319 = 1595) discriminates (growth_pages + 1) // 2 (798) from growth_pages // 2 (797).
    odd_decode, odd_floor, odd_ceiling = _reservation_plan(
        prompt_pages=104,
        backing_per_checkpoint=384,
        concurrency=5,
        max_output_pages=3960,
        min_seed_prompt_pages=4,
    )
    assert odd_decode == 319
    odd_growth = 5 * odd_decode
    assert odd_growth == 1595
    assert odd_ceiling - odd_floor == odd_growth // 2 - 4 * 5
    assert (5 * (104 + 2 + odd_decode)) - odd_ceiling == (odd_growth + 1) // 2 == 798
    assert (5 * (104 + odd_decode)) - odd_ceiling == (odd_growth + 1) // 2 - 2 * 5 == 788
    assert _next_seed_prompt_pages(seed_ceiling, seed_floor, seed_ceiling, 768, 768, 4064, 4) is None

    # Verify _seed_copies enforces exactly 1 copy at the rounded minimum page floor
    # (counterexample: short=190, tokens_per_copy=10, page_tokens=32 -> min_pages=4).
    assert _seed_copies(4, 4, 32, 190, 10) == 1
    assert _seed_copies(10, 4, 32, 190, 10) == 23

    reserve_pages = 2 * 384
    # Calibrated fixtures where 1 copy genuinely produces 4 pages (short=190 -> 100 tok)
    # and 12 pages (short=450 -> 360 tok) at page_tokens=32, tokens_per_copy=10.
    for short, tokens_per_copy, page_tokens, expected_min_pages, starts in (
        (190, 10, 32, 4, (2480, 3100, 5000, 15760)),
        (450, 10, 32, 12, (2480, 3960, 5000, 15760)),
    ):
        min_seed_tokens = max(1, short - 9 * tokens_per_copy)
        min_seed_prompt_pages = max(1, (min_seed_tokens + page_tokens - 1) // page_tokens)
        assert min_seed_prompt_pages == expected_min_pages
        _, floor_m, ceiling_m = _reservation_plan(
            prompt_pages=104,
            backing_per_checkpoint=384,
            concurrency=8,
            max_output_pages=3960,
            min_seed_prompt_pages=min_seed_prompt_pages,
        )
        for start_free in starts:
            for max_checkpoints_per_seed in (1, 2, 4, 6, 8):
                state = {"free": start_free, "evictions": 0, "steps": 0}

                def fake_metrics():
                    return {
                        "flare_free_kv_pages": state["free"],
                        "flare_snapshot_capacity": 256,
                        "flare_free_snapshots": 100,
                        "flare_snapshot_evictions_total": state["evictions"],
                    }

                def fake_ask(_tag, seed_copies):
                    actual_prompt_tokens = short + (seed_copies - 10) * tokens_per_copy
                    actual_prompt_pages = (actual_prompt_tokens + page_tokens - 1) // page_tokens
                    checkpoints = min(2, max_checkpoints_per_seed) if seed_copies == 1 else max_checkpoints_per_seed
                    state["free"] -= actual_prompt_pages + checkpoints * 384
                    state["steps"] += 1
                    assert state["free"] >= floor_m
                    return {"usage": {"prompt_tokens": actual_prompt_tokens}}

                final_free = _seed_until_window(
                    fake_metrics,
                    fake_ask,
                    seed_floor=floor_m,
                    seed_ceiling=ceiling_m,
                    reserve_pages=reserve_pages,
                    max_seed_pages=4064,
                    min_seed_prompt_pages=min_seed_prompt_pages,
                    page_tokens=page_tokens,
                    short=short,
                    tokens_per_copy=tokens_per_copy,
                    max_seeds=32,
                )
                assert floor_m <= final_free <= ceiling_m

    # Non-ratchet overhead adaptation via shared _next_observed_overhead: a single high-overhead step
    # followed by a low-overhead step grows the next prompt size rather than locking into clamped steps.
    observed_overhead = reserve_pages
    first_prompt = _next_seed_prompt_pages(15760, seed_floor, seed_ceiling, observed_overhead, reserve_pages, 4064, 4)
    high_consumed = first_prompt + 8 * 384
    observed_overhead = _next_observed_overhead(observed_overhead, reserve_pages, first_prompt, high_consumed, False)
    after_high = 15760 - high_consumed
    shrunk_prompt = _next_seed_prompt_pages(after_high, seed_floor, seed_ceiling, observed_overhead, reserve_pages, 4064, 4)
    assert shrunk_prompt == 4
    low_consumed = shrunk_prompt + 384
    observed_overhead = _next_observed_overhead(observed_overhead, reserve_pages, shrunk_prompt, low_consumed, False)
    after_low = after_high - low_consumed
    recovered_prompt = _next_seed_prompt_pages(after_low, seed_floor, seed_ceiling, observed_overhead, reserve_pages, 4064, 4)
    assert recovered_prompt > shrunk_prompt


def test_reservation_plan_constrained_window_and_two_checkpoint_final_step():
    # Tight max_output_pages right at the minimum window boundary (2 * 384 + 4 + 4 = 776, margin=32 -> 202 decode pages).
    decode_pages, seed_floor, seed_ceiling = _reservation_plan(
        prompt_pages=104,
        backing_per_checkpoint=384,
        concurrency=8,
        max_output_pages=202,
        min_seed_prompt_pages=4,
    )
    assert decode_pages == 202
    assert seed_ceiling - seed_floor == 776

    # Starting at seed_ceiling + 1, a clamped 1-copy seed publishing 2 checkpoints + 4 prompt pages retains slack.
    free_pages = seed_ceiling + 1
    seed_pages = _next_seed_prompt_pages(
        free_pages, seed_floor, seed_ceiling, 2 * 384, 2 * 384, max_seed_pages=4064, min_seed_prompt_pages=4,
    )
    assert seed_pages == 4
    assert _seed_copies(seed_pages, 4, 32, 190, 10) == 1
    free_pages -= 4 + 2 * 384
    assert seed_floor + 5 == free_pages <= seed_ceiling

    # One page smaller fails planning cleanly instead of allowing overshoot during seeding.
    with pytest.raises(ValueError, match="insufficient decode capacity"):
        _reservation_plan(
            prompt_pages=104,
            backing_per_checkpoint=384,
            concurrency=8,
            max_output_pages=201,
            min_seed_prompt_pages=4,
        )

    # Larger min_seed_prompt_pages shifts the minimum window boundary accordingly (2 * 384 + 12 + 4 = 784 -> 204 pages).
    decode_pages_12, floor_12, ceiling_12 = _reservation_plan(
        prompt_pages=104,
        backing_per_checkpoint=384,
        concurrency=8,
        max_output_pages=204,
        min_seed_prompt_pages=12,
    )
    assert decode_pages_12 == 204
    assert ceiling_12 - floor_12 == 784
    with pytest.raises(ValueError, match="insufficient decode capacity"):
        _reservation_plan(
            prompt_pages=104,
            backing_per_checkpoint=384,
            concurrency=8,
            max_output_pages=203,
            min_seed_prompt_pages=12,
        )

    # Physical total_kv_pages bound rejects batches that fit per-request context but exceed total VRAM KV pool
    # (8 * (66 + 2) = 544 admission + 8 * 202 = 1616 decode -> 2160 pages required; 2000 fails, 2160 passes).
    with pytest.raises(ValueError, match="insufficient decode capacity.*total_kv_pages=2000"):
        _reservation_plan(
            prompt_pages=66,
            backing_per_checkpoint=384,
            concurrency=8,
            max_output_pages=3960,
            min_seed_prompt_pages=4,
            total_kv_pages=2000,
        )
    phys_decode, phys_floor, phys_ceiling = _reservation_plan(
        prompt_pages=66,
        backing_per_checkpoint=384,
        concurrency=8,
        max_output_pages=3960,
        min_seed_prompt_pages=4,
        total_kv_pages=2160,
    )
    assert phys_decode == 202
    assert 8 * (66 + 2 + phys_decode) == 2160
    assert phys_ceiling - phys_floor == 776


def test_reservation_plan_handles_snapshot_cap_replacement_and_loop_bounds():
    decode_pages, seed_floor, seed_ceiling = _reservation_plan(
        prompt_pages=104,
        backing_per_checkpoint=384,
        concurrency=8,
        max_output_pages=202,
        min_seed_prompt_pages=4,
    )
    assert decode_pages == 202
    reserve_pages = 2 * 384

    # 1. End-to-end _seed_until_window trace at the exact safe_cap = headroom - 4 boundary with a
    #    zero-release single-checkpoint replacement + 1 completion page:
    #    Step 1 starts at ceiling + 200 (1856), sends unconfirmed probe 976 - 768 - 4 = 204 pages, evicts a
    #    2-checkpoint 2000-page prompt -> free = 3652 (headroom = 2772, safe_cap = 2768), confirming cap.
    #    Step 2 sends exactly safe_cap = 2768 pages; a 1-checkpoint eviction frees 0 shared prompt pages and
    #    adds +1 completion page -> free = 3652 - 2769 = 883 (seed_floor + 3), landing inside [880, 1656].
    split_state = {"free": seed_ceiling + 200, "evictions": 0, "step": 0, "seeds": []}

    def split_metrics():
        return {
            "flare_free_kv_pages": split_state["free"],
            "flare_snapshot_capacity": 2,
            "flare_free_snapshots": 0,
            "flare_snapshot_evictions_total": split_state["evictions"],
        }

    def split_ask(_tag, seed_copies):
        actual_prompt_tokens = 190 + (seed_copies - 10) * 10
        actual_prompt_pages = (actual_prompt_tokens + 31) // 32
        split_state["seeds"].append(actual_prompt_pages)
        split_state["step"] += 1
        if split_state["step"] == 1:
            split_state["free"] -= actual_prompt_pages - 2000
            split_state["evictions"] += 2
        else:
            # 1-checkpoint eviction frees 0 shared prompt pages, +1 completion page.
            split_state["free"] -= actual_prompt_pages + 1
            split_state["evictions"] += 1
        return {"usage": {"prompt_tokens": actual_prompt_tokens}}

    split_free = _seed_until_window(
        split_metrics,
        split_ask,
        seed_floor=seed_floor,
        seed_ceiling=seed_ceiling,
        reserve_pages=reserve_pages,
        max_seed_pages=4064,
        min_seed_prompt_pages=4,
        page_tokens=32,
        short=190,
        tokens_per_copy=10,
    )
    assert split_state["seeds"] == [204, 2768]
    assert split_free == seed_floor + 3

    # 2. Discriminating loss-of-saturation reset test:
    #    Step 1: full -> full eviction with large release (2000) sets cap_confirmed=True.
    #    Step 2: full -> non-full (free_snaps becomes 1) MUST reset cap_confirmed=False.
    #    Step 3: non-full -> full refill without eviction leaves cap_confirmed=False.
    #    Step 4: full again; MUST use the unconfirmed full-ring probe headroom - 768 - 4
    #            rather than stale confirmed-cap safe_cap = headroom - 4.
    gap_state = {"free": seed_ceiling + 200, "free_snaps": 0, "evictions": 0, "step": 0, "seeds": [], "step4_free": 0}

    def gap_metrics():
        return {
            "flare_free_kv_pages": gap_state["free"],
            "flare_snapshot_capacity": 4,
            "flare_free_snapshots": gap_state["free_snaps"],
            "flare_snapshot_evictions_total": gap_state["evictions"],
        }

    def gap_ask(_tag, seed_copies):
        actual_prompt_tokens = 190 + (seed_copies - 10) * 10
        actual_prompt_pages = (actual_prompt_tokens + 31) // 32
        gap_state["seeds"].append(actual_prompt_pages)
        gap_state["step"] += 1
        if gap_state["step"] == 1:
            # Full -> full eviction confirms cap with large release (2000).
            gap_state["free"] -= actual_prompt_pages - 2000
            gap_state["evictions"] += 2
        elif gap_state["step"] == 2:
            # Full -> non-full loses saturation; releases 2500 so free stays well above ceiling.
            gap_state["free"] -= actual_prompt_pages - 2500
            gap_state["evictions"] += 1
            gap_state["free_snaps"] = 1
        elif gap_state["step"] == 3:
            # Non-full -> full refill without evicting; consumes prompt + 2 checkpoints.
            gap_state["free"] -= actual_prompt_pages + reserve_pages
            gap_state["free_snaps"] = 0
            gap_state["step4_free"] = gap_state["free"]
        else:
            gap_state["free"] -= actual_prompt_pages
            gap_state["evictions"] += 2
        return {"usage": {"prompt_tokens": actual_prompt_tokens}}

    gap_free = _seed_until_window(
        gap_metrics,
        gap_ask,
        seed_floor=seed_floor,
        seed_ceiling=seed_ceiling,
        reserve_pages=reserve_pages,
        max_seed_pages=4064,
        min_seed_prompt_pages=4,
        page_tokens=32,
        short=190,
        tokens_per_copy=10,
    )
    assert seed_floor <= gap_free <= seed_ceiling
    # Step 2 ran confirmed (sent 2768); step 4 MUST have reset to unconfirmed h - 768 - 4.
    assert gap_state["seeds"][1] == 2768
    h4 = gap_state["step4_free"] - seed_floor
    expected_unconfirmed_step4 = max(4, h4 - reserve_pages - 4)
    assert gap_state["seeds"][3] == expected_unconfirmed_step4
    assert gap_state["seeds"][3] < h4 - 4

    def run_fifo_case(
        initial_ring,
        snap_cap,
        evicts_per_seed,
        start_free,
        *,
        floor=seed_floor,
        ceiling=seed_ceiling,
        reserve=reserve_pages,
        max_seed=4064,
        min_seed=4,
        page_tokens=32,
        short=190,
        tokens_per_copy=10,
        one_copy_spill=0,
    ):
        state = {
            "free": start_free,
            "evictions": 0,
            "ring": list(initial_ring),
            "steps": 0,
            "trace": [start_free],
            "copies": [],
        }

        def metrics():
            return {
                "flare_free_kv_pages": state["free"],
                "flare_snapshot_capacity": snap_cap,
                "flare_free_snapshots": 0,
                "flare_snapshot_evictions_total": state["evictions"],
            }

        def ask(_tag, seed_copies):
            actual_prompt_tokens = short + (seed_copies - 10) * tokens_per_copy
            actual_prompt_pages = (actual_prompt_tokens + page_tokens - 1) // page_tokens
            retained_pages = actual_prompt_pages + (one_copy_spill if seed_copies == 1 else 0)
            evicted_pages = state["ring"].pop(0)
            state["ring"].append(retained_pages)
            state["free"] -= retained_pages - evicted_pages
            state["evictions"] += evicts_per_seed
            state["steps"] += 1
            state["trace"].append(state["free"])
            state["copies"].append(seed_copies)
            return {"usage": {"prompt_tokens": actual_prompt_tokens}}

        final_free = _seed_until_window(
            metrics,
            ask,
            seed_floor=floor,
            seed_ceiling=ceiling,
            reserve_pages=reserve,
            max_seed_pages=max_seed,
            min_seed_prompt_pages=min_seed,
            page_tokens=page_tokens,
            short=short,
            tokens_per_copy=tokens_per_copy,
        )
        return final_free, state

    # 3. Stateful snapshot-cap replacement at sampled excess values across:
    # - 2-entry heterogeneous FIFOs [503, 1502] and [1000, 1000] (4 snapshot slots; [1000, 1000] at
    #   free=2652 hits exact consumed=0 at free=1884 on seed 3, triggers drain after seed 4, sends the
    #   first 1-copy drain request on seed 5, and resumes refill on seed 7)
    # - 1-entry rings with 2 checkpoints/seed and 1 checkpoint/seed (sampled excess in [1, 3000])
    # - 4-entry uniform and heterogeneous FIFOs [4, 4, 4, 4], [400, 900, 1500, 2200],
    #   [503, 1502, 3500, 2200], and [2200, 4, 2200, 4] (8 snapshot slots)
    # - 65-entry FIFOs [4064]*64 + [4] (direct traversal) and [2000]*64 + [4] (slot-counted drain-and-fill)
    # - 256-entry (512-slot) FIFOs [2200, 3000] + [4]*254 (finishes on seed 3 without draining) and
    #   [2200, 3000, 3000] + [4]*253 (verifies actual 1-copy drain on seed 4 and refill resume on seed 257)
    for initial_ring, snap_cap, evicts_per_seed, cases in (
        ([503, 1502], 4, 2, ((1, 6), (40, 6), (500, 4), (1200, 8), (2000, 8), (3000, 10), (5000, 10))),
        ([1000, 1000], 4, 2, ((996, 8),)),
        ([4], 2, 2, ((1, 3), (40, 3), (500, 3), (1200, 3), (2000, 6), (3000, 6))),
        ([4], 1, 1, ((1, 3), (40, 3), (500, 3), (1200, 3), (2000, 5), (3000, 5))),
        ([4, 4, 4, 4], 8, 2, ((1, 3), (40, 3), (1200, 3), (3000, 3), (5000, 3))),
        ([400, 900, 1500, 2200], 8, 2, ((1, 14), (40, 14), (1200, 14), (2000, 14), (3000, 14), (5000, 16))),
        ([503, 1502, 3500, 2200], 8, 2, ((1, 14), (5, 14), (40, 14))),
        ([2200, 4, 2200, 4], 8, 2, ((1, 3), (1200, 3), (3000, 14), (5000, 5))),
        ([4064] * 64 + [4], 130, 2, ((1, 70),)),
        ([2000] * 64 + [4], 130, 2, ((1, 120),)),
        ([2200, 3000] + [4] * 254, 512, 2, ((2260, 3),)),
        ([2200, 3000, 3000] + [4] * 253, 512, 2, ((2260, 270),)),
    ):
        for start_excess, max_expected_steps in cases:
            final_cap_free, cap_state = run_fifo_case(
                initial_ring, snap_cap, evicts_per_seed, seed_ceiling + start_excess,
            )
            assert seed_floor <= final_cap_free <= seed_ceiling
            assert cap_state["steps"] <= max_expected_steps
            if initial_ring == [1000, 1000] and start_excess == 996:
                # Seed 3 hits exact consumed=0 at free=1884; seed 4 triggers drain; seed 5 sends 1-copy drain.
                assert cap_state["trace"][:5] == [2652, 2652, 1884, 1884, 2652]
                assert cap_state["copies"][4] == 1
                assert cap_state["copies"][6] > 1
            if initial_ring == [2200, 3000] + [4] * 254 and start_excess == 2260:
                assert cap_state["trace"] == [3916, 3852, 3884, 888]
            if initial_ring == [2200, 3000, 3000] + [4] * 253 and start_excess == 2260:
                # Verify drain actually emitted 1-copy seeds starting on seed 4 and resumed refill on seed 257.
                assert cap_state["copies"][3] == 1
                assert cap_state["copies"][256] > 1

    # 3b. 1-entry min_seed=1 fixture (page_tokens=64, short=150, tokens_per_copy=10, free=3969)
    #     converges cleanly without stalling at a zero-net replacement fixed point.
    one_page_free, one_page_state = run_fifo_case(
        [1], 2, 2, 3969, min_seed=1, page_tokens=64, short=150, tokens_per_copy=10,
    )
    assert seed_floor <= one_page_free <= seed_ceiling
    assert one_page_state["steps"] <= 8

    # 3c. Coarse copy-granularity fixtures (page_tokens=4, short=336, tokens_per_copy=16 -> 1 copy=48 pages,
    #     copy_step_pages=4 so copies map to 48, 52, 56, ...): _reservation_plan sizes min_window >=
    #     floor_pages + copy_step_pages + 7 = 59 (yielding [440, 500]) so:
    #     - unconfirmed probe [48] at 501 sends 2 copies (52) -> 497 in 1 step;
    #     - [52, 52] at 501 discriminates unconfirmed budget 55 (2 copies=52) from confirmed budget 57
    #       (3 copies=56), landing at 497 on step 2 with copies == [2, 3];
    #     - [52] with 4-page retained spill on 1-copy drain seeds (48 + 4 = 52) converges cleanly at
    #       both free=527 (1 step -> 499) and free=529 (drains on seed 3, refills 10 copies=84 -> 497).
    coarse_decode, coarse_floor, coarse_ceiling = _reservation_plan(
        prompt_pages=104,
        backing_per_checkpoint=1,
        concurrency=4,
        max_output_pages=3960,
        min_seed_prompt_pages=48,
        copy_step_pages=4,
    )
    assert coarse_decode == 38
    assert (coarse_floor, coarse_ceiling) == (440, 500)
    coarse_free, coarse_state = run_fifo_case(
        [48], 2, 2, coarse_ceiling + 1,
        floor=coarse_floor, ceiling=coarse_ceiling, reserve=2,
        min_seed=48, page_tokens=4, short=336, tokens_per_copy=16,
    )
    assert coarse_floor <= coarse_free <= coarse_ceiling
    assert coarse_state["steps"] == 1
    assert coarse_free == 497
    coarse_conf_free, coarse_conf_state = run_fifo_case(
        [52, 52], 4, 2, coarse_ceiling + 1,
        floor=coarse_floor, ceiling=coarse_ceiling, reserve=2,
        min_seed=48, page_tokens=4, short=336, tokens_per_copy=16,
    )
    assert coarse_floor <= coarse_conf_free <= coarse_ceiling
    assert coarse_conf_state["steps"] == 2
    assert coarse_conf_state["copies"] == [2, 3]
    assert coarse_conf_state["trace"] == [501, 501, 497]
    assert coarse_conf_free == 497
    coarse_spill_527, coarse_spill_527_state = run_fifo_case(
        [52], 2, 2, 527,
        floor=coarse_floor, ceiling=coarse_ceiling, reserve=2,
        min_seed=48, page_tokens=4, short=336, tokens_per_copy=16, one_copy_spill=4,
    )
    assert coarse_floor <= coarse_spill_527 <= coarse_ceiling
    assert coarse_spill_527 == 499
    assert coarse_spill_527_state["steps"] == 1
    coarse_spill_529, coarse_spill_529_state = run_fifo_case(
        [52], 2, 2, 529,
        floor=coarse_floor, ceiling=coarse_ceiling, reserve=2,
        min_seed=48, page_tokens=4, short=336, tokens_per_copy=16, one_copy_spill=4,
    )
    assert coarse_floor <= coarse_spill_529 <= coarse_ceiling
    assert coarse_spill_529 == 497
    assert coarse_spill_529_state["steps"] == 4
    assert coarse_spill_529_state["copies"] == [9, 3, 1, 10]
    assert coarse_spill_529_state["trace"] == [529, 501, 525, 529, 497]

    # 3d. Full-ring refill reservation fixture: 256-entry (512-slot, 2 evictions/seed) ring
    #     [68, 72, 72] + [80]*253 with max_seed_pages=80 and window [96, 144] at free=170 triggers drain
    #     after seed 2 with 510 seeds left; capping drain_steps_remaining to min(256, 510 - 256) = 254
    #     runs 254 drain steps (free climbs to 19468), then 256 refill steps reach 142 on seed 512.
    tight_decode, tight_floor, tight_ceiling = _reservation_plan(18, 1, 4, 62)
    assert (tight_decode, tight_floor, tight_ceiling) == (32, 96, 144)
    tight_free, tight_state = run_fifo_case(
        [68, 72, 72] + [80] * 253, 512, 2, 170,
        floor=tight_floor, ceiling=tight_ceiling, reserve=2, max_seed=80,
    )
    assert tight_floor <= tight_free <= tight_ceiling
    assert tight_free == 142
    assert tight_state["steps"] == 512
    assert len(tight_state["trace"]) == 513
    assert tight_state["trace"][:3] == [170, 170, 172]
    assert tight_state["trace"][256] == 19468
    assert tight_state["trace"][511] == 218
    assert tight_state["trace"][512] == 142
    assert tight_state["copies"][2] == 1
    assert tight_state["copies"][256] > 1

    # 3e. Skip drain when remaining seed budget cannot revisit its first drained entry
    #     (512-entry, 1 eviction/seed ring [70, 72, 72, 4] + [80]*508 at free=172: after seed 2,
    #     seeds_left=510 <= ring_entries=512 so drain is skipped and normal seed 4 lands at 104).
    skip_drain_free, skip_drain_state = run_fifo_case(
        [70, 72, 72, 4] + [80] * 508, 512, 1, 172,
        floor=tight_floor, ceiling=tight_ceiling, reserve=2, max_seed=80,
    )
    assert tight_floor <= skip_drain_free <= tight_ceiling
    assert skip_drain_free == 104
    assert skip_drain_state["steps"] == 4
    assert skip_drain_state["trace"] == [172, 172, 172, 172, 104]

    # 3f. Unconfirmed full-ring probe uses headroom - reserve_pages - 4 directly so both
    #     [4] + [80]*511 at free=160 and [4] + [80]*510 at free=220 land in [96, 144] on seed 1.
    probe_free, probe_state = run_fifo_case(
        [4] + [80] * 511, 512, 1, 160,
        floor=tight_floor, ceiling=tight_ceiling, reserve=2, max_seed=80,
    )
    assert tight_floor <= probe_free <= tight_ceiling
    assert probe_free == 106
    assert probe_state["steps"] == 1
    assert probe_state["trace"] == [160, 106]

    probe511_free, probe511_state = run_fifo_case(
        [4] + [80] * 510, 511, 1, 220,
        floor=tight_floor, ceiling=tight_ceiling, reserve=2, max_seed=80,
    )
    assert tight_floor <= probe511_free <= tight_ceiling
    assert probe511_free == 144
    assert probe511_state["steps"] == 1
    assert probe511_state["trace"] == [220, 144]

    # 3g. Unconfirmed full-ring probe respects the 4-page completion/rounding spill margin even when
    #     (headroom - reserve_pages) // 2 > headroom - reserve_pages - 4 (66 - 60 = 6 -> 2 pages, not 3).
    spill_decode, spill_floor, spill_ceiling = _reservation_plan(
        prompt_pages=18,
        backing_per_checkpoint=30,
        concurrency=5,
        max_output_pages=34,
        min_seed_prompt_pages=1,
    )
    assert (spill_decode, spill_floor, spill_ceiling) == (34, 120, 185)
    spill_probe = _next_seed_prompt_pages(
        spill_ceiling + 1, spill_floor, spill_ceiling, 0, 60, 4064, min_seed_prompt_pages=1,
    )
    assert spill_probe == 2
    assert (spill_ceiling + 1) - (spill_probe + 60 + 4) == spill_floor

    # 3h. Stagnation starting on a sub-maximal step and continuing on a maximal step:
    #     254-entry (508-slot, 2 evictions/seed) ring [80]*252 + [60, 60] at free=182 hits
    #     162 -> 160 -> 180 (sub-maximal 60 < 80, stag=1) -> 180 (maximal 80, stag=2, seeds_left=256 > 254);
    #     retaining stagnant_had_submax triggers a 2-step drain (seeds 257-258) plus 254 refill steps -> 142.
    submax_free, submax_state = run_fifo_case(
        [80] * 252 + [60, 60], 508, 2, 182,
        floor=tight_floor, ceiling=tight_ceiling, reserve=2, max_seed=80,
    )
    assert tight_floor <= submax_free <= tight_ceiling
    assert submax_free == 142
    assert submax_state["steps"] == 512
    assert submax_state["trace"][252:260] == [182, 162, 160, 180, 180, 256, 332, 332]
    assert submax_state["copies"][256:259] == [1, 1, 247]

    # 3i. Traverse remaining original ring entries before draining when budget permits both
    #     normal traversal and drain+refill (5-entry ring [77, 79, 44, 84, 84] at free=179:
    #     seeds_left=510 > 2*5 waits for stagnant_steps >= 5, so seed 3 pops 44 -> 144 without
    #     draining the two 84-page spill-retaining entries).
    preserve_free, preserve_state = run_fifo_case(
        [77, 79, 44, 84, 84], 5, 1, 179,
        floor=tight_floor, ceiling=tight_ceiling, reserve=2, max_seed=80,
    )
    assert tight_floor <= preserve_free <= tight_ceiling
    assert preserve_free == 144
    assert preserve_state["steps"] == 3
    assert preserve_state["trace"] == [179, 179, 179, 144]

    # Infeasible 1-entry excess > max_seed_pages fails via stagnation instead of burning 512 seeds
    # (conserved total free + ring[0] = 6660, so minimum reachable free = 6660 - 4064 = 2596 > 1656).
    infeasible_state = {"free": seed_ceiling + 5000, "evictions": 0, "ring": [4], "steps": 0}

    def infeasible_metrics():
        return {
            "flare_free_kv_pages": infeasible_state["free"],
            "flare_snapshot_capacity": 2,
            "flare_free_snapshots": 0,
            "flare_snapshot_evictions_total": infeasible_state["evictions"],
        }

    def infeasible_ask(_tag, seed_copies):
        actual_prompt_tokens = 190 + (seed_copies - 10) * 10
        actual_prompt_pages = (actual_prompt_tokens + 31) // 32
        evicted_pages = infeasible_state["ring"].pop(0)
        infeasible_state["ring"].append(actual_prompt_pages)
        infeasible_state["free"] -= actual_prompt_pages - evicted_pages
        infeasible_state["evictions"] += 2
        infeasible_state["steps"] += 1
        return {"usage": {"prompt_tokens": actual_prompt_tokens}}

    with pytest.raises(AssertionError, match="seeding stagnated"):
        _seed_until_window(
            infeasible_metrics,
            infeasible_ask,
            seed_floor=seed_floor,
            seed_ceiling=seed_ceiling,
            reserve_pages=reserve_pages,
            max_seed_pages=4064,
            min_seed_prompt_pages=4,
            page_tokens=32,
            short=190,
            tokens_per_copy=10,
        )
    assert infeasible_state["steps"] < 32

    # Undershooting seed_floor fails immediately inside _seed_until_window with seed diagnostics.
    under_state = {"free": seed_ceiling + 1, "evictions": 0}

    def under_metrics():
        return {
            "flare_free_kv_pages": under_state["free"],
            "flare_snapshot_capacity": 256,
            "flare_free_snapshots": 100,
            "flare_snapshot_evictions_total": under_state["evictions"],
        }

    def under_ask(_tag, _copies):
        under_state["free"] = seed_floor - 1

    with pytest.raises(AssertionError, match="seeding undershot seed_floor=880 on seed_tag=200"):
        _seed_until_window(
            under_metrics,
            under_ask,
            seed_floor=seed_floor,
            seed_ceiling=seed_ceiling,
            reserve_pages=reserve_pages,
            max_seed_pages=4064,
            min_seed_prompt_pages=4,
            page_tokens=32,
            short=190,
            tokens_per_copy=10,
        )

    # Seed budget boundary: landing inside the window on exactly the 512th seed succeeds;
    # remaining 1 page above seed_ceiling after 512 seeds raises a clear exhaustion AssertionError.
    for extra_pages, expect_raise in ((0, False), (1, True)):
        budget_state = {"free": seed_ceiling + _MAX_SEED_ITERATIONS + extra_pages, "calls": 0}

        def budget_metrics():
            return {
                "flare_free_kv_pages": budget_state["free"],
                "flare_snapshot_capacity": 24,
                "flare_free_snapshots": 0,
                "flare_snapshot_evictions_total": budget_state["calls"],
            }

        def budget_ask(_tag, _copies):
            budget_state["free"] -= 1
            budget_state["calls"] += 1

        if expect_raise:
            with pytest.raises(AssertionError, match="within 512 seeds"):
                _seed_until_window(
                    budget_metrics,
                    budget_ask,
                    seed_floor=seed_floor,
                    seed_ceiling=seed_ceiling,
                    reserve_pages=reserve_pages,
                    max_seed_pages=4064,
                    min_seed_prompt_pages=4,
                    page_tokens=32,
                    short=190,
                    tokens_per_copy=10,
                )
            assert budget_state["calls"] == _MAX_SEED_ITERATIONS
        else:
            landed = _seed_until_window(
                budget_metrics,
                budget_ask,
                seed_floor=seed_floor,
                seed_ceiling=seed_ceiling,
                reserve_pages=reserve_pages,
                max_seed_pages=4064,
                min_seed_prompt_pages=4,
                page_tokens=32,
                short=190,
                tokens_per_copy=10,
            )
            assert budget_state["calls"] == _MAX_SEED_ITERATIONS
            assert landed == seed_ceiling

    # Non-eviction non-positive progress fails immediately; non-eviction positive progress succeeds even
    # if an earlier eviction had raised free pages above best_free.
    with pytest.raises(AssertionError, match="seeding made no net free-page progress"):
        _update_seed_progress(
            after_free=seed_ceiling + 50,
            best_free=seed_ceiling + 50,
            seed_floor=seed_floor,
            seed_ceiling=seed_ceiling,
            seed_pages=10,
            consumed=0,
            evicted_during_seed=False,
            stagnant_steps=0,
            max_stagnant_steps=8,
        )
    assert _update_seed_progress(
        after_free=seed_ceiling + 50,
        best_free=seed_ceiling + 20,
        seed_floor=seed_floor,
        seed_ceiling=seed_ceiling,
        seed_pages=50,
        consumed=50,
        evicted_during_seed=False,
        stagnant_steps=1,
        max_stagnant_steps=8,
    ) == (seed_ceiling + 20, 1)

    # Eviction stagnation allows up to max_stagnant_steps evicting steps since the last strict minimum,
    # then fails on +1; setting a new strict minimum resets stagnant_steps to 0.
    best = seed_ceiling + 50
    stagnant = 0
    for expected in range(1, 9):
        best, stagnant = _update_seed_progress(
            after_free=seed_ceiling + 60,
            best_free=best,
            seed_floor=seed_floor,
            seed_ceiling=seed_ceiling,
            seed_pages=10,
            consumed=-10,
            evicted_during_seed=True,
            stagnant_steps=stagnant,
            max_stagnant_steps=8,
        )
        assert stagnant == expected
        assert best == seed_ceiling + 50
    with pytest.raises(AssertionError, match="seeding stagnated"):
        _update_seed_progress(
            after_free=seed_ceiling + 50,
            best_free=best,
            seed_floor=seed_floor,
            seed_ceiling=seed_ceiling,
            seed_pages=10,
            consumed=0,
            evicted_during_seed=True,
            stagnant_steps=stagnant,
            max_stagnant_steps=8,
        )
    assert _update_seed_progress(
        after_free=seed_ceiling + 40,
        best_free=best,
        seed_floor=seed_floor,
        seed_ceiling=seed_ceiling,
        seed_pages=10,
        consumed=10,
        evicted_during_seed=True,
        stagnant_steps=stagnant,
        max_stagnant_steps=8,
    ) == (seed_ceiling + 40, 0)


def test_decode_reclaim_tracker_isolates_post_prefill_decode_interval():
    def sample(prefill, generated, backing, evictions, active=8, completed=24):
        return {
            "flare_active_requests": active,
            "flare_requests_completed_total": completed,
            "flare_prefill_tokens_total": prefill,
            "flare_generated_tokens_total": generated,
            "flare_snapshot_backing_pages": backing,
            "flare_snapshot_evictions_total": evictions,
        }

    # 1. Reclaim on stationary generation followed by later prefill advance must report no reclaim.
    resumed_prefill = _DecodeReclaimTracker(concurrency=8, before_completed=24)
    for row in (
        sample(100, 0, 1000, 0),
        sample(100, 10, 1000, 0),
        sample(100, 10, 600, 1),
        sample(101, 10, 600, 1),
        sample(101, 500, 600, 1),
    ):
        resumed_prefill.observe(row)
    assert resumed_prefill.reclaim_after_prefill(final_prefill=101) == _DecodeReclaimResult(0, 0, 2, False)

    # 2. Reclaim on stationary generation on the final prefill plateau reports post_anchor_decode_advanced=False.
    stationary_gen = _DecodeReclaimTracker(concurrency=8, before_completed=24)
    for row in (
        sample(100, 0, 1000, 0),
        sample(100, 10, 1000, 0),
        sample(100, 10, 600, 1),
    ):
        stationary_gen.observe(row)
    assert stationary_gen.reclaim_after_prefill(final_prefill=100) == _DecodeReclaimResult(0, 0, 3, False)

    # 3. Eviction right at the final-prefill boundary (before first generation advance re-anchor) reports no reclaim,
    #    while distinguishing that post-prefill decode samples WERE observed and generation advanced post-anchor.
    boundary_evict = _DecodeReclaimTracker(concurrency=8, before_completed=24)
    for row in (
        sample(8000, 0, 4000, 0),
        sample(8000, 16, 2800, 3),
        sample(8000, 4096, 2800, 3),
    ):
        boundary_evict.observe(row)
    assert boundary_evict.reclaim_after_prefill(final_prefill=8000) == _DecodeReclaimResult(0, 0, 3, True)

    # 4. Active-count gap (drops to 7 then returns to 8 without completion) breaks the segment and reports no reclaim.
    active_gap = _DecodeReclaimTracker(concurrency=8, before_completed=24)
    for row in (
        sample(8000, 0, 4000, 0, active=8, completed=24),
        sample(8000, 16, 4000, 0, active=8, completed=24),
        sample(8000, 500, 2800, 3, active=7, completed=24),
        sample(8000, 2000, 2800, 3, active=8, completed=24),
        sample(8000, 3000, 2800, 3, active=8, completed=24),
    ):
        active_gap.observe(row)
    assert active_gap.reclaim_after_prefill(final_prefill=8000) == _DecodeReclaimResult(0, 0, 4, False)

    # 5. Completion increment alone (active unchanged) is excluded.
    completed_guard = _DecodeReclaimTracker(concurrency=8, before_completed=24)
    for row in (
        sample(8000, 0, 4000, 0, active=8, completed=24),
        sample(8000, 16, 4000, 0, active=8, completed=24),
        sample(8000, 2000, 2800, 3, active=8, completed=25),
    ):
        completed_guard.observe(row)
    assert completed_guard.reclaim_after_prefill(final_prefill=8000) == _DecodeReclaimResult(0, 0, 2, False)

    # 6. Non-monotone backing bump with earlier lower-eviction peak finds the valid (gen 2 -> gen 4) witness.
    bump_then_drop = _DecodeReclaimTracker(concurrency=8, before_completed=24)
    for row in (
        sample(8000, 0, 10, 0),
        sample(8000, 1, 10, 0),
        sample(8000, 2, 30, 0),
        sample(8000, 3, 40, 1),
        sample(8000, 4, 20, 1),
    ):
        bump_then_drop.observe(row)
    assert bump_then_drop.reclaim_after_prefill(final_prefill=8000) == _DecodeReclaimResult(10, 1, 5, True)

    # 7. Joint backing drop and eviction across advancing generation after prefill completes is captured.
    decode_only = _DecodeReclaimTracker(concurrency=8, before_completed=24)
    for row in (
        sample(8000, 0, 4000, 0),
        sample(8000, 16, 4000, 0),
        sample(8000, 4096, 2848, 3),
    ):
        decode_only.observe(row)
    assert decode_only.reclaim_after_prefill(final_prefill=8000) == _DecodeReclaimResult(1152, 3, 3, True)


def test_reservation_plan_rejects_tiny_decode_window():
    with pytest.raises(ValueError, match="insufficient decode capacity"):
        _reservation_plan(
            prompt_pages=104,
            backing_per_checkpoint=384,
            concurrency=8,
            max_output_pages=8,
        )


def test_core_limits_reads_v1_proto_forwards_tp_and_surfaces_errors(monkeypatch):
    from ignition.preparation import runtime_core_pb2 as proto

    # v1 read_index path reads protobuf fields directly without MessageToDict and rejects nonpositive limits.
    v1_index = proto.ModelIndex(
        ranks=[proto.BundleIndex(execution=proto.Execution(max_active=12))],
        contract=proto.ServingContract(max_sequence_tokens=65536),
    )
    monkeypatch.setattr("tests.server.test_cache_memory.read_index", lambda _path: (v1_index, 0))
    assert _core_limits("v1.safetensors", 1) == (12, 65536)
    for bad_active, bad_seq in ((0, 65536), (12, 0)):
        bad_v1 = proto.ModelIndex(
            ranks=[proto.BundleIndex(execution=proto.Execution(max_active=bad_active))],
            contract=proto.ServingContract(max_sequence_tokens=bad_seq),
        )
        monkeypatch.setattr("tests.server.test_cache_memory.read_index", lambda _path, idx=bad_v1: (idx, 0))
        with pytest.raises(ValueError, match="malformed v1 core limits"):
            _core_limits("v1_bad.safetensors", 1)

    # v2 payload fallback forwards --tensor-parallel and validates deployments[0].
    def fail_v1(_path):
        raise ValueError("unsupported payload core")

    seen_cmds = []

    def fake_check_output(cmd, **kwargs):
        seen_cmds.append((cmd, kwargs))
        tp = int(cmd[cmd.index("--tensor-parallel") + 1])
        if tp == 4:
            return json.dumps({
                "deployments": [{"tensor_parallel": 4, "max_active": 8, "max_sequence_tokens": 131072}],
            }).encode("utf-8")
        if tp == 2:
            raise subprocess.CalledProcessError(
                1, cmd, stderr=b"core has no deployment with tensor-parallel size 2\xff",
            )
        if tp == 3:
            raise subprocess.CalledProcessError(1, cmd, stderr=b"")
        if tp == 6:
            assert kwargs["timeout"] == 60
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"], stderr=b"reading payload header...")
        if tp == 7:
            return json.dumps({}).encode("utf-8")
        if tp == 9:
            return json.dumps({
                "deployments": [{"tensor_parallel": 4, "max_active": 8, "max_sequence_tokens": 131072}],
            }).encode("utf-8")
        if tp == 10:
            return b"null"
        if tp == 11:
            return json.dumps({"deployments": [{"tensor_parallel": 11}]}).encode("utf-8")
        if tp == 12:
            return json.dumps({
                "deployments": [{"tensor_parallel": 12, "max_active": None, "max_sequence_tokens": 131072}],
            }).encode("utf-8")
        if tp == 13:
            return json.dumps({
                "deployments": [{"tensor_parallel": 13.5, "max_active": 8, "max_sequence_tokens": 131072}],
            }).encode("utf-8")
        if tp == 14:
            return json.dumps({
                "deployments": [{"tensor_parallel": 14, "max_active": True, "max_sequence_tokens": 131072}],
            }).encode("utf-8")
        if tp == 15:
            return json.dumps({"deployments": [123]}).encode("utf-8")
        if tp == 16:
            return json.dumps({
                "deployments": [
                    {"tensor_parallel": 16, "max_active": 8, "max_sequence_tokens": 131072},
                    {"tensor_parallel": 16, "max_active": 16, "max_sequence_tokens": 262144},
                ],
            }).encode("utf-8")
        if tp == 17:
            return b"\xff\xfe"
        if tp == 18:
            return b"{not valid json"
        if tp == 19:
            return json.dumps({
                "deployments": [{"tensor_parallel": 19, "max_active": 8, "max_sequence_tokens": 0}],
            }).encode("utf-8")
        return json.dumps({"deployments": []}).encode("utf-8")

    monkeypatch.setattr("tests.server.test_cache_memory.read_index", fail_v1)
    monkeypatch.setattr("tests.server.test_cache_memory.subprocess.check_output", fake_check_output)

    assert _core_limits("v2.safetensors", 4) == (8, 131072)
    cmd, kwargs = seen_cmds[0]
    assert cmd == [
        str(ROOT / "flare-cli/target/release/flare"),
        "inspect",
        "--unverified",
        "--json",
        "--tensor-parallel",
        "4",
        "v2.safetensors",
    ]
    assert kwargs["stderr"] is subprocess.PIPE
    assert kwargs["timeout"] == 60
    assert "text" not in kwargs

    # Subprocess failure decodes invalid UTF-8 bytes stderr with replacement and preserves __cause__.
    with pytest.raises(RuntimeError, match="unsupported payload core.*no deployment with tensor-parallel size 2") as exc_info:
        _core_limits("v2.safetensors", 2)
    assert isinstance(exc_info.value.__cause__, ValueError)
    assert "size 2\ufffd" in str(exc_info.value)

    # Empty stderr falls back to str(inspect_exc) while preserving __cause__.
    with pytest.raises(RuntimeError, match="unsupported payload core.*returned non-zero exit status 1") as exc_info:
        _core_limits("v2.safetensors", 3)
    assert isinstance(exc_info.value.__cause__, ValueError)

    # TimeoutExpired reports the timeout duration independently of unrelated partial bytes stderr.
    with pytest.raises(
        RuntimeError,
        match="unsupported payload core.*timed out after 60s: reading payload header...",
    ) as exc_info:
        _core_limits("v2.safetensors", 6)
    assert "b'" not in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, ValueError)

    # Malformed UTF-8/JSON, root, deployment type, missing/non-int fields, and count/TP mismatches raise ValueError.
    with pytest.raises(ValueError, match="malformed flare inspect output.*tensor_parallel=17"):
        _core_limits("v2.safetensors", 17)
    with pytest.raises(ValueError, match="malformed flare inspect output.*tensor_parallel=18"):
        _core_limits("v2.safetensors", 18)
    with pytest.raises(ValueError, match="expected JSON object, got NoneType"):
        _core_limits("v2.safetensors", 10)
    with pytest.raises(ValueError, match="missing deployments list"):
        _core_limits("v2.safetensors", 7)
    with pytest.raises(ValueError, match="expected deployment object, got int"):
        _core_limits("v2.safetensors", 15)
    with pytest.raises(ValueError, match="missing deployment field 'max_active'"):
        _core_limits("v2.safetensors", 11)
    with pytest.raises(ValueError, match="expected positive integer for 'max_active', got None"):
        _core_limits("v2.safetensors", 12)
    with pytest.raises(ValueError, match="expected positive integer for 'tensor_parallel', got 13.5"):
        _core_limits("v2.safetensors", 13)
    with pytest.raises(ValueError, match="expected positive integer for 'max_active', got True"):
        _core_limits("v2.safetensors", 14)
    with pytest.raises(ValueError, match="expected positive integer for 'max_sequence_tokens', got 0"):
        _core_limits("v2.safetensors", 19)
    with pytest.raises(ValueError, match="expected 1 deployment for tensor_parallel=8.*got 0"):
        _core_limits("v2.safetensors", 8)
    with pytest.raises(ValueError, match="expected deployment with tensor_parallel=9.*got tensor_parallel=4"):
        _core_limits("v2.safetensors", 9)
    with pytest.raises(ValueError, match="expected 1 deployment for tensor_parallel=16.*got 2"):
        _core_limits("v2.safetensors", 16)

    # Missing flare binary (OSError) also preserves read_index as __cause__.
    def missing_binary(*_args, **_kwargs):
        raise FileNotFoundError("flare binary missing")

    monkeypatch.setattr("tests.server.test_cache_memory.subprocess.check_output", missing_binary)
    with pytest.raises(RuntimeError, match="unsupported payload core.*flare binary missing") as exc_info:
        _core_limits("corrupt.safetensors", 1)
    assert isinstance(exc_info.value.__cause__, ValueError)


def test_server_drafts_none_and_memory_limit_env(tmp_path, monkeypatch):
    """Verify server() omits --mtp-draft-tokens when drafts=None and forwards FLARE_TEST_MEMORY_LIMIT."""
    launched = []

    class FakeProcess:
        def __init__(self, args, **_kwargs):
            launched.append(list(args))
            self.returncode = None

        def poll(self):
            return self.returncode

        def send_signal(self, _sig):
            self.returncode = 0

        def wait(self, timeout=None):
            del timeout
            self.returncode = 0
            return 0

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("FLARE_OFFLOAD_TEST_CORE", "/fake/model.safetensors")
    monkeypatch.setenv("FLARE_TEST_MEMORY_LIMIT", "36G")
    monkeypatch.delenv("FLARE_TEST_PUBLISHER_KEYS", raising=False)
    monkeypatch.delenv("FLARE_TEST_TRUST_STORE", raising=False)
    monkeypatch.setattr("tests.server.test_prefix_cache_offload.subprocess.Popen", FakeProcess)
    monkeypatch.setattr("tests.server.test_prefix_cache_offload.Service.get", lambda self, path: "ok")

    with server(tmp_path, "default-drafts", drafts=None, flags=("--max-concurrency", "8")):
        pass
    assert "--mtp-draft-tokens" not in launched[-1]
    assert launched[-1][-2:] == ["--memory-limit", "36G"]

    monkeypatch.delenv("FLARE_TEST_MEMORY_LIMIT", raising=False)
    with server(tmp_path, "explicit-drafts", drafts=5, flags=("--max-concurrency", "4")):
        pass
    idx = launched[-1].index("--mtp-draft-tokens")
    assert launched[-1][idx + 1] == "5"
    assert "--memory-limit" not in launched[-1]


def test_post_chat_completion_thinking_fallback(monkeypatch):
    """Verify conflicting thinking settings trigger one retry without chat_template_kwargs."""
    import io

    sent_bodies = []

    class FakeResponse:
        def __init__(self, payload):
            self._payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(self._payload).encode()

    def fake_urlopen(request, timeout=None):
        del timeout
        body = json.loads(request.data.decode())
        sent_bodies.append(body)
        if "chat_template_kwargs" in body:
            raise urllib.error.HTTPError(
                request.full_url,
                400,
                "Bad Request",
                {},
                io.BytesIO(
                    b'{"error":{"message":"Conflicting thinking settings: '
                    b'enable_thinking=false with reasoning_effort=low."}}'
                ),
            )
        return FakeResponse({"choices": [{"message": {"content": "42"}, "finish_reason": "stop"}]})

    monkeypatch.setattr("tests.server.test_cache_memory.urllib.request.urlopen", fake_urlopen)
    state = {"include_reasoning_effort": True}
    result = _post_chat_completion(
        "http://127.0.0.1:8000",
        "qwen4",
        [{"role": "user", "content": "hi"}],
        maximum=64,
        resident_prompts=False,
        ignore_eos=False,
        thinking_state=state,
    )
    assert result["choices"][0]["message"]["content"] == "42"
    assert state["include_reasoning_effort"] is False
    assert len(sent_bodies) == 2
    assert sent_bodies[0]["chat_template_kwargs"] == {"reasoning_effort": "low"}
    assert "chat_template_kwargs" not in sent_bodies[1]
    assert sent_bodies[1]["enable_thinking"] is False

    # Subsequent calls reuse the settled state without triggering another 400.
    _post_chat_completion(
        "http://127.0.0.1:8000",
        "qwen4",
        [{"role": "user", "content": "hi again"}],
        maximum=64,
        resident_prompts=True,
        ignore_eos=True,
        thinking_state=state,
    )
    assert len(sent_bodies) == 3
    assert "chat_template_kwargs" not in sent_bodies[2]
    assert sent_bodies[2]["top_k"] == 1
    assert sent_bodies[2]["ignore_eos"] is True

    # Unrelated HTTP 400 errors surface immediately instead of retrying.
    def unrelated_400(request, timeout=None):
        del timeout
        raise urllib.error.HTTPError(
            request.full_url,
            400,
            "Bad Request",
            {},
            io.BytesIO(b'{"error":{"message":"invalid parameter value"}}'),
        )

    monkeypatch.setattr("tests.server.test_cache_memory.urllib.request.urlopen", unrelated_400)
    with pytest.raises(RuntimeError, match="invalid parameter value") as exc_info:
        _post_chat_completion(
            "http://127.0.0.1:8000",
            "qwen4",
            [{"role": "user", "content": "bad"}],
            maximum=64,
            resident_prompts=False,
            ignore_eos=False,
            thinking_state={"include_reasoning_effort": True},
        )
    assert isinstance(exc_info.value.__cause__, urllib.error.HTTPError)

