# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Discrete-event simulator coupling PrefixCache eviction and HostStore D2H/H2D."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

from .cache import CheckpointNode, EvictionPolicy, PrefixCache, RetentionRole
from .workloads import RequestSpec, Scenario, generate_requests


@dataclass
class HostEntry:
    key: tuple[int, int]
    consumed_tokens: int
    total_bytes: int


@dataclass
class InflightCopyout:
    node_id: int
    key: tuple[int, int]
    consumed_tokens: int
    tail_pages: int
    total_bytes: int
    finish_s: float


@dataclass
class SimulationResult:
    scenario: str
    policy: str
    total_requests: int
    total_recompute_s: float
    total_restore_s: float
    vram_hit_token_frac: float
    effective_hit_token_frac: float
    all_p95_ttft_ms: float
    target_p50_ttft_ms: float
    target_p95_ttft_ms: float
    target_full_prefill_misses: int
    target_turns_after_0: int
    abandoned_copyouts: int
    leaf_evictions: int
    compactions: int


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return s[idx]


def run_simulation(scenario: Scenario, policy: EvictionPolicy, seed: int = 1) -> SimulationResult:
    reqs = generate_requests(scenario, seed)
    geom = scenario.geometry
    offload = scenario.offload
    cache = PrefixCache(geom, policy)

    # Host RAM LRU store: key -> HostEntry.
    host_ram: OrderedDict[tuple[int, int], HostEntry] = OrderedDict()
    host_bytes_used = 0

    # Serialized D2H offload pipe + deferred unpinned copy-out queue.
    inflight: list[InflightCopyout] = []
    deferred_copyouts: list[int] = []
    d2h_free_at_s = 0.0
    max_copyout_pinned_pages = max(
        1, int(geom.vram_pages * offload.max_pinned_copyout_fraction)
    )

    abandoned_copyouts = 0
    total_recompute_ns = 0
    total_restore_ns = 0
    total_prompt_tokens = 0
    vram_reused_tokens = 0
    effective_reused_tokens = 0
    all_ttft_ms: list[float] = []
    target_ttft_ms: list[float] = []
    target_full_prefill_misses = 0
    target_turns_after_0 = 0

    def pinned_copyout_pages() -> int:
        return sum(c.tail_pages for c in inflight)

    def host_insert(entry: HostEntry) -> None:
        nonlocal host_bytes_used
        if entry.key in host_ram:
            host_ram.move_to_end(entry.key)
            return
        while host_ram and host_bytes_used + entry.total_bytes > offload.ram_bytes:
            _, oldest = host_ram.popitem(last=False)
            host_bytes_used -= oldest.total_bytes
        if entry.total_bytes <= offload.ram_bytes:
            host_ram[entry.key] = entry
            host_bytes_used += entry.total_bytes

    def host_lookup(session_id: int, prompt_tokens: int, vram_tokens: int) -> Optional[HostEntry]:
        if not offload.enabled:
            return None
        best: Optional[HostEntry] = None
        for entry in host_ram.values():
            if (
                entry.key[0] == session_id
                and vram_tokens < entry.consumed_tokens <= prompt_tokens
            ):
                if best is None or entry.consumed_tokens > best.consumed_tokens:
                    best = entry
        if best is not None:
            host_ram.move_to_end(best.key)
        return best

    def advance_copyouts(now_s: float) -> None:
        nonlocal abandoned_copyouts, d2h_free_at_s
        if not offload.enabled:
            return
        still_inflight: list[InflightCopyout] = []
        for item in inflight:
            if item.finish_s <= now_s:
                if item.node_id in cache.nodes:
                    cache.unpin(item.node_id)
                    restore_ns = offload.restore_ns(item.total_bytes)
                    cache.mark_host_resident(item.node_id, restore_ns)
                host_insert(
                    HostEntry(
                        key=item.key,
                        consumed_tokens=item.consumed_tokens,
                        total_bytes=item.total_bytes,
                    )
                )
            else:
                still_inflight.append(item)
        inflight[:] = still_inflight

        # Retry deferred copy-outs that are still resident in VRAM.
        remaining_deferred: list[int] = []
        for nid in deferred_copyouts:
            node = cache.nodes.get(nid)
            if node is None:
                abandoned_copyouts += 1
                continue
            if node.key in host_ram:
                continue
            if pinned_copyout_pages() + node.tail_pages <= max_copyout_pinned_pages:
                _enqueue_copyout(node, now_s)
            else:
                remaining_deferred.append(nid)
        deferred_copyouts[:] = remaining_deferred

    def _enqueue_copyout(node: CheckpointNode, now_s: float) -> None:
        nonlocal d2h_free_at_s
        chain_pages = cache.total_chain_pages(node.id)
        total_bytes = geom.checkpoint_bytes(chain_pages)
        copy_bytes = geom.checkpoint_bytes(node.tail_pages)
        start_s = max(now_s, d2h_free_at_s)
        finish_s = start_s + offload.copyout_s(copy_bytes)
        d2h_free_at_s = finish_s
        cache.pin(node.id)
        inflight.append(
            InflightCopyout(
                node_id=node.id,
                key=node.key,
                consumed_tokens=node.consumed_tokens,
                tail_pages=node.tail_pages,
                total_bytes=total_bytes,
                finish_s=finish_s,
            )
        )

    def offer_copyout(node: CheckpointNode, now_s: float) -> None:
        if not offload.enabled or node.key in host_ram:
            return
        if any(c.node_id == node.id for c in inflight):
            return
        if offload.fresh_first_copyout:
            if pinned_copyout_pages() + node.tail_pages <= max_copyout_pinned_pages:
                _enqueue_copyout(node, now_s)
            elif node.id not in deferred_copyouts:
                deferred_copyouts.append(node.id)
        else:
            if node.id not in deferred_copyouts:
                deferred_copyouts.append(node.id)
            advance_copyouts(now_s)

    for req in reqs:
        now_s = req.arrival_s
        advance_copyouts(now_s)
        epoch = cache.new_use_epoch()

        vram_hit = cache.lookup(req.session_id, req.prompt_tokens)
        vram_tokens = vram_hit.consumed_tokens if vram_hit is not None else 0
        host_hit = host_lookup(req.session_id, req.prompt_tokens, vram_tokens)

        restore_ns = 0
        parent_id: Optional[int] = vram_hit.id if vram_hit is not None else None
        effective_tokens = vram_tokens

        if host_hit is not None:
            missing_pages = geom.pages_for_tokens(vram_tokens, host_hit.consumed_tokens)
            restore_bytes = geom.checkpoint_bytes(missing_pages)
            cand_restore_ns = offload.restore_ns(restore_bytes)
            saved_prefill_ns = geom.prefill_ns(vram_tokens, host_hit.consumed_tokens)
            if cand_restore_ns * 2 < saved_prefill_ns:
                # Evict to make room for host restore.
                cache.evict_until(
                    missing_pages + geom.snapshot_backing_pages,
                    1,
                )
                restored = cache.publish(
                    session_id=req.session_id,
                    parent_id=parent_id,
                    consumed_tokens=host_hit.consumed_tokens,
                    role=RetentionRole.ANCHOR,
                    use_epoch=epoch,
                    host_restore_ns=cand_restore_ns,
                )
                cache.touch_hit(restored.id, epoch)
                parent_id = restored.id
                effective_tokens = host_hit.consumed_tokens
                restore_ns = cand_restore_ns
        elif vram_hit is not None:
            cache.touch_hit(vram_hit.id, epoch)

        recompute_ns = geom.prefill_ns(effective_tokens, req.prompt_tokens)
        total_recompute_ns += recompute_ns
        total_restore_ns += restore_ns
        total_prompt_tokens += req.prompt_tokens
        vram_reused_tokens += vram_tokens
        effective_reused_tokens += effective_tokens

        ttft_ms = (recompute_ns + restore_ns) / 1e6
        all_ttft_ms.append(ttft_ms)
        if req.session_class == scenario.target_class:
            target_ttft_ms.append(ttft_ms)
            if req.turn_index > 0:
                target_turns_after_0 += 1
                if effective_tokens == 0:
                    target_full_prefill_misses += 1

        # Pin reused prefix during execution.
        if parent_id is not None and parent_id in cache.nodes:
            cache.pin(parent_id)

        # Allocate pages for prompt suffix + output and publish Anchor (prompt end)
        # and Endpoint (terminal), matching Helios multi-turn capture behavior.
        prompt_suffix_pages = geom.pages_for_tokens(effective_tokens, req.prompt_tokens)
        cache.evict_until(prompt_suffix_pages + geom.snapshot_backing_pages, 1)
        anchor_node = cache.publish(
            session_id=req.session_id,
            parent_id=parent_id,
            consumed_tokens=req.prompt_tokens,
            role=RetentionRole.ANCHOR,
            use_epoch=epoch,
        )
        offer_copyout(anchor_node, now_s)

        terminal_tokens = req.prompt_tokens + req.output_tokens
        output_pages = geom.pages_for_tokens(req.prompt_tokens, terminal_tokens)
        if output_pages > 0 or terminal_tokens > req.prompt_tokens:
            cache.evict_until(output_pages + geom.snapshot_backing_pages, 1)
            term_node = cache.publish(
                session_id=req.session_id,
                parent_id=anchor_node.id,
                consumed_tokens=terminal_tokens,
                role=RetentionRole.ENDPOINT,
                use_epoch=epoch,
            )
            offer_copyout(term_node, now_s)

        if parent_id is not None and parent_id in cache.nodes:
            cache.unpin(parent_id)

    return SimulationResult(
        scenario=scenario.name,
        policy=policy.value,
        total_requests=len(reqs),
        total_recompute_s=total_recompute_ns / 1e9,
        total_restore_s=total_restore_ns / 1e9,
        vram_hit_token_frac=(vram_reused_tokens / max(1, total_prompt_tokens)),
        effective_hit_token_frac=(effective_reused_tokens / max(1, total_prompt_tokens)),
        all_p95_ttft_ms=_percentile(all_ttft_ms, 95.0),
        target_p50_ttft_ms=_percentile(target_ttft_ms, 50.0),
        target_p95_ttft_ms=_percentile(target_ttft_ms, 95.0),
        target_full_prefill_misses=target_full_prefill_misses,
        target_turns_after_0=target_turns_after_0,
        abandoned_copyouts=abandoned_copyouts,
        leaf_evictions=cache.leaf_evictions,
        compactions=cache.compactions,
    )
