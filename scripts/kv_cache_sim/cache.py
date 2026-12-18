# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prefix-tree GPU KV cache with pluggable eviction policies."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from .model import ModelGeometry


class RetentionRole(Enum):
    ENDPOINT = 0
    MESSAGE = 1
    ANCHOR = 2


class EvictionPolicy(Enum):
    V073_LRU = "v073_lru"
    TWO_TIER_CLOCK_OFFLOAD = "two_tier_clock_offload"
    GDSF_CLOCK_F2_OFFLOAD = "gdsf_clock_f2_offload"
    GDSF_CLOCK_F4_OFFLOAD = "gdsf_clock_f4_offload"
    GDSF_CLOCK_F8_OFFLOAD = "gdsf_clock_f8_offload"
    GDSF_CLOCK_HITS_OFFLOAD = "gdsf_clock_hits_offload"
    GDSF_FLAT_OFFLOAD = "gdsf_flat_offload"


@dataclass
class CheckpointNode:
    id: int
    key: tuple[int, int]  # (session_id, consumed_tokens)
    parent: Optional[int]
    consumed_tokens: int
    tail_pages: int
    snapshot_backing_pages: int
    role: RetentionRole
    accessed: int
    accessed_at_evicted_pages: int
    prefill_ns: int
    reused: bool = False
    reuse_hits: int = 0
    reused_at_evicted_pages: int = 0
    reused_at_evicted_nodes: int = 0
    host_restore_ns: Optional[int] = None
    # GDSF inflation-clock priority (used by GDSF_CLOCK_OFFLOAD).
    clock_base_l: float = 0.0
    children: list[int] = field(default_factory=list)
    direct_pins: int = 0
    pins: int = 0

    @property
    def child_count(self) -> int:
        return len(self.children)

    @property
    def only_child(self) -> Optional[int]:
        return self.children[0] if len(self.children) == 1 else None


class PrefixCache:
    """Faithful model of Helios's PrefixCheckpointCache."""

    def __init__(self, geometry: ModelGeometry, policy: EvictionPolicy) -> None:
        self.geometry = geometry
        self.policy = policy
        self.nodes: dict[int, CheckpointNode] = {}
        self.by_key: dict[tuple[int, int], int] = {}
        self.next_id = 1
        self.clock = 0
        self.ready_tail_pages = 0
        self.ready_snapshot_pages = 0
        self.evicted_pages = 0
        self.evicted_checkpoints = 0
        self.inflation_l = 0.0
        # Counters for analysis.
        self.leaf_evictions = 0
        self.compactions = 0
        self.evicted_unoffloaded_leaves = 0
        self.evicted_offloaded_leaves = 0

    @property
    def used_pages(self) -> int:
        return self.ready_tail_pages + self.ready_snapshot_pages

    @property
    def free_pages(self) -> int:
        return max(0, self.geometry.vram_pages - self.used_pages)

    @property
    def used_snapshots(self) -> int:
        return len(self.nodes)

    @property
    def free_snapshots(self) -> int:
        return max(0, self.geometry.snapshot_capacity - self.used_snapshots)

    def new_use_epoch(self) -> int:
        self.clock += 1
        return self.clock

    def _uses_hard_tier(self) -> bool:
        return self.policy in (
            EvictionPolicy.V073_LRU,
            EvictionPolicy.TWO_TIER_CLOCK_OFFLOAD,
        )

    def _uses_offload_price(self) -> bool:
        return self.policy != EvictionPolicy.V073_LRU

    def _uses_clock(self) -> bool:
        return self.policy in (
            EvictionPolicy.TWO_TIER_CLOCK_OFFLOAD,
            EvictionPolicy.GDSF_CLOCK_F2_OFFLOAD,
            EvictionPolicy.GDSF_CLOCK_F4_OFFLOAD,
            EvictionPolicy.GDSF_CLOCK_F8_OFFLOAD,
            EvictionPolicy.GDSF_CLOCK_HITS_OFFLOAD,
        )

    def lookup(self, session_id: int, prompt_tokens: int) -> Optional[CheckpointNode]:
        """Longest exact-prefix match in VRAM for this session."""
        best: Optional[CheckpointNode] = None
        for node in self.nodes.values():
            if node.key[0] == session_id and node.consumed_tokens <= prompt_tokens:
                if best is None or node.consumed_tokens > best.consumed_tokens:
                    best = node
        return best

    def chain(self, node_id: int) -> list[int]:
        out: list[int] = []
        cur: Optional[int] = node_id
        while cur is not None:
            out.append(cur)
            cur = self.nodes[cur].parent
        return out

    def total_chain_pages(self, node_id: int) -> int:
        return sum(self.nodes[nid].tail_pages for nid in self.chain(node_id))

    def pin(self, node_id: int) -> None:
        node = self.nodes[node_id]
        node.direct_pins += 1
        for anc in self.chain(node_id):
            self.nodes[anc].pins += 1

    def unpin(self, node_id: int) -> None:
        node = self.nodes[node_id]
        assert node.direct_pins > 0
        node.direct_pins -= 1
        for anc in self.chain(node_id):
            self.nodes[anc].pins -= 1

    def touch(self, node_id: int, use_epoch: int) -> None:
        node = self.nodes[node_id]
        node.accessed = max(node.accessed, use_epoch)
        node.accessed_at_evicted_pages = self.evicted_pages
        node.clock_base_l = self.inflation_l

    def touch_hit(self, node_id: int, use_epoch: int) -> None:
        self.touch(node_id, use_epoch)
        node = self.nodes[node_id]
        node.reused = True
        node.reuse_hits += 1
        node.reused_at_evicted_pages = self.evicted_pages
        node.reused_at_evicted_nodes = self.evicted_checkpoints

    def mark_host_resident(self, node_id: int, restore_ns: int) -> None:
        node = self.nodes.get(node_id)
        if node is not None:
            node.host_restore_ns = restore_ns

    def publish(
        self,
        session_id: int,
        parent_id: Optional[int],
        consumed_tokens: int,
        role: RetentionRole,
        use_epoch: int,
        host_restore_ns: Optional[int] = None,
    ) -> CheckpointNode:
        key = (session_id, consumed_tokens)
        if key in self.by_key:
            existing = self.nodes[self.by_key[key]]
            if role.value > existing.role.value:
                existing.role = role
            if host_restore_ns is not None:
                existing.host_restore_ns = host_restore_ns
            self.touch_hit(existing.id, use_epoch)
            return existing

        parent_tokens = 0
        inherited_reuse = False
        if parent_id is not None and parent_id in self.nodes:
            parent = self.nodes[parent_id]
            parent_tokens = parent.consumed_tokens
            tail_tokens = consumed_tokens - parent_tokens
            if parent.reused and parent_tokens * 2 >= tail_tokens:
                inherited_reuse = True
        else:
            parent_id = None

        tail_pages = self.geometry.pages_for_tokens(parent_tokens, consumed_tokens)
        prefill_ns = self.geometry.prefill_ns(parent_tokens, consumed_tokens)
        nid = self.next_id
        self.next_id += 1
        node = CheckpointNode(
            id=nid,
            key=key,
            parent=parent_id,
            consumed_tokens=consumed_tokens,
            tail_pages=tail_pages,
            snapshot_backing_pages=self.geometry.snapshot_backing_pages,
            role=role,
            accessed=use_epoch,
            accessed_at_evicted_pages=self.evicted_pages,
            prefill_ns=prefill_ns,
            reused=inherited_reuse,
            reuse_hits=1 if inherited_reuse else 0,
            reused_at_evicted_pages=self.evicted_pages,
            reused_at_evicted_nodes=self.evicted_checkpoints,
            host_restore_ns=host_restore_ns,
            clock_base_l=self.inflation_l,
        )
        self.nodes[nid] = node
        self.by_key[key] = nid
        if parent_id is not None:
            self.nodes[parent_id].children.append(nid)
        self.ready_tail_pages += tail_pages
        self.ready_snapshot_pages += node.snapshot_backing_pages
        return node

    def is_role_preserving(self, node: CheckpointNode) -> bool:
        if node.child_count != 1:
            return False
        if node.role == RetentionRole.ENDPOINT:
            return True
        child = self.nodes[node.only_child]
        return child.role.value >= node.role.value

    def _eviction_candidates(self) -> list[CheckpointNode]:
        return [
            n
            for n in self.nodes.values()
            if (n.pins == 0 and n.child_count == 0)
            or (n.direct_pins == 0 and n.child_count == 1)
        ]

    def _miss_cost_ns(self, node: CheckpointNode) -> int:
        if self.is_role_preserving(node):
            return 0
        cost = node.prefill_ns
        if self._uses_offload_price() and node.host_restore_ns is not None:
            cost = min(cost, node.host_restore_ns)
        return cost

    def _freed_pages(self, node: CheckpointNode) -> int:
        if node.child_count == 0:
            return max(1, node.tail_pages + node.snapshot_backing_pages)
        return max(1, node.snapshot_backing_pages)

    def _reuse_multiplier(self, node: CheckpointNode) -> int:
        if self.policy == EvictionPolicy.GDSF_CLOCK_F2_OFFLOAD:
            return 2 if node.reused else 1
        if self.policy == EvictionPolicy.GDSF_CLOCK_F4_OFFLOAD:
            return 4 if node.reused else 1
        if self.policy == EvictionPolicy.GDSF_CLOCK_F8_OFFLOAD:
            return 8 if node.reused else 1
        if self.policy == EvictionPolicy.GDSF_CLOCK_HITS_OFFLOAD:
            return min(1 + 2 * node.reuse_hits, 8)
        if self.policy == EvictionPolicy.GDSF_FLAT_OFFLOAD:
            return 2 if node.reused else 1
        return 1

    def _page_horizon(self) -> int:
        return max(1, self.ready_tail_pages + self.ready_snapshot_pages)

    def _value_score(self, node: CheckpointNode) -> float:
        miss = self._miss_cost_ns(node)
        if miss == 0:
            return 0.0
        freed = self._freed_pages(node)
        mult = self._reuse_multiplier(node)
        if self._uses_clock():
            return node.clock_base_l + (mult * miss) / freed
        horizon = self._page_horizon()
        elapsed = max(0, self.evicted_pages - node.accessed_at_evicted_pages)
        return (mult * miss * horizon) / (float(freed) * (horizon + elapsed))

    def _victim_sort_key(
        self, node: CheckpointNode, need_pages: bool
    ) -> tuple:
        can_free_page = (node.child_count == 0 and node.tail_pages > 0) or (
            node.snapshot_backing_pages > 0
        )
        page_prio = not can_free_page if need_pages else False

        if self.policy == EvictionPolicy.V073_LRU:
            return (
                page_prio,
                node.reused,
                node.accessed,
                not self.is_role_preserving(node) if need_pages else False,
                node.role.value,
                node.consumed_tokens,
                node.id,
            )

        if self._uses_hard_tier():
            return (
                page_prio,
                node.reused,
                self._value_score(node),
                node.accessed,
                node.role.value,
                node.consumed_tokens,
                node.id,
            )

        return (
            page_prio,
            self._value_score(node),
            node.accessed,
            node.role.value,
            node.consumed_tokens,
            node.id,
        )

    def _demote_expired_reused(self, page_horizon: int, node_horizon: int) -> None:
        if not self._uses_hard_tier():
            return
        snapshot_horizon = node_horizon * 2
        for node in self.nodes.values():
            if not node.reused:
                continue
            page_turnover = self.evicted_pages - node.reused_at_evicted_pages
            node_turnover = self.evicted_checkpoints - node.reused_at_evicted_nodes
            if (page_turnover >= page_horizon and node_turnover >= node_horizon) or (
                node_turnover >= snapshot_horizon
            ):
                node.reused = False

    def evict_one(self, need_pages: bool) -> Optional[CheckpointNode]:
        candidates = self._eviction_candidates()
        if not candidates:
            return None
        victim = min(candidates, key=lambda n: self._victim_sort_key(n, need_pages))
        return self._retire(victim.id)

    def evict_until(self, need_free_pages: int, need_free_snapshots: int) -> list[CheckpointNode]:
        evicted: list[CheckpointNode] = []
        while self.free_pages < need_free_pages or self.free_snapshots < need_free_snapshots:
            need_pages = self.free_pages < need_free_pages
            victim = self.evict_one(need_pages)
            if victim is None:
                break
            evicted.append(victim)
        return evicted

    def _retire(self, nid: int) -> CheckpointNode:
        if self.policy == EvictionPolicy.V073_LRU:
            page_horizon = max(1, self.ready_tail_pages)
        else:
            page_horizon = self._page_horizon()
        node_horizon = max(1, len(self.nodes))

        node = self.nodes[nid]
        is_leaf = node.child_count == 0
        role_preserving = self.is_role_preserving(node)
        score_before = self._value_score(node)

        del self.nodes[nid]
        del self.by_key[node.key]
        self.ready_tail_pages -= node.tail_pages
        self.ready_snapshot_pages -= node.snapshot_backing_pages

        if is_leaf:
            self.leaf_evictions += 1
            if node.host_restore_ns is not None:
                self.evicted_offloaded_leaves += 1
            else:
                self.evicted_unoffloaded_leaves += 1
            if node.parent is not None and node.parent in self.nodes:
                self.nodes[node.parent].children.remove(nid)
            if self.policy == EvictionPolicy.V073_LRU:
                self.evicted_pages += node.tail_pages
            else:
                self.evicted_pages += node.tail_pages + node.snapshot_backing_pages
            self.evicted_checkpoints += 1
            if self._uses_clock() and score_before > 0:
                self.inflation_l = max(self.inflation_l, score_before)
            self._demote_expired_reused(page_horizon, node_horizon)
        else:
            self.compactions += 1
            heir_id = node.only_child
            assert heir_id is not None
            heir = self.nodes[heir_id]
            heir.tail_pages += node.tail_pages
            heir.prefill_ns += node.prefill_ns
            heir.parent = node.parent
            self.ready_tail_pages += node.tail_pages
            if node.parent is not None and node.parent in self.nodes:
                p = self.nodes[node.parent]
                p.children = [heir_id if c == nid else c for c in p.children]
            if self.policy == EvictionPolicy.V073_LRU:
                self.evicted_checkpoints += 1
                self._demote_expired_reused(page_horizon, node_horizon)
            else:
                self.evicted_pages += node.snapshot_backing_pages
                if not role_preserving:
                    self.evicted_checkpoints += 1
                    self._demote_expired_reused(page_horizon, node_horizon)
        return node
