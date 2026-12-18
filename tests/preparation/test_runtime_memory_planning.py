# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Workspace lifetimes and memory-cost metadata preserve scheduler behavior."""

from types import SimpleNamespace

import pytest
import sympy
import torch
from torch._inductor import config, memory
from torch._inductor.codegen.common import WorkspaceArg, WorkspaceZeroMode
from torch._inductor.codegen.memory_planning import MemoryPlanner
from torch._inductor.dependencies import StarDep
from torch.utils._ordered_set import OrderedSet

from ignition.runtime_patches import memory_planning


@pytest.mark.parametrize("mode,expected", [
    (WorkspaceZeroMode.UNINITIALIZED, []),
    (WorkspaceZeroMode.ZERO_ON_CALL, []),
    (WorkspaceZeroMode.ZERO_PER_GRAPH, [1]),
])
def test_workspace_live_range_tracks_graph_wide_zeroing(mode, expected):
    node = WorkspaceArg(count=sympy.Integer(256), zero_mode=mode,
                        device=torch.device("cpu"), outer_name="workspace")
    updates = []
    group = SimpleNamespace(node=node, is_output=False, update_usage=updates.append)
    replacement = next(function for owner, name, function in memory_planning.replacements()
                       if owner is MemoryPlanner and name == "compute_live_ranges")
    planner = MemoryPlanner(wrapper=None, buffer_groups=[group])
    replacement(planner, [])
    assert updates == expected


class _Node:
    def __init__(self, index):
        self.name = f"node{index}"
        self.outputs = []
        self.unmet_dependencies = OrderedSet()

    def get_name(self):
        return self.name

    def get_outputs(self):
        return self.outputs

    def get_buffer_names(self):
        return OrderedSet(buffer.name for buffer in self.outputs)


class _Buffer:
    def __init__(self, name, allocated, freed, successors, ordering_successors=None):
        self.name = name
        self.mpi_buffer = memory.MemoryPlanningInfoForBuffer(
            size_alloc=allocated, size_free=freed, succ_nodes=OrderedSet(successors),
            succ_nodes_for_ordering=OrderedSet(
                successors if ordering_successors is None else ordering_successors))

    def get_name(self):
        return self.name


@pytest.mark.parametrize("count", [3, 6, 12])
@pytest.mark.parametrize("retained_outputs", [False, True])
def test_zero_cost_aliases_preserve_ordering_and_memory_estimates(count, retained_outputs):
    replacement = next(function for owner, name, function in memory_planning.replacements()
                       if owner is memory and name == "assign_memory_planning_info_for_scheduler_nodes")
    nodes = [_Node(index) for index in range(count)]
    for index, node in enumerate(nodes):
        node.outputs.extend(_Buffer(f"zero{index}_{alias}", 0, 0, nodes[index + 1:])
                            for alias in range(10))
    nodes[0].outputs.append(_Buffer("real", 64, 64, nodes[1:]))
    nodes[1].outputs.extend((_Buffer("multi_parent", 17, 0, nodes[2:]),
                            _Buffer("multi_child", 0, 17, nodes[2:])))
    nodes[0].outputs.append(_Buffer("order_only", 0, 0, [], nodes[1:]))
    buffers = {buffer.name: buffer for node in nodes for buffer in node.outputs}
    names = {node.name: node for node in nodes}
    inputs = {name: memory.FreeableInputBuffer(name, memory.MemoryPlanningInfoForBuffer(
        size_free=size, succ_nodes=OrderedSet(successors),
        succ_nodes_for_ordering=OrderedSet(successors)))
        for name, size, successors in (("input_real", 24, nodes[:2]), ("input_zero", 0, nodes))}
    for node in nodes:
        for buffer in node.outputs:
            for successor in buffer.mpi_buffer.succ_nodes_for_ordering:
                successor.unmet_dependencies.add(StarDep(buffer.name))
    outputs = OrderedSet(["real", "zero0_0"] if retained_outputs else [])

    def measurements():
        orders = {}
        for method in (memory.topological_sort_lpmf, memory.topological_sort_bfs,
                       memory.topological_sort_dfs):
            order = (method(nodes, inputs, buffers, outputs)
                     if method is memory.topological_sort_lpmf else method(nodes))
            orders[method.__name__] = tuple(node.name for node in order)
        region_peak = memory.estimate_region_peak_memory(nodes, region_start=0, region_end=count - 1,
            step_of=nodes.index, graph_outputs=outputs, cur_memory=24)
        edges = tuple((node.name, tuple(pred.name for pred in node.mpi_node.pred_nodes),
                       tuple(succ.name for succ in node.mpi_node.succ_nodes)) for node in nodes)
        return orders, region_peak, memory.estimate_peak_memory(nodes, inputs, outputs), edges

    def predecessors():
        return tuple(tuple(buffer.name for buffer in node.mpi_node.pred_buffers) for node in nodes)

    # Debug export retains every predecessor even when another test has installed the patch.
    with config.patch(reorder_for_peak_memory_debug=True):
        memory.assign_memory_planning_info_for_scheduler_nodes(nodes, names, buffers, inputs)
    baseline, baseline_predecessors = measurements(), predecessors()
    with config.patch(reorder_for_peak_memory_debug=False):
        replacement(nodes, names, buffers, inputs)
    assert measurements() == baseline
    assert all(buffer.mpi_buffer.size_alloc != 0 or buffer.mpi_buffer.size_free != 0
               for node in nodes for buffer in node.mpi_node.pred_buffers)
    for node in nodes[2:]:
        assert buffers["multi_parent"] in node.mpi_node.pred_buffers
        assert buffers["multi_child"] in node.mpi_node.pred_buffers
    assert inputs["input_real"] in nodes[0].mpi_node.pred_buffers
    assert sum(map(len, predecessors())) < sum(map(len, baseline_predecessors))
    with config.patch(reorder_for_peak_memory_debug=True):
        replacement(nodes, names, buffers, inputs)
    assert predecessors() == baseline_predecessors
    assert measurements() == baseline


def _fake_block(nbytes, begin, end, *, earliest=None):
    return SimpleNamespace(
        symbolic_size=sympy.Integer(nbytes) if isinstance(nbytes, int) else nbytes,
        live_range=SimpleNamespace(begin=begin, end=end),
        get_earliest_available=lambda: earliest,
    )


def _assert_zero_aliasing(assignments, total, align_bytes=256):
    placed = []
    for blk, off in assignments:
        sz = int(blk.symbolic_size)
        if sz == 0:
            assert off == 0
            continue
        assert off >= 0 and off % align_bytes == 0
        assert off + sz <= total
        placed.append((blk.live_range.begin, blk.live_range.end, off, off + sz))
    for i in range(len(placed)):
        b1, e1, o1, oe1 = placed[i]
        for j in range(i + 1, len(placed)):
            b2, e2, o2, oe2 = placed[j]
            assert not ((b1 < e2 and b2 < e1) and (o1 < oe2 and o2 < oe1)), (
                f"overlap: [{b1},{e1})@[{o1},{oe1}) vs [{b2},{e2})@[{o2},{oe2})"
            )


def test_flat_pool_compaction_beats_greedy_on_long_lived_and_staircase_intervals():
    # Synthetic staircase + full-graph long-lived buffers modeled after large prefill pools:
    # Greedy places large transient blocks first in a staircase, then stacks the long-lived
    # buffers on top; strip-packing + Balas-Taillard compaction eliminates the fragmentation gap.
    blocks = [
        # Long-lived full-span buffers (span = 100 >= 20% of 100)
        _fake_block(4096, 0, 100),
        _fake_block(4096, 0, 100),
        _fake_block(2048, 0, 100),
        # Overlapping staircase around t in [10, 40)
        _fake_block(32768, 10, 22),
        _fake_block(24576, 15, 28),
        _fake_block(24576, 22, 35),
        _fake_block(32768, 28, 40),
        _fake_block(16384, 10, 35),
        _fake_block(16384, 15, 40),
        # Second staircase around t in [50, 80)
        _fake_block(32768, 50, 62),
        _fake_block(24576, 55, 68),
        _fake_block(24576, 62, 75),
        _fake_block(32768, 68, 80),
        _fake_block(16384, 50, 75),
        _fake_block(16384, 55, 80),
        # Small temporaries including zero-size block
        _fake_block(1024, 18, 25),
        _fake_block(0, 0, 50),
    ]
    greedy_total, greedy_assign = memory_planning._pack_flat_pool(blocks, compact=False)
    compact_total, compact_assign = memory_planning._pack_flat_pool(
        blocks, compact=True, compact_min_bytes=0,
    )
    assert len(greedy_assign) == len(blocks)
    assert len(compact_assign) == len(blocks)
    _assert_zero_aliasing(compact_assign, compact_total)
    assert compact_total < greedy_total, f"expected compaction {compact_total} < greedy {greedy_total}"
    # Verify exact determinism on repeated calls.
    compact_total2, compact_assign2 = memory_planning._pack_flat_pool(
        blocks, compact=True, compact_min_bytes=0,
    )
    assert compact_total2 == compact_total
    assert [off for _, off in compact_assign2] == [off for _, off in compact_assign]
    # Zero-size block stays at offset 0.
    zero_offsets = [off for blk, off in compact_assign if int(blk.symbolic_size) == 0]
    assert zero_offsets == [0]


def test_flat_pool_handles_symbolic_deferred_and_degenerate_ranges():
    sym = sympy.Symbol("s0")
    assert memory_planning._pack_flat_pool([_fake_block(sym, 0, 10)]) is None
    assert memory_planning._pack_flat_pool([_fake_block(1024, 0, 10, earliest=5)]) is None
    assert memory_planning._pack_flat_pool([_fake_block(-256, 0, 10)]) is None
    assert memory_planning._pack_flat_pool([]) == (0, [])
    # Degenerate point/inverted/non-finite live ranges fall back cleanly without KeyError.
    assert memory_planning._pack_flat_pool([
        _fake_block(1024, 5, 5),
        _fake_block(4096, 0, 10),
    ]) is None
    assert memory_planning._pack_flat_pool([_fake_block(1024, 10, 5)]) is None
    assert memory_planning._pack_flat_pool([
        _fake_block(1024, float("inf"), float("-inf")),
    ]) is None


def test_flat_pool_skips_conflict_graph_on_small_and_dense_pools(monkeypatch):
    def fail_conflict_graph(*args, **kwargs):
        raise AssertionError("_build_conflict_graph must not run on small or dense pools")

    monkeypatch.setattr(memory_planning, "_build_conflict_graph", fail_conflict_graph)
    # Small pool (< 64 MiB default compact_min_bytes): packs cleanly without conflict graph.
    small = [_fake_block(4096, 0, 10), _fake_block(2048, 5, 15), _fake_block(4096, 10, 20)]
    tot, asgn = memory_planning._pack_flat_pool(small)
    assert tot == 6144
    _assert_zero_aliasing(asgn, tot)

    # Dense pool (max_active > _MAX_CONFLICT_ACTIVE): packs cleanly without materializing adj.
    monkeypatch.setattr(memory_planning, "_MAX_CONFLICT_ACTIVE", 4)
    dense = [_fake_block(1 << 20, 0, 10) for _ in range(6)]
    tot, asgn = memory_planning._pack_flat_pool(dense, compact=True, compact_min_bytes=0)
    assert tot == 6 << 20
    _assert_zero_aliasing(asgn, tot)


def test_flat_allocate_groups_packs_combined_pool_unconditionally():
    from torch._inductor import config

    blocks = [
        _fake_block(4096, 0, 10),
        _fake_block(2048, 5, 15),
        _fake_block(4096, 10, 20),
    ]
    for blk in blocks:
        blk.device = "cuda:0"
        blk.allocated = False
        blk.mark_allocated = lambda b=blk: setattr(b, "allocated", True)

    class _Group:
        def __init__(self, allocation):
            self.allocation = None
            self._alloc = allocation

        def make_allocation(self):
            self.allocation = self._alloc

    class _Pools:
        def __init__(self):
            self.device_to_pools = {}
            self.finalized = False

        def finalize(self):
            self.finalized = True

    planner = SimpleNamespace(
        buffer_groups=[_Group(blk) for blk in blocks],
        pools=_Pools(),
    )
    fallback_calls = []
    # Use ConfigModule.patch instead of monkeypatch.setattr; monkeypatch calls
    # delattr on teardown, which sets ConfigModule._config["memory_pool"].hide = True.
    with config.patch(memory_pool="combined"):
        memory_planning._flat_allocate_groups(planner, lambda p: fallback_calls.append(p))
    assert not fallback_calls
    assert planner.pools.finalized
    assert all(blk.allocated for blk in blocks)
    pool = planner.pools.device_to_pools["cuda:0"][0]
    assert int(pool.root.get_symbolic_size()) == 6144

    # Non-combined pool config delegates to Inductor's original allocator.
    with config.patch(memory_pool="intermediates"):
        memory_planning._flat_allocate_groups(planner, lambda p: fallback_calls.append(p))
    assert fallback_calls == [planner]


def test_sub_20_percent_span_wall_stays_floor_pinned_through_stage1_and_stage2(monkeypatch):
    """Verify an 8.6%-span wall retains its winning Stage-0 pin threshold through Stage-1
    priority promotion and Stage-2 Balas-Taillard frozen_set."""
    b_wall = _fake_block(210 << 20, 100, 444)  # 344 / 4000 = 8.6% (< 20%)
    blocks = [
        _fake_block(9 << 20, 0, 4000),
        _fake_block(4 << 20, 0, 3995),
        b_wall,
        # Phase A [95, 115): forces unpinned wall mid-air to 1213 MiB under frac=0.20.
        _fake_block(600 << 20, 95, 115),
        _fake_block(600 << 20, 98, 114),
        # Phase B [150, 180): 850 + 200 + 180 (+13+210 = 1453 MiB peak); unpinned wall@1213
        # strands 180 MiB above it (+150 MiB hole -> 1603 MiB), so Stage 0 picks frac=0.05.
        _fake_block(850 << 20, 150, 180),
        _fake_block(200 << 20, 150, 180),
        _fake_block(180 << 20, 150, 180),
        # Phase C [250, 290): <1%-span greedy trap overlapping wall so Stage 0 (frac=0.05)
        # leaves a real gap (1523 > 1453 peak) that Stage 1 must solve without unpinning wall.
        _fake_block(330 << 20, 250, 265),
        _fake_block(330 << 20, 275, 290),
        _fake_block(290 << 20, 250, 280),
        _fake_block(290 << 20, 260, 290),
        _fake_block(270 << 20, 260, 275),
        _fake_block(120 << 20, 265, 280),
    ]
    nb = [int(b.symbolic_size) for b in blocks]
    beg = [b.live_range.begin for b in blocks]
    end = [b.live_range.end for b in blocks]
    peak, _ = memory_planning._live_peak_and_max_active(range(len(blocks)), nb, beg, end)

    ordered_blocks = sorted(
        blocks, key=lambda b: (-int(b.symbolic_size), -(b.live_range.end - b.live_range.begin), b.live_range.begin)
    )
    wall_sorted_idx = next(i for i, b in enumerate(ordered_blocks) if b is b_wall)

    stage_wall_offs = []
    orig_pack = memory_planning._greedy_pack_order

    def spy_pack(order, _nb, _nb_al, _adj):
        tot, offs = orig_pack(order, _nb, _nb_al, _adj)
        stage_wall_offs.append(offs[wall_sorted_idx])
        return tot, offs

    with monkeypatch.context() as mp:
        mp.setattr(memory_planning, "_greedy_pack_order", spy_pack)
        mp.setattr(memory_planning, "_balas_taillard_subdag", lambda *a, **k: (None, 1 << 60, 1))
        s1_tot, s1_asgn = memory_planning._pack_flat_pool(
            blocks, compact=True, compact_min_bytes=0,
        )
    _assert_zero_aliasing(s1_asgn, s1_tot)
    s1_offsets = {id(blk): off for blk, off in s1_asgn}
    assert s1_tot == peak, f"Stage 1 must reach exact peak={peak >> 20} MiB, got {s1_tot >> 20} MiB"
    assert s1_offsets[id(b_wall)] == (13 << 20), (
        f"8.6%-span wall must stay floor-pinned at 13 MiB, got {s1_offsets[id(b_wall)] >> 20} MiB"
    )
    # 10 Stage-0 policies ran before Stage 1 (baseline uses direct pack for n <= 64).
    stage1_offs = stage_wall_offs[10:]
    assert len(stage1_offs) >= 1, f"Stage 1 did not execute: total calls={len(stage_wall_offs)}"
    assert all(off == (13 << 20) for off in stage1_offs), (
        f"Stage 1 unpinned <20%-span wall: {[o >> 20 for o in stage1_offs]}"
    )

    bt_comps = []
    orig_bt = memory_planning._balas_taillard_subdag

    def spy_bt(comp, *args, **kwargs):
        bt_comps.append(list(comp))
        return orig_bt(comp, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(memory_planning, "_balas_taillard_subdag", spy_bt)
        full_tot, full_asgn = memory_planning._pack_flat_pool(
            blocks, compact=True, compact_min_bytes=0,
        )
    _assert_zero_aliasing(full_asgn, full_tot)
    full_offsets = {id(blk): off for blk, off in full_asgn}
    assert full_tot == peak
    assert full_offsets[id(b_wall)] == (13 << 20)

    # Exercise Stage 2 directly with deterministic stage1_max_iters=0 (no clock mocking).
    bt_comps.clear()
    with monkeypatch.context() as mp:
        mp.setattr(memory_planning, "_balas_taillard_subdag", spy_bt)
        g_tot, _ = memory_planning._pack_flat_pool(blocks, compact=False)
        s2_tot, s2_asgn = memory_planning._pack_flat_pool(
            blocks, compact=True, compact_min_bytes=0, stage1_max_iters=0,
        )
    _assert_zero_aliasing(s2_asgn, s2_tot)
    assert bt_comps, "Stage 2 Balas-Taillard should have executed"
    assert all(wall_sorted_idx not in comp for comp in bt_comps), (
        f"Stage 2 must keep 8.6%-span wall (idx={wall_sorted_idx}) in frozen_set, got comps={bt_comps}"
    )
    assert s2_tot < g_tot
    assert {id(blk): off for blk, off in s2_asgn}[id(b_wall)] == (13 << 20)
