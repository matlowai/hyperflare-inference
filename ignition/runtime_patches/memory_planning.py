# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preserve temporary lifetimes, flat 1D pool packing, and retain compiler pool sizes for capture."""

import random
import sympy

from . import _replace

# CUDA global-memory / tensor-core alignment requirement (256 B matches Inductor's alignment).
_ALIGN_BYTES = 256
# Below 64 MiB, greedy largest-first 1D packing is already within a few MiB of peak live bytes,
# so multi-stage compaction is reserved for large prefill/decode intermediate pools (>= 64 MiB).
_DEFAULT_COMPACT_MIN_BYTES = 64 << 20
# Upper bound on simultaneous live buffers before skipping O(N * |active|) adjacency construction
# and multi-stage compaction on pathologically dense graphs.
_MAX_CONFLICT_ACTIVE = 512
# Deterministic work budgets for Stage 1 (priority promotion) and Stage 2 (Balas-Taillard DAG
# compaction); fixed iteration caps keep compiled pool layouts reproducible across runs/hosts.
_STAGE1_MAX_ITERS = 80
_STAGE2_MAX_ROUNDS = 16
_STAGE2_MAX_ITERS_PER_COMP = 1200
_STAGE2_MAX_TOTAL_ITERS = 18_000


class _FlatAllocationRoot:
    """Flat 1D offset-packed root for an Inductor AllocationPool (zero guillotine fragmentation)."""

    def __init__(self, total_bytes: int, assignments: list):
        self._total_bytes = int(total_bytes)
        self._assignments = assignments
        self.allocations = ()
        self._live_ranges = None

    def get_symbolic_size(self):
        return sympy.Integer(self._total_bytes)

    def get_live_ranges(self):
        if self._live_ranges is None:
            from torch._inductor.codegen.memory_planning import LiveRange, LiveRanges

            ranges = [block.live_range for block, _ in self._assignments]
            self._live_ranges = LiveRanges(ranges if ranges else [LiveRange(0, 0)])
        return self._live_ranges

    def finalize(self, pool, offset):
        base = int(offset)
        for block, block_offset in self._assignments:
            block.finalize(pool, sympy.Integer(base + block_offset))
        return self


def _align_up(value: int) -> int:
    return (value + _ALIGN_BYTES - 1) // _ALIGN_BYTES * _ALIGN_BYTES if value else 0


def _build_conflict_graph(beg: list[int], end: list[int]) -> list[list[int]]:
    """Build exact interval-overlap adjacency list for half-open [beg[i], end[i]) ranges."""
    n = len(beg)
    events = []
    for i in range(n):
        if beg[i] >= end[i]:
            raise ValueError(f"degenerate live range [{beg[i]}, {end[i]})")
        events.append((beg[i], 1, i))
        events.append((end[i], 0, i))
    events.sort()
    active: set[int] = set()
    adj: list[list[int]] = [[] for _ in range(n)]
    for _, kind, i in events:
        if kind == 0:
            active.remove(i)
        else:
            for j in active:
                adj[i].append(j)
                adj[j].append(i)
            active.add(i)
    for nbrs in adj:
        nbrs.sort()
    return adj


def _live_peak_and_max_active(
    indices,
    nb: list[int],
    beg: list[int],
    end: list[int],
) -> tuple[int, int]:
    """Exact maximum simultaneous live byte footprint (aligned up) and peak active count."""
    events = []
    for i in indices:
        events.append((beg[i], 1, nb[i]))
        events.append((end[i], 0, -nb[i]))
    events.sort()
    cur_bytes = peak_bytes = 0
    cur_active = max_active = 0
    for _, kind, delta in events:
        cur_bytes += delta
        cur_active += 1 if kind == 1 else -1
        if cur_bytes > peak_bytes:
            peak_bytes = cur_bytes
        if cur_active > max_active:
            max_active = cur_active
    return _align_up(peak_bytes), max_active


def _balas_taillard_subdag(
    comp: list[int],
    nb: list[int],
    nb_al: list[int],
    adj: list[list[int]],
    sub_set: set[int],
    init_offs: dict[int, int],
    floor_of: list[int],
    target_stop: int,
    max_iters: int,
    seed: int,
    *,
    tabu_key_reversed: bool = True,
) -> tuple[list[int], int, int]:
    """Deterministic disjunctive-graph Balas-Taillard tabu compaction over ``comp``.

    Every interval conflict inside ``comp`` is oriented by ``init_offs`` into an acyclic DAG.
    Because every node has strictly positive size and ``dist`` holds exact longest-path offsets,
    reversing any tight critical arc ``(u -> v)`` is mathematically guaranteed to keep the DAG
    acyclic. External nodes in ``sub_set - comp`` stay fixed via ``cfloor`` / ``fixed_above``.
    """
    m = len(comp)
    comp_set = set(comp)
    cmap = {idx: k for k, idx in enumerate(comp)}
    cnb = [nb[idx] for idx in comp]
    cnb_al = [nb_al[idx] for idx in comp]
    cfloor = [floor_of[idx] for idx in comp]
    fixed_above = [1 << 62] * m
    for k, idx in enumerate(comp):
        ou = init_offs[idx]
        for j in adj[idx]:
            if j in sub_set and j not in comp_set:
                oj = init_offs[j]
                if oj < ou:
                    end_j = oj + nb_al[j]
                    if end_j > cfloor[k]:
                        cfloor[k] = end_j
                elif oj < fixed_above[k]:
                    fixed_above[k] = oj

    out_e: list[list[int]] = [[] for _ in range(m)]
    in_e: list[list[int]] = [[] for _ in range(m)]
    for u in range(m):
        ou = init_offs[comp[u]]
        for j in adj[comp[u]]:
            v = cmap.get(j)
            if v is not None and u < v:
                ov = init_offs[comp[v]]
                if ou < ov or (ou == ov and u < v):
                    out_e[u].append(v)
                    in_e[v].append(u)
                else:
                    out_e[v].append(u)
                    in_e[u].append(v)

    def fwd_bwd():
        indeg = [len(in_e[u]) for u in range(m)]
        topo = [u for u in range(m) if indeg[u] == 0]
        dist = list(cfloor)
        parent = [-1] * m
        qi = 0
        violated = False
        while qi < len(topo):
            u = topo[qi]
            qi += 1
            if dist[u] + cnb[u] > fixed_above[u]:
                violated = True
            du_end = dist[u] + cnb_al[u]
            for v in out_e[u]:
                if du_end > dist[v]:
                    dist[v] = du_end
                    parent[v] = u
                nd = indeg[v] - 1
                indeg[v] = nd
                if nd == 0:
                    topo.append(v)
        if len(topo) != m:
            raise AssertionError("disjunctive-graph compaction encountered a cycle")
        tail = list(cnb)
        for u in reversed(topo):
            tu = cnb_al[u]
            best_t = cnb[u]
            for v in out_e[u]:
                val = tu + tail[v]
                if val > best_t:
                    best_t = val
            tail[u] = best_t
        worst = 0
        worst_h = dist[0] + cnb[0]
        for u in range(1, m):
            h = dist[u] + cnb[u]
            if h > worst_h:
                worst_h = h
                worst = u
        return worst_h, dist, tail, parent, worst, violated

    cur_h, dist, tail, parent, worst, _ = fwd_bwd()
    best_h = cur_h
    best_d = list(dist)
    rng = random.Random(seed)
    tabu: dict[tuple[int, int], int] = {}
    no_imp = 0
    near_margin = max(1, best_h // 100)
    iters_used = 0

    for it in range(1, max_iters + 1):
        if best_h <= target_stop:
            break
        iters_used = it
        crit = []
        cur = worst
        while parent[cur] != -1:
            pred = parent[cur]
            crit.append((pred, cur))
            cur = pred
        if not crit:
            break
        best_mv = None
        best_est = 1 << 62
        best_any = None
        best_any_est = 1 << 62
        for u, v in crit:
            nd_v = cfloor[v]
            for p in in_e[v]:
                if p != u:
                    val = dist[p] + cnb_al[p]
                    if val > nd_v:
                        nd_v = val
            nd_u = dist[u]
            if nd_v + cnb_al[v] > nd_u:
                nd_u = nd_v + cnb_al[v]
            nt_u = cnb[u]
            tu_al = cnb_al[u]
            for s in out_e[u]:
                if s != v:
                    val = tu_al + tail[s]
                    if val > nt_u:
                        nt_u = val
            nt_v = cnb_al[v] + nt_u
            if cnb[v] > nt_v:
                nt_v = cnb[v]
            tv_al = cnb_al[v]
            for s in out_e[v]:
                val = tv_al + tail[s]
                if val > nt_v:
                    nt_v = val
            est = nd_u + nt_u if (nd_u + nt_u) >= (nd_v + nt_v) else (nd_v + nt_v)
            if est < best_any_est:
                best_any_est = est
                best_any = (u, v)
            if tabu.get((u, v), 0) <= it or est < best_h:
                if est < best_est:
                    best_est = est
                    best_mv = (u, v)
        if best_mv is None:
            best_mv = rng.choice(crit) if (not tabu_key_reversed or best_any is None) else best_any
        u, v = best_mv
        out_e[u].remove(v)
        in_e[v].remove(u)
        out_e[v].append(u)
        in_e[u].append(v)
        res = fwd_bwd()
        if res[5]:
            out_e[v].remove(u)
            in_e[u].remove(v)
            out_e[u].append(v)
            in_e[v].append(u)
            tabu[(u, v)] = it + 25
            continue
        tabu[(v, u) if tabu_key_reversed else (u, v)] = it + 8 + rng.randrange(14)
        cur_h, dist, tail, parent, worst, _ = res
        if cur_h < best_h:
            best_h = cur_h
            best_d = list(dist)
            no_imp = 0
        else:
            no_imp += 1
            if no_imp > 140:
                near = [u for u in range(m) if dist[u] + cnb[u] >= cur_h - near_margin]
                if near:
                    worst = rng.choice(near)
                no_imp = 0

    return best_d, best_h, iters_used


def _finish_with_small_items(
    n: int,
    nb: list[int],
    span: list[int],
    beg: list[int],
    adj: list[list[int]],
    partial_offs: dict[int, int],
) -> tuple[int, list[int]]:
    placed = [-1] * n
    for idx, off in partial_offs.items():
        placed[idx] = off
    rem = [i for i in range(n) if placed[i] < 0]
    rem.sort(key=lambda idx: (-nb[idx], -span[idx], beg[idx], idx))
    for i in rem:
        occ = sorted((placed[j], placed[j] + nb[j]) for j in adj[i] if placed[j] >= 0)
        cand = 0
        nbytes = nb[i]
        for start, stop in occ:
            if cand + nbytes <= start:
                break
            if stop > cand:
                cand = _align_up(stop)
        placed[i] = cand
    total = max((placed[i] + nb[i] for i in range(n)), default=0)
    return total, placed


def _greedy_pack_order(
    order: list[int],
    nb: list[int],
    nb_al: list[int],
    adj: list[list[int]] | None = None,
    *,
    beg: list[int] | None = None,
    end: list[int] | None = None,
) -> tuple[int, list[int]]:
    """Hole-aware first-fit-low placement in ``order`` starting from offset 0.

    When ``adj`` is provided, gathers conflicting placed intervals in O(deg(i)); otherwise
    filters previously placed intervals directly so small pools and dense conflict graphs skip
    materializing the full adjacency list.
    """
    n = len(nb)
    offs = [-1] * n
    placed: list[tuple[int, int, int, int]] | None = [] if adj is None else None
    total = 0
    for i in order:
        if adj is not None:
            occ = sorted((offs[j], offs[j] + nb_al[j]) for j in adj[i] if offs[j] >= 0)
        else:
            bi, ei = beg[i], end[i]
            occ = sorted((o, oe) for b, e, o, oe in placed if bi < e and b < ei)
        cand = 0
        nbytes = nb[i]
        for start, stop in occ:
            if cand + nbytes <= start:
                break
            if stop > cand:
                cand = stop
        offs[i] = cand
        hi = cand + nbytes
        if placed is not None:
            placed.append((beg[i], end[i], cand, cand + nb_al[i]))
        if hi > total:
            total = hi
    return total, offs


def _compute_local_live_peaks(nb: list[int], beg: list[int], end: list[int]) -> list[int]:
    """Compute per-buffer local simultaneous live byte pressure in O(N log N)."""
    n = len(nb)
    events = []
    for i in range(n):
        if beg[i] >= end[i]:
            raise ValueError(f"degenerate live range [{beg[i]}, {end[i]})")
        events.append((beg[i], 1, i))
        events.append((end[i], 0, i))
    events.sort()
    cur_live = 0
    buf_peak = [0] * n
    active: set[int] = set()
    for _, kind, idx in events:
        if kind == 0:
            active.remove(idx)
            cur_live -= nb[idx]
        else:
            active.add(idx)
            cur_live += nb[idx]
            if cur_live > buf_peak[idx]:
                buf_peak[idx] = cur_live
            if len(active) <= 128:
                for a in active:
                    if cur_live > buf_peak[a]:
                        buf_peak[a] = cur_live
    return buf_peak


def _compact_flat_pool_offsets(
    nb: list[int],
    beg: list[int],
    end: list[int],
    adj: list[list[int]],
    greedy_tot: int,
    greedy_offs: list[int],
    peak_al: int,
    *,
    stage1_max_iters: int = _STAGE1_MAX_ITERS,
    stage2_max_total_iters: int = _STAGE2_MAX_TOTAL_ITERS,
) -> tuple[int, list[int]]:
    """Deterministic floor-pinning + priority promotion + Balas-Taillard strip-packing compaction.

    Combines three complementary stages bounded strictly by fixed work units (no wall-clock
    deadlines) so compiled layouts are identical across runs and machines:
    1. Multi-threshold long-lived floor-pinning sweep (20% down to 1% of graph span) plus
       local-peak-pressure ordering so cross-layer buffers pin to offset 0 instead of creating
       mid-air fragmentation walls while allowing transient buffers to fill holes underneath.
    2. Iterative critical-ceiling priority promotion (O(N log N)/iter, fixed iteration cap)
       carrying each candidate's winning Stage-0 pin threshold to resolve global staircases.
    3. Hole-aware Balas-Taillard disjunctive-graph DAG compaction over tight-contact hot
       neighborhoods while keeping winning-threshold low-floor buffers frozen.

    Always starts from ``greedy_tot`` and returns the strictly smallest verified layout so
    compaction can never regress pool size on any input.
    """
    n = len(nb)
    span = [end[i] - beg[i] for i in range(n)]
    nb_al = [_align_up(x) for x in nb]
    gap_margin = max(_ALIGN_BYTES, min(256 << 10, peak_al // 256))
    if greedy_tot <= peak_al + gap_margin:
        return greedy_tot, greedy_offs

    min_b, max_e = min(beg), max(end)
    total_span = max(1, max_e - min_b)
    max_nb = max(nb)
    zero_floor = [0] * n
    best_tot = greedy_tot
    best_frac = 0.20
    best_offs = greedy_offs

    # Stage 0: Fast hole-free multi-threshold floor sweep (10 deterministic policies).
    buf_peak = _compute_local_live_peaks(nb, beg, end)
    candidates: list[tuple[int, float, list[int], list[int]]] = []
    for frac in (0.20, 0.10, 0.05, 0.03, 0.025, 0.02, 0.015, 0.01):
        thr = total_span * frac
        pin = [i for i in range(n) if span[i] >= thr]
        if len(pin) == n:
            continue
        rest = [i for i in range(n) if span[i] < thr]
        order = (
            sorted(pin, key=lambda i: (-span[i], -nb[i], beg[i], i))
            + sorted(rest, key=lambda i: (-nb[i], -span[i], beg[i], i))
        )
        tot, offs = _greedy_pack_order(order, nb, nb_al, adj)
        candidates.append((tot, frac, order, offs))
        if tot < best_tot:
            best_tot, best_frac, best_offs = tot, frac, offs
    for frac in (0.20, 0.02):
        thr = total_span * frac
        pin = [i for i in range(n) if span[i] >= thr]
        if len(pin) == n:
            continue
        rest = [i for i in range(n) if span[i] < thr]
        order = (
            sorted(pin, key=lambda i: (-span[i], -nb[i], beg[i], i))
            + sorted(rest, key=lambda i: (-buf_peak[i], -nb[i], -span[i], beg[i], i))
        )
        tot, offs = _greedy_pack_order(order, nb, nb_al, adj)
        candidates.append((tot, frac, order, offs))
        if tot < best_tot:
            best_tot, best_frac, best_offs = tot, frac, offs

    # Stage 1: Iterative critical-ceiling priority promotion (deterministic iteration cap).
    if best_tot > peak_al + gap_margin and candidates and stage1_max_iters > 0:
        candidates.sort(key=lambda item: item[0])
        starts = [candidates[0]]
        for cand in candidates[1:]:
            if cand[0] != starts[0][0] or cand[2][:16] != starts[0][2][:16]:
                starts.append(cand)
                break
        promo_configs = [(starts[0], False), (starts[0], True)]
        if len(starts) > 1:
            promo_configs.append((starts[1], False))
        for (init_tot, init_frac, init_order, init_offs), boost_large in promo_configs:
            if best_tot <= peak_al + gap_margin:
                break
            pin_thr = total_span * init_frac
            prio = [0.0] * n
            base_rank = {idx: r for r, idx in enumerate(init_order)}
            cur_tot, cur_offs = init_tot, init_offs
            no_imp = 0
            for _ in range(stage1_max_iters):
                if best_tot <= peak_al + gap_margin:
                    break
                thresh = max(peak_al, cur_tot - max(2 << 20, (cur_tot - peak_al) // 2))
                hot = [i for i in range(n) if cur_offs[i] + nb[i] > thresh]
                if not hot:
                    break
                if no_imp > 10:
                    for k in range(n):
                        prio[k] *= 0.96
                for u in hot:
                    excess = (cur_offs[u] + nb[u] - peak_al) / max(1, peak_al)
                    prio[u] += 1.0 + excess * 4.0
                    ou = cur_offs[u]
                    for v in adj[u]:
                        if cur_offs[v] < ou and cur_offs[v] + nb_al[v] >= ou - (8 << 20):
                            if span[v] > span[u]:
                                prio[v] += 0.6 + excess * 2.5
                            elif boost_large and nb[v] >= max_nb // 8:
                                prio[v] += 0.25 + excess
                order = sorted(
                    range(n),
                    key=lambda i: (0 if span[i] >= pin_thr else 1, -prio[i], base_rank[i]),
                )
                tot, offs = _greedy_pack_order(order, nb, nb_al, adj)
                cur_tot, cur_offs = tot, offs
                if tot < best_tot:
                    best_tot, best_frac, best_offs = tot, init_frac, offs
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= 24:
                        break

    # Stage 2: Hole-aware Balas-Taillard DAG compaction on tight-contact hot neighborhoods
    # under a deterministic total iteration budget.
    if best_tot > peak_al + gap_margin and stage2_max_total_iters > 0:
        thr_bt = max(_ALIGN_BYTES, min(1 << 20, max_nb // 128))
        pin_thr = total_span * best_frac
        active_span_thr = total_span * min(0.05, best_frac)
        active_set = {
            i for i in range(n)
            if nb[i] >= thr_bt or best_offs[i] + nb[i] > peak_al or span[i] >= active_span_thr
        }
        frozen_set = {
            i for i in active_set
            if span[i] >= pin_thr and best_offs[i] + nb[i] < peak_al // 4
        }
        movable = sorted(active_set - frozen_set)
        mov_set = set(movable)
        offs_d = {i: best_offs[i] for i in active_set}
        bt_budget = stage2_max_total_iters
        stuck: dict[int, int] = {}
        for round_idx in range(_STAGE2_MAX_ROUNDS):
            if bt_budget <= 0 or best_tot <= peak_al + gap_margin:
                break
            hot = [i for i in movable if offs_d[i] + nb[i] > peak_al]
            if not hot:
                break
            hot.sort(key=lambda i: (0 if stuck.get(i, 0) <= round_idx else 1, -(offs_d[i] + nb[i])))
            used: set[int] = set()
            improved_any = False
            max_comp = 160 if round_idx < 3 else (240 if round_idx < 7 else 320)
            for hnode in hot:
                if hnode in used or bt_budget <= 0:
                    continue
                if offs_d[hnode] + nb[hnode] <= peak_al:
                    continue
                comp = [hnode]
                comp_set = {hnode}
                qi = 0
                while qi < len(comp) and len(comp) < max_comp:
                    u = comp[qi]
                    qi += 1
                    ou = offs_d[u]
                    nbrs = [v for v in adj[u] if v in mov_set and v not in comp_set]
                    nbrs.sort(key=lambda v: (
                        0 if (offs_d[v] + nb_al[v] == ou or ou + nb_al[u] == offs_d[v]) else 1,
                        -(offs_d[v] + nb[v]),
                        -nb[v],
                        v,
                    ))
                    for v in nbrs:
                        if len(comp) >= max_comp:
                            break
                        comp_set.add(v)
                        comp.append(v)
                if len(comp) <= 2:
                    stuck[hnode] = round_idx + 4
                    continue
                used.update(comp)
                before_h = max(offs_d[i] + nb[i] for i in comp)
                comp_iters = min(_STAGE2_MAX_ITERS_PER_COMP, bt_budget)
                best_d, after_h, iters_used = _balas_taillard_subdag(
                    comp, nb, nb_al, adj, active_set, offs_d, zero_floor, peak_al,
                    comp_iters, 42 + round_idx * 1009 + hnode,
                    tabu_key_reversed=(round_idx % 2 == 0),
                )
                bt_budget -= max(1, iters_used)
                if after_h < before_h:
                    for k, idx in enumerate(comp):
                        offs_d[idx] = best_d[k]
                    improved_any = True
                else:
                    stuck[hnode] = round_idx + 4
            cand_tot, cand_offs = _finish_with_small_items(n, nb, span, beg, adj, offs_d)
            if cand_tot < best_tot:
                best_tot, best_offs = cand_tot, cand_offs
            if not improved_any and max_comp >= 320:
                break

    return best_tot, best_offs


def _verify_flat_pool_layout(
    placed: list[tuple[int, int, int, int]],
    total: int,
) -> None:
    """Verify alignment, bounds, and zero spatio-temporal overlap via O(N log N + E) sweep."""
    events = []
    for idx, (b, e, o, oe) in enumerate(placed):
        if b >= e:
            raise ValueError(f"degenerate live range [{b}, {e})")
        if o < 0 or o % _ALIGN_BYTES != 0 or oe > total:
            raise AssertionError(f"flat pool alignment/bounds violated: [{o}, {oe}) vs {total}")
        events.append((b, 1, idx))
        events.append((e, 0, idx))
    events.sort()
    active: set[int] = set()
    for _, kind, idx in events:
        if kind == 0:
            active.remove(idx)
        else:
            b1, e1, o1, oe1 = placed[idx]
            for other in active:
                b2, e2, o2, oe2 = placed[other]
                if o1 < oe2 and o2 < oe1:
                    raise AssertionError(
                        f"flat pool overlap: [{b1},{e1})@[{o1},{oe1}) vs [{b2},{e2})@[{o2},{oe2})"
                    )
            active.add(idx)


def _int_bound(value):
    if type(value) is int or isinstance(value, sympy.Integer):
        return int(value)
    return None


def _pack_flat_pool(
    blocks,
    *,
    compact: bool = True,
    compact_min_bytes: int = _DEFAULT_COMPACT_MIN_BYTES,
    stage1_max_iters: int = _STAGE1_MAX_ITERS,
    stage2_max_total_iters: int = _STAGE2_MAX_TOTAL_ITERS,
):
    """1D offset packing over exact half-open LiveRange [begin, end) intervals.

    Computes a fast greedy largest-first baseline and, for large pools (>= 64 MiB) when
    ``compact`` is true, refines offsets with deterministic floor-pinning, priority promotion,
    and Balas-Taillard disjunctive-graph strip-packing compaction, keeping the strictly smaller
    layout. Returns ``(total_bytes, [(block, offset), ...])`` or ``None`` if any block has a
    symbolic/deferred size or a degenerate/non-finite live range (``begin >= end``).
    """
    nonzero = []
    zero_blocks = []
    for block in blocks:
        if block.get_earliest_available() is not None:
            return None
        sym = block.symbolic_size
        if not isinstance(sym, (int, sympy.Integer)):
            return None
        nbytes = int(sym)
        if nbytes < 0:
            return None
        if nbytes == 0:
            zero_blocks.append(block)
        else:
            begin = _int_bound(block.live_range.begin)
            end = _int_bound(block.live_range.end)
            if begin is None or end is None or begin >= end:
                return None
            nonzero.append((block, nbytes, begin, end))

    if not nonzero:
        return 0, [(block, 0) for block in zero_blocks]

    # Canonical deterministic order: largest first, then longest live range, then earliest begin.
    nonzero.sort(key=lambda item: (-item[1], -(item[3] - item[2]), item[2]))
    nb = [item[1] for item in nonzero]
    beg = [item[2] for item in nonzero]
    end = [item[3] for item in nonzero]
    n = len(nonzero)
    peak_al, max_active = _live_peak_and_max_active(range(n), nb, beg, end)
    gap_margin = max(_ALIGN_BYTES, min(256 << 10, peak_al // 256))

    # Avoid materializing an O(N * |active|) adjacency list for small pools or dense graphs.
    can_build_adj = max_active <= _MAX_CONFLICT_ACTIVE
    nb_al = [_align_up(x) for x in nb]
    sum_nb = sum(nb)
    if not can_build_adj or (n <= 64 and (not compact or sum_nb < compact_min_bytes)):
        adj = None
        total, offs = _greedy_pack_order(list(range(n)), nb, nb_al, None, beg=beg, end=end)
    else:
        adj = _build_conflict_graph(beg, end)
        total, offs = _greedy_pack_order(list(range(n)), nb, nb_al, adj)

    if (
        compact
        and can_build_adj
        and n >= 4
        and total >= compact_min_bytes
        and total > peak_al + gap_margin
    ):
        if adj is None:
            adj = _build_conflict_graph(beg, end)
        total, offs = _compact_flat_pool_offsets(
            nb, beg, end, adj, total, offs, peak_al,
            stage1_max_iters=stage1_max_iters,
            stage2_max_total_iters=stage2_max_total_iters,
        )

    placed = [(beg[i], end[i], offs[i], offs[i] + nb[i]) for i in range(n)]
    _verify_flat_pool_layout(placed, total)
    assignments = [(nonzero[i][0], offs[i]) for i in range(n)]
    assignments.extend((block, 0) for block in zero_blocks)
    return total, assignments


def _flat_allocate_groups(planner, fallback):
    """Flat 1D offset packer for combined Inductor memory pools."""
    from torch._inductor import config
    from torch._inductor.codegen.memory_planning import AllocationPool

    if config.memory_pool != "combined" or not planner.buffer_groups:
        return fallback(planner)
    for group in planner.buffer_groups:
        group.make_allocation()
    by_device: dict = {}
    for group in planner.buffer_groups:
        if not group.allocation:
            raise AssertionError("group has no allocation")
        by_device.setdefault(group.allocation.device, []).append(group.allocation)
    for device, blocks in by_device.items():
        packed = _pack_flat_pool(blocks)
        if packed is None:
            for block in sorted(blocks, key=lambda x: (-x.size_hint, -len(x.live_range))):
                planner.pools.allocate(block)
            continue
        total, assignments = packed
        for block, _ in assignments:
            block.mark_allocated()
        pool = AllocationPool(device, _FlatAllocationRoot(total, assignments), can_expand=False)
        planner.pools.device_to_pools.setdefault(device, []).append(pool)
    planner.pools.finalize()


def replacements():
    from torch._inductor import memory
    from torch._inductor.codegen.memory_planning import MemoryPlanner
    from torch._inductor.output_code import CompiledFxGraph

    orig_allocate_groups = getattr(MemoryPlanner.allocate_groups, "_flare_orig", MemoryPlanner.allocate_groups)

    def allocate_groups(self):
        return _flat_allocate_groups(self, orig_allocate_groups)

    allocate_groups._flare_orig = orig_allocate_groups

    plan = _replace(MemoryPlanner.plan, ((
        "    self.allocate_groups()\n    self.mark_first_last_usage(lines)\n",
        "    self.allocate_groups()\n"
        "    V.graph._flare_pool_sizes = tuple(\n"
        "        (device.type, pool.root.get_symbolic_size())\n"
        "        for device, pools in self.pools.device_to_pools.items()\n"
        "        for pool in pools\n"
        "    )\n"
        "    self.mark_first_last_usage(lines)\n",
    ),), allow_applied=True)
    compiled_graph = _replace(CompiledFxGraph.__init__, ((
        "    self.metrics_deltas = metrics_deltas\n    self.counter_deltas = counter_deltas\n",
        "    self.metrics_deltas = metrics_deltas\n"
        "    self._flare_pool_sizes = getattr(graph, '_flare_pool_sizes', ())\n"
        "    self.counter_deltas = counter_deltas\n",
    ),), allow_applied=True)

    compute_live_ranges = _replace(MemoryPlanner.compute_live_ranges, (
        (
            "    for group in self.buffer_groups:\n",
            "    from torch._inductor.codegen.common import WorkspaceArg, WorkspaceZeroMode\n"
            "    for group in self.buffer_groups:\n",
        ),
        (
            "        if group.is_output:\n            group.update_usage(timestep)\n",
            "        if group.is_output or (\n"
            "            isinstance(group.node, WorkspaceArg)\n"
            "            and group.node.zero_mode == WorkspaceZeroMode.ZERO_PER_GRAPH\n"
            "        ):\n"
            "            group.update_usage(timestep)\n",
        ),
    ), allow_applied=True)
    assign_memory_planning_info = _replace(memory.assign_memory_planning_info_for_scheduler_nodes, (
        (
            "        for buffer in node.get_outputs():\n"
            "            for succ_node in buffer.mpi_buffer.succ_nodes:\n",
            "        for buffer in node.get_outputs():\n"
            "            if not config.reorder_for_peak_memory_debug and (\n"
            "                buffer.mpi_buffer.size_alloc == 0 and buffer.mpi_buffer.size_free == 0\n"
            "            ):\n"
            "                continue\n"
            "            for succ_node in buffer.mpi_buffer.succ_nodes:\n",
        ),
        (
            "    for freeable_buffer in name_to_freeable_input_buf.values():\n"
            "        for succ_node in freeable_buffer.mpi_buffer.succ_nodes:\n",
            "    for freeable_buffer in name_to_freeable_input_buf.values():\n"
            "        if not config.reorder_for_peak_memory_debug and (\n"
            "            freeable_buffer.mpi_buffer.size_alloc == 0\n"
            "            and freeable_buffer.mpi_buffer.size_free == 0\n"
            "        ):\n"
            "            continue\n"
            "        for succ_node in freeable_buffer.mpi_buffer.succ_nodes:\n",
        ),
    ), allow_applied=True)
    return (
        (MemoryPlanner, "allocate_groups", allocate_groups),
        (MemoryPlanner, "plan", plan),
        (CompiledFxGraph, "__init__", compiled_graph),
        (MemoryPlanner, "compute_live_ranges", compute_live_ranges),
        (memory, "assign_memory_planning_info_for_scheduler_nodes", assign_memory_planning_info),
    )
