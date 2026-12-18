# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Diffusion prepared-graph scheduling simulator and completion-episode oracle.

Models deterministic three-stage diffusion pipelines (Encode -> Denoise[0..N-1]
-> Decode) across resolution buckets, batch capacities, optional two-frame
pipelining with trailing-barrier chaining on step N-1, and asynchronous rank-0
RGB device-to-host transfer. All times are in milliseconds.
"""

from collections import deque
from dataclasses import dataclass, field
from functools import cache
from itertools import combinations
from math import exp, isfinite, log
from typing import Protocol

from .utility import ServicePrice

STAGE_ENCODE = "encode"
STAGE_DENOISE = "denoise"
STAGE_DECODE = "decode"
STAGE_DONE = "done"


@dataclass(frozen=True)
class DiffusionGraph:
    """Prepared CUDA graph for one diffusion stage and optional resolution bucket."""

    name: str
    stage: str
    duration_ms: float
    batch_capacity: int = 1
    bucket: str | None = None

    def __post_init__(self):
        if not self.name or self.stage not in (STAGE_ENCODE, STAGE_DENOISE, STAGE_DECODE):
            raise ValueError("graph requires a name and stage in {encode, denoise, decode}")
        if not isfinite(self.duration_ms) or self.duration_ms <= 0:
            raise ValueError("graph duration must be positive and finite")
        if self.batch_capacity < 1:
            raise ValueError("graph batch capacity must be at least 1")
        if self.stage != STAGE_DENOISE and self.batch_capacity != 1:
            raise ValueError("only denoise graphs support batch_capacity > 1")

    def matches_bucket(self, bucket: str) -> bool:
        return self.bucket is None or self.bucket == bucket


@dataclass(frozen=True)
class DiffusionRequest:
    """Deterministic diffusion request with known denoise step count and bucket."""

    name: str
    steps: int
    bucket: str = "1024x1024"
    arrival_ms: float = 0.0
    weight: float = 1.0
    needs_encode: bool = True
    needs_decode: bool = True

    def __post_init__(self):
        if not self.name or not self.bucket:
            raise ValueError("request requires a nonempty name and bucket")
        if not isinstance(self.steps, int) or self.steps < 1:
            raise ValueError("request steps must be a positive integer")
        if not isfinite(self.arrival_ms) or self.arrival_ms < 0:
            raise ValueError("arrival time must be finite and nonnegative")
        if not isfinite(self.weight) or self.weight <= 0:
            raise ValueError("request weight must be positive and finite")


@dataclass(frozen=True)
class DiffusionAction:
    """Scheduled graph launch and its participating request names."""

    graph: DiffusionGraph
    requests: tuple[str, ...]

    def __post_init__(self):
        if not self.requests or len(self.requests) > self.graph.batch_capacity:
            raise ValueError("action participant count exceeds graph batch capacity")
        if len(set(self.requests)) != len(self.requests):
            raise ValueError("action participants must be distinct")


@dataclass(frozen=True)
class DiffusionView:
    """Observable scheduler view of one live diffusion request."""

    name: str
    bucket: str
    stage: str
    completed_steps: int
    scheduled_steps: int
    total_steps: int
    needs_decode: bool
    arrival_ms: float
    last_service_ms: float
    weight: float = 1.0
    encode_in_flight: bool = False
    decode_in_flight: bool = False

    @property
    def remaining_denoise_steps(self) -> int:
        if self.stage == STAGE_ENCODE:
            return self.total_steps
        if self.stage == STAGE_DENOISE:
            return self.total_steps - self.scheduled_steps
        return 0


class DiffusionPolicy(Protocol):
    """Interface shared by diffusion scheduling policies."""

    def choose(
        self,
        views: list[DiffusionView],
        catalog: tuple[DiffusionGraph, ...],
        now_ms: float,
        *,
        allow_encode: bool = True,
        allow_denoise: bool = True,
        allow_decode: bool = True,
        allow_barrier: bool = True,
    ) -> DiffusionAction | None: ...

    def observe(
        self,
        duration_ms: float,
        action: DiffusionAction,
        solo_work_ms: dict[str, float],
        active_names: set[str],
    ) -> None: ...


@dataclass(frozen=True)
class DiffusionOracleResult:
    """Exact backward-DP solution for a finite zero-arrival diffusion burst."""

    first: DiffusionAction | None
    weighted_ttfc_sum_ms: float
    mean_ttfc_ms: float
    max_ttfc_ms: float
    makespan_ms: float
    states: int
    actions: tuple[DiffusionAction, ...]


@dataclass
class DiffusionResult:
    """Discrete-event diffusion simulation output."""

    summary: dict
    requests: list[dict]
    trace: list[dict]


def _solo_durations(
    catalog: tuple[DiffusionGraph, ...], bucket: str
) -> tuple[float, float, float]:
    """Return fastest solo (encode_ms, denoise_b1_ms, decode_ms) for a bucket."""
    enc = min(
        (g.duration_ms for g in catalog if g.stage == STAGE_ENCODE and g.matches_bucket(bucket)),
        default=0.0,
    )
    den = min(
        (
            g.duration_ms
            for g in catalog
            if g.stage == STAGE_DENOISE and g.batch_capacity == 1 and g.matches_bucket(bucket)
        ),
        default=0.0,
    )
    if den == 0.0:
        den = min(
            (g.duration_ms for g in catalog if g.stage == STAGE_DENOISE and g.matches_bucket(bucket)),
            default=0.0,
        )
    dec = min(
        (g.duration_ms for g in catalog if g.stage == STAGE_DECODE and g.matches_bucket(bucket)),
        default=0.0,
    )
    return enc, den, dec


def _remaining_solo_ms(view: DiffusionView, catalog: tuple[DiffusionGraph, ...]) -> float:
    enc_ms, den_ms, dec_ms = _solo_durations(catalog, view.bucket)
    if den_ms <= 0:
        raise ValueError(f"catalog has no denoise graph for bucket {view.bucket!r}")
    decode_rem = dec_ms if view.needs_decode else 0.0
    if view.stage == STAGE_ENCODE:
        if enc_ms <= 0:
            raise ValueError(f"catalog has no encode graph for bucket {view.bucket!r}")
        return enc_ms + view.total_steps * den_ms + decode_rem
    if view.stage == STAGE_DENOISE:
        return max(1, view.remaining_denoise_steps) * den_ms + decode_rem
    if view.stage == STAGE_DECODE:
        if dec_ms <= 0:
            raise ValueError(f"catalog has no decode graph for bucket {view.bucket!r}")
        return dec_ms
    return 0.0


def _action_requires_barrier(action: DiffusionAction, views_by_name: dict[str, DiffusionView]) -> bool:
    if action.graph.stage == STAGE_DECODE:
        return True
    if action.graph.stage == STAGE_DENOISE:
        return any(
            views_by_name[name].scheduled_steps + 1 >= views_by_name[name].total_steps
            for name in action.requests
        )
    return False


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def solve_diffusion_oracle(
    requests: tuple[DiffusionRequest, ...] | list[DiffusionRequest],
    catalog: tuple[DiffusionGraph, ...],
    *,
    makespan_weight: float = 0.0,
    max_states: int = 200_000,
) -> DiffusionOracleResult:
    """Solve the exact finite-episode completion DP for a zero-arrival diffusion burst.

    Minimizes sum_i(weight_i * completion_ms_i) + makespan_weight * makespan_ms
    over all legal single-stage graph choices using exact backward dynamic
    programming with symmetry canonicalization across identical request classes.
    Raises RuntimeError if reachable canonical states exceed max_states.
    """
    reqs = tuple(requests)
    if not reqs or len({r.name for r in reqs}) != len(reqs):
        raise ValueError("oracle requests require nonempty unique names")
    if any(r.arrival_ms != 0.0 for r in reqs):
        raise ValueError("oracle requires all requests to be present at t = 0")
    if not catalog or len({g.name for g in catalog}) != len(catalog):
        raise ValueError("oracle catalog requires nonempty unique graph names")
    if not isfinite(makespan_weight) or makespan_weight < 0 or max_states < 1:
        raise ValueError("invalid oracle parameters")

    # Group jobs by identical static signature for exact symmetry reduction.
    signatures: list[tuple[str, int, float, bool, bool]] = []
    sig_to_class: dict[tuple[str, int, float, bool, bool], int] = {}
    class_members: list[list[int]] = []
    for idx, req in enumerate(reqs):
        sig = (req.bucket, req.steps, req.weight, req.needs_encode, req.needs_decode)
        cid = sig_to_class.get(sig)
        if cid is None:
            cid = len(signatures)
            sig_to_class[sig] = cid
            signatures.append(sig)
            class_members.append([])
        class_members[cid].append(idx)

    # Progress code for a job with N steps:
    # -1: needs encode, 0..N-1: denoise steps completed, N: needs decode, N+1: done.
    def initial_progress(req: DiffusionRequest) -> int:
        return -1 if req.needs_encode else 0

    def is_done(cid: int, prog: int) -> bool:
        _, steps, _, _, needs_decode = signatures[cid]
        return prog >= (steps + 1 if needs_decode else steps)

    def stage_of(cid: int, prog: int) -> str:
        _, steps, _, _, needs_decode = signatures[cid]
        if prog == -1:
            return STAGE_ENCODE
        if prog < steps:
            return STAGE_DENOISE
        if needs_decode and prog == steps:
            return STAGE_DECODE
        return STAGE_DONE

    # Keep only the fastest graph per (stage, bucket-match, batch_capacity).
    encode_by_bucket: dict[str, DiffusionGraph] = {}
    decode_by_bucket: dict[str, DiffusionGraph] = {}
    denoise_by_bucket: dict[str, tuple[DiffusionGraph, ...]] = {}
    for bucket in {r.bucket for r in reqs}:
        encs = [g for g in catalog if g.stage == STAGE_ENCODE and g.matches_bucket(bucket)]
        if encs:
            encode_by_bucket[bucket] = min(encs, key=lambda g: (g.duration_ms, g.name))
        decs = [g for g in catalog if g.stage == STAGE_DECODE and g.matches_bucket(bucket)]
        if decs:
            decode_by_bucket[bucket] = min(decs, key=lambda g: (g.duration_ms, g.name))
        by_cap: dict[int, DiffusionGraph] = {}
        for g in catalog:
            if g.stage == STAGE_DENOISE and g.matches_bucket(bucket):
                cur = by_cap.get(g.batch_capacity)
                if cur is None or (g.duration_ms, g.name) < (cur.duration_ms, cur.name):
                    by_cap[g.batch_capacity] = g
        denoise_by_bucket[bucket] = tuple(by_cap[c] for c in sorted(by_cap))

    root = tuple(
        tuple(sorted(initial_progress(reqs[i]) for i in members))
        for members in class_members
    )

    seen: set[tuple[tuple[int, ...], ...]] = set()

    # Canonical transition: returns (graph, participating (cid, pos) tuples, next_state).
    def transitions(state: tuple[tuple[int, ...], ...]):
        seen.add(state)
        if len(seen) > max_states:
            raise RuntimeError(f"diffusion oracle exceeded {max_states} canonical states")
        options: list[tuple[DiffusionGraph, tuple[tuple[int, int], ...], tuple[tuple[int, ...], ...]]] = []

        # Deduplicate symmetric single-job choices (encode / decode) per (cid, prog).
        for cid, group in enumerate(state):
            bucket, steps, _, _, needs_decode = signatures[cid]
            seen_prog: set[int] = set()
            for pos, prog in enumerate(group):
                if prog in seen_prog:
                    continue
                st = stage_of(cid, prog)
                if st == STAGE_ENCODE:
                    seen_prog.add(prog)
                    graph = encode_by_bucket.get(bucket)
                    if graph is None:
                        continue
                    nxt = list(group)
                    nxt[pos] = 0
                    nxt_state = list(state)
                    nxt_state[cid] = tuple(sorted(nxt))
                    options.append((graph, ((cid, pos),), tuple(nxt_state)))
                elif st == STAGE_DECODE:
                    seen_prog.add(prog)
                    graph = decode_by_bucket.get(bucket)
                    if graph is None:
                        continue
                    nxt = list(group)
                    nxt[pos] = steps + 1
                    nxt_state = list(state)
                    nxt_state[cid] = tuple(sorted(nxt))
                    options.append((graph, ((cid, pos),), tuple(nxt_state)))

        # Denoise cohorts per resolution bucket.
        by_bucket: dict[str, list[tuple[int, int, int]]] = {}
        for cid, group in enumerate(state):
            bucket = signatures[cid][0]
            for pos, prog in enumerate(group):
                if stage_of(cid, prog) == STAGE_DENOISE:
                    by_bucket.setdefault(bucket, []).append((cid, pos, prog))

        for bucket, ready in by_bucket.items():
            graphs = denoise_by_bucket.get(bucket, ())
            if not graphs:
                continue
            max_cap = min(len(ready), max(g.batch_capacity for g in graphs))
            # Enumerate unique multisets of (cid, prog) cohorts of size 1..max_cap.
            for count in range(1, max_cap + 1):
                eligible_graphs = [g for g in graphs if g.batch_capacity >= count]
                if not eligible_graphs:
                    continue
                best_graph = min(eligible_graphs, key=lambda g: (g.duration_ms, g.name))
                emitted_keys: set[tuple[tuple[int, int], ...]] = set()
                for cohort in combinations(ready, count):
                    key = tuple(sorted((cid, prog) for cid, _, prog in cohort))
                    if key in emitted_keys:
                        continue
                    emitted_keys.add(key)
                    nxt_state = [list(group) for group in state]
                    picked = []
                    for cid, pos, prog in cohort:
                        nxt_state[cid][pos] = prog + 1
                        picked.append((cid, pos))
                    canon = tuple(tuple(sorted(group)) for group in nxt_state)
                    options.append((best_graph, tuple(picked), canon))

        return options

    policy: dict[
        tuple[tuple[int, ...], ...],
        tuple[DiffusionGraph, tuple[tuple[int, int], ...], tuple[tuple[int, ...], ...]],
    ] = {}

    @cache
    def solve(state: tuple[tuple[int, ...], ...]) -> tuple[float, float]:
        unfinished_weight = sum(
            signatures[cid][2]
            for cid, group in enumerate(state)
            for prog in group
            if not is_done(cid, prog)
        )
        if unfinished_weight == 0.0:
            return (0.0, 0.0)
        opts = transitions(state)
        if not opts:
            raise ValueError("catalog cannot finish the diffusion oracle workload")
        best_choice = None
        best_cost = float("inf")
        best_elapsed = float("inf")
        for graph, picked, nxt_state in opts:
            sub_cost, sub_elapsed = solve(nxt_state)
            total_cost = (unfinished_weight + makespan_weight) * graph.duration_ms + sub_cost
            total_elapsed = graph.duration_ms + sub_elapsed
            if (total_cost, total_elapsed, graph.duration_ms, graph.name) < (
                best_cost,
                best_elapsed,
                best_choice[0].duration_ms if best_choice else float("inf"),
                best_choice[0].name if best_choice else "",
            ):
                best_cost = total_cost
                best_elapsed = total_elapsed
                best_choice = (graph, picked, nxt_state)
        assert best_choice is not None
        policy[state] = best_choice
        return (best_cost, best_elapsed)

    _, makespan = solve(root)

    # Reconstruct one concrete optimal schedule by mapping canonical picks to
    # concrete requests in deterministic index order.
    concrete_prog = [initial_progress(r) for r in reqs]
    completion_ms: list[float] = [0.0] * len(reqs)
    concrete_actions: list[DiffusionAction] = []
    now = 0.0
    cur_state = root
    while cur_state in policy:
        graph, picked, nxt_state = policy[cur_state]
        used_indices: set[int] = set()
        names: list[str] = []
        for cid, pos in picked:
            target_prog = cur_state[cid][pos]
            chosen_idx = next(
                idx
                for idx in class_members[cid]
                if idx not in used_indices and concrete_prog[idx] == target_prog
            )
            used_indices.add(chosen_idx)
            names.append(reqs[chosen_idx].name)
        now += graph.duration_ms
        for idx in used_indices:
            cid = sig_to_class[
                (reqs[idx].bucket, reqs[idx].steps, reqs[idx].weight, reqs[idx].needs_encode, reqs[idx].needs_decode)
            ]
            if graph.stage == STAGE_ENCODE:
                concrete_prog[idx] = 0
            elif graph.stage == STAGE_DENOISE:
                concrete_prog[idx] += 1
            elif graph.stage == STAGE_DECODE:
                concrete_prog[idx] = reqs[idx].steps + 1
            if is_done(cid, concrete_prog[idx]):
                completion_ms[idx] = now
        concrete_actions.append(DiffusionAction(graph, tuple(names)))
        cur_state = nxt_state

    weighted_sum = sum(r.weight * c for r, c in zip(reqs, completion_ms))
    mean_ttfc = sum(completion_ms) / len(reqs)
    max_ttfc = max(completion_ms)
    return DiffusionOracleResult(
        first=concrete_actions[0] if concrete_actions else None,
        weighted_ttfc_sum_ms=weighted_sum,
        mean_ttfc_ms=mean_ttfc,
        max_ttfc_ms=max_ttfc,
        makespan_ms=makespan,
        states=len(seen),
        actions=tuple(concrete_actions),
    )


@dataclass(frozen=True)
class DiffusionUtilityConfig:
    """Parameters for DiffusionUtilityScheduler.

    Uses a unified solo-work-ms ServicePrice (maximum_rate = 1.0, initial
    active_count = 1 so earlier waiting requests strictly dominate newer
    arrivals) combined with remaining-time completion rate V_job / R_i,
    per-step delivery fairness and step-age pricing for streaming progress
    and partial-image output, two-stage Encode -> Denoise lookahead,
    exact-horizon B > 1 coalescing bonus, and terminal Decode retirement.
    """

    job_value: float = 1000.0
    fairness: float = 15.2
    delivery_fairness: float = 4.0
    step_age_price: float = 0.01
    adaptation_ms: float = 40_000.0
    rate_history: str = "service"
    terminal_decode_priority: bool = True
    two_stage_lookahead: bool = True
    coalescing_enabled: bool = True

    def __post_init__(self):
        if not isfinite(self.job_value) or self.job_value <= 0:
            raise ValueError("job_value must be positive and finite")
        if not isfinite(self.fairness) or self.fairness < 0:
            raise ValueError("fairness must be finite and nonnegative")
        if not isfinite(self.delivery_fairness) or self.delivery_fairness < 0:
            raise ValueError("delivery_fairness must be finite and nonnegative")
        if not isfinite(self.step_age_price) or self.step_age_price < 0:
            raise ValueError("step_age_price must be finite and nonnegative")
        if not isfinite(self.adaptation_ms) or self.adaptation_ms <= 0:
            raise ValueError("adaptation_ms must be positive and finite")
        if self.rate_history not in ("service", "exponential", "cumulative"):
            raise ValueError("rate_history must be service, exponential, or cumulative")

    @classmethod
    def throughput(cls) -> "DiffusionUtilityConfig":
        """Zero per-step delivery diversion while retaining solo-work fairness."""
        return cls(delivery_fairness=0.0, step_age_price=0.0)


class DiffusionUtilityScheduler:
    """Utility-rate scheduler tailored to deterministic multi-stage diffusion."""

    def __init__(self, config: DiffusionUtilityConfig | None = None):
        self.config = config or DiffusionUtilityConfig()
        self.prices: dict[str, ServicePrice] = {}
        self.delivery_prices: dict[str, ServicePrice] = {}
        self.log_scale = 0.0
        self._coalesce_bonus: dict[str, float] = {}
        self._excluded_wait_ms: dict[str, float] = {}
        self._incumbent_denoise_batch_ms = 0.0
        self._total_age_price = 0.0

    def _ensure_prices(self, views: list[DiffusionView]) -> None:
        live = {v.name for v in views}
        self.prices = {name: p for name, p in self.prices.items() if name in live}
        self.delivery_prices = {
            name: p for name, p in self.delivery_prices.items() if name in live
        }
        for view in views:
            if view.name not in self.prices:
                # Unified solo-work-ms unit (maximum_rate = 1.0) with active_count = 1
                # prevents newer arrivals under backlog from starting with a higher
                # price than earlier waiting requests.
                self.prices[view.name] = ServicePrice.initial(
                    self.config.fairness * view.weight, 1.0, 1
                )
            if view.stage == STAGE_DENOISE and view.name not in self.delivery_prices:
                self.delivery_prices[view.name] = ServicePrice.initial(
                    self.config.delivery_fairness * view.weight, 1.0, 1
                )

    def _delivery_references(
        self, views: list[DiffusionView], catalog: tuple[DiffusionGraph, ...]
    ) -> tuple[dict[str, float], float]:
        """Compute batch-feasible excluded-wait reference sigma_i and incumbent denoise batch work."""
        denoisers = [
            v for v in views if v.stage == STAGE_DENOISE and v.remaining_denoise_steps > 0
        ]
        total_denoisers = len(denoisers)
        if total_denoisers == 0:
            return {}, 0.0
        by_bucket: dict[str, list[DiffusionView]] = {}
        for view in denoisers:
            by_bucket.setdefault(view.bucket, []).append(view)
        excluded_wait: dict[str, float] = {}
        best_incumbent = (float("inf"), 0.0, 0.0)
        for bucket, group in by_bucket.items():
            best = (float("inf"), 0.0, 0.0)
            for graph in catalog:
                if graph.stage != STAGE_DENOISE or not graph.matches_bucket(bucket):
                    continue
                served = min(len(group), graph.batch_capacity)
                if served <= 0:
                    continue
                cost = graph.duration_ms / served
                if cost < best[0] or (cost == best[0] and served > best[1]):
                    best = (cost, float(served), graph.duration_ms)
                if cost < best_incumbent[0] or (
                    cost == best_incumbent[0] and served > best_incumbent[1]
                ):
                    best_incumbent = (cost, float(served), graph.duration_ms)
            if best[0] < float("inf"):
                sigma = max(0.0, total_denoisers - best[1]) * best[0]
                for view in group:
                    excluded_wait[view.name] = sigma
        incumbent_batch_ms = (
            best_incumbent[1] * best_incumbent[2]
            if best_incumbent[0] < float("inf")
            else 0.0
        )
        return excluded_wait, incumbent_batch_ms

    def _compute_coalescing_bonuses(
        self, views: list[DiffusionView], catalog: tuple[DiffusionGraph, ...]
    ) -> dict[str, float]:
        """Exact-horizon B > 1 coalescing bonus per encoding request.

        Awards a positive bonus to an encoder in bucket b only when adding
        encoders strictly increases bucket b's achievable denoise step rate
        and yields positive net unfinished-wait savings over the exact overlap
        horizon with currently denoising requests in bucket b.
        """
        if not self.config.coalescing_enabled:
            return {}
        bonuses: dict[str, float] = {}
        buckets = {v.bucket for v in views}
        for bucket in buckets:
            denoisers = [
                v for v in views if v.bucket == bucket and v.stage == STAGE_DENOISE and v.remaining_denoise_steps > 0
            ]
            encoders = [
                v for v in views if v.bucket == bucket and v.stage == STAGE_ENCODE and not v.encode_in_flight
            ]
            if not denoisers or not encoders:
                continue
            den_graphs = [g for g in catalog if g.stage == STAGE_DENOISE and g.matches_bucket(bucket)]
            if not den_graphs:
                continue
            enc_ms, den1_ms, _ = _solo_durations(catalog, bucket)
            if enc_ms <= 0 or den1_ms <= 0:
                continue

            def best_rate(n: int) -> float:
                return max(min(n, g.batch_capacity) / g.duration_ms for g in den_graphs)

            k = len(denoisers)
            q = len(encoders)
            base_rate = best_rate(k)
            if base_rate <= 0:
                continue

            mean_den_rate = (
                sum(
                    self.config.job_value * d.weight / _remaining_solo_ms(d, catalog)
                    + exp(self.prices[d.name].log_price - log(self.prices[d.name].maximum_rate))
                    for d in denoisers
                )
                / k
            )

            for enc in encoders:
                overlap_steps = sum(min(d.remaining_denoise_steps, enc.total_steps) for d in denoisers) / k
                if overlap_steps <= 0:
                    continue
                best_bonus = 0.0
                for added in range(1, q + 1):
                    next_rate = best_rate(k + added)
                    if next_rate <= base_rate:
                        continue
                    added_rate = best_rate(added)
                    # Net unfinished-wait reduction over the exact overlap horizon
                    # after accounting for delaying k active denoisers during encode.
                    net_wait_saved = (
                        overlap_steps
                        * (
                            (k + added) * (k / base_rate)
                            + (added * added) / added_rate
                            - ((k + added) * (k + added)) / next_rate
                        )
                        - k * added * enc_ms
                    )
                    if net_wait_saved <= 0:
                        continue
                    # Convert per-added-encoder GPU time savings into completion value.
                    saved_time_per_enc = (
                        overlap_steps * ((k + added) / added) * (1.0 - base_rate / next_rate) / base_rate
                    )
                    candidate_bonus = mean_den_rate * saved_time_per_enc
                    if candidate_bonus > best_bonus:
                        best_bonus = candidate_bonus
                if best_bonus > 0:
                    bonuses[enc.name] = best_bonus
        return bonuses

    def _base_work_value(
        self,
        view: DiffusionView,
        solo_work_ms: float,
        catalog: tuple[DiffusionGraph, ...],
    ) -> float:
        remaining = _remaining_solo_ms(view, catalog)
        intrinsic = exp(-self.log_scale) * (self.config.job_value * view.weight / remaining) * solo_work_ms
        price = self.prices[view.name]
        fair = price.value(solo_work_ms, self.log_scale)
        return intrinsic + fair

    def _encode_value(
        self,
        view: DiffusionView,
        enc_ms: float,
        catalog: tuple[DiffusionGraph, ...],
        now_ms: float,
    ) -> float:
        base = self._base_work_value(view, enc_ms, catalog)
        unit = exp(-self.log_scale)
        bonus = unit * self._coalesce_bonus.get(view.name, 0.0)
        first_output = 0.0
        if self.config.step_age_price > 0 and self._incumbent_denoise_batch_ms > 0:
            wait_ms = max(0.0, now_ms - view.arrival_ms)
            first_output = (
                unit
                * self.config.step_age_price
                * view.weight
                * self._incumbent_denoise_batch_ms
                * wait_ms
            )
        return base + bonus + first_output

    def _denoise_lane_value(
        self,
        view: DiffusionView,
        den1_ms: float,
        preceding_ms: float,
        horizon_ms: float,
        catalog: tuple[DiffusionGraph, ...],
        now_ms: float,
    ) -> float:
        value = self._base_work_value(view, den1_ms, catalog)
        if view.stage != STAGE_DENOISE:
            return value
        service_ms = max(0.0, horizon_ms - preceding_ms)
        deliv_price = self.delivery_prices.get(view.name)
        if deliv_price is not None and deliv_price.coefficient > 0:
            value += deliv_price.value(service_ms, self.log_scale)
        if self.config.step_age_price > 0:
            age_price = exp(-self.log_scale) * self.config.step_age_price * view.weight
            age_ms = max(0.0, now_ms - view.last_service_ms)
            sigma = self._excluded_wait_ms.get(view.name, 0.0)
            value += age_price * sigma * (age_ms + horizon_ms)
            if service_ms > 0:
                value += age_price * service_ms * (age_ms + (horizon_ms + preceding_ms) / 2.0)
        return value

    def _action_score(
        self,
        action: DiffusionAction,
        views_by_name: dict[str, DiffusionView],
        catalog: tuple[DiffusionGraph, ...],
        now_ms: float,
    ) -> float:
        stage = action.graph.stage
        duration = action.graph.duration_ms
        total = 0.0
        for name in action.requests:
            view = views_by_name[name]
            enc_ms, den1_ms, dec_ms = _solo_durations(catalog, view.bucket)
            if stage == STAGE_ENCODE:
                total += self._encode_value(view, enc_ms, catalog, now_ms)
            elif stage == STAGE_DENOISE:
                total += self._denoise_lane_value(
                    view, den1_ms, 0.0, duration, catalog, now_ms
                )
            elif stage == STAGE_DECODE:
                total += self._base_work_value(view, dec_ms, catalog)
        base_score = total / duration - self._total_age_price * duration / 2.0
        if stage == STAGE_ENCODE and self.config.two_stage_lookahead:
            enc_name = action.requests[0]
            enc_view = views_by_name[enc_name]
            lookahead = self._two_stage_encode_score(
                action, total, enc_view, views_by_name, catalog, now_ms
            )
            if lookahead is not None and lookahead > base_score:
                return lookahead
        return base_score

    def _two_stage_encode_score(
        self,
        encode_action: DiffusionAction,
        encode_value: float,
        enc_view: DiffusionView,
        views_by_name: dict[str, DiffusionView],
        catalog: tuple[DiffusionGraph, ...],
        now_ms: float,
    ) -> float | None:
        """Compound value rate of Encode(e) followed by the best Denoise cohort containing e."""
        bucket = enc_view.bucket
        _, den1_ms, _ = _solo_durations(catalog, bucket)
        if den1_ms <= 0:
            return None
        peers = [
            v
            for v in views_by_name.values()
            if v.bucket == bucket and v.stage == STAGE_DENOISE and v.remaining_denoise_steps > 0
        ]
        if not peers:
            return None
        encode_ms = encode_action.graph.duration_ms
        best: float | None = None
        for graph in catalog:
            if graph.stage != STAGE_DENOISE or not graph.matches_bucket(bucket):
                continue
            if graph.batch_capacity < 2:
                continue
            horizon_ms = encode_ms + graph.duration_ms
            enc_den_val = self._denoise_lane_value(
                enc_view, den1_ms, encode_ms, horizon_ms, catalog, now_ms
            )
            peer_vals = sorted(
                (
                    self._denoise_lane_value(p, den1_ms, encode_ms, horizon_ms, catalog, now_ms)
                    for p in peers
                ),
                reverse=True,
            )
            max_peers = min(len(peer_vals), graph.batch_capacity - 1)
            for count in range(1, max_peers + 1):
                batch_size = count + 1
                # Batching reduces mean completion time over serial B=1 only when
                # t_b < ((b + 1) / 2) * t_1.
                if graph.duration_ms >= 0.5 * (batch_size + 1) * den1_ms:
                    continue
                combined_val = encode_value + enc_den_val + sum(peer_vals[:count])
                rate = combined_val / horizon_ms - self._total_age_price * horizon_ms / 2.0
                if best is None or rate > best:
                    best = rate
        return best

    def choose(
        self,
        views: list[DiffusionView],
        catalog: tuple[DiffusionGraph, ...],
        now_ms: float,
        *,
        allow_encode: bool = True,
        allow_denoise: bool = True,
        allow_decode: bool = True,
        allow_barrier: bool = True,
    ) -> DiffusionAction | None:
        if not views:
            return None
        self._ensure_prices(views)
        views_by_name = {v.name: v for v in views}
        self._coalesce_bonus = self._compute_coalescing_bonuses(views, catalog)
        self._excluded_wait_ms, self._incumbent_denoise_batch_ms = (
            self._delivery_references(views, catalog)
        )

        # Compute numerical scaling anchor matching UtilityScheduler.
        scale_terms = [0.0, log(self.config.job_value)]
        if self.config.step_age_price > 0:
            scale_terms.append(log(self.config.step_age_price))
        for bonus in self._coalesce_bonus.values():
            if bonus > 0:
                scale_terms.append(log(bonus))
        for price in list(self.prices.values()) + list(self.delivery_prices.values()):
            if price.coefficient > 0:
                scale_terms.append(price.log_price - log(price.maximum_rate))
        self.log_scale = max(scale_terms)
        unit = exp(-self.log_scale)
        self._total_age_price = (
            sum(
                unit * self.config.step_age_price * v.weight
                for v in views
                if v.stage == STAGE_DENOISE and v.remaining_denoise_steps > 0
            )
            if self.config.step_age_price > 0
            else 0.0
        )

        decode_candidates: list[DiffusionAction] = []
        if allow_decode and allow_barrier:
            for view in views:
                if view.stage == STAGE_DECODE and not view.decode_in_flight:
                    for graph in catalog:
                        if graph.stage == STAGE_DECODE and graph.matches_bucket(view.bucket):
                            decode_candidates.append(DiffusionAction(graph, (view.name,)))

        # Terminal retirement: ready Decode launches free slots and complete jobs
        # strictly faster without delaying remaining denoise cohorts.
        if self.config.terminal_decode_priority and decode_candidates:
            return self._select_best(decode_candidates, views_by_name, catalog, now_ms)

        candidates: list[DiffusionAction] = list(decode_candidates)

        if allow_encode:
            for view in views:
                if view.stage == STAGE_ENCODE and not view.encode_in_flight:
                    for graph in catalog:
                        if graph.stage == STAGE_ENCODE and graph.matches_bucket(view.bucket):
                            candidates.append(DiffusionAction(graph, (view.name,)))

        if allow_denoise:
            by_bucket: dict[str, list[DiffusionView]] = {}
            for view in views:
                if view.stage == STAGE_DENOISE and view.remaining_denoise_steps > 0:
                    by_bucket.setdefault(view.bucket, []).append(view)
            for bucket, ready in by_bucket.items():
                _, den1_ms, _ = _solo_durations(catalog, bucket)
                if den1_ms <= 0:
                    continue
                pool_base = ready if allow_barrier else [v for v in ready if v.remaining_denoise_steps > 1]
                if not pool_base:
                    continue
                for graph in catalog:
                    if graph.stage != STAGE_DENOISE or not graph.matches_bucket(bucket):
                        continue
                    ranked = sorted(
                        pool_base,
                        key=lambda v: (
                            -self._denoise_lane_value(
                                v, den1_ms, 0.0, graph.duration_ms, catalog, now_ms
                            ),
                            v.arrival_ms,
                            v.name,
                        ),
                    )
                    max_b = min(len(ranked), graph.batch_capacity)
                    for b in range(1, max_b + 1):
                        cohort = tuple(v.name for v in ranked[:b])
                        action = DiffusionAction(graph, cohort)
                        if not allow_barrier and _action_requires_barrier(action, views_by_name):
                            continue
                        candidates.append(action)

        if not candidates:
            return None
        return self._select_best(candidates, views_by_name, catalog, now_ms)

    def _select_best(
        self,
        actions: list[DiffusionAction],
        views_by_name: dict[str, DiffusionView],
        catalog: tuple[DiffusionGraph, ...],
        now_ms: float,
    ) -> DiffusionAction:
        return min(
            actions,
            key=lambda a: (
                -round(self._action_score(a, views_by_name, catalog, now_ms), 12),
                min(views_by_name[n].arrival_ms for n in a.requests),
                a.graph.duration_ms,
                a.graph.batch_capacity,
                a.graph.name,
                a.requests,
            ),
        )

    def observe(
        self,
        duration_ms: float,
        action: DiffusionAction,
        solo_work_ms: dict[str, float],
        active_names: set[str],
    ) -> None:
        self.prices = {n: p for n, p in self.prices.items() if n in active_names}
        self.delivery_prices = {
            n: p for n, p in self.delivery_prices.items() if n in active_names
        }
        served = set(action.requests)
        for name, price in self.prices.items():
            delivered = solo_work_ms.get(name, 0.0)
            price.observe(
                duration_ms,
                delivered,
                self.config.adaptation_ms,
                history=self.config.rate_history,
            )
        is_denoise = action.graph.stage == STAGE_DENOISE
        for name, price in self.delivery_prices.items():
            price.observe(
                duration_ms,
                duration_ms if (is_denoise and name in served) else 0.0,
                self.config.adaptation_ms,
                history=self.config.rate_history,
            )


class NaiveLlmDiffusionScheduler:
    """Diffusion adapter using Helios LLM UtilityScheduler defaults directly.

    Applies token_fairness = 16, delivery_fairness = 4, age_price = 0.1,
    adaptation_ms = 100, decode_value = 64, and rate_history = "service" to
    diffusion stages (Encode as prefill, Denoise/Decode steps as token
    deliveries) to quantify the TTFC degradation from streaming-token fairness.
    """

    def __init__(
        self,
        *,
        token_fairness: float = 16.0,
        delivery_fairness: float = 4.0,
        age_price: float = 0.1,
        adaptation_ms: float = 100.0,
        decode_value: float = 64.0,
        rate_history: str = "service",
    ):
        self.token_fairness = token_fairness
        self.delivery_fairness = delivery_fairness
        self.age_price = age_price
        self.adaptation_ms = adaptation_ms
        self.decode_value = decode_value
        self.rate_history = rate_history
        self.token_prices: dict[str, ServicePrice] = {}
        self.delivery_prices: dict[str, ServicePrice] = {}
        self.log_scale = 0.0

    def _prepare(self, views: list[DiffusionView], catalog: tuple[DiffusionGraph, ...]) -> None:
        live = {v.name for v in views}
        self.token_prices = {n: p for n, p in self.token_prices.items() if n in live}
        self.delivery_prices = {n: p for n, p in self.delivery_prices.items() if n in live}
        active_count = max(1, len(views))
        for view in views:
            _, den1_ms, _ = _solo_durations(catalog, view.bucket)
            max_rate = 1.0 / max(den1_ms, 1e-6)
            if view.name not in self.token_prices:
                self.token_prices[view.name] = ServicePrice.initial(
                    self.token_fairness * view.weight, max_rate, active_count
                )
            else:
                self.token_prices[view.name].rebase(max_rate)
            if view.stage != STAGE_ENCODE and view.name not in self.delivery_prices:
                self.delivery_prices[view.name] = ServicePrice.initial(
                    self.delivery_fairness * view.weight, 1.0, active_count
                )
        scale_terms = [
            0.0,
            log(self.decode_value),
            log(self.age_price) if self.age_price > 0 else float("-inf"),
        ]
        for p in list(self.token_prices.values()) + list(self.delivery_prices.values()):
            if p.coefficient > 0:
                scale_terms.append(p.log_price - log(p.maximum_rate))
        self.log_scale = max(scale_terms)

    def _score_action(
        self,
        action: DiffusionAction,
        views: list[DiffusionView],
        views_by_name: dict[str, DiffusionView],
        now_ms: float,
    ) -> float:
        duration = action.graph.duration_ms
        unit = exp(-self.log_scale)
        reward = 0.0
        decoders = [v for v in views if v.stage != STAGE_ENCODE]
        decoding = len(decoders)
        for name in action.requests:
            view = views_by_name[name]
            is_delivery = action.graph.stage != STAGE_ENCODE
            work = self.decode_value * view.weight if is_delivery else view.weight
            reward += unit * work
            reward += self.token_prices[name].value(1.0, self.log_scale)
            if is_delivery and name in self.delivery_prices:
                reward += self.delivery_prices[name].value(duration, self.log_scale)
            if is_delivery and self.age_price > 0 and decoding > 0:
                age = max(0.0, now_ms - view.last_service_ms)
                served = min(decoding, action.graph.batch_capacity)
                excluded_wait = max(0, decoding - served) * (duration / max(1, served))
                reward += unit * self.age_price * view.weight * (
                    excluded_wait * (age + duration) + duration * (age + duration / 2.0)
                )
        if self.age_price > 0 and decoding > 0:
            reward -= unit * self.age_price * (duration * duration / 2.0) * sum(v.weight for v in decoders)
        return reward / duration

    def choose(
        self,
        views: list[DiffusionView],
        catalog: tuple[DiffusionGraph, ...],
        now_ms: float,
        *,
        allow_encode: bool = True,
        allow_denoise: bool = True,
        allow_decode: bool = True,
        allow_barrier: bool = True,
    ) -> DiffusionAction | None:
        if not views:
            return None
        self._prepare(views, catalog)
        views_by_name = {v.name: v for v in views}
        candidates: list[DiffusionAction] = []
        if allow_encode:
            for v in views:
                if v.stage == STAGE_ENCODE and not v.encode_in_flight:
                    for g in catalog:
                        if g.stage == STAGE_ENCODE and g.matches_bucket(v.bucket):
                            candidates.append(DiffusionAction(g, (v.name,)))
        if allow_decode and allow_barrier:
            for v in views:
                if v.stage == STAGE_DECODE and not v.decode_in_flight:
                    for g in catalog:
                        if g.stage == STAGE_DECODE and g.matches_bucket(v.bucket):
                            candidates.append(DiffusionAction(g, (v.name,)))
        if allow_denoise:
            by_bucket: dict[str, list[DiffusionView]] = {}
            for v in views:
                if v.stage == STAGE_DENOISE and v.remaining_denoise_steps > 0:
                    by_bucket.setdefault(v.bucket, []).append(v)
            for bucket, ready in by_bucket.items():
                for g in catalog:
                    if g.stage != STAGE_DENOISE or not g.matches_bucket(bucket):
                        continue
                    pool = ready if allow_barrier else [v for v in ready if v.remaining_denoise_steps > 1]
                    if not pool:
                        continue
                    ranked = sorted(
                        pool,
                        key=lambda v: (
                            -self._score_action(DiffusionAction(g, (v.name,)), views, views_by_name, now_ms),
                            v.arrival_ms,
                            v.name,
                        ),
                    )
                    for b in range(1, min(len(ranked), g.batch_capacity) + 1):
                        action = DiffusionAction(g, tuple(v.name for v in ranked[:b]))
                        if not allow_barrier and _action_requires_barrier(action, views_by_name):
                            continue
                        candidates.append(action)
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda a: (
                -self._score_action(a, views, views_by_name, now_ms),
                a.graph.duration_ms,
                a.graph.name,
                a.requests,
            ),
        )

    def observe(
        self,
        duration_ms: float,
        action: DiffusionAction,
        solo_work_ms: dict[str, float],
        active_names: set[str],
    ) -> None:
        self.token_prices = {n: p for n, p in self.token_prices.items() if n in active_names}
        self.delivery_prices = {n: p for n, p in self.delivery_prices.items() if n in active_names}
        served = set(action.requests)
        for name, price in self.token_prices.items():
            price.observe(
                duration_ms,
                1.0 if name in served else 0.0,
                self.adaptation_ms,
                history=self.rate_history,
            )
        is_delivery = action.graph.stage != STAGE_ENCODE
        for name, price in self.delivery_prices.items():
            price.observe(
                duration_ms,
                duration_ms if (is_delivery and name in served) else 0.0,
                self.adaptation_ms,
                history=self.rate_history,
            )


@dataclass
class _ReqState:
    request: DiffusionRequest
    stage: str
    completed_steps: int = 0
    scheduled_steps: int = 0
    last_service_ms: float = 0.0
    encode_in_flight: bool = False
    decode_in_flight: bool = False
    completion_ms: float | None = None

    def view(self) -> DiffusionView:
        r = self.request
        return DiffusionView(
            name=r.name,
            bucket=r.bucket,
            stage=self.stage,
            completed_steps=self.completed_steps,
            scheduled_steps=self.scheduled_steps,
            total_steps=r.steps,
            needs_decode=r.needs_decode,
            arrival_ms=r.arrival_ms,
            last_service_ms=self.last_service_ms,
            weight=r.weight,
            encode_in_flight=self.encode_in_flight,
            decode_in_flight=self.decode_in_flight,
        )


@dataclass
class _InFlightFrame:
    action: DiffusionAction
    start_ms: float
    end_ms: float
    barrier: bool
    pipelined: bool
    solo_work_ms: dict[str, float]


def run_diffusion(
    requests: list[DiffusionRequest] | tuple[DiffusionRequest, ...],
    catalog: tuple[DiffusionGraph, ...],
    scheduler: DiffusionPolicy,
    *,
    horizon_ms: float = 120_000.0,
    max_steps: int = 100_000,
    pipeline_depth: int = 1,
    launch_gap_ms: float = 0.0,
    d2h_ms: float = 0.0,
) -> DiffusionResult:
    """Run a discrete-event diffusion serving simulation.

    Supports single-frame execution (pipeline_depth = 1) and two-frame
    pipelining with trailing-barrier chaining on step N-1 (pipeline_depth = 2).
    When d2h_ms > 0, Decode completions launch an asynchronous rank-0 RGB D2H
    transfer that occupies the single RGB buffer for d2h_ms while allowing
    non-Decode GPU compute on other requests to overlap.
    """
    reqs = list(requests)
    if len({r.name for r in reqs}) != len(reqs):
        raise ValueError("request names must be unique")
    if not isfinite(horizon_ms) or horizon_ms <= 0 or max_steps < 1:
        raise ValueError("simulation limits must be positive and finite")
    if pipeline_depth not in (1, 2):
        raise ValueError("pipeline_depth must be 1 or 2")
    if not isfinite(launch_gap_ms) or launch_gap_ms < 0:
        raise ValueError("launch_gap_ms must be finite and nonnegative")
    if not isfinite(d2h_ms) or d2h_ms < 0:
        raise ValueError("d2h_ms must be finite and nonnegative")

    states: dict[str, _ReqState] = {}
    for r in reqs:
        init_stage = STAGE_ENCODE if r.needs_encode else STAGE_DENOISE
        states[r.name] = _ReqState(r, init_stage, last_service_ms=r.arrival_ms)

    in_flight: deque[_InFlightFrame] = deque()
    rgb_buf_busy_until: float | None = None
    rgb_buf_owner: str | None = None
    now = 0.0
    busy = 0.0
    trace: list[dict] = []

    def complete_d2h_if_ready(current_ms: float) -> None:
        nonlocal rgb_buf_owner, rgb_buf_busy_until
        if rgb_buf_owner is not None and rgb_buf_busy_until is not None and current_ms >= rgb_buf_busy_until:
            owner_state = states[rgb_buf_owner]
            owner_state.decode_in_flight = False
            owner_state.stage = STAGE_DONE
            owner_state.completion_ms = rgb_buf_busy_until
            rgb_buf_owner = None
            rgb_buf_busy_until = None

    def try_commit(current_ms: float) -> bool:
        nonlocal rgb_buf_owner
        if len(in_flight) >= pipeline_depth:
            return False
        if any(frame.barrier for frame in in_flight):
            return False
        if len(trace) + len(in_flight) >= max_steps:
            raise RuntimeError("simulation exceeded the graph launch limit")

        active = [
            s
            for s in states.values()
            if s.completion_ms is None
            and s.stage != STAGE_DONE
            and s.request.arrival_ms <= current_ms
            and s.request.name != rgb_buf_owner
        ]
        if not active:
            return False
        views = [s.view() for s in active]
        views_by_name = {v.name: v for v in views}

        queue_empty = len(in_flight) == 0
        # Trailing-barrier chaining: step N-1 (barrier = True) may occupy frame 1
        # only when frame 0 is a non-barrier Denoise submission.
        allow_barrier = queue_empty or (
            in_flight[0].action.graph.stage == STAGE_DENOISE and not in_flight[0].barrier
        )
        allow_decode = queue_empty and rgb_buf_owner is None
        action = scheduler.choose(
            views,
            catalog,
            current_ms,
            allow_encode=True,
            allow_denoise=True,
            allow_decode=allow_decode,
            allow_barrier=allow_barrier,
        )
        if action is None:
            return False

        barrier = _action_requires_barrier(action, views_by_name)
        if barrier and not allow_barrier:
            raise RuntimeError("policy returned a barrier action when barrier chaining is disallowed")
        if action.graph.stage == STAGE_DECODE and not allow_decode:
            raise RuntimeError("policy returned Decode while queue or RGB buffer was occupied")

        pipelined = not queue_empty
        start = in_flight[-1].end_ms if pipelined else current_ms + (launch_gap_ms if trace else 0.0)
        end = start + action.graph.duration_ms
        solo_work: dict[str, float] = {}
        for name in action.requests:
            st = states[name]
            enc_ms, den1_ms, dec_ms = _solo_durations(catalog, st.request.bucket)
            if action.graph.stage == STAGE_ENCODE:
                st.encode_in_flight = True
                solo_work[name] = enc_ms
            elif action.graph.stage == STAGE_DENOISE:
                st.scheduled_steps += 1
                solo_work[name] = den1_ms
            elif action.graph.stage == STAGE_DECODE:
                st.decode_in_flight = True
                rgb_buf_owner = name
                rgb_buf_busy_until = None
                solo_work[name] = dec_ms

        in_flight.append(_InFlightFrame(action, start, end, barrier, pipelined, solo_work))
        return True

    while now < horizon_ms:
        complete_d2h_if_ready(now)
        unfinished = [s for s in states.values() if s.completion_ms is None]
        if not unfinished:
            break

        # Fill available pipeline slots at current time.
        while len(in_flight) < pipeline_depth:
            if not try_commit(now):
                break

        if in_flight:
            # Advance to earliest event: oldest frame completion or RGB D2H completion.
            head = in_flight[0]
            next_t = head.end_ms
            if (
                rgb_buf_owner is not None
                and rgb_buf_busy_until is not None
                and rgb_buf_busy_until > now
                and rgb_buf_busy_until < next_t
            ):
                now = min(rgb_buf_busy_until, horizon_ms)
                complete_d2h_if_ready(now)
                continue

            frame = in_flight.popleft()
            now = frame.end_ms
            busy += frame.action.graph.duration_ms
            complete_d2h_if_ready(now)

            for name in frame.action.requests:
                st = states[name]
                st.last_service_ms = now
                if frame.action.graph.stage == STAGE_ENCODE:
                    st.encode_in_flight = False
                    st.stage = STAGE_DENOISE
                elif frame.action.graph.stage == STAGE_DENOISE:
                    st.completed_steps += 1
                    if st.completed_steps >= st.request.steps:
                        if st.request.needs_decode:
                            st.stage = STAGE_DECODE
                        else:
                            st.stage = STAGE_DONE
                            st.completion_ms = now
                elif frame.action.graph.stage == STAGE_DECODE:
                    if d2h_ms > 0:
                        rgb_buf_busy_until = now + d2h_ms
                    else:
                        st.decode_in_flight = False
                        st.stage = STAGE_DONE
                        st.completion_ms = now
                        rgb_buf_owner = None

            trace.append(
                {
                    "start_ms": frame.start_ms,
                    "end_ms": frame.end_ms,
                    "graph": frame.action.graph.name,
                    "stage": frame.action.graph.stage,
                    "batch_size": len(frame.action.requests),
                    "duration_ms": frame.action.graph.duration_ms,
                    "barrier": frame.barrier,
                    "pipelined": frame.pipelined,
                    "requests": list(frame.action.requests),
                }
            )
            active_after = {
                s.request.name
                for s in states.values()
                if s.completion_ms is None
                and s.stage != STAGE_DONE
                and s.request.arrival_ms <= now
                and s.request.name != rgb_buf_owner
            }
            scheduler.observe(
                frame.action.graph.duration_ms,
                frame.action,
                frame.solo_work_ms,
                active_after,
            )
        else:
            # No launchable work right now; jump to next arrival or pending D2H finish.
            next_events: list[float] = []
            future_arrivals = [
                s.request.arrival_ms for s in unfinished if s.request.arrival_ms > now
            ]
            if future_arrivals:
                next_events.append(min(future_arrivals))
            if rgb_buf_owner is not None and rgb_buf_busy_until is not None and rgb_buf_busy_until > now:
                next_events.append(rgb_buf_busy_until)
            if not next_events:
                break
            now = min(min(next_events), horizon_ms)

    complete_d2h_if_ready(now)

    rows = []
    completed_ttfcs: list[float] = []
    weighted_ttfc_sum = 0.0
    for st in states.values():
        r = st.request
        ttfc = (st.completion_ms - r.arrival_ms) if st.completion_ms is not None else None
        if ttfc is not None:
            completed_ttfcs.append(ttfc)
            weighted_ttfc_sum += r.weight * ttfc
        rows.append(
            {
                "name": r.name,
                "bucket": r.bucket,
                "steps": r.steps,
                "arrival_ms": r.arrival_ms,
                "completed_steps": st.completed_steps,
                "completion_ms": st.completion_ms,
                "ttfc_ms": ttfc,
                "unfinished": st.completion_ms is None,
            }
        )

    denoise_events = [e for e in trace if e["stage"] == STAGE_DENOISE]
    batched_denoise = sum(1 for e in denoise_events if e["batch_size"] > 1)
    mean_batch = (
        sum(e["batch_size"] for e in denoise_events) / len(denoise_events)
        if denoise_events
        else 0.0
    )
    step_times: dict[str, list[float]] = {}
    for event in denoise_events:
        for name in event["requests"]:
            step_times.setdefault(name, []).append(event["end_ms"])
    inter_step_gaps = [
        t2 - t1
        for times in step_times.values()
        for t1, t2 in zip(times, times[1:])
    ]
    ttfs_values = [
        times[0] - states[name].request.arrival_ms
        for name, times in step_times.items()
        if times
    ]
    summary = {
        "elapsed_ms": now,
        "busy_ms": busy,
        "launches": len(trace),
        "completed": len(completed_ttfcs),
        "unfinished": sum(1 for r in rows if r["unfinished"]),
        "mean_ttfc_ms": sum(completed_ttfcs) / len(completed_ttfcs) if completed_ttfcs else 0.0,
        "p50_ttfc_ms": _percentile(completed_ttfcs, 0.50),
        "p95_ttfc_ms": _percentile(completed_ttfcs, 0.95),
        "p99_ttfc_ms": _percentile(completed_ttfcs, 0.99),
        "max_ttfc_ms": max(completed_ttfcs, default=0.0),
        "max_inter_step_gap_ms": max(inter_step_gaps, default=0.0),
        "max_ttfs_ms": max(ttfs_values, default=0.0),
        "weighted_ttfc_sum_ms": weighted_ttfc_sum,
        "total_denoise_launches": len(denoise_events),
        "batched_denoise_launches": batched_denoise,
        "mean_denoise_batch": mean_batch,
        "pipelined_launches": sum(1 for e in trace if e["pipelined"]),
    }
    return DiffusionResult(summary, rows, trace)


def diffusion_catalog(
    *,
    buckets: tuple[str, ...] = ("1024x1024",),
    denoise_ms_by_batch: dict[int, float] | None = None,
    encode_ms: float = 80.0,
    decode_ms: float = 100.0,
) -> tuple[DiffusionGraph, ...]:
    """Build a synthetic diffusion prepared-graph catalog across resolution buckets."""
    by_batch = denoise_ms_by_batch or {1: 50.0}
    graphs: list[DiffusionGraph] = [
        DiffusionGraph("encode-b1", STAGE_ENCODE, encode_ms, batch_capacity=1, bucket=None)
    ]
    for bucket in buckets:
        for batch, duration in sorted(by_batch.items()):
            graphs.append(
                DiffusionGraph(
                    f"denoise-{bucket}-b{batch}",
                    STAGE_DENOISE,
                    duration,
                    batch_capacity=batch,
                    bucket=bucket,
                )
            )
        graphs.append(
            DiffusionGraph(
                f"decode-{bucket}-b1",
                STAGE_DECODE,
                decode_ms,
                batch_capacity=1,
                bucket=bucket,
            )
        )
    return tuple(graphs)


def workload_a_identical_b1_burst(
    count: int = 4, steps: int = 28
) -> tuple[list[DiffusionRequest], tuple[DiffusionGraph, ...]]:
    """Workload A: simultaneous identical requests on a B=1 catalog."""
    catalog = diffusion_catalog(denoise_ms_by_batch={1: 50.0})
    requests = [DiffusionRequest(f"req-{i}", steps=steps, arrival_ms=0.0) for i in range(count)]
    return requests, catalog


def workload_b1_mixed_burst() -> tuple[list[DiffusionRequest], tuple[DiffusionGraph, ...]]:
    """Workload B1: mixed 6-step and 28-step simultaneous B=1 burst."""
    catalog = diffusion_catalog(denoise_ms_by_batch={1: 50.0})
    requests = [
        DiffusionRequest("long-0", steps=28, arrival_ms=0.0),
        DiffusionRequest("long-1", steps=28, arrival_ms=0.0),
        DiffusionRequest("short-0", steps=6, arrival_ms=0.0),
        DiffusionRequest("short-1", steps=6, arrival_ms=0.0),
    ]
    return requests, catalog


def workload_b2_starvation_stress(
    *, short_count: int = 24, interarrival_ms: float = 500.0
) -> tuple[list[DiffusionRequest], tuple[DiffusionGraph, ...]]:
    """Workload B2: 28-step requests contending with continuous 6-step arrivals."""
    catalog = diffusion_catalog(denoise_ms_by_batch={1: 50.0})
    requests = [
        DiffusionRequest("long-0", steps=28, arrival_ms=0.0),
        DiffusionRequest("long-1", steps=28, arrival_ms=0.0),
    ]
    for i in range(short_count):
        requests.append(
            DiffusionRequest(f"short-{i}", steps=6, arrival_ms=interarrival_ms * (i + 1))
        )
    return requests, catalog


def workload_c_scaling(
    *, strong: bool = True, count: int = 4, steps: int = 28, stagger_ms: float = 0.0
) -> tuple[list[DiffusionRequest], tuple[DiffusionGraph, ...]]:
    """Workload C: B=1 + B>1 catalog under strong or weak batch scaling."""
    if strong:
        denoise = {1: 50.0, 2: 60.0, 4: 85.0}
    else:
        denoise = {1: 50.0, 2: 96.0, 4: 192.0}
    catalog = diffusion_catalog(denoise_ms_by_batch=denoise)
    requests = [
        DiffusionRequest(f"req-{i}", steps=steps, arrival_ms=stagger_ms * i)
        for i in range(count)
    ]
    return requests, catalog


def workload_d_buckets(
    *, shared: bool = True, steps: int = 28
) -> tuple[list[DiffusionRequest], tuple[DiffusionGraph, ...]]:
    """Workload D: four requests in shared versus disjoint resolution buckets."""
    buckets = ("1024x1024", "768x1344", "1344x768", "512x512")
    catalog = diffusion_catalog(
        buckets=buckets, denoise_ms_by_batch={1: 50.0, 2: 60.0, 4: 85.0}
    )
    if shared:
        requests = [
            DiffusionRequest(f"req-{i}", steps=steps, bucket="1024x1024", arrival_ms=0.0)
            for i in range(4)
        ]
    else:
        requests = [
            DiffusionRequest(f"req-{i}", steps=steps, bucket=buckets[i], arrival_ms=0.0)
            for i in range(4)
        ]
    return requests, catalog
