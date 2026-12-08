# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Maximum expected useful work per millisecond over prepared graph choices."""

from collections.abc import Callable

from .model import Action, Graph, Lane, Value, View, expected_output


def _select_packed_prefill_lanes(
    prefills: list[View],
    graph: Graph,
    reward: Callable[[Lane, Graph], float],
) -> tuple[Lane, ...] | None:
    """Two-order greedy cohort selection mirroring Helios select_packed_prefill_cohort."""
    if len(prefills) < 2:
        return None
    offers = []
    for view in prefills:
        tokens = min(view.remaining_prefill, graph.prefill_capacity)
        if tokens <= 0:
            continue
        emitted = float(tokens == view.remaining_prefill)
        lane = Lane(view.name, tokens, 0, emitted, view.weight)
        offers.append((view, lane, reward(lane, graph)))
    if len(offers) < 2:
        return None
    min1_tokens = 0
    min1_index = -1
    min2_tokens = 0
    for index, (_, lane, _) in enumerate(offers):
        tokens = lane.prefill
        if min1_index < 0 or tokens < min1_tokens:
            min2_tokens = min1_tokens if min1_index >= 0 else 0
            min1_tokens = tokens
            min1_index = index
        elif min2_tokens == 0 or tokens < min2_tokens:
            min2_tokens = tokens
    pairable = [
        offer
        for index, offer in enumerate(offers)
        if offer[1].prefill + (min2_tokens if index == min1_index else min1_tokens)
        <= graph.packed_token_capacity
    ]
    if len(pairable) < 2:
        return None
    best: tuple[float, int, int, tuple[str, ...], tuple[Lane, ...]] | None = None
    for by_density in (False, True):
        ordered = sorted(
            pairable,
            key=lambda item: (
                -(item[2] / item[1].prefill) if by_density else -item[2],
                -item[2],
                item[1].prefill,
                item[0].last_service_ms,
                item[0].name,
            ),
        )
        chosen: list[Lane] = []
        total_tokens = 0
        total_val = 0.0
        for _, lane, val in ordered:
            if len(chosen) == graph.prefill_batch_capacity:
                break
            if total_tokens + lane.prefill > graph.packed_token_capacity:
                continue
            chosen.append(lane)
            total_tokens += lane.prefill
            total_val += val
        if len(chosen) < 2:
            continue
        names = tuple(lane.name for lane in chosen)
        key = (total_val, len(chosen), total_tokens)
        if best is None or key > best[:3] or (key == best[:3] and names < best[3]):
            best = (total_val, len(chosen), total_tokens, names, tuple(chosen))
    return None if best is None else best[4]


def candidates(views: list[View], catalog: tuple[Graph, ...], value: Value,
               *, lane_value: Callable[[Lane, Graph], float] | None = None) -> list[Action]:
    if len({v.name for v in views}) != len(views):
        raise ValueError("request names must be unique")
    prefills = [v for v in views if v.remaining_prefill]
    decodes = [v for v in views if not v.remaining_prefill]
    actions = []
    reward = lane_value if lane_value is not None else lambda lane, graph: lane.useful_work(value)
    for graph in catalog:
        if graph.prefill_batch_capacity >= 2:
            chosen = _select_packed_prefill_lanes(prefills, graph, reward)
            if chosen:
                actions.append(Action(graph, chosen))
            continue
        rows = []
        if graph.decode_capacity:
            for view in decodes:
                width = min(graph.width, view.output_budget)
                emitted = expected_output(view.acceptance, width)
                rows.append((view, Lane(view.name, 0, width, emitted, view.weight)))
            # Shape cost is fixed: its optimal subset contains the largest
            # weighted contributions. Empty physical rows earn no work.
            rows.sort(key=lambda row: (-reward(row[1], graph), row[0].last_service_ms, row[0].name))
            rows = [lane for _, lane in rows[:graph.decode_capacity]]
        for view in [None, *prefills] if graph.prefill_capacity else [None]:
            lanes = list(rows)
            if view is not None:
                tokens = min(view.remaining_prefill, graph.prefill_capacity)
                emitted = float(tokens == view.remaining_prefill)
                lanes.append(Lane(view.name, tokens, 0, emitted, view.weight))
            if lanes:
                actions.append(Action(graph, tuple(lanes)))
    return actions


def rank(views: list[View], catalog: tuple[Graph, ...], value: Value) -> list[Action]:
    clocks = {view.name: view.last_service_ms for view in views}
    return sorted(candidates(views, catalog, value), key=lambda a: (
        -a.score(value), a.graph.duration_ms,
        min(clocks[lane.name] for lane in a.lanes),
        (a.graph.packed_token_capacity or a.graph.prefill_capacity)
        + a.graph.decode_capacity * a.graph.width,
        a.graph.name, tuple(lane.name for lane in a.lanes),
    ))


def choose(views: list[View], catalog: tuple[Graph, ...], value: Value) -> Action:
    ranked = rank(views, catalog, value)
    if not ranked:
        raise ValueError("the prepared catalog cannot advance a live request")
    return ranked[0]
