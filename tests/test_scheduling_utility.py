# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from itertools import combinations
from math import exp, isfinite, log
from random import Random

import pytest

from scripts.scheduling_sim.analysis import fair_allocation
from scripts.scheduling_sim.model import Action, Graph, Lane, Request, Value, View, expected_output
from scripts.scheduling_sim.simulator import run
from scripts.scheduling_sim.utility import ServicePrice, UtilityConfig, UtilityScheduler
from scripts.scheduling_sim.workloads import catalog, gb10_catalog, prefill_storm_gb10, workloads


def scheduler(*, beta=64, token=4, delivery=4, age=0, adaptation=100):
    return UtilityScheduler(Value(beta), UtilityConfig(token, delivery, adaptation, age))


def test_rate_update_uses_elapsed_time_and_actual_service():
    price = ServicePrice.initial(3, 10, 2)
    price.observe(20, 60, 100)
    assert exp(price.log_fraction) == pytest.approx(exp(-0.2) * 0.5 + (1 - exp(-0.2)) * 0.3)
    before = price.log_price
    price.observe(200, 0, 100)
    assert price.log_price == pytest.approx(before + 2)


def test_equal_rate_intervals_compose_without_launch_count_bias():
    whole = ServicePrice.initial(1, 10, 3)
    pieces = replace(whole)
    whole.observe(60, 120, 100)
    for duration in (3, 7, 19, 31):
        pieces.observe(duration, duration * 2, 100)
    assert whole.log_fraction == pytest.approx(pieces.log_fraction)


def test_cumulative_history_is_the_actual_time_weighted_service_mean():
    price = ServicePrice.initial(3, 10, 2)
    price.observe(20, 60, 100, history="cumulative")
    price.observe(180, 0, 100, history="cumulative")
    assert exp(price.log_fraction) == pytest.approx((100 / 2 + 60 / 10) / (100 + 200))
    assert price.elapsed_ms == 200


def test_cumulative_history_does_not_exponentiate_an_unavoidable_round_of_long_prefills():
    cumulative = ServicePrice.initial(4, 4096 / 66, 16)
    exponential = replace(cumulative)
    cumulative.observe(15 * 66, 0, 100, history="cumulative")
    exponential.observe(15 * 66, 0, 100)
    initial = log(4 * 16)
    assert cumulative.log_price - initial == pytest.approx(log(10.9))
    assert exponential.log_price - initial == pytest.approx(9.9)


def test_service_history_integrates_entropy_dual_descent():
    price = ServicePrice.initial(3, 10, 2)
    price.observe(20, 60, 100, history="service")
    expected_inverse = exp(-0.06) * 2 + (1 - exp(-0.06)) / 0.3
    assert exp(-price.log_fraction) == pytest.approx(expected_inverse)
    before = exp(price.log_price)
    price.observe(200, 0, 100, history="service")
    assert exp(price.log_price) == pytest.approx(before + 6)


def test_service_history_composes_equal_rate_intervals():
    whole = ServicePrice.initial(1, 10, 3)
    pieces = replace(whole)
    whole.observe(60, 120, 100, history="service")
    for duration in (3, 7, 19, 31):
        pieces.observe(duration, duration * 2, 100, history="service")
    assert whole.log_fraction == pytest.approx(pieces.log_fraction)


def test_service_history_prices_a_round_of_long_prefills_linearly():
    price = ServicePrice.initial(4, 4096 / 66, 16)
    price.observe(15 * 66, 0, 100, history="service")
    assert exp(price.log_price) == pytest.approx(4 * (16 + 9.9))


def test_long_unserviced_interval_has_finite_scores_and_recovers_after_service():
    policy = scheduler()
    views = [View("a", 0, 4096, (1.0,) * 7), View("b", 0, 4096, (1.0,) * 7)]
    graphs = (Graph("decode", 30, decode_capacity=1, width=8),)
    policy.prepare(views, graphs)
    policy.observe(100_000, [{"request": "a", "prefill": 0, "emitted": 8}])
    action = policy.choose(views, graphs, 100_000)
    assert action.lanes[0].name == "b"
    assert 0 < policy.score(action) < 1
    policy.observe(30, [{"request": "b", "prefill": 0, "emitted": 8}])
    assert policy.choose(views, graphs, 100_030).lanes[0].name == "a"


@pytest.mark.parametrize("count", [1, 2, 16])
@pytest.mark.parametrize("age_price", [0, 0.01, 1000])
def test_prefill_only_keeps_efficient_full_chunks_without_a_chunk_clock(count, age_price):
    policy = scheduler(age=age_price)
    views = [View(f"p{i}", 32768, 4096, (1.0,) * 7) for i in range(count)]
    for step in range(8):
        action = policy.choose(views, catalog(), step * 66)
        assert action.graph.prefill_capacity == 4096
        lane = action.lanes[0]
        policy.observe(66, [{"request": lane.name, "prefill": 4096, "emitted": 0}])


@pytest.mark.parametrize("remaining", [1, 32, 64])
def test_small_tail_earns_only_useful_work(remaining):
    policy = scheduler(age=1)
    action = policy.choose([View("p", remaining, 4096, (1.0,) * 7)], catalog())
    assert action.graph.prefill_capacity == 64
    assert action.expected_work(Value(64)) == remaining + 64


def test_smaller_full_prefill_can_win_when_its_extra_efficiency_is_too_small_for_decode_wait():
    graphs = (Graph("small", 8, prefill_capacity=512),
              Graph("large", 62, prefill_capacity=4096),
              Graph("decode", 15, decode_capacity=4))
    prefill = View("p", 32768, 4096, ())
    decode = [View(f"d{i}", 0, 4096, ()) for i in range(4)]
    policy = scheduler(beta=1, token=0, delivery=0, age=0.04)
    assert policy.choose([prefill], graphs).graph.name == "large"
    assert policy.choose([prefill, *decode], graphs).graph.name == "small"


def test_age_is_rewarded_once_for_a_burst_not_once_per_token():
    policy = scheduler(token=0, delivery=0, age=0.1)
    views = [View("d", 0, 4096, (1.0,) * 7)]
    graphs = (Graph("one", 30, decode_capacity=1), Graph("eight", 30, decode_capacity=1, width=8))
    policy.prepare(views, graphs, 500)
    actions = [Action(g, (Lane("d", 0, g.width, g.width, 1),)) for g in graphs]
    difference = (policy.score(actions[1]) - policy.score(actions[0])) / exp(-policy.log_scale)
    assert difference == pytest.approx(7 * 64 / 30)


def test_intrinsic_decode_value_changes_phase_choice():
    views = [View("p", 32768, 4096, (1.0,) * 7), View("d", 0, 4096, (1.0,) * 7)]
    assert scheduler(beta=1).choose(views, catalog()).graph.prefill_capacity == 4096
    assert scheduler(beta=1000).choose(views, catalog()).graph.decode_capacity


def test_delivery_history_counts_a_burst_once_and_token_history_counts_accepted_tokens():
    policy = scheduler()
    views = [View("a", 0, 4096, (1.0,) * 7), View("b", 0, 4096, (1.0,) * 7)]
    policy.prepare(views, catalog())
    policy.observe(30, [{"request": "a", "prefill": 0, "emitted": 1},
                        {"request": "b", "prefill": 0, "emitted": 8}])
    a, b = policy.prices.values()
    assert a.deliveries.log_fraction == b.deliveries.log_fraction
    assert a.tokens.log_fraction < b.tokens.log_fraction


def test_prefill_to_decode_preserves_service_history_and_starts_a_delivery_history():
    policy = scheduler()
    policy.prepare([View("p", 64, 100, (1.0,) * 7)], catalog())
    policy.observe(3, [{"request": "p", "prefill": 64, "emitted": 1}])
    price = policy.prices["p"].tokens.value(1, 0)
    policy.prepare([View("p", 0, 99, (1.0,) * 7, last_service_ms=3)], catalog(), 3)
    assert policy.prices["p"].tokens.value(1, 0) == pytest.approx(price)
    assert policy.prices["p"].deliveries is not None
    assert policy.ages["p"][0] == 0


@pytest.mark.parametrize("history", ["exponential", "cumulative", "service"])
def test_normalizer_changes_preserve_the_marginal_service_price(history):
    price = ServicePrice.initial(4, 100, 16)
    price.observe(17, 200, 100, history=history)
    before = price.value(1, 0)
    for rate in (0.01, 1000, 100):
        price.rebase(rate)
        assert price.value(1, 0) == pytest.approx(before)


@pytest.mark.parametrize("count", [1, 2, 5, 16])
def test_delivery_reference_and_initial_price_use_feasible_batch_service(count):
    graphs = catalog()
    streams = [View(f"d{i}", 0, 4096, (1.0,) * 7) for i in range(count)]
    per_delivery_ms, neg_served = min(
        (g.duration_ms / min(count, g.decode_capacity), -min(count, g.decode_capacity))
        for g in graphs if g.decode_capacity)
    served = -neg_served
    expected_wait = (count - served) * per_delivery_ms
    expected_share = served / count
    for extra_prefills in (0, 7):
        policy = scheduler(age=0.1)
        policy.prepare(streams + [View(f"p{i}", 32768, 4096, ())
                                  for i in range(extra_prefills)], graphs)
        assert len(policy.ages) == count
        for stream in streams:
            assert policy.ages[stream.name][1] == pytest.approx(expected_wait)
            assert policy.prices[stream.name].deliveries.value(1, 0) == pytest.approx(4 / expected_share)


def test_unexcluded_decoders_pick_peak_throughput_speculation_depth():
    graphs = (
        Graph("d1_w3", 31, decode_capacity=1, width=3),
        Graph("d1_w6", 38, decode_capacity=1, width=6),
        Graph("d4_w3", 34, decode_capacity=4, width=3),
        Graph("d4_w6", 41, decode_capacity=4, width=6),
    )
    # Conditional per-step acceptance giving cumulative survival [0.70, 0.45, 0.25, 0.20, 0.15]:
    # E(3)=2.15 (69.4 tok/s at 31ms), E(6)=2.75 (72.4 tok/s at 38ms).
    acceptance = (0.70, 0.45 / 0.70, 0.25 / 0.45, 0.20 / 0.25, 0.15 / 0.20)
    policy = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service"))
    solo = [View("d0", 0, 512, acceptance)]
    assert policy.choose(solo, graphs, 0).graph.name == "d1_w6"
    batch = [View(f"d{i}", 0, 512, acceptance) for i in range(4)]
    assert policy.choose(batch, graphs, 0).graph.name == "d4_w6"


@pytest.mark.parametrize("count", [5, 16])
@pytest.mark.parametrize("accepted", [0, 3, 7])
def test_short_prompt_startup_and_subsequent_decode_gaps(count, accepted):
    requests = [Request(f"r{i:02}", 64, 10000, max_new_tokens=10000,
                        acceptance=tuple(float(j < accepted) for j in range(7)))
                for i in range(count)]
    policy = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service"))
    result = run(requests, catalog(), Value(64), scheduler=policy, horizon_ms=5000)
    assert all(row["ttft_ms"] is not None and row["ttft_ms"] < 100 for row in result.requests)
    assert result.summary["max_output_gap_ms"] < 150
    outputs = [row["output_tokens"] for row in result.requests]
    assert min(outputs) > 100
    assert max(outputs) - min(outputs) <= 8


def test_prerequisite_is_valued_with_the_shared_following_batch():
    policy = scheduler(token=0, delivery=0, age=0.1)
    views = [View(f"d{i}", 0, 4096, (1.,) * 7) for i in range(16)]
    graph = Graph("batch", 60, decode_capacity=16, width=8)
    solo = Graph("solo", 30, decode_capacity=1, width=8)
    policy.prepare(views, (solo, graph), 100)
    lanes = tuple(Lane(v.name, 0, 8, 8, 1) for v in views)
    ready = policy.score(Action(graph, lanes[:-1]))
    assert policy.score(Action(solo, lanes[-1:]), preceding_ms=0.1) < ready
    assert policy.score(Action(graph, lanes), preceding_ms=0.1) > ready
    assert policy.score(Action(graph, lanes), preceding_ms=1000) < ready


@pytest.mark.parametrize("seed", range(5))
def test_graph_cohort_ranking_matches_every_subset_with_age_and_fairness(seed):
    rng = Random(seed)
    views = [View(f"d{i}", 0, 100, tuple(rng.random() for _ in range(7)),
                  1 + rng.random(), rng.random() * 100) for i in range(6)]
    policy = scheduler(age=0.04)
    policy.prepare(views, catalog(), 100)
    for price in policy.prices.values():
        price.tokens.log_fraction -= rng.random() * 3
        price.deliveries.log_fraction -= rng.random() * 3
    for graph in (g for g in catalog() if g.decode_capacity):
        action = policy.choose(views, (graph,), 100)
        exhaustive = max(policy.score(Action(graph, tuple(
            Lane(v.name, 0, graph.width, expected_output(v.acceptance, graph.width), v.weight)
            for v in subset)))
            for count in range(1, min(graph.decode_capacity, len(views)) + 1)
            for subset in combinations(views, count))
        assert policy.score(action) == pytest.approx(exhaustive)


@pytest.mark.parametrize("name", list(workloads()))
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("history", ["exponential", "cumulative", "service"])
def test_common_workloads_complete_or_make_progress_to_the_horizon(name, mixed, history):
    requests = workloads()[name]
    policy = scheduler(age=0.01)
    policy.config = replace(policy.config, rate_history=history)
    result = run(requests, catalog(mixed=mixed), Value(64), scheduler=policy, horizon_ms=15000)
    assert result.summary["busy_ms"] == result.summary["elapsed_ms"]
    assert all(row["prefill_tokens"] or row["output_tokens"] for row in result.requests)
    if name != "continuous_decode":
        assert result.summary["unfinished"] == 0
    assert all(e["duration_ms"] > 0 and e["expected_work"] > 0 for e in result.trace)


@pytest.mark.parametrize("history", ["exponential", "cumulative", "service"])
@pytest.mark.parametrize("scale", [0.001, 1.0, 1000.0])
def test_time_units_rescale_preferences_without_changing_graph_choice(history, scale):
    views = [View("p", 32768, 4096, (1.0,) * 7),
             View("d", 0, 4096, (1.0,) * 7, last_service_ms=10)]
    policy = UtilityScheduler(Value(64), UtilityConfig(4, 4, 100, 0.04, history))
    base = policy.choose(views, catalog(mixed=True), 100)
    policy = UtilityScheduler(Value(64), UtilityConfig(
        4 / scale, 4 / scale, 100 * scale, 0.04 / scale**2, history))
    rescaled = policy.choose([replace(v, last_service_ms=v.last_service_ms * scale) for v in views],
                            tuple(replace(g, duration_ms=g.duration_ms * scale)
                                  for g in catalog(mixed=True)), 100 * scale)
    assert rescaled.graph.name == base.graph.name


def test_five_identical_streams_do_not_accumulate_the_tie_break_service_imbalance():
    requests = [Request(f"d{i}", 0, 10000, max_new_tokens=10000, acceptance=(0.0,) * 7) for i in range(5)]
    result = run(requests, catalog(), Value(64), scheduler=scheduler(), horizon_ms=2100)
    outputs = [row["output_tokens"] for row in result.requests]
    assert max(outputs) - min(outputs) <= 1


@pytest.mark.parametrize("rates,values,fairness,durations", [
    (((1., 0.), (0., 7.)), (0., 0.), (1., 3.), (1., 13.)),
    (((1., 0.), (0., 7.)), (2., 4.), (1., 3.), (1., 13.)),
    (((1., 0., 1.), (0., 1., 1.), (.4, .4, .4)), (1., 1., 1.), (1., 1., 1.), (2., 7., 1.)),
])
@pytest.mark.parametrize("history", ["exponential", "service"])
def test_stationary_prices_match_offline_rate_allocation(rates, values, fairness, durations, history):
    optimum = fair_allocation(rates, values, fairness)
    prices = [ServicePrice.initial(f, max(row[i] for row in rates), len(values))
              for i, f in enumerate(fairness)]
    served = [0.] * len(values)
    elapsed = 0
    for step in range(50000):
        choice = max(range(len(rates)), key=lambda k: sum(
            (v + exp(p.log_price) / p.maximum_rate) * r
            for v, p, r in zip(values, prices, rates[k])))
        dt = durations[choice]
        for i, price in enumerate(prices):
            delivered = dt * rates[choice][i]
            price.observe(dt, delivered, 1000, history=history)
            if step >= 25000:
                served[i] += delivered
        if step >= 25000:
            elapsed += dt
    measured = [n / elapsed for n in served]
    utility = sum(v * r + f * log(r) for v, f, r in zip(values, fairness, measured))
    assert 0 <= optimum.utility - utility < 0.0001


def test_age_continuation_satisfies_the_reference_poisson_equation():
    durations = (2., 5., 7.)
    probabilities = (.2, .3, .5)
    served = ((True, False), (False, True), (True, True))
    values = (3., 7., 11.)
    cost = (0.2, 0.7)
    mean = sum(p * t for p, t in zip(probabilities, durations))
    references = [
        sum(p * t for p, t, s in zip(probabilities, durations, served) if not s[i])
        / sum(p for p, s in zip(probabilities, served) if s[i])
        for i in range(2)
    ]
    expected_rate = sum(p * v for p, v in zip(probabilities, values)) / mean
    expected_rate -= sum(
        c * sum(p * (t * t / 2 + ref * t) for p, t, s in zip(probabilities, durations, served) if not s[i]) / mean
        for i, (c, ref) in enumerate(zip(cost, references))
    )
    for ages in ((0., 0.), (0., 1000.), (53., 7.)):
        before = -sum(c * ref * age for c, ref, age in zip(cost, references, ages))
        reward = 0
        for p, t, s, v in zip(probabilities, durations, served, values):
            immediate = v - sum(
                c * (age * t + t * t / 2)
                for c, age, selected in zip(cost, ages, s) if not selected
            )
            after = -sum(c * ref * (0 if selected else age + t)
                         for c, ref, age, selected in zip(cost, references, ages, s))
            reward += p * (immediate + after - before)
        assert reward / mean == pytest.approx(expected_rate)


@pytest.mark.parametrize("config", [(-1, 0, 1, 0), (0, -1, 1, 0), (0, 0, 0, 0), (0, 0, 1, -1)])
def test_invalid_preferences_are_rejected(config):
    with pytest.raises(ValueError):
        UtilityConfig(*config)


def test_simultaneous_burst_coalesces_prefills_into_full_decode_batches():
    # Under throughput policy (age_price=0.0, first-output waiting age inactive),
    # coalescing independently eliminates sub-batch decode rounds and cuts max TTFT.
    tp_base = run(
        workloads()["burst_eight"],
        catalog(),
        Value(64),
        scheduler=UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.0, "service", 0.0)),
        horizon_ms=15000,
    )
    tp_coal = run(
        workloads()["burst_eight"],
        catalog(),
        Value(64),
        scheduler=UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.0, "service")),
        horizon_ms=15000,
    )
    assert tp_coal.summary["unfinished"] == 0
    assert max(r["ttft_ms"] for r in tp_coal.requests) < max(r["ttft_ms"] for r in tp_base.requests)
    assert tp_coal.trace[-1]["end_ms"] < tp_base.trace[-1]["end_ms"]
    tp_base_sub = sum(len(e["lanes"]) < 8 for e in tp_base.trace if e["decode_capacity"])
    tp_coal_sub = sum(len(e["lanes"]) < 8 for e in tp_coal.trace if e["decode_capacity"])
    assert tp_base_sub > 0 and tp_coal_sub == 0, f"tp_coal_sub={tp_coal_sub}, tp_base_sub={tp_base_sub}"

    # Under balanced policy (age_price=0.1), coalescing does not regress max TTFT,
    # makespan, or sub-batch fragmentation relative to coalescing-off.
    bal_base = run(
        workloads()["burst_eight"],
        catalog(),
        Value(64),
        scheduler=UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service", 0.0)),
        horizon_ms=15000,
    )
    coal_policy = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service"))
    coal = run(workloads()["burst_eight"], catalog(), Value(64), scheduler=coal_policy, horizon_ms=15000)
    assert coal.summary["unfinished"] == 0
    bal_base_ttft = max(row["ttft_ms"] for row in bal_base.requests)
    coal_ttft = max(row["ttft_ms"] for row in coal.requests)
    bal_base_sub = sum(len(event["lanes"]) < 8 for event in bal_base.trace if event["decode_capacity"])
    coal_sub = sum(len(event["lanes"]) < 8 for event in coal.trace if event["decode_capacity"])
    assert coal_ttft <= bal_base_ttft and coal_ttft <= 600.0
    assert coal.trace[-1]["end_ms"] <= bal_base.trace[-1]["end_ms"]
    assert coal_sub <= bal_base_sub and coal_sub <= 2

    low_base = run(
        workloads()["burst_eight_low"],
        catalog(),
        Value(64),
        scheduler=UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service", 0.0)),
        horizon_ms=15000,
    )
    low_coal_policy = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service"))
    low_coal = run(workloads()["burst_eight_low"], catalog(), Value(64), scheduler=low_coal_policy, horizon_ms=15000)
    assert low_coal.summary["unfinished"] == 0
    low_base_sub = sum(len(event["lanes"]) < 8 for event in low_base.trace if event["decode_capacity"])
    low_coal_sub = sum(len(event["lanes"]) < 8 for event in low_coal.trace if event["decode_capacity"])
    assert low_coal_sub <= low_base_sub and low_coal_sub == 0


def test_first_output_waiting_age_reduces_returning_prompt_stall_without_throughput_drift():
    graphs = (
        Graph("p256", 10.0, prefill_capacity=256),
        Graph("d8", 24.0, decode_capacity=8),
    )
    requests = [
        *(Request(f"d{i}", prompt_tokens=0, output_tokens=80, arrival_ms=0.0) for i in range(8)),
        Request("ret", prompt_tokens=204, output_tokens=8, arrival_ms=200.0),
    ]
    bal = run(requests, graphs, Value(64), scheduler=UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service")), horizon_ms=5000)
    ret_row = next(r for r in bal.requests if r["name"] == "ret")
    assert ret_row["ttft_ms"] < 400.0, f"expected returning prompt TTFT < 400ms, got {ret_row['ttft_ms']}"

    # Under age_price=0.0, first-output waiting age is inactive.
    tp_sched = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.0, "service"))
    views = [
        *(View(f"d{i}", 0, 64, (1.0,), last_service_ms=0.0) for i in range(8)),
        View("ret", 204, 64, (1.0,), last_service_ms=0.0),
    ]
    tp_sched.prepare(views, graphs, now_ms=500.0)
    assert tp_sched._first_output_value == {}


def test_first_output_waiting_age_scaling_linearity_exclusions_and_burst_bounds():
    # Exact b_served * T_dec scaling (excluding mixed graphs), work / initial_prefill linearity,
    # and zero-age inertness.
    graphs = (
        Graph("p128", 5.0, prefill_capacity=128),
        Graph("p512", 18.0, prefill_capacity=512),
        Graph("d2", 12.0, decode_capacity=2),
        Graph("d4", 40.0, decode_capacity=4),
        Graph("mixed4", 4.0, prefill_capacity=256, decode_capacity=4),
    )
    sched = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service", 0.0))
    views = [
        *(View(f"d{i}", 0, 64, (1.0,), last_service_ms=0.0) for i in range(4)),
        View("p", 512, 64, (1.0,), last_service_ms=0.0),
        View("fresh", 128, 64, (1.0,), last_service_ms=200.0),
    ]
    sched.prepare(views, graphs, now_ms=200.0)
    # Pure decode winner is d2 (6 ms/del) -> b_served * T_dec = 2 * 12 = 24.0 (mixed4 excluded).
    # Unscaled first_output_value = 0.1 * 24.0 * 200.0 = 480.0.
    unscaled = sched._first_output_value["p"] * exp(sched.log_scale)
    assert unscaled == pytest.approx(480.0)
    assert "fresh" not in sched._first_output_value

    # Partial chunk (128/512 = 0.25) vs finishing step (1.0) linearity.
    partial_lane = Lane("p", prefill=128, width=0, expected_output=0.0, weight=1.0)
    finish_lane = Lane("p", prefill=512, width=0, expected_output=1.0, weight=1.0)
    v_partial = sched.lane_value(partial_lane)
    v_finish = sched.lane_value(finish_lane)
    sched_zero = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.0, "service", 0.0))
    sched_zero.prepare(views, graphs, now_ms=200.0)
    assert v_partial - sched_zero.lane_value(partial_lane) == pytest.approx(
        0.25 * sched._first_output_value["p"]
    )
    assert v_finish - sched_zero.lane_value(finish_lane) == pytest.approx(
        sched._first_output_value["p"]
    )

    # Adversarial oversubscribed (K_dec=32, B=4, 16 waiting prompts) and small-batch
    # (K_dec=4, B=1, 24 waiting prompts) bursts remain bounded without starving decoders.
    for k_dec, batch_cap, n_waiters in [(32, 4, 16), (4, 1, 24)]:
        stress_graphs = (
            Graph("p256", 12.0, prefill_capacity=256),
            Graph(f"d{batch_cap}", 10.0 + 2.0 * batch_cap, decode_capacity=batch_cap),
        )
        reqs = [
            *(Request(f"d{i}", prompt_tokens=0, output_tokens=32, arrival_ms=0.0) for i in range(k_dec)),
            *(Request(f"w{i}", prompt_tokens=204, output_tokens=8, arrival_ms=200.0) for i in range(n_waiters)),
        ]
        result = run(
            reqs,
            stress_graphs,
            Value(64),
            scheduler=UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service")),
            horizon_ms=60000,
        )
        assert result.summary["unfinished"] == 0
        assert all(isfinite(row["ttft_ms"]) for row in result.requests)
        waiter_ttfts = [row["ttft_ms"] for row in result.requests if row["name"].startswith("w")]
        assert max(waiter_ttfts) < 15000.0, f"{k_dec}/{batch_cap}/{n_waiters}: max_ttft={max(waiter_ttfts)}"


def test_coalescing_horizon_averages_active_decoder_budgets():
    graphs = (
        Graph("prefill-512", 10.0, prefill_capacity=512),
        Graph("decode-b1", 15.0, decode_capacity=1),
        Graph("decode-b2", 20.0, decode_capacity=2),
        Graph("decode-b4", 24.0, decode_capacity=4),
    )
    policy = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service"))
    # Mixed cohort: one near-EOS decoder (budget=1) and one long decoder (budget=100).
    # Cohort-mean horizon is (min(1, 64) + min(100, 64)) / 2 = 32.5.
    policy.prepare([View("d0", 0, 1, ()), View("d1", 0, 100, ()), View("p0", 512, 128, ())], graphs)
    actual_mixed = policy._coalesce_token["p0"] * exp(policy.log_scale)
    expected_mixed = 64.0 * 3.0 * (1.0 - (2.0 / 20.0) / (3.0 / 24.0)) * 32.5 / 512.0
    assert abs(actual_mixed - expected_mixed) < 1e-9

    # Single-decoder cohort matches exact min(horizon, post_prefill, budget).
    policy_single = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service"))
    policy_single.prepare([View("d0", 0, 10, ()), View("p0", 512, 128, ())], graphs)
    actual_single = policy_single._coalesce_token["p0"] * exp(policy_single.log_scale)
    expected_single = 64.0 * 2.0 * (1.0 - (1.0 / 15.0) / (2.0 / 20.0)) * 10.0 / 512.0
    assert abs(actual_single - expected_single) < 1e-9


def test_coalescing_heterogeneous_budget_end_to_end_balanced():
    graphs = catalog()
    value = Value(64)

    # Non-speculative cohort: one near-EOS decoder (max_new_tokens=8 < 64) alongside three
    # long decoders and four queued 4K prefills under balanced policy (age_price=0.1).
    dec_reqs = [
        Request("short0", 0, 8, arrival_ms=0.0, acceptance=(0.0,) * 7, max_new_tokens=8),
        *(Request(f"long{i}", 0, 256, arrival_ms=0.0, acceptance=(0.0,) * 7, max_new_tokens=256) for i in range(3)),
        *(Request(f"p{i}", 4096, 256, arrival_ms=50.0, acceptance=(0.0,) * 7, max_new_tokens=256) for i in range(4)),
    ]
    dec_off = run(
        dec_reqs,
        graphs,
        value,
        scheduler=UtilityScheduler(value, UtilityConfig(16, 4, 100, 0.1, "service", 0.0)),
        horizon_ms=30_000,
    )
    dec_coal = run(
        dec_reqs,
        graphs,
        value,
        scheduler=UtilityScheduler(value, UtilityConfig(16, 4, 100, 0.1, "service")),
        horizon_ms=30_000,
    )
    assert dec_coal.summary["unfinished"] == 0
    dec_off_ttfts = [row["ttft_ms"] for row in dec_off.requests if row["name"].startswith("p")]
    dec_coal_ttfts = [row["ttft_ms"] for row in dec_coal.requests if row["name"].startswith("p")]
    assert dec_coal.summary["elapsed_ms"] < dec_off.summary["elapsed_ms"]
    assert dec_coal.summary["elapsed_ms"] <= 7740.0
    assert sum(dec_coal_ttfts) / len(dec_coal_ttfts) < sum(dec_off_ttfts) / len(dec_off_ttfts)
    assert max(dec_coal_ttfts) < max(dec_off_ttfts) and max(dec_coal_ttfts) <= 330.0
    assert dec_coal.summary["max_output_gap_ms"] < dec_off.summary["max_output_gap_ms"]
    assert dec_coal.summary["max_output_gap_ms"] <= 190.0

    # Speculative cohort: one short decoder (max_new_tokens=32 < 64) alongside three long
    # decoders and five queued 4K prefills under balanced policy (age_price=0.1).
    spec_reqs = [
        Request("short0", 0, 32, arrival_ms=0.0, acceptance=(1.0,) * 7, max_new_tokens=32),
        *(Request(f"long{i}", 0, 256, arrival_ms=0.0, acceptance=(1.0,) * 7, max_new_tokens=256) for i in range(3)),
        *(Request(f"p{i}", 4096, 256, arrival_ms=50.0, acceptance=(1.0,) * 7, max_new_tokens=256) for i in range(5)),
    ]
    spec_off = run(
        spec_reqs,
        graphs,
        value,
        scheduler=UtilityScheduler(value, UtilityConfig(16, 4, 100, 0.1, "service", 0.0)),
        horizon_ms=30_000,
    )
    spec_coal = run(
        spec_reqs,
        graphs,
        value,
        scheduler=UtilityScheduler(value, UtilityConfig(16, 4, 100, 0.1, "service")),
        horizon_ms=30_000,
    )
    assert spec_coal.summary["unfinished"] == 0
    spec_off_ttfts = [row["ttft_ms"] for row in spec_off.requests if row["name"].startswith("p")]
    spec_coal_ttfts = [row["ttft_ms"] for row in spec_coal.requests if row["name"].startswith("p")]
    assert spec_coal.summary["elapsed_ms"] < spec_off.summary["elapsed_ms"]
    assert spec_coal.summary["elapsed_ms"] <= 1885.0
    assert sum(spec_coal_ttfts) / len(spec_coal_ttfts) < sum(spec_off_ttfts) / len(spec_off_ttfts)
    assert max(spec_coal_ttfts) < max(spec_off_ttfts) and max(spec_coal_ttfts) <= 440.0
    assert spec_coal.summary["max_output_gap_ms"] <= spec_off.summary["max_output_gap_ms"]
    assert spec_coal.summary["max_output_gap_ms"] <= 220.0


def test_coalescing_surplus_vanishes_at_saturated_batch_and_single_token_budget():
    graphs = (
        Graph("prefill-512", 10.0, prefill_capacity=512),
        Graph("decode-b4", 20.0, decode_capacity=4),
        Graph("decode-b8", 45.0, decode_capacity=8),
    )
    decoders = [View(f"d{i}", 0, 256, ()) for i in range(4)]
    # Saturated batch (4/20 > 5/45) with a single queued prefill yields zero coalescing bonus.
    policy = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service"))
    policy.prepare([*decoders, View("p0", 512, 256, ())], graphs)
    assert not policy._coalesce_token

    # Single-token output budget finishes on prefill and never enters decode, so bonus is zero.
    graphs_growing = (
        Graph("prefill-512", 10.0, prefill_capacity=512),
        Graph("decode-b1", 20.0, decode_capacity=1),
        Graph("decode-b2", 22.0, decode_capacity=2),
    )
    policy.prepare([View("d0", 0, 256, ()), View("p0", 512, 1, ())], graphs_growing)
    assert not policy._coalesce_token

    # With 4 queued prefills and a faster B=8 bucket (8/32 > 4/20), multi-step K->K+m activates.
    graphs_jump = (
        Graph("prefill-512", 10.0, prefill_capacity=512),
        Graph("decode-b4", 20.0, decode_capacity=4),
        Graph("decode-b8", 32.0, decode_capacity=8),
    )
    prefills = [View(f"p{i}", 512, 256, ()) for i in range(4)]
    policy.prepare([*decoders, *prefills], graphs_jump)
    assert all(policy._coalesce_token.get(p.name, 0.0) > 0.0 for p in prefills)


def test_gb10_prefill_storm_decode_age_pricing_avoids_one_second_stalls():
    graphs = gb10_catalog()
    requests = prefill_storm_gb10()
    balanced = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.1, "service"))
    throughput = UtilityScheduler(Value(64), UtilityConfig(16, 4, 100, 0.0, "service"))
    res_bal = run(requests, graphs, Value(64), scheduler=balanced, horizon_ms=30_000)
    res_tp = run(requests, graphs, Value(64), scheduler=throughput, horizon_ms=30_000)
    assert res_tp.summary["max_output_gap_ms"] > 1000.0
    assert res_bal.summary["max_output_gap_ms"] < 800.0
    assert res_bal.summary["max_output_gap_ms"] < res_tp.summary["max_output_gap_ms"] * 0.6
    first_interactive_done = min(
        row["completion_ms"]
        for row in res_bal.requests
        if row["name"].startswith("interactive-") and row["completion_ms"] is not None
    )
    contended_prefill_caps = {
        e["prefill_capacity"]
        for e in res_bal.trace
        if e["prefill_capacity"] and e["start_ms"] < first_interactive_done
    }
    assert contended_prefill_caps and max(contended_prefill_caps) <= 4096


def test_coalescing_indivisible_tail_gets_full_surplus_while_chunks_stay_amortized():
    graphs = (
        Graph("P128", 12.0, prefill_capacity=128),
        Graph("P512", 18.0, prefill_capacity=512),
        Graph("P2048", 40.0, prefill_capacity=2048),
        Graph("D1", 9.0, decode_capacity=1, width=4),
        Graph("D2", 10.0, decode_capacity=2, width=4),
    )
    acc = (0.8, 0.8, 0.8)
    config = UtilityConfig(16, 4, 100, 0.1, "service", coalescing_horizon_tokens=64.0)
    sched = UtilityScheduler(Value(64), config)
    dec = View("dec", remaining_prefill=0, output_budget=256, acceptance=acc)

    # Initial prompt (1349 > min_prefill_cap 128) amortizes over initial_prefill.
    p_init = View("p0", remaining_prefill=1349, output_budget=256, acceptance=acc)
    sched.prepare([dec, p_init], graphs, 0.0)
    base = sched._coalesce_token["p0"] * exp(sched.log_scale)
    assert base > 0.0

    # Multi-chunk intermediate position (325 > 128) keeps initial_prefill.
    p_mid = View("p0", remaining_prefill=325, output_budget=256, acceptance=acc)
    sched.prepare([dec, p_mid], graphs, 26.0)
    mid = sched._coalesce_token["p0"] * exp(sched.log_scale)
    assert abs(mid - base) < 1e-9

    # Indivisible completing tail (1 <= 128) receives the full unlocked surplus.
    p_tail = View("p0", remaining_prefill=1, output_budget=256, acceptance=acc)
    sched.prepare([dec, p_tail], graphs, 53.0)
    tail = sched._coalesce_token["p0"] * exp(sched.log_scale)
    assert abs(tail / base - 1349.0) < 1e-6


def test_utility_cheapest_cover_avoids_greedy_prefill_tail_split():
    # Classic 129-token prefill-tail counterexample: 128 + 64 takes 5.0 ms, single 256 takes 4.5 ms.
    graphs_129 = (
        Graph("p64", 2.0, prefill_capacity=64),
        Graph("p128", 3.0, prefill_capacity=128),
        Graph("p256", 4.5, prefill_capacity=256),
    )
    policy = UtilityScheduler(Value(1), UtilityConfig(0, 0, 100, 0.0, "service"))
    action = policy.choose([View("p", 129, 1, ())], graphs_129, 0.0)
    assert action.graph.name == "p256"
    assert action.lanes[0].prefill == 129

    # Fixed-cost launch curve: 161 -> 256, 411 -> 512, while 300 keeps optimal 256 + 128 split.
    graphs_fixed = (
        Graph("p128", 68.0, prefill_capacity=128),
        Graph("p256", 126.0, prefill_capacity=256),
        Graph("p512", 250.0, prefill_capacity=512),
    )
    policy_fixed = UtilityScheduler(Value(8), UtilityConfig(0, 0, 100, 0.0, "service"))
    assert policy_fixed.choose([View("p", 161, 16, ())], graphs_fixed, 0.0).graph.name == "p256"
    assert policy_fixed.choose([View("p", 411, 16, ())], graphs_fixed, 0.0).graph.name == "p512"
    assert policy_fixed.choose([View("p", 300, 16, ())], graphs_fixed, 0.0).graph.name == "p256"


def test_utility_cheapest_cover_preserves_smaller_chunk_under_decode_age_pressure():
    graphs = (
        Graph("p128", 68.0, prefill_capacity=128),
        Graph("p256", 126.0, prefill_capacity=256),
        Graph("d1", 20.0, decode_capacity=1),
    )
    policy = UtilityScheduler(
        Value(8), UtilityConfig(0, 0, 100, 0.25, "service", coalescing_horizon_tokens=0.0)
    )
    views = [View("dec", 0, 128, ()), View("pre", 161, 16, ())]
    policy.prepare(views, graphs, 0.0)
    a128 = Action(graphs[0], (Lane("pre", 128, 0, 0.0, 1.0),))
    a256 = Action(graphs[1], (Lane("pre", 161, 0, 1.0, 1.0),))
    assert policy.score(a128) > policy.score(a256)
