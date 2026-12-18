# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure multi-rank handoff CPU time, request p99, and GPU/scheduler round metrics.

Samples local-host `/proc/<pid>/stat` user+system CPU time for local rank PIDs,
labeled Prometheus `/metrics` series (reporting GPU-only speculative round time
and scheduler execution time, distinct from end-to-end cross-rank complete-round
latency), and timestamped SSE streaming latency across active decode, active
prefill, and idle windows. For cross-host deployments, run local PID sampling on
each host alongside this HTTP/metrics collector.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import re
import time
from urllib.parse import urlsplit


CLK_TCK = os.sysconf("SC_CLK_TCK")
METRIC_LINE = re.compile(
    r"^([a-zA-Z0-9_:]+)(?:\{[^}]*\})?\s+([0-9eE.+\-]+)$"
)


def read_proc_cpu_seconds(pid: int) -> tuple[float, float]:
    """Return (user_s, sys_s) CPU time for a local `pid` from `/proc/<pid>/stat`."""
    with open(f"/proc/{pid}/stat", "r", encoding="utf-8") as handle:
        raw = handle.read()
    rparen = raw.rfind(")")
    fields = raw[rparen + 2 :].split()
    utime_ticks = int(fields[11])
    stime_ticks = int(fields[12])
    return utime_ticks / CLK_TCK, stime_ticks / CLK_TCK


def snapshot_pids(pids: list[int]) -> dict[int, tuple[float, float]]:
    return {pid: read_proc_cpu_seconds(pid) for pid in pids}


def diff_cpu_ms(
    before: dict[int, tuple[float, float]],
    after: dict[int, tuple[float, float]],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for pid, (u0, s0) in before.items():
        u1, s1 = after[pid]
        out[str(pid)] = {
            "user_ms": round((u1 - u0) * 1000.0, 3),
            "sys_ms": round((s1 - s0) * 1000.0, 3),
            "total_ms": round(((u1 - u0) + (s1 - s0)) * 1000.0, 3),
        }
    return out


def fetch_metrics(url: str) -> dict[str, float]:
    """Fetch `/metrics` and sum labeled Prometheus series by metric name."""
    parsed = urlsplit(url)
    cls = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )
    conn = cls(parsed.hostname, parsed.port, timeout=30)
    try:
        conn.request("GET", "/metrics")
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise RuntimeError(f"GET /metrics failed with HTTP {resp.status}: {body[:200]}")
    finally:
        conn.close()
    totals: dict[str, float] = {}
    for line in body.splitlines():
        if not line or line.startswith("#"):
            continue
        match = METRIC_LINE.match(line)
        if match:
            name = match.group(1)
            totals[name] = totals.get(name, 0.0) + float(match.group(2))
    return totals


def percentile(samples: list[float], pct: float) -> float | None:
    if not samples:
        return None
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * pct)))
    return ordered[idx]


def run_streaming_request(
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
) -> dict[str, object]:
    parsed = urlsplit(url)
    cls = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
        }
    ).encode("utf-8")
    conn = cls(parsed.hostname, parsed.port, timeout=600)
    t_start = time.monotonic()
    t_first: float | None = None
    chunk_times: list[float] = []
    saw_done = False
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=payload,
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            detail = resp.read().decode("utf-8", errors="replace")
            return {"ok": False, "error": f"HTTP {resp.status}: {detail[:300]}"}
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                saw_done = True
                break
            now = time.monotonic()
            chunk = json.loads(data)
            if "error" in chunk:
                return {"ok": False, "error": f"SSE error: {chunk['error']}"}
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    if t_first is None:
                        t_first = now
                    chunk_times.append(now)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        conn.close()
    if not saw_done:
        return {"ok": False, "error": "SSE stream ended without [DONE]"}
    t_end = time.monotonic()
    chunk_intervals_ms = [
        (b - a) * 1000.0 for a, b in zip(chunk_times, chunk_times[1:])
    ]
    return {
        "ok": True,
        "e2e_ms": (t_end - t_start) * 1000.0,
        "ttft_ms": ((t_first - t_start) * 1000.0) if t_first is not None else None,
        "chunks": len(chunk_times),
        "chunk_intervals_ms": chunk_intervals_ms,
    }


def metric_delta(
    before: dict[str, float], after: dict[str, float], name: str
) -> float | None:
    if name not in before or name not in after:
        return None
    return after[name] - before[name]


def round_latency_summary(
    before: dict[str, float], after: dict[str, float]
) -> dict[str, float | None]:
    rounds_delta = metric_delta(before, after, "flare_speculative_rounds_total")
    gpu_ns_delta = metric_delta(before, after, "flare_speculative_gpu_nanoseconds_total")
    sched_execs_delta = metric_delta(before, after, "flare_scheduler_executions_total")
    sched_ns_delta = metric_delta(
        before, after, "flare_scheduler_execution_nanoseconds_total"
    )
    mean_gpu_ms = (
        round((gpu_ns_delta / rounds_delta) / 1e6, 3)
        if rounds_delta is not None and gpu_ns_delta is not None and rounds_delta > 0
        else None
    )
    mean_sched_ms = (
        round((sched_ns_delta / sched_execs_delta) / 1e6, 3)
        if sched_execs_delta is not None
        and sched_ns_delta is not None
        and sched_execs_delta > 0
        else None
    )
    return {
        "speculative_rounds": rounds_delta,
        "scheduler_executions": sched_execs_delta,
        "mean_speculative_gpu_only_ms": mean_gpu_ms,
        "mean_scheduler_execution_ms": mean_sched_ms,
    }


def run_phase(
    url: str,
    model: str,
    pids: list[int],
    concurrency: int,
    requests: int,
    prompt_words: int,
    max_tokens: int,
) -> dict[str, object]:
    base_prompt = " ".join(f"token{i % 97}" for i in range(prompt_words))
    cpu_before = snapshot_pids(pids)
    metrics_before = fetch_metrics(url)
    t0 = time.monotonic()
    outcomes: list[dict[str, object]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [
            pool.submit(
                run_streaming_request,
                url,
                model,
                f"Request {idx}: {base_prompt}. Summarize concisely.",
                max_tokens,
            )
            for idx in range(requests)
        ]
        for fut in concurrent.futures.as_completed(futures):
            outcomes.append(fut.result())
    wall_ms = (time.monotonic() - t0) * 1000.0
    metrics_after = fetch_metrics(url)
    cpu_after = snapshot_pids(pids)

    ok_results = [r for r in outcomes if r.get("ok")]
    errors = [r.get("error") for r in outcomes if not r.get("ok")]
    e2e = [float(r["e2e_ms"]) for r in ok_results]
    ttft = [float(r["ttft_ms"]) for r in ok_results if r["ttft_ms"] is not None]
    pooled_intervals: list[float] = []
    for r in ok_results:
        pooled_intervals.extend(r["chunk_intervals_ms"])  # type: ignore[arg-type]

    def fmt(val: float | None) -> float | None:
        return round(val, 2) if val is not None else None

    return {
        "wall_ms": round(wall_ms, 2),
        "completed": len(ok_results),
        "failed": len(errors),
        "errors": errors[:5],
        "e2e_p50_ms": fmt(percentile(e2e, 0.50)),
        "e2e_p99_ms": fmt(percentile(e2e, 0.99)),
        "ttft_p50_ms": fmt(percentile(ttft, 0.50)),
        "ttft_p99_ms": fmt(percentile(ttft, 0.99)),
        "chunk_interval_p50_ms": fmt(percentile(pooled_intervals, 0.50)),
        "chunk_interval_p99_ms": fmt(percentile(pooled_intervals, 0.99)),
        "rounds": round_latency_summary(metrics_before, metrics_after),
        "local_cpu_by_pid": diff_cpu_ms(cpu_before, cpu_after),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--pids",
        default="",
        help="Comma-separated local-host rank PIDs to sample /proc/<pid>/stat CPU time",
    )
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--decode-requests", type=int, default=16)
    parser.add_argument("--decode-max-tokens", type=int, default=64)
    parser.add_argument("--prefill-requests", type=int, default=4)
    parser.add_argument("--prefill-words", type=int, default=4096)
    parser.add_argument("--idle-seconds", type=float, default=5.0)
    args = parser.parse_args()

    pids = [int(p.strip()) for p in args.pids.split(",") if p.strip()]
    decode_report = run_phase(
        args.url,
        args.model,
        pids,
        args.concurrency,
        args.decode_requests,
        128,
        args.decode_max_tokens,
    )
    prefill_report = run_phase(
        args.url,
        args.model,
        pids,
        min(args.concurrency, args.prefill_requests),
        args.prefill_requests,
        args.prefill_words,
        8,
    )

    idle_cpu_before = snapshot_pids(pids)
    t_idle0 = time.monotonic()
    time.sleep(args.idle_seconds)
    idle_wall_ms = (time.monotonic() - t_idle0) * 1000.0
    idle_cpu_after = snapshot_pids(pids)

    report = {
        "active_decode": decode_report,
        "active_prefill": prefill_report,
        "idle": {
            "wall_ms": round(idle_wall_ms, 2),
            "local_cpu_by_pid": diff_cpu_ms(idle_cpu_before, idle_cpu_after),
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
