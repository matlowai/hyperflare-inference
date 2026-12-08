# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small serving workloads and a synthetic prepared graph timing table."""

from .model import Graph, Request


def catalog(*, mixed: bool = False, packed_prefill: bool = False) -> tuple[Graph, ...]:
    graphs = [Graph(f"prefill-{p}", 2 + p / 64, prefill_capacity=p)
              for p in (64, 128, 256, 512, 1024, 2048, 4096)]
    if packed_prefill:
        for batch, width, packed in ((2, 512, 1024), (2, 1024, 2048), (4, 512, 2048), (4, 1024, 4096)):
            graphs.append(Graph(f"packed-prefill-b{batch}-w{width}-p{packed}",
                                2 + packed / 64,
                                prefill_capacity=width,
                                prefill_batch_capacity=batch,
                                packed_token_capacity=packed))
    for batch in (1, 2, 4, 8, 16):
        for width, singleton_ms in ((1, 15.0), (3, 17.3), (8, 30.0)):
            decode_ms = singleton_ms + 2 * (batch - 1)
            graphs.append(Graph(f"decode-b{batch}-w{width}", decode_ms,
                                decode_capacity=batch, width=width))
            if mixed:
                for p in (64, 256, 512, 1024, 4096):
                    graphs.append(Graph(f"mixed-p{p}-b{batch}-w{width}",
                                        max(2 + p / 64, decode_ms) + 1 + 0.15 * (p / 64 + batch * width),
                                        prefill_capacity=p, decode_capacity=batch, width=width))
    return tuple(graphs)


def workloads() -> dict[str, list[Request]]:
    def prefill(name, tokens=32_768, **kwargs):
        return Request(name, tokens, 128, **kwargs)

    def decode(name, accepted=7, output=128, **kwargs):
        probabilities = tuple(float(i < accepted) for i in range(7))
        return Request(name, 0, output, acceptance=probabilities, **kwargs)

    return {
        "solo_prefill": [prefill("p")],
        "two_prefills": [prefill("p0"), prefill("p1")],
        "sixteen_prefills": [prefill(f"p{i}") for i in range(16)],
        "tail_64": [prefill("p", 64)],
        "tail_576": [prefill("p", 576)],
        "two_decodes_low": [decode("d0", 0), decode("d1", 0)],
        "two_decodes_high": [decode("d0"), decode("d1")],
        "two_decodes_heterogeneous": [decode("high"), decode("low", 0)],
        "sixteen_decodes": [decode(f"d{i}", i % 8) for i in range(16)],
        "prefill_decode_low": [prefill("p"), decode("d", 0)],
        "prefill_decode_high": [prefill("p"), decode("d")],
        "prefill_four_decodes": [prefill("p"), *(decode(f"d{i}") for i in range(4))],
        "prefill_five_decodes": [prefill("p"), *(decode(f"d{i}") for i in range(5))],
        "short_arrival": [prefill("long"), prefill("short", 64, arrival_ms=1)],
        "short_decode": [decode("long", output=2048), decode("short", output=3)],
        "continuous_decode": [prefill("p"), decode("d", output=4096)],
        "burst_four": [Request(f"b{i}", 4096, 256) for i in range(4)],
        "burst_eight": [Request(f"b{i}", 4096, 256) for i in range(8)],
        "burst_eight_8k": [Request(f"b{i}", 8192, 256) for i in range(8)],
        "burst_four_low": [Request(f"b{i}", 4096, 256, acceptance=(0.0,) * 7) for i in range(4)],
        "burst_eight_low": [Request(f"b{i}", 4096, 256, acceptance=(0.0,) * 7) for i in range(8)],
    }


def gb10_catalog(max_chunk: int = 16_384) -> tuple[Graph, ...]:
    """Synthetic 16K prefill and speculative decode timings modeled after 4x GB10 TP4."""
    prefill_ms = {
        128: 45.0,
        256: 65.0,
        512: 98.0,
        1024: 150.0,
        2048: 227.0,
        4096: 380.0,
        6144: 534.0,
        8192: 687.0,
        10240: 841.0,
        12288: 995.0,
        14336: 1148.0,
        16384: 1302.0,
    }
    graphs = [
        Graph(f"prefill-{cap}", duration_ms, prefill_capacity=cap)
        for cap, duration_ms in prefill_ms.items()
        if cap <= max_chunk
    ]
    decode_ms = {
        1:  {1: 18.0, 3: 28.0, 4: 32.0, 8: 48.0},
        2:  {1: 22.0, 3: 36.0, 4: 41.0, 8: 62.0},
        4:  {1: 28.0, 3: 49.0, 4: 56.0, 8: 84.0},
        8:  {1: 42.0, 3: 72.0, 4: 82.0, 8: 120.0},
        12: {1: 58.0, 3: 94.0, 4: 108.0, 8: 158.0},
        16: {1: 72.0, 3: 108.0, 4: 124.0, 8: 182.0},
    }
    for batch, widths in decode_ms.items():
        for width, duration_ms in widths.items():
            graphs.append(Graph(f"decode-b{batch}-w{width}", duration_ms,
                                decode_capacity=batch, width=width))
    return tuple(graphs)


def prefill_storm_gb10() -> list[Request]:
    """Twelve active interactive decode streams contending with four 24K-30K cold prompts."""
    acc = (0.736,) * 7
    decoders = [
        Request(f"interactive-{i}", 0, 340, acceptance=acc, max_new_tokens=512)
        for i in range(12)
    ]
    heavy_prompts = (24_000, 26_000, 28_000, 30_000)
    prefillers = [
        Request(f"heavy-{i}", prompt, 96, arrival_ms=200.0 * i, acceptance=acc, max_new_tokens=256)
        for i, prompt in enumerate(heavy_prompts)
    ]
    return decoders + prefillers
