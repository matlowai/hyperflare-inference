# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Model geometry, prefill timing curves, and host-offload parameters."""

from __future__ import annotations

from dataclasses import dataclass

MIB = 1 << 20
GIB = 1 << 30
INITIAL_PREFILL_RATE_TOK_PER_S = 8_000.0


@dataclass(frozen=True)
class ModelGeometry:
    """KV-cache geometry and prefill cost curve for a simulated model."""

    name: str
    page_tokens: int
    vram_pages: int
    snapshot_capacity: int
    snapshot_backing_pages: int
    bytes_per_page: int
    bytes_per_snapshot: int
    # Prefill cost model: ns = c_lin * delta + c_quad * (end^2 - start^2) / 2.
    c_lin_ns_per_tok: float
    c_quad_ns_per_tok2: float

    def prefill_ns(self, start_tokens: int, end_tokens: int) -> int:
        if end_tokens <= start_tokens:
            return 0
        delta = end_tokens - start_tokens
        quad = 0.5 * self.c_quad_ns_per_tok2 * (
            end_tokens * end_tokens - start_tokens * start_tokens
        )
        return max(1, int(self.c_lin_ns_per_tok * delta + quad))

    def pages_for_tokens(self, start_tokens: int, end_tokens: int) -> int:
        return (end_tokens // self.page_tokens) - (start_tokens // self.page_tokens)

    def checkpoint_bytes(self, tail_pages: int) -> int:
        return tail_pages * self.bytes_per_page + self.bytes_per_snapshot


@dataclass(frozen=True)
class HostOffloadConfig:
    """Host RAM offload bandwidth and capacity parameters."""

    enabled: bool = False
    ram_bytes: int = 128 * GIB
    d2h_bytes_per_sec: float = 300.0 * MIB
    h2d_bytes_per_sec: float = 16.0 * GIB
    # Max GPU-pinned pages allowed in flight for outbound D2H copies before
    # export_fits defers new copy-outs (models VRAM pin headroom).
    max_pinned_copyout_fraction: float = 0.15
    # When True, fresh publications jump ahead of deferred copy-outs (v0.7.3).
    fresh_first_copyout: bool = True

    def restore_ns(self, total_bytes: int) -> int:
        if not self.enabled or self.h2d_bytes_per_sec <= 0:
            return 0
        # Include 2 ms fixed setup/sync latency.
        return 2_000_000 + int(total_bytes / self.h2d_bytes_per_sec * 1e9)

    def copyout_s(self, total_bytes: int) -> float:
        if not self.enabled or self.d2h_bytes_per_sec <= 0:
            return 0.0
        return total_bytes / self.d2h_bytes_per_sec


# Realistic geometries calibrated to 2x RTX PRO 6000 / 5090 TP2 serving:
# - Full attention: ~256 KiB/page (64 tokens), strong quadratic attention cost,
#   negligible snapshot row (0 aliased backing pages).
#   8,192 pages = 524,288 token slots in VRAM.
FULL_ATTN_GEOMETRY = ModelGeometry(
    name="full_attn",
    page_tokens=64,
    vram_pages=8_192,
    snapshot_capacity=512,
    snapshot_backing_pages=0,
    bytes_per_page=256 * 1024,
    bytes_per_snapshot=64 * 1024,
    c_lin_ns_per_tok=40_000.0,   # 25k tok/s linear FFN baseline
    c_quad_ns_per_tok2=2.5,      # +12.5 s quadratic attention at 100k tokens
)

# - Hybrid recurrent (Qwen3-Next / Qwen3.5 style): small KV pages (sparse full-attn
#   layers, ~128 KiB/page), large recurrent continuation row aliasing 64 KV pages
#   (~8 MiB/snapshot), much flatter prefill curve (linear recurrence + sparse attn).
HYBRID_RECURRENT_GEOMETRY = ModelGeometry(
    name="hybrid_recurrent",
    page_tokens=64,
    vram_pages=8_192,
    snapshot_capacity=128,
    snapshot_backing_pages=64,
    bytes_per_page=128 * 1024,
    bytes_per_snapshot=8 * MIB,
    c_lin_ns_per_tok=65_000.0,   # ~15.4k tok/s linear recurrence + FFN
    c_quad_ns_per_tok2=0.45,     # sparse full-attention quadratic term
)
