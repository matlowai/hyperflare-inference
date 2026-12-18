# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Serving-metadata helpers for zero-KV text-to-image diffusion cores."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from . import runtime_core_pb2 as pb

_IMAGE_OUTPUT_KINDS = frozenset({
    pb.IMAGE_RGB_U8,
    pb.IMAGE_RGBA_U8,
    "IMAGE_RGB_U8",
    "IMAGE_RGBA_U8",
})


def diffusion_server_config(
    *,
    model_id: str,
    identity: str,
    model_contract: Mapping[str, Any],
    max_sequence_tokens: int,
    state_rows: int,
    frontend: Mapping[str, Any],
    assets: Mapping[str, Any],
    max_active: int | None = None,
    served_names: Sequence[str] = (),
) -> dict[str, Any]:
    """Build a zero-KV serving configuration for a prepared diffusion model.

    Diffusion cores carry no paged KV cache (``pages=0``, ``page_tokens=0``,
    ``snapshots=0``), no text sampling defaults, and no speculative proposal
    source. Continuation storage is sized solely through ``STATE_ROWS``.
    """
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("diffusion server_config requires a nonempty model_id")
    if not isinstance(identity, str) or not identity:
        raise ValueError("diffusion server_config requires a nonempty identity")
    if not isinstance(model_contract, Mapping) or not isinstance(
        model_contract.get("iteration_bounds"), Mapping
    ):
        raise ValueError("diffusion server_config requires a model_contract with iteration_bounds")
    graphs = model_contract.get("graphs") or ()
    has_image_output = any(
        isinstance(output, Mapping) and output.get("kind") in _IMAGE_OUTPUT_KINDS
        for graph in graphs
        if isinstance(graph, Mapping)
        for output in (graph.get("outputs") or ())
    )
    if not has_image_output:
        raise ValueError(
            "diffusion server_config requires at least one graph declaring an IMAGE_RGB_U8 or IMAGE_RGBA_U8 output"
        )
    if type(max_sequence_tokens) is not int or max_sequence_tokens <= 0:
        raise ValueError("diffusion max_sequence_tokens must be a positive integer")
    if type(state_rows) is not int or state_rows <= 0:
        raise ValueError("diffusion state_rows must be a positive integer")
    if max_active is not None and (type(max_active) is not int or max_active <= 0):
        raise ValueError("diffusion max_active must be a positive integer or None")
    config: dict[str, Any] = {
        "model_id": model_id,
        "identity": identity,
        "model_contract": dict(model_contract),
        "max_sequence_tokens": max_sequence_tokens,
        "prefill_chunk_size": 0,
        "pages": 0,
        "state_rows": state_rows,
        "snapshots": 0,
        "page_tokens": 0,
        "frontend": dict(frontend),
        "assets": dict(assets),
    }
    if max_active is not None:
        config["max_active"] = max_active
    if served_names:
        config["served_names"] = list(served_names)
    return config
