# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare the GPU KV-cache codec for the target CUDA device."""

from pathlib import Path

from .cubin import compile_cubin

GPU_CODEC_MODULE_NAME = "kv_codec_gpu"
_SOURCE = Path(__file__).with_name("kv_codec_gpu.cu")


def compile_gpu_codec_cubin(
    capability: tuple[int, int] | None = None,
    *,
    device: int | None = None,
    cache_dir: Path | None = None,
) -> Path:
    """Compile `kv_codec_gpu.cu` into a target-architecture ELF cubin and return its path.

    Caches the compiled cubin per `(arch, source_hash, nvcc_version)` under `cache_dir / "kv_codec"`
    when provided (typically `[paths] kernel_cache`), falling back to a per-user temporary directory
    so multi-rank TP exports compile once and reuse the verified ELF cubin.
    """
    if capability is None:
        import torch

        capability = tuple(int(x) for x in torch.cuda.get_device_capability(device))
    return compile_cubin(_SOURCE, capability, cache_dir, "kv_codec")
