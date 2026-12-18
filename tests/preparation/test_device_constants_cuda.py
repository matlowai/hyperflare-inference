# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA integration checks for CoreStorage persistent device constants and transient guards."""

import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from ignition.preparation.core_storage import CoreStorage

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


def _in_persistent_regions(storage: CoreStorage, tensor: torch.Tensor) -> bool:
    addr = int(tensor.data_ptr())
    end = addr + int(tensor.nbytes)
    return any(
        region.address <= addr and end <= region.address + region.nbytes
        for region in storage.persistent_regions
    )


def _run_isolated(check_name: str) -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            f"from tests.preparation.test_device_constants_cuda import {check_name}; {check_name}()",
        ],
        check=True,
        timeout=120,
        cwd=Path(__file__).resolve().parents[2],
    )


def test_b12x_device_constants_inside_transient_allocate_in_persistent_storage():
    pytest.importorskip("b12x._lib.device_constants")
    _run_isolated("check_b12x_device_constants_inside_transient")


@torch.no_grad()
def check_b12x_device_constants_inside_transient():
    from b12x._lib.dense_gemm.buffers import _cached_alpha_one
    from b12x._lib.quant.lut_e4m3 import lut_e4m3_direct_table
    from b12x.attention._shared.contiguous.api import _attention_sink_placeholder
    from b12x.moe._shared.kernels.w4a16.kernel.buffers import _rot_scales_dummy

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    with CoreStorage(device=0) as core_storage:
        try:
            with core_storage.retain_transient_backing():
                with core_storage.transient():
                    alpha = _cached_alpha_one(device)
                    sink = _attention_sink_placeholder(0)
                    lut = lut_e4m3_direct_table(device)
                    rot = _rot_scales_dummy(device)
            # Constants allocated during transient warmup land in persistent VMM storage
            # and remain valid after transient physical backing is released.
            for tensor in (alpha, sink, lut, rot):
                assert _in_persistent_regions(core_storage, tensor)
            assert float(alpha.item()) == 1.0
            assert float(sink.item()) == 0.0
            assert int(lut.numel()) == 3 * (1 << 16)
            assert float(rot.item()) == 0.0
        finally:
            core_storage.close()


def test_core_storage_transient_raises_on_pinned_allocation():
    _run_isolated("check_core_storage_transient_raises_on_pinned_allocation")


@torch.no_grad()
def check_core_storage_transient_raises_on_pinned_allocation():
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    with CoreStorage(device=0) as core_storage:
        leaked = []
        try:
            with pytest.raises(RuntimeError, match="pinned allocation"):
                with core_storage.transient():
                    leaked.append(torch.empty((1024,), dtype=torch.float32, device=device))
        finally:
            leaked.clear()
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            core_storage.close()
