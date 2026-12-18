# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Importing Ignition sampling modules must not eagerly import FlashInfer or initialize CUDA."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from ignition.components import flashinfer_sampling

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_importing_sampling_does_not_import_flashinfer_or_initialize_cuda():
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing}" if existing else str(REPO_ROOT)
    code = """
import sys
import torch

assert "flashinfer" not in sys.modules
assert not torch.cuda.is_initialized()

from ignition.components import flashinfer_sampling
from ignition.components.sampling import RequestAdmission, philox4x32_reference

RequestAdmission(generation=1, seed=0).validate(128)
values = philox4x32_reference(1, 0)
assert len(values) == 4
assert hasattr(flashinfer_sampling, "device_support_pdl")
assert "flashinfer" not in sys.modules
assert not torch.cuda.is_initialized()
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_device_support_pdl_remains_patchable(monkeypatch):
    monkeypatch.setattr(flashinfer_sampling, "device_support_pdl", lambda device: False)
    assert flashinfer_sampling.device_support_pdl("cuda") is False
