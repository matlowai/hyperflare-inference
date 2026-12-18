# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CoreStorage initializes its device CUDA context before low-window reservation."""

import os
import subprocess
import sys

import pytest


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                    reason="requires an explicitly assigned CUDA device")
def test_core_storage_initializes_in_fresh_process_without_prior_cuda_call():
    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign CUDA_VISIBLE_DEVICES before running GPU tests"
    subprocess.run([sys.executable, "-c", """
from ignition.preparation.core_storage import CoreStorage

storage = CoreStorage(device=0)
storage.close()
"""], check=True, timeout=60)
