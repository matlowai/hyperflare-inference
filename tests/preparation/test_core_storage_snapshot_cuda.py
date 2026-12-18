# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CoreStorage and ScratchPool snapshots remain memory-safe for MemPool IDs above 256."""

import os
import subprocess
import sys

import pytest


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                    reason="requires an explicitly assigned CUDA device")
def test_pool_snapshots_above_small_int_cache_do_not_corrupt_pymalloc():
    subprocess.run([sys.executable, "-c", """
import sys
import torch
from ignition.preparation.core_storage import CoreStorage

_ = torch.empty(1, device="cuda:0")
# Advance PyTorch's MemPool counter past CPython's immortal small-int cache (<= 256).
for _ in range(260):
    torch.cuda.MemPool()

storage = CoreStorage(device=0)
try:
    with storage.retain_transient_backing():
        for _ in range(8):
            with storage.transient():
                buf = torch.empty((1024,), device="cuda:0")
                del buf
            # Drain 32-byte PyLong pymalloc pools to surface any refcount underflow immediately.
            probe = [10**9 + i for i in range(4000)]
            del probe
        assert storage._retention_pool.id[1] > 256

    scratch = storage.scratch_pool()
    assert scratch.pool_id[1] > 256
    with scratch:
        buf = torch.empty((1024,), device="cuda:0")
        buf.fill_(7.0)
    ref_before = sys.getrefcount(scratch.pool_id[1])
    scratch.release_backing()
    ref_after = sys.getrefcount(scratch.pool_id[1])
    assert ref_after == ref_before, (ref_before, ref_after)
    probe = [10**9 + i for i in range(4000)]
    del probe
    scratch.materialize()
    buf.zero_()
    torch.cuda.synchronize()
    del buf
    scratch.retire()
finally:
    storage.close()
"""], check=True)


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                    reason="requires an explicitly assigned CUDA device")
def test_scratch_pool_discard_unbacked_and_stale_va_materialize():
    subprocess.run([sys.executable, "-c", """
import gc
import torch
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.examples import (
    declaration_tensor,
    flush_declaration_pool,
    retire_declaration_pools,
    set_declaration_pool,
)

storage = CoreStorage(device=0)
try:
    # 1. release_backing() -> drop tensors -> retire(discard_unbacked=True): no remap, no VA leak, no error.
    scratch = storage.scratch_pool()
    with scratch:
        buf = torch.full((4 * 1024 * 1024,), 3.0, dtype=torch.float32, device="cuda:0")
    torch.cuda.synchronize()
    free_allocated, _ = torch.cuda.mem_get_info(0)
    scratch.release_backing()
    free_unbacked, _ = torch.cuda.mem_get_info(0)
    assert free_unbacked > free_allocated, (free_allocated, free_unbacked)
    del buf
    gc.collect()
    scratch.retire(discard_unbacked=True)
    assert storage.error is None
    free_retired, _ = torch.cuda.mem_get_info(0)
    assert free_retired >= free_unbacked - (4 << 20), (free_unbacked, free_retired)

    # Subsequent ScratchPool allocation succeeds cleanly after discarded VA reclamation.
    scratch2 = storage.scratch_pool()
    with scratch2:
        live = torch.full((1024,), 5.0, dtype=torch.float32, device="cuda:0")
        dead = torch.full((2 * 1024 * 1024,), 9.0, dtype=torch.float32, device="cuda:0")
    torch.cuda.synchronize()
    scratch2.release_backing()
    del dead
    gc.collect()
    # empty_cache() can free inactive unbacked segments back to CoreStorage's free list;
    # materialize() must reconcile against currently owned segments and remap only live ones.
    torch.cuda.empty_cache()
    scratch2.materialize()
    assert storage.error is None
    # Remapped backing is zeroed (cuMemsetD8Async drained before return).
    assert live.count_nonzero().item() == 0
    del live
    scratch2.retire()
    assert storage.error is None

    # 2. Explicit phase-boundary flush_declaration_pool + retire_declaration_pools on real ScratchPools.
    examples = {}
    pool_a = storage.scratch_pool()
    set_declaration_pool(examples, pool_a, exclude_prefixes=("pinned.",))
    t1 = declaration_tensor(examples, "temp.x", (2 * 1024 * 1024,), torch.float32, "cuda:0")
    t_pin = declaration_tensor(examples, "pinned.y", (1024,), torch.float32, "cuda:0")
    t_pin.fill_(42.0)
    torch.cuda.synchronize()
    del t1
    pool_b = storage.scratch_pool()
    flush_declaration_pool(examples, next_pool=pool_b)
    # Pinned excluded tensor remains mapped and readable across pool flush!
    assert (t_pin == 42.0).all().item()
    t2 = declaration_tensor(examples, "temp.z", (1024,), torch.float32, "cuda:0")
    t2.fill_(7.0)
    torch.cuda.synchronize()
    assert (t2 == 7.0).all().item()
    del t2
    retire_declaration_pools(examples)
    assert storage.error is None
finally:
    storage.close()
"""], check=True)
