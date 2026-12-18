# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real 2-GPU TP CUDA verification for PeerSlab VMM lifetimes, zero-copy remote views, and IPC refcounting."""

import os
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _rank(rank, rendezvous):
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.module_images import ModuleImages
    from ignition.preparation.peer_storage import PeerSlab

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        with ModuleImages(), CoreStorage(rank=rank, world=2, device=rank) as storage:
            peer = storage.peer_storage
            granule = storage.granularity

            # 1. Verify single-granule VMM backing & descriptor reuse across 8 small buffers on real GPUs.
            # Pre-seed a dirty granule and free it so zero_init=True is exercised on recycled memory.
            pre_dirty = peer.cudaMalloc(granule)
            peer.cudaMemset(pre_dirty, 0xA5, granule)
            torch.cuda.synchronize()
            peer.cudaFree(pre_dirty)
            dist.barrier()

            with PeerSlab(peer, dist.group.WORLD, capacity_bytes=granule, zero_init=True) as slab:
                assert len(peer.owned) == 1
                assert sum(peer.owned.values()) == granule
                assert len(peer.imported_mappings) == 1

                # Verify zero_init synchronized before cross-rank handoff: remote read is immediately zero
                # without any caller-side torch.cuda.synchronize() or dist.barrier().
                s0 = slab.suballocate(4096)
                s1 = slab.suballocate(4096)
                local_t0 = s0.tensor((1024,), torch.int32)
                remote_t0 = s0.tensor((1024,), torch.int32, rank=1 - rank)
                assert local_t0.data_ptr() == s0.device_ptr
                assert remote_t0.data_ptr() == s0.peers[1 - rank]
                assert remote_t0.clone().count_nonzero().item() == 0
                assert local_t0.count_nonzero().item() == 0

                # Verify zero-copy cross-rank writes & reads (both local write -> remote read and remote write -> local read).
                local_t0.fill_(100 + rank)
                torch.cuda.synchronize()
                dist.barrier()
                assert (remote_t0.clone() == (100 + (1 - rank))).all().item()

                dist.barrier()
                remote_t0.fill_(200 + rank)
                torch.cuda.synchronize()
                dist.barrier()
                assert (local_t0.clone() == (200 + (1 - rank))).all().item()

                # Verify refcounted offset-0 open/close never unmaps parent slab.
                h0 = [None, None]
                dist.all_gather_object(h0, slab.cudaIpcGetMemHandleBytes(s0.device_ptr))
                r_a = slab.cudaIpcOpenMemHandleBytes(h0[1 - rank])
                r_b = slab.cudaIpcOpenMemHandleBytes(h0[1 - rank])
                assert r_a == r_b == s0.peers[1 - rank]
                slab.cudaIpcCloseMemHandle(r_a)
                slab.cudaIpcCloseMemHandle(r_b)
                with pytest.raises(KeyError):
                    slab.cudaIpcCloseMemHandle(r_a)
                # Parent mapping is still live after unmatched close attempt (holds 200 + rank written above).
                assert (remote_t0.clone() == (200 + rank)).all().item()

                # Verify 6 more small cudaMalloc calls reuse the single 2 MiB VMM slab.
                ptrs = [slab.cudaMalloc(1024) for _ in range(6)]
                assert len(peer.owned) == 1
                for p in ptrs:
                    slab.cudaFree(p)

                # Verify PeerStorage.reset() zeroes the backing slab across ranks.
                dist.barrier()
                slab.reset()
                torch.cuda.synchronize()
                dist.barrier()
                assert remote_t0.clone().count_nonzero().item() == 0

                # Verify overflow fallback allocation is also zeroed under zero_init=True.
                dirty = peer.cudaMalloc(4096)
                peer.cudaMemset(dirty, 0x5A, 4096)
                torch.cuda.synchronize()
                peer.cudaFree(dirty)
                fb_ptr = slab.cudaMalloc(granule)
                assert len(peer.owned) == 2
                from ignition.preparation.persistent import tensor_from_pointer

                fb_view = tensor_from_pointer(
                    fb_ptr,
                    shape=(4096,),
                    dtype=torch.uint8,
                    device=torch.device("cuda", rank),
                    nbytes=4096,
                )
                assert fb_view.count_nonzero().item() == 0
                slab.cudaFree(fb_ptr)

                # Keep s1 alive until barrier so close() tests unmap-before-free cleanly across ranks.
                assert s1.device_ptr == s0.device_ptr + 4096
                dist.barrier()

            assert peer.owned == {}
            assert peer.imported == {}
            assert peer.imported_mappings == {}
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1",
    reason="requires two assigned CUDA devices and FLARE_RUN_TP_CUDA_TESTS=1",
)
def test_peer_slab_2gpu_vmm_ipc_and_remote_views(tmp_path):
    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign two CUDA devices explicitly"
    assert torch.cuda.device_count() >= 2
    mp.spawn(_rank, args=((tmp_path / "gloo").as_uri(),), nprocs=2, join=True)
