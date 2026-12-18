# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for PeerSlab and PeerSlabSlice suballocation and memory inventory accounting."""

import pickle
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from ignition.preparation.memory_inventory import Claim, attribute
from ignition.preparation.peer_storage import (
    DEFAULT_PEER_SLAB_BYTES,
    CudaByteBufferView,
    PeerSlab,
    PeerSlabSlice,
    PeerStorage,
)


def _fake_peer_storage(*, rank=0, world=3, base_address=0x10_0000_0000, granule=2 << 20):
    """Build a CPU-only PeerStorage test double backed by deterministic virtual addresses."""
    owner = object.__new__(PeerStorage)
    next_addr = [base_address + rank * 0x1000_0000]
    mappings = {}
    alloc_calls = []
    free_calls = []
    export_calls = []
    open_calls = []
    close_calls = []

    def fake_alloc(size, device, stream):
        nbytes = int(size.value)
        backed = ((nbytes + granule - 1) // granule) * granule
        ptr = next_addr[0]
        next_addr[0] += backed
        mappings[ptr] = SimpleNamespace(nbytes=backed)
        alloc_calls.append((ptr, nbytes, backed))
        return ptr

    def fake_free(ptr, size, device, stream):
        addr = int(ptr.value)
        free_calls.append(addr)
        mappings.pop(addr, None)

    owner.storage = SimpleNamespace(
        rank=rank,
        world=world,
        device=rank,
        error=None,
        cuda=SimpleNamespace(call=lambda *args: None),
        library=SimpleNamespace(flare_core_allocate=fake_alloc, flare_core_free=fake_free),
        mappings=mappings,
    )
    owner._export_ranks = tuple(range(world))
    owner.owned = {}
    owner.imported = {}
    owner.imported_mappings = {}
    owner.dynamic = {}
    owner.lib = None
    owner.funcs = None

    def fake_get_handle(pointer, *, ranks=None):
        ptr = int(pointer)
        export_calls.append(ptr)
        return pickle.dumps(("fake-vmm", rank, ptr, owner.owned[ptr]))

    def fake_open_handle(data):
        tag, src_rank, ptr, extent = pickle.loads(data)
        assert tag == "fake-vmm"
        open_calls.append((src_rank, ptr, extent))
        owner.imported[ptr] = extent
        owner.imported_mappings[ptr] = [(ptr, extent)]
        return ptr

    def fake_close_handle(pointer):
        ptr = int(pointer)
        close_calls.append(ptr)
        owner.imported_mappings.pop(ptr, None)
        owner.imported.pop(ptr, None)

    owner.cudaIpcGetMemHandleBytes = fake_get_handle
    owner.cudaIpcOpenMemHandleBytes = fake_open_handle
    owner.cudaIpcCloseMemHandle = fake_close_handle
    owner._trace = SimpleNamespace(
        alloc_calls=alloc_calls,
        free_calls=free_calls,
        export_calls=export_calls,
        open_calls=open_calls,
        close_calls=close_calls,
    )
    return owner


def test_peer_slab_suballocates_from_one_vmm_buffer_without_double_counting():
    ps = _fake_peer_storage(rank=0, world=1)
    slab = PeerSlab(ps, capacity_bytes=DEFAULT_PEER_SLAB_BYTES)

    assert len(ps._trace.alloc_calls) == 1
    assert ps.owned == {slab.device_ptr: DEFAULT_PEER_SLAB_BYTES}
    assert slab.owned is ps.owned
    assert slab.peers == (slab.device_ptr,)
    assert slab.used_bytes == 0
    assert slab.remaining_bytes == DEFAULT_PEER_SLAB_BYTES

    s0 = slab.suballocate(100)
    s1 = slab.suballocate(300)
    s2 = slab.suballocate(64, alignment=4096)

    assert isinstance(s0, PeerSlabSlice)
    assert s0.byte_offset == 0 and s0.nbytes == 100
    assert s0.device_ptr == slab.device_ptr
    assert s0.peers == (slab.device_ptr,)

    assert s1.byte_offset == 256 and s1.nbytes == 300
    assert s1.device_ptr == slab.device_ptr + 256
    assert s1.peers == (slab.device_ptr + 256,)

    assert s2.byte_offset == 4096 and s2.nbytes == 64
    assert s2.device_ptr == slab.device_ptr + 4096
    assert slab.used_bytes == 4096 + 64
    assert slab.remaining_bytes == DEFAULT_PEER_SLAB_BYTES - (4096 + 64)

    # Parent PeerStorage.owned still has exactly ONE 2 MiB entry -> no double counting!
    assert len(ps._trace.alloc_calls) == 1
    assert ps.owned == {slab.device_ptr: DEFAULT_PEER_SLAB_BYTES}
    assert s0.owned is ps.owned and s1.owned is ps.owned and s2.owned is ps.owned

    # Verify memory_inventory attribution counts the backing slab exactly once.
    backing = [(slab.device_ptr, slab.device_ptr + DEFAULT_PEER_SLAB_BYTES)]
    claims = [
        Claim(addr, addr + size, "TP communication", "PeerStorage.owned", "peer_storage.py", 110)
        for addr, size in ps.owned.items()
    ]
    rows = attribute(backing, claims)
    assert sum(row["nbytes"] for row in rows) == DEFAULT_PEER_SLAB_BYTES
    assert len(rows) == 1 and rows[0]["nbytes"] == DEFAULT_PEER_SLAB_BYTES

    slab.close()
    assert slab.closed
    assert ps.owned == {}
    assert ps._trace.free_calls == [slab.device_ptr]
    # Idempotent close.
    slab.close()
    assert ps._trace.free_calls == [slab.device_ptr]


def test_peer_slab_tp3_ipc_drop_in_shares_one_descriptor_across_collectives(monkeypatch):
    world = 3
    group = object()
    slabs = []
    storages = [_fake_peer_storage(rank=r, world=world) for r in range(world)]
    expected_bases = [0x10_0000_0000 + r * 0x1000_0000 for r in range(world)]

    for r in range(world):
        monkeypatch.setattr(dist, "get_rank", lambda group=None, _r=r: _r)
        monkeypatch.setattr(dist, "get_world_size", lambda group=None: world)
        monkeypatch.setattr(
            dist,
            "all_gather_object",
            lambda out, obj, group=None: out.__setitem__(
                slice(None),
                [
                    (42 if peer == 0 else 77 + peer, DEFAULT_PEER_SLAB_BYTES, pickle.dumps(("fake-vmm", peer, expected_bases[peer], DEFAULT_PEER_SLAB_BYTES)))
                    for peer in range(world)
                ],
            ),
        )
        slabs.append(PeerSlab(storages[r], group=group, capacity_bytes=DEFAULT_PEER_SLAB_BYTES))

    # All ranks adopt rank 0's slab_id even when rank-local IDs differ.
    assert {slab._slab_id for slab in slabs} == {42}

    for r, slab in enumerate(slabs):
        assert slab.device_ptr == expected_bases[r]
        assert slab.peers == tuple(expected_bases)
        assert len(storages[r]._trace.alloc_calls) == 1
        assert len(storages[r]._trace.export_calls) == 1
        assert len(storages[r]._trace.open_calls) == world - 1

    # Simulate 4 tiny b12x collectives using `ipc=slab` directly: zero extra VMM allocations or IPC exports!
    for collective_idx, nbytes in enumerate((4096, 8192, 16384, 512)):
        ptrs = [slab.cudaMalloc(nbytes) for slab in slabs]
        handles = [slab.cudaIpcGetMemHandleBytes(ptrs[r]) for r, slab in enumerate(slabs)]
        for r, slab in enumerate(slabs):
            opened = [
                ptrs[r] if peer == r else slab.cudaIpcOpenMemHandleBytes(handles[peer])
                for peer in range(world)
            ]
            byte_offset = ptrs[r] - expected_bases[r]
            assert opened == [expected_bases[peer] + byte_offset for peer in range(world)]
            for peer in range(world):
                if peer != r:
                    slab.cudaIpcCloseMemHandle(opened[peer])
            slab.cudaFree(ptrs[r])

    for r, ps in enumerate(storages):
        assert len(ps._trace.alloc_calls) == 1
        assert len(ps._trace.export_calls) == 1
        assert len(ps._trace.open_calls) == world - 1
        assert len(ps._trace.close_calls) == 0
        assert ps.owned == {expected_bases[r]: DEFAULT_PEER_SLAB_BYTES}

    # Closing the slabs releases all remote mappings and frees the single VMM buffer once per rank.
    for r, slab in enumerate(slabs):
        slab.close()
        assert storages[r].owned == {}
        assert storages[r].imported == {}
        assert len(storages[r]._trace.close_calls) == world - 1
        assert storages[r]._trace.free_calls == [expected_bases[r]]


def test_peer_slab_fallback_and_exhaustion_and_slice_tensor_validation(monkeypatch):
    ps = _fake_peer_storage(rank=0, world=1)
    with PeerSlab(ps, capacity_bytes=1024, alignment=256, fallback=True) as slab:
        s0 = slab.suballocate(512)
        assert slab.remaining_bytes == 512

        # Direct suballocate raises MemoryError when exceeding remaining slab space.
        with pytest.raises(MemoryError):
            slab.suballocate(600)

        # cudaMalloc falls back to parent PeerStorage when fallback=True.
        big_ptr = slab.cudaMalloc(4096)
        assert big_ptr in ps.owned
        assert len(ps._trace.alloc_calls) == 2
        slab.cudaFree(big_ptr)
        assert big_ptr not in ps.owned

        # Slice .tensor() validates bounds and builds a zero-copy view via tensor_from_pointer (local and peer).
        import ignition.preparation.persistent as persistent_mod

        calls = []

        def fake_tensor_from_pointer(ptr, *, shape, dtype, device, nbytes):
            calls.append((ptr, shape, dtype, device, nbytes))
            return torch.empty(shape, dtype=dtype)

        monkeypatch.setattr(persistent_mod, "tensor_from_pointer", fake_tensor_from_pointer)
        view = s0.tensor((8, 16), torch.bfloat16)
        assert view.shape == (8, 16)
        assert view.dtype == torch.bfloat16
        assert calls[-1] == (s0.device_ptr, (8, 16), torch.bfloat16, torch.device("cuda", 0), 256)

        peer_view = s0.tensor((8, 16), torch.bfloat16, rank=0)
        assert peer_view.shape == (8, 16)
        assert calls[-1] == (s0.peers[0], (8, 16), torch.bfloat16, torch.device("cuda", 0), 256)

        with pytest.raises(IndexError, match="out of range"):
            s0.tensor((8,), torch.uint8, rank=-1)
        with pytest.raises(IndexError, match="out of range"):
            s0.tensor((8,), torch.uint8, rank=True)
        with pytest.raises(ValueError, match="exceeds slice size"):
            s0.tensor((512,), torch.float16)

        # CudaByteBufferView exposes the expected __cuda_array_interface__ contract.
        raw_view = CudaByteBufferView(s0.device_ptr, 256)
        assert raw_view.__cuda_array_interface__ == {
            "shape": (256,),
            "typestr": "|u1",
            "data": (s0.device_ptr, False),
            "version": 3,
        }

    # Strict mode (fallback=False) raises MemoryError on cudaMalloc overflow.
    ps2 = _fake_peer_storage(rank=0, world=1)
    with PeerSlab(ps2, capacity_bytes=512, fallback=False) as strict_slab:
        with pytest.raises(MemoryError):
            strict_slab.cudaMalloc(1024)


def test_peer_slab_rejects_invalid_arguments_and_mismatched_handles():
    ps = _fake_peer_storage(rank=0, world=1)
    with pytest.raises(ValueError, match="capacity_bytes"):
        PeerSlab(ps, capacity_bytes=0)
    with pytest.raises(ValueError, match="power of two"):
        PeerSlab(ps, capacity_bytes=1024, alignment=300)

    with PeerSlab(ps, capacity_bytes=1024) as slab_a:
        with PeerSlab(ps, capacity_bytes=1024) as slab_b:
            ptr_a = slab_a.cudaMalloc(256)
            handle_a = slab_a.cudaIpcGetMemHandleBytes(ptr_a)
            with pytest.raises(ValueError, match="PeerSlab handle mismatch"):
                slab_b.cudaIpcOpenMemHandleBytes(handle_a)
            with pytest.raises(ValueError, match="power of two"):
                slab_a.suballocate(64, alignment=12)
            with pytest.raises(ValueError, match="nbytes"):
                slab_a.suballocate(0)

    with pytest.raises(RuntimeError, match="closed"):
        slab_a.suballocate(64)


def test_peer_slab_and_slice_are_unavailable_to_forward_pickler():
    from ignition.preparation.forward_metadata import _Unavailable, dumps, loads

    ps = _fake_peer_storage(rank=0, world=1)
    with PeerSlab(ps, capacity_bytes=1024) as slab:
        sl = slab.suballocate(256)
        restored = loads(dumps((slab, sl)))
        assert isinstance(restored[0], _Unavailable)
        assert isinstance(restored[1], _Unavailable)


def test_peer_slab_zero_init_uses_lib_or_peer_memset_and_raises_when_unavailable():
    # 1. Uses peer_storage.cudaMemset + cudaDeviceSynchronize when self.lib is absent.
    memset_calls = []
    ps = _fake_peer_storage(rank=0, world=1)
    ps.cudaMemset = lambda ptr, val, count: memset_calls.append(("memset", ptr, val, count))
    ps.cudaDeviceSynchronize = lambda: memset_calls.append(("sync",))
    with PeerSlab(ps, capacity_bytes=1024, zero_init=True) as slab:
        assert memset_calls == [("memset", slab.device_ptr, 0, 1024), ("sync",)]
        assert not hasattr(slab, "funcs")
        sl = slab.suballocate(256)
        assert not hasattr(sl, "funcs")

    # 2. Uses self.lib.cudaMemset + cudaDeviceSynchronize via _CudaRuntimeBridge when self.lib is present.
    lib_calls = []

    class FakeLib:
        def cudaMemset(self, ptr, val, count):
            lib_calls.append(("memset", ptr.value, val, count))
            return 0

        def cudaDeviceSynchronize(self):
            lib_calls.append(("sync",))
            return 0

    ps_lib = _fake_peer_storage(rank=0, world=1)
    ps_lib.lib = FakeLib()
    with PeerSlab(ps_lib, capacity_bytes=512, zero_init=True) as slab:
        assert lib_calls == [("memset", slab.device_ptr, 0, 512), ("sync",)]

    # 3. Uses storage.cuda.call("cuMemsetD8_v2", ...) + cuCtxSynchronize when lib and peer_storage.cudaMemset are absent.
    cuda_calls = []
    ps_cuda = _fake_peer_storage(rank=0, world=1)
    ps_cuda.storage.cuda = SimpleNamespace(
        call=lambda name, *args: cuda_calls.append((name, *(a.value for a in args)))
    )
    with PeerSlab(ps_cuda, capacity_bytes=512, zero_init=True) as slab:
        assert cuda_calls == [("cuMemsetD8_v2", slab.device_ptr, 0, 512), ("cuCtxSynchronize",)]
        # Fallback allocations also honor zero_init=True and synchronize before returning.
        fb_ptr = slab.cudaMalloc(1024)
        assert cuda_calls[-2:] == [("cuMemsetD8_v2", fb_ptr, 0, 1024), ("cuCtxSynchronize",)]

    # 4. Raises RuntimeError and frees allocated slab when zero_init=True has no memset path.
    ps_none = _fake_peer_storage(rank=0, world=1)
    ps_none.storage.cuda = None
    with pytest.raises(RuntimeError, match="cannot zero memory"):
        PeerSlab(ps_none, capacity_bytes=512, zero_init=True)
    assert ps_none.owned == {}


def test_peer_slab_forwards_subgroup_ranks_to_ipc_export(monkeypatch):
    import torch.distributed as dist

    exported_ranks = []
    ps = _fake_peer_storage(rank=0, world=4)
    orig_export = ps.cudaIpcGetMemHandleBytes

    def tracking_export(pointer, *, ranks=None):
        exported_ranks.append(ranks)
        return orig_export(pointer, ranks=ranks)

    ps.cudaIpcGetMemHandleBytes = tracking_export
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda group=None: [0, 2])
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out, obj, group=None: out.__setitem__(slice(None), [obj, (obj[0], obj[1], obj[2])]),
    )
    with PeerSlab(ps, group="sub", capacity_bytes=1024) as slab:
        assert exported_ranks == [(0, 2)]
        assert slab.world_size == 2
        # Fallback export also inherits subgroup ranks (0, 2).
        fb_ptr = slab.cudaMalloc(2048)
        slab.cudaIpcGetMemHandleBytes(fb_ptr)
        assert exported_ranks == [(0, 2), (0, 2)]

    # Raw (non-pickled) fallback handle and duck-typed peer_storage without ranks kwarg work cleanly.
    raw_handles = []
    ps_raw = _fake_peer_storage(rank=0, world=1)
    ps_raw.cudaIpcGetMemHandleBytes = lambda ptr: b"\x00" * 64
    ps_raw.cudaIpcOpenMemHandleBytes = lambda data: (raw_handles.append(data) or 0x77_0000)
    with PeerSlab(ps_raw, capacity_bytes=512, fallback=True) as slab_raw:
        fb_ptr = slab_raw.cudaMalloc(1024)
        raw = slab_raw.cudaIpcGetMemHandleBytes(fb_ptr)
        assert raw == b"\x00" * 64
        opened = slab_raw.cudaIpcOpenMemHandleBytes(raw)
        assert opened == 0x77_0000 and raw_handles == [raw]
        slab_raw.cudaIpcCloseMemHandle(opened)
        assert ps_raw._trace.close_calls == [0x77_0000]


def test_peer_slab_slice_guards_double_allocation_and_closed_parent():
    ps = _fake_peer_storage(rank=0, world=1)
    with PeerSlab(ps, capacity_bytes=1024) as slab:
        sl = slab.suballocate(256)
        ptr = sl.cudaMalloc(128)
        assert ptr == sl.device_ptr

        # Second active cudaMalloc on the same slice must fail instead of silently aliasing.
        with pytest.raises(MemoryError, match="already has an active allocation"):
            sl.cudaMalloc(64)

        # Freeing releases the slot for a subsequent sequential allocation.
        sl.cudaFree(ptr)
        assert sl.cudaMalloc(256) == sl.device_ptr
        sl.cudaFree(ptr)

    # After parent slab closes, slice AND parent handle operations must fail cleanly.
    assert slab.peers == ()
    with pytest.raises(RuntimeError, match="closed"):
        sl.cudaMalloc(64)
    with pytest.raises(RuntimeError, match="closed"):
        sl.tensor((16,), torch.uint8)
    with pytest.raises(RuntimeError, match="closed"):
        sl.cudaIpcGetMemHandleBytes(sl.device_ptr)
    with pytest.raises(RuntimeError, match="closed"):
        slab.cudaIpcGetMemHandleBytes(sl.device_ptr)
    with pytest.raises(RuntimeError, match="closed"):
        slab.cudaIpcOpenMemHandleBytes(b"anything")
    with pytest.raises(RuntimeError, match="closed"):
        sl.cudaIpcOpenMemHandleBytes(b"anything")


def test_peer_slab_refcounts_open_slices_and_never_unmaps_parent_on_offset0_double_close(monkeypatch):
    world = 2
    storages = [_fake_peer_storage(rank=r, world=world) for r in range(world)]
    expected_bases = [0x10_0000_0000 + r * 0x1000_0000 for r in range(world)]
    slabs = []
    for r in range(world):
        monkeypatch.setattr(dist, "get_rank", lambda group=None, _r=r: _r)
        monkeypatch.setattr(dist, "get_world_size", lambda group=None: world)
        monkeypatch.setattr(
            dist,
            "all_gather_object",
            lambda out, obj, group=None: out.__setitem__(
                slice(None),
                [
                    (999, DEFAULT_PEER_SLAB_BYTES, pickle.dumps(("fake-vmm", peer, expected_bases[peer], DEFAULT_PEER_SLAB_BYTES)))
                    for peer in range(world)
                ],
            ),
        )
        slabs.append(PeerSlab(storages[r], group="g", capacity_bytes=DEFAULT_PEER_SLAB_BYTES))

    # Offset-0 slice and non-zero slice from rank 1 opened twice on rank 0.
    p0 = slabs[1].cudaMalloc(256)
    p1 = slabs[1].cudaMalloc(256)
    h0 = slabs[1].cudaIpcGetMemHandleBytes(p0)
    h1 = slabs[1].cudaIpcGetMemHandleBytes(p1)

    r0_a = slabs[0].cudaIpcOpenMemHandleBytes(h0)
    r0_b = slabs[0].cudaIpcOpenMemHandleBytes(h0)
    r1_a = slabs[0].cudaIpcOpenMemHandleBytes(h1)
    r1_b = slabs[0].cudaIpcOpenMemHandleBytes(h1)
    assert r0_a == r0_b == expected_bases[1]
    assert r1_a == r1_b == expected_bases[1] + 256

    # Two closes match the two opens; a third close must raise KeyError and NOT unmap parent slab.
    slabs[0].cudaIpcCloseMemHandle(r0_a)
    slabs[0].cudaIpcCloseMemHandle(r0_b)
    with pytest.raises(KeyError, match="not an open PeerSlab slice handle"):
        slabs[0].cudaIpcCloseMemHandle(r0_a)
    assert expected_bases[1] in storages[0].imported_mappings
    assert storages[0]._trace.close_calls == []

    slabs[0].cudaIpcCloseMemHandle(r1_a)
    slabs[0].cudaIpcCloseMemHandle(r1_b)
    with pytest.raises(KeyError, match="not an open PeerSlab slice handle"):
        slabs[0].cudaIpcCloseMemHandle(r1_a)

    for slab in slabs:
        slab.close()
    assert storages[0].imported_mappings == {}
    assert storages[0]._trace.close_calls == [expected_bases[1]]


def test_peer_slab_close_frees_unfreed_fallback_allocations():
    # Normal scope exit frees every remaining fallback VMM allocation alongside the backing slab.
    ps = _fake_peer_storage(rank=0, world=1)
    with PeerSlab(ps, capacity_bytes=512, fallback=True) as slab:
        fb1 = slab.cudaMalloc(2048)
        fb2 = slab.cudaMalloc(4096)
        assert fb1 in ps.owned and fb2 in ps.owned
        assert len(ps.owned) == 3

    assert ps.owned == {}
    assert set(ps._trace.free_calls) == {slab.device_ptr, fb1, fb2}

    # Exception exit also frees fallback allocations without leaking VMM memory.
    ps_exc = _fake_peer_storage(rank=0, world=1)
    with pytest.raises(RuntimeError, match="boom"):
        with PeerSlab(ps_exc, capacity_bytes=512, fallback=True) as slab_exc:
            fb_exc = slab_exc.cudaMalloc(2048)
            assert fb_exc in ps_exc.owned
            raise RuntimeError("boom")
    assert ps_exc.owned == {}
    assert set(ps_exc._trace.free_calls) == {slab_exc.device_ptr, fb_exc}


def test_peer_slab_cuda_free_resets_slice_allocated_and_exit_preserves_body_exception():
    # Freeing a PeerSlabSlice allocation through the parent slab resets _allocated so reuse succeeds.
    ps = _fake_peer_storage(rank=0, world=1)
    with PeerSlab(ps, capacity_bytes=1024) as slab:
        sl = slab.suballocate(256)
        ptr = sl.cudaMalloc(128)
        assert ptr == sl.device_ptr
        slab.cudaFree(ptr)
        assert sl.cudaMalloc(256) == sl.device_ptr
        slab.cudaFree(ptr)

    # Cleanup failures inside __exit__ must not mask an active exception from the with-body.
    ps_err = _fake_peer_storage(rank=0, world=1)
    orig_free = ps_err.cudaFree

    def failing_free(pointer):
        orig_free(pointer)
        raise RuntimeError("free boom")

    ps_err.cudaFree = failing_free
    with pytest.raises(ValueError, match="body boom") as exc_info:
        with PeerSlab(ps_err, capacity_bytes=512) as slab_err:
            raise ValueError("body boom")
    assert slab_err.closed is True
    assert any("PeerSlab cleanup also failed: RuntimeError('free boom')" in note for note in exc_info.value.__notes__)

    # On normal exit without a body exception, cleanup failures still propagate.
    ps_normal = _fake_peer_storage(rank=0, world=1)
    orig_free_normal = ps_normal.cudaFree

    def failing_free_normal(pointer):
        orig_free_normal(pointer)
        raise RuntimeError("normal exit free boom")

    ps_normal.cudaFree = failing_free_normal
    with pytest.raises(RuntimeError, match="normal exit free boom"):
        with PeerSlab(ps_normal, capacity_bytes=512):
            pass


def test_peer_slab_group_none_nonzero_rank_and_fallback_remote_refcounts(monkeypatch):
    # group=None uses local rank 0 even when storage.rank > 0, so tensor(rank=sl.rank) and handle round-trip work.
    ps_rank2 = _fake_peer_storage(rank=2, world=4)
    seen_ptr = []
    import ignition.preparation.persistent as persistent_mod

    monkeypatch.setattr(
        persistent_mod,
        "tensor_from_pointer",
        lambda ptr, *, shape, dtype, device, nbytes: (seen_ptr.append(ptr) or torch.empty(shape, dtype=dtype)),
    )
    with PeerSlab(ps_rank2, group=None, capacity_bytes=1024) as slab:
        assert slab.rank == 0 and slab.world_size == 1 and len(slab.peers) == 1
        sl = slab.suballocate(256)
        sl.tensor((64,), torch.int32, rank=sl.rank)
        assert seen_ptr == [sl.device_ptr]
        handle = slab.cudaIpcGetMemHandleBytes(sl.device_ptr)
        opened = slab.cudaIpcOpenMemHandleBytes(handle)
        assert opened == sl.device_ptr
        slab.cudaIpcCloseMemHandle(opened)

    # Fallback remote pointers opened multiple times close 1:1 on explicit close and during slab.close().
    ps_fb = _fake_peer_storage(rank=0, world=1)
    raw_handle_a = b"cposix\nsystem\n" + b"\x00" * 50  # arbitrary bytes with pickle-like prefix must not invoke pickle
    raw_handle_b = b"\x80\x04" + b"\x11" * 62
    ps_fb.cudaIpcOpenMemHandleBytes = lambda data: (0xAA_0000 if data == raw_handle_a else 0xBB_0000)
    with PeerSlab(ps_fb, capacity_bytes=512, fallback=True) as slab_fb:
        # Matched duplicate opens/closes on handle A:
        assert slab_fb.cudaIpcOpenMemHandleBytes(raw_handle_a) == 0xAA_0000
        assert slab_fb.cudaIpcOpenMemHandleBytes(raw_handle_a) == 0xAA_0000
        slab_fb.cudaIpcCloseMemHandle(0xAA_0000)
        slab_fb.cudaIpcCloseMemHandle(0xAA_0000)
        assert ps_fb._trace.close_calls == [0xAA_0000, 0xAA_0000]
        # Unclosed duplicate opens on handle B must be closed count times on slab.close():
        assert slab_fb.cudaIpcOpenMemHandleBytes(raw_handle_b) == 0xBB_0000
        assert slab_fb.cudaIpcOpenMemHandleBytes(raw_handle_b) == 0xBB_0000
        assert slab_fb.cudaIpcOpenMemHandleBytes(raw_handle_b) == 0xBB_0000
    assert ps_fb._trace.close_calls == [0xAA_0000, 0xAA_0000, 0xBB_0000, 0xBB_0000, 0xBB_0000]

    # Deterministic VMM granule savings: 8 small buffers in one 2 MiB PeerSlab vs 8 raw PeerStorage allocations (16 MiB).
    ps_raw_cmp = _fake_peer_storage(rank=0, world=1)
    raw_ptrs = [ps_raw_cmp.cudaMalloc(4096) for _ in range(8)]
    assert len(ps_raw_cmp.owned) == 8 and sum(ps_raw_cmp.owned.values()) == 8 * DEFAULT_PEER_SLAB_BYTES
    for p in raw_ptrs:
        ps_raw_cmp.cudaFree(p)

    ps_slab_cmp = _fake_peer_storage(rank=0, world=1)
    with PeerSlab(ps_slab_cmp, capacity_bytes=DEFAULT_PEER_SLAB_BYTES) as cmp_slab:
        for _ in range(8):
            cmp_slab.suballocate(4096)
        assert len(ps_slab_cmp.owned) == 1 and sum(ps_slab_cmp.owned.values()) == DEFAULT_PEER_SLAB_BYTES


def test_peer_slab_closed_handle_guard_recycled_va_and_unique_slab_ids():
    # Closed slab must refuse cudaIpcCloseMemHandle and never delegate to peer_storage (recycled VA safety).
    ps = _fake_peer_storage(rank=0, world=1)
    slab1 = PeerSlab(ps, capacity_bytes=512)
    sl1 = slab1.suballocate(128)
    handle1 = slab1.cudaIpcGetMemHandleBytes(sl1.device_ptr)
    opened1 = slab1.cudaIpcOpenMemHandleBytes(handle1)
    slab1.close()

    # Simulate a recycled VA now owned by a newer live peer mapping on peer_storage.
    ps._trace.close_calls.clear()
    with pytest.raises(RuntimeError, match="closed PeerSlab"):
        slab1.cudaIpcCloseMemHandle(opened1)
    with pytest.raises(RuntimeError, match="closed PeerSlab"):
        sl1.cudaIpcCloseMemHandle(opened1)
    assert ps._trace.close_calls == []

    # Open slab must also reject untracked pointers without delegating to peer_storage.
    with PeerSlab(ps, capacity_bytes=512) as slab2:
        with pytest.raises(KeyError, match="not an open PeerSlab handle"):
            slab2.cudaIpcCloseMemHandle(0xDEADBEEF)
        assert ps._trace.close_calls == []

        # Random 64-bit slab IDs prevent deterministic collisions across distinct slabs.
        with PeerSlab(ps, capacity_bytes=512) as slab3:
            assert slab2._slab_id != slab3._slab_id
            h2 = slab2.cudaIpcGetMemHandleBytes(slab2.suballocate(64).device_ptr)
            with pytest.raises(ValueError, match="PeerSlab handle mismatch"):
                slab3.cudaIpcOpenMemHandleBytes(h2)
