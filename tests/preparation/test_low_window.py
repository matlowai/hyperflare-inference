# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Sealing the low device window keeps every free span below the external floor reserved."""

import ctypes as C
import os
from types import SimpleNamespace

import pytest

from ignition.preparation.core_storage import CoreStorage

GRANULE = 2 << 20


class AddressSpace:
    """cuMemAddressReserve over occupied spans: a busy hint yields another address, as the driver does."""

    def __init__(self, occupied):
        self.taken = list(occupied)
        self.calls = 0

    def free(self, address, size):
        return all(address + size <= start or start + length <= address for start, length in self.taken)

    def call(self, name, *args):
        self.calls += 1
        if name == "cuMemAlloc_v2":
            # The driver's next device allocation goes to the lowest free granule.
            address = next(a for a in range(CoreStorage.LOW_SCAN_START, 1 << 45, GRANULE)
                           if self.free(a, GRANULE))
            C.cast(args[0], C.POINTER(C.c_uint64))[0] = address
        elif name == "cuMemAddressReserve":
            window, size, _, hint, _ = args
            size, hint = size.value, hint.value
            address = hint if self.free(hint, size) else 1 << 45
            self.taken.append((address, size))
            C.cast(window, C.POINTER(C.c_uint64))[0] = address
        elif name == "cuMemAddressFree":
            self.taken.remove((args[0].value, args[1].value))


def storage(space):
    owner = object.__new__(CoreStorage)
    owner.integrated, owner.granularity, owner.cuda, owner.low_reservations = True, GRANULE, space, []
    return owner


@pytest.mark.skipif(os.name == "nt", reason="Windows retains its low device allocation pool")
def test_every_free_span_below_the_floor_is_reserved_and_frees_are_resealed():
    floor, start = CoreStorage.EXTERNAL_FLOOR, CoreStorage.LOW_SCAN_START
    context = (0x327c00000, 0x32ee00000 - 0x327c00000)
    scratch = (0x380000000, 64 << 20)
    space = AddressSpace([context, scratch])
    owner = storage(space)
    owner.seal_low_window()
    reserved = sorted(owner.low_reservations)
    # Everything from the scan start to the floor is either occupied or reserved, and nothing more.
    spans = sorted(reserved + [context, scratch])
    assert spans[0][0] == start and spans[-1][0] + spans[-1][1] == floor
    assert all(a + n == b for (a, n), (b, _) in zip(spans, spans[1:]))
    # Storage freed later reopens a span; sealing again reserves just that span.
    space.taken.remove(scratch)
    calls = space.calls
    owner.seal_low_window()
    assert all(span in owner.low_reservations for span in reserved)
    filled = sorted(set(owner.low_reservations) - set(reserved))
    assert filled[0][0] == scratch[0] and filled[-1][0] + filled[-1][1] == sum(scratch)
    assert all(a + n == b for (a, n), (b, _) in zip(filled, filled[1:]))
    # Held spans are skipped, and a taken granule costs one probe (a reserve and a free).
    assert space.calls - calls < 2 * (context[1] // GRANULE) + 50


@pytest.mark.skipif(os.name == "nt", reason="Windows retains its low device allocation pool")
def test_setup_seals_the_window_and_verifies_allocations_land_above_the_floor():
    space = AddressSpace([(0x327c00000, 0x32ee00000 - 0x327c00000)])
    owner = storage(space)
    owner._reserve_low_window()
    assert owner.low_reservations
    # A driver that still places allocations below the floor fails setup.
    owner = storage(AddressSpace([]))
    owner.seal_low_window = lambda: None
    with pytest.raises(RuntimeError, match="still start at 0x100000000"):
        owner._reserve_low_window()


def test_windows_keeps_low_addresses_available_for_driver_allocations(monkeypatch):
    from ignition.preparation import core_storage

    monkeypatch.setattr(core_storage, "os", SimpleNamespace(name="nt"))
    space = AddressSpace([])
    storage(space).seal_low_window()
    assert space.calls == 0


@pytest.mark.parametrize("already_initialized,integrated,target_device,fail_reserve", [
    (False, True, 1, False),
    (True, True, 1, False),
    (True, True, 1, True),
    (False, False, 0, False),
])
def test_init_binds_device_context_across_low_window_and_mempool(
    monkeypatch, already_initialized, integrated, target_device, fail_reserve
):
    import sys
    import torch
    from ignition.preparation import core_storage

    events = []
    state = {"initialized": already_initialized, "current": 0}

    class FakeLibrary:
        flare_core_error = SimpleNamespace(restype=None)
        flare_core_snapshot = SimpleNamespace(restype=None)

        def __init__(self, _path):
            self.flare_core_initialize_window = lambda *args: 0

    class FakeCuda:
        def call(self, name, *args):
            if name == "cuDeviceGetAttribute":
                C.cast(args[0], C.POINTER(C.c_int))[0] = 0

    class FakePluggableAllocator:
        def __init__(self, *args):
            self._alloc = object()

        def allocator(self):
            return self._alloc

    class FakeMemPool:
        def __init__(self, _allocator):
            events.append(("mem_pool", state["current"]))
            self.id = (0, len(events))

    class StopAfterReserve(Exception):
        pass

    def fake_get_device_properties(device):
        # Match PyTorch: get_device_properties triggers _lazy_init() before set_device.
        state["initialized"] = True
        return SimpleNamespace(is_integrated=integrated, major=12, minor=1, total_memory=128 << 30)

    def fake_set_device(device):
        state["initialized"] = True
        state["current"] = device
        events.append(("set_device", device))

    def fake_reserve(self):
        events.append(("reserve", state["current"]))
        if fail_reserve:
            raise StopAfterReserve

    monkeypatch.setitem(
        sys.modules,
        "flare_heliopause",
        SimpleNamespace(flare_heliopause=SimpleNamespace(__file__="fake.so")),
    )
    monkeypatch.setattr(core_storage.C, "CDLL", FakeLibrary)
    monkeypatch.setattr(core_storage, "_Cuda", FakeCuda)
    monkeypatch.setattr(torch.cuda, "get_device_properties", fake_get_device_properties)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: state["initialized"])
    monkeypatch.setattr(torch.cuda, "current_device", lambda: state["current"])
    monkeypatch.setattr(torch.cuda, "set_device", fake_set_device)
    monkeypatch.setattr(torch.cuda.memory, "CUDAPluggableAllocator", FakePluggableAllocator)
    monkeypatch.setattr(torch.cuda, "MemPool", FakeMemPool)
    monkeypatch.setattr(torch.cuda, "use_mem_pool", lambda pool, device=None: (pool, device))
    monkeypatch.setattr(
        CoreStorage,
        "_snapshot",
        lambda self: dict(
            granularity=GRANULE,
            host_vmm=False,
            host_reserved=False,
            host_error=None,
            host_base=CoreStorage.HOST_BASE,
            host_extent=CoreStorage.HOST_RESERVATION_BYTES,
        ),
    )
    monkeypatch.setattr(CoreStorage, "_reserve_low_window", fake_reserve)

    owner = CoreStorage.__new__(CoreStorage)
    if fail_reserve and integrated and os.name != "nt":
        with pytest.raises(StopAfterReserve):
            CoreStorage.__init__(owner, rank=0, world=1, device=target_device)
        assert events == [("set_device", target_device), ("reserve", target_device), ("set_device", 0)]
        return

    CoreStorage.__init__(owner, rank=0, world=1, device=target_device)
    expected = [("set_device", target_device)]
    if integrated and os.name != "nt":
        expected.append(("reserve", target_device))
    expected.extend([("mem_pool", target_device), ("mem_pool", target_device)])
    if already_initialized and target_device != 0:
        expected.append(("set_device", 0))
    assert events == expected
