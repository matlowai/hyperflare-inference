# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only unit tests for MappedHost DeviceRequestState.histogram allocation."""

from types import SimpleNamespace

import torch

from ignition.components import sampling
from ignition.preparation import persistent


def test_device_request_state_histogram_host_allocator_keeps_int32_lossless():
    allocated = []

    def fake_host_allocate(name, shape, dtype):
        buf = torch.full(shape, 7, dtype=dtype, device="cpu")
        region = SimpleNamespace(
            name=name,
            address=buf.data_ptr(),
            extent=buf.numel() * buf.element_size(),
            closed=False,
            host_view=buf,
            device_view=buf,
        )
        allocated.append(region)
        return region

    state = sampling.DeviceRequestState.allocate(
        "cpu",
        vocab_size=256,
        capacity=4,
        host_allocator=fake_host_allocate,
    )
    assert len(allocated) == 1
    assert allocated[0].name == "request_histogram"
    assert state.histogram.dtype is torch.int32
    assert state.histogram.shape == (4, 256)
    assert state.histogram.data_ptr() == allocated[0].device_view.data_ptr()
    assert int(state.histogram.abs().sum()) == 0

    # Verify >32K counts remain 100% lossless in int32 (no int16 truncation).
    state.histogram[0, 42] = 65_537
    assert int(state.histogram[0, 42]) == 65_537

    # Verify persistent_copy retains MappedHost tensors ONLY when preserve_host=True,
    # and otherwise materializes a fresh copy.
    fake_storage = SimpleNamespace(host_regions=allocated, device=0, _persistent_arena=None)
    token = persistent._ACTIVE_STORAGE.set(fake_storage)
    try:
        copied = persistent.persistent_copy(state.histogram, preserve_host=True)
        copied_dev = persistent.persistent_copy(state.histogram)
    finally:
        persistent._ACTIVE_STORAGE.reset(token)
    assert copied is state.histogram
    assert copied.data_ptr() == state.histogram.data_ptr()
    assert copied_dev is not state.histogram
    assert torch.equal(copied_dev, state.histogram)


def test_device_request_state_default_allocates_device_histogram():
    state = sampling.DeviceRequestState.allocate(
        "cpu",
        vocab_size=128,
        capacity=2,
    )
    assert state.histogram.dtype is torch.int32
    assert state.histogram.shape == (2, 128)
    assert int(state.histogram.abs().sum()) == 0


def test_device_request_state_host_allocator_validates_device_view():
    import pytest

    def bad_dtype_alloc(name, shape, dtype):
        buf = torch.zeros(shape, dtype=torch.int16, device="cpu")
        return SimpleNamespace(host_view=buf, device_view=buf)

    with pytest.raises(ValueError, match="histogram"):
        sampling.DeviceRequestState.allocate("cpu", vocab_size=64, capacity=2, host_allocator=bad_dtype_alloc)

    def bad_shape_alloc(name, shape, dtype):
        buf = torch.zeros((shape[0], shape[1] + 1), dtype=dtype, device="cpu")
        return SimpleNamespace(host_view=buf, device_view=buf)

    with pytest.raises(ValueError, match="histogram"):
        sampling.DeviceRequestState.allocate("cpu", vocab_size=64, capacity=2, host_allocator=bad_shape_alloc)
