# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed continuation regions preserve alignment, slot isolation, and byte identity."""

import pytest
import torch

from ignition.components.state import StateLayout, StateStorage, save_hidden


def test_mixed_dtype_regions_alias_only_their_slot_bytes():
    layout = StateLayout.from_specs((("count", (1,), torch.int64),
                                    ("history", (3, 5), torch.bfloat16),
                                    ("recurrent", (2, 3, 3), torch.float32)))
    assert [region.offset for region in layout.regions] == [0, 256, 512]
    assert layout.row_bytes == 768
    pool = StateStorage.allocate(layout, 6, "cpu")
    for region in layout.regions:
        view = pool.region(region.name)
        assert view.stride(0) * view.element_size() == layout.row_bytes
        assert view.untyped_storage().data_ptr() == pool.backing.data_ptr()
        view[1].fill_(3)
        assert not view[0].count_nonzero() and not view[2:].count_nonzero()
    pool.backing[5].copy_(pool.backing[1])
    for region in layout.regions:
        torch.testing.assert_close(pool.region(region.name)[5], pool.region(region.name)[1], rtol=0, atol=0)
    assert layout.snapshot_capacity(1535) == 1


@pytest.mark.parametrize("specifications,error", [
    ([], ValueError),
    ([("", (1,), torch.float32)], ValueError),
    ([("x", (1,), torch.float32)] * 2, ValueError),
    ([("x", (0,), torch.float32)], ValueError),
    ([("x", (True,), torch.float32)], ValueError),
    ([("x", (1,), "float32")], TypeError),
])
def test_invalid_region_specifications(specifications, error):
    with pytest.raises(error):
        StateLayout.from_specs(specifications)


def test_hidden_checkpoints_preserve_unselected_physical_slots():
    pool = StateStorage.allocate(StateLayout.from_specs((("hidden", (7,), torch.bfloat16),)), 6, "cpu")
    pool.backing.fill_(0x31)
    before = pool.backing.clone()
    source = torch.arange(28, dtype=torch.bfloat16).reshape(4, 7)
    save_hidden(source, pool.region("hidden")[1:5], torch.tensor([2, -1, 0, 3]), torch.tensor([1, 0, 1, 0]))
    torch.testing.assert_close(pool.region("hidden")[1], source[2])
    torch.testing.assert_close(pool.region("hidden")[3], source[0])
    assert torch.equal(pool.backing[[0, 2, 4, 5]], before[[0, 2, 4, 5]])


def test_declared_state_extent_does_not_depend_on_rank_local_device_memory():
    class Storage:
        def device_allocate(self, name, shape, dtype, *, group, maximum, units):
            assert units in (3, 6)
            assert (name, group, maximum) == ("continuations", "STATE_ROWS", 73)
            return torch.zeros(shape, dtype=dtype)

    layout = StateLayout.from_specs((("hidden", (7,), torch.bfloat16),))
    pool = StateStorage.allocate(layout, 6, "cpu", storage=Storage(), maximum_slots=73)
    assert pool.backing.shape == (6, layout.row_bytes)
    assert pool.memory_capacity.tolist() == [6, 0]
    partial = StateStorage.allocate(layout, 6, "cpu", storage=Storage(), maximum_slots=73, backed_slots=3)
    assert partial.backing.shape == pool.backing.shape
    assert partial.memory_capacity.tolist() == [3, 0]
    with pytest.raises(ValueError, match="partial state backing"):
        StateStorage.allocate(layout, 6, "cpu", backed_slots=3)
    with pytest.raises(ValueError, match="extent"):
        StateStorage.allocate(layout, 6, "cpu", storage=Storage(), maximum_slots=5)


def test_request_row_scatter_and_prefix_gather_preserve_unselected_data():
    from ignition.components.state import gather_rows, scatter_rows

    retained = torch.full((4, 7, 13), -1.0)
    proposals = torch.arange(2 * 3 * 13, dtype=torch.float32).view(2, 3, 13)
    scatter_rows(proposals, torch.tensor([3, 1]), retained, torch.tensor([True, True]))
    assert torch.equal(retained[3, :3], proposals[0])
    assert torch.equal(retained[1, :3], proposals[1])
    assert retained[[0, 2]].eq(-1).all() and retained[:, 3:].eq(-1).all()
    verification = torch.empty((2, 2, 13))
    gather_rows(retained, torch.tensor([1, 3]), verification)
    assert verification.is_contiguous()
    assert torch.equal(verification, proposals[[1, 0], :2])
    scatter_rows(proposals, torch.tensor([-1, 0]), retained, torch.tensor([True, False]))
    assert retained[0].eq(-1).all()
    # By default, scatter_rows protects null continuation slot 0 even when active.
    scatter_rows(proposals, torch.tensor([0, 2]), retained, torch.tensor([True, True]))
    assert retained[0].eq(-1).all()
    assert torch.equal(retained[2, :3], proposals[1])
    # Explicit allow_zero=True permits 0-indexed non-continuation targets such as KV pages.
    scatter_rows(proposals, torch.tensor([0, 2]), retained, torch.tensor([True, False]), allow_zero=True)
    assert torch.equal(retained[0, :3], proposals[0])


def test_scatter_rows_respects_dynamic_memory_capacity():
    from ignition.components.state import scatter_rows

    retained = torch.full((6, 4), -1.0)
    proposals = torch.arange(8, dtype=torch.float32).view(2, 4)
    capacity = torch.tensor([3, 0], dtype=torch.int64)
    scatter_rows(proposals, torch.tensor([2, 4]), retained, torch.tensor([True, True]), memory_capacity=capacity)
    assert torch.equal(retained[2], proposals[0])
    assert retained[4].eq(-1).all()
    capacity[0] = 5
    scatter_rows(proposals, torch.tensor([2, 4]), retained, torch.tensor([False, True]), memory_capacity=capacity)
    assert torch.equal(retained[4], proposals[1])
    with pytest.raises(ValueError, match="memory_capacity"):
        scatter_rows(proposals, torch.tensor([1, 2]), retained, torch.tensor([True, True]),
                     memory_capacity=torch.tensor([3], dtype=torch.int32))


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires CUDA",
)
def test_cuda_scatter_rows_dynamic_capacity_and_null_slot_protection():
    import os

    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1")
    from ignition.components.state import gather_rows, scatter_rows

    device = torch.device("cuda")
    retained = torch.full((6, 4), -1.0, device=device)
    proposals = torch.arange(8, dtype=torch.float32, device=device).view(2, 4)
    capacity = torch.tensor([3, 0], dtype=torch.int64, device=device)

    # Null slot 0 is rejected by default; slot 4 is rejected while capacity[0] == 3.
    scatter_rows(proposals, torch.tensor([0, 4], dtype=torch.int64, device=device), retained,
                 torch.tensor([True, True], device=device), memory_capacity=capacity)
    assert retained[0].eq(-1).all() and retained[4].eq(-1).all()

    # Raising live capacity permits slot 4 without recompiling.
    capacity[0] = 5
    scatter_rows(proposals, torch.tensor([2, 4], dtype=torch.int64, device=device), retained,
                 torch.tensor([True, True], device=device), memory_capacity=capacity)
    assert torch.equal(retained[2], proposals[0])
    assert torch.equal(retained[4], proposals[1])

    # Explicit allow_zero=True writes slot 0 for 0-indexed page tables.
    scatter_rows(proposals, torch.tensor([0, 2], dtype=torch.int64, device=device), retained,
                 torch.tensor([True, False], device=device), allow_zero=True)
    assert torch.equal(retained[0], proposals[0])

    gathered = torch.empty((2, 4), dtype=torch.float32, device=device)
    gather_rows(retained, torch.tensor([4, 2], dtype=torch.int32, device=device), gathered)
    assert torch.equal(gathered, proposals[[1, 0]])


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires CUDA",
)
def test_cuda_wide_row_kernels_exceed_legacy_griddim_y_ceiling():
    import os

    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1")
    from ignition.components.state import gather_rows, gather_rows_three, scatter_rows

    device = torch.device("cuda")
    # 70,000 * 1024 + 37 > 65,535 * 1024 forces >65,535 column blocks on gridDim.x
    # and exercises the tail mask on the final partial block.
    width = 70_000 * 1024 + 37
    pool = torch.zeros((3, width), dtype=torch.uint8, device=device)
    src = torch.zeros((2, width), dtype=torch.uint8, device=device)
    probe_cols = [0, 1023, 1024, 65_535 * 1024, 65_536 * 1024, width - 1]
    for idx, col in enumerate(probe_cols):
        src[0, col] = (idx + 11) % 251
        src[1, col] = (idx + 73) % 251

    scatter_rows(
        src,
        torch.tensor([2, 1], dtype=torch.int64, device=device),
        pool,
        torch.tensor([True, True], device=device),
    )
    assert int(pool[0].sum().item()) == 0
    for idx, col in enumerate(probe_cols):
        assert int(pool[2, col].item()) == (idx + 11) % 251
        assert int(pool[1, col].item()) == (idx + 73) % 251

    dst = torch.empty((2, width), dtype=torch.uint8, device=device)
    gather_rows(pool, torch.tensor([1, 2], dtype=torch.int32, device=device), dst)
    for idx, col in enumerate(probe_cols):
        assert int(dst[0, col].item()) == (idx + 73) % 251
        assert int(dst[1, col].item()) == (idx + 11) % 251

    # Exercise gather_rows_three on wide multi-tile rows as well.
    w3 = 70_000 * 1024 + 13
    s0 = torch.zeros((2, w3), dtype=torch.uint8, device=device)
    s1 = torch.zeros((2, w3), dtype=torch.uint8, device=device)
    s2 = torch.zeros((2, w3), dtype=torch.uint8, device=device)
    s0[1, w3 - 1] = 19
    s1[1, 65_536 * 1024] = 29
    s2[1, 0] = 37
    d0 = torch.empty((1, w3), dtype=torch.uint8, device=device)
    d1 = torch.empty((1, w3), dtype=torch.uint8, device=device)
    d2 = torch.empty((1, w3), dtype=torch.uint8, device=device)
    gather_rows_three(
        (s0, s1, s2),
        torch.tensor([1], dtype=torch.int32, device=device),
        (d0, d1, d2),
    )
    assert int(d0[0, w3 - 1].item()) == 19
    assert int(d1[0, 65_536 * 1024].item()) == 29
    assert int(d2[0, 0].item()) == 37
