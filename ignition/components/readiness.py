# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Frame-owned GPU timestamps around captured external readiness waits."""

import itertools
import weakref

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import globaltimer

BARRIER_SHAPE = (1, 8)
BARRIER_DTYPE = torch.bfloat16

_BARRIERS = weakref.WeakValueDictionary()
_BARRIER_HANDLES = itertools.count()


@triton.jit(do_not_specialize=["write_next"])
def _timestamp(timestamps, frame, write_next, STRIDE: tl.constexpr, SLOT: tl.constexpr):
    index = tl.load(frame)
    now = globaltimer()
    base = timestamps + index * STRIDE + SLOT
    tl.store(base, now)
    if write_next != 0:
        tl.store(base + 1, now)


def record_timestamp(timestamps, frame, slot, *, write_next=0):
    _timestamp[(1,)](timestamps, frame, write_next, timestamps.shape[1], slot, num_warps=1)


def wait_for_readiness(source, event, timings, frame, interval, barrier_input, barrier_output, barrier_handle):
    from cuda.bindings import driver

    emit_timestamps = timings.numel() > 0
    if emit_timestamps:
        record_timestamp(timings, frame, 3 * interval)
    stream = torch.cuda.current_stream(source.device)
    flags = int(torch.cuda.is_current_stream_capturing())
    status, = driver.cuStreamWaitEvent(driver.CUstream(stream.cuda_stream), driver.CUevent(event), flags)
    if int(status):
        raise RuntimeError(f"embedding readiness wait failed: {status}")
    if barrier_handle > 0:
        if emit_timestamps:
            record_timestamp(timings, frame, 3 * interval + 1)
        _BARRIERS[barrier_handle - 1](barrier_input, barrier_output)
        if emit_timestamps:
            record_timestamp(timings, frame, 3 * interval + 2)
    elif emit_timestamps:
        record_timestamp(timings, frame, 3 * interval + 1, write_next=1)


class ReadinessTimings:
    def __init__(self, frame, intervals, *, enabled: bool = True):
        if (frame.shape != (1,) or frame.dtype != torch.int32 or frame.device.type != "cuda"
                or type(intervals) is not int or not 0 < intervals <= 64):
            raise ValueError("readiness timings require a CUDA int32 frame index and 1 to 64 intervals")
        self.frame = frame
        self.intervals = intervals
        self.enabled = bool(enabled)
        if self.enabled:
            self.timestamps = torch.zeros((2, 3 * intervals), dtype=torch.int64, device=frame.device)
        else:
            # Zero-element tensor allocates no VRAM while remaining a valid custom_op Tensor arg.
            self.timestamps = torch.empty((0, 0), dtype=torch.int64, device=frame.device)

    @classmethod
    def allocate(cls, frame, intervals, *, enabled: bool = True):
        return cls(frame, intervals, enabled=enabled)

    def buffers(self):
        if not self.enabled or self.timestamps.numel() == 0:
            return {}
        return {"readiness_timestamps": self.timestamps}


class PreparedReadinessWait:
    @staticmethod
    def barrier_operands(device):
        return (
            torch.zeros(BARRIER_SHAPE, dtype=BARRIER_DTYPE, device=device),
            torch.zeros(BARRIER_SHAPE, dtype=BARRIER_DTYPE, device=device),
        )

    def __init__(self, timings, interval, *, barrier=None):
        max_intervals = timings.intervals if hasattr(timings, "intervals") else timings.timestamps.shape[1] // 3
        if type(interval) is not int or not 0 <= interval < max_intervals:
            raise ValueError("readiness interval is outside its timestamp buffer")
        self.timings, self.interval = timings, interval
        self.barrier = barrier
        if barrier is None or getattr(barrier, "single", False):
            self.handle = 0
            self.input = self.output = None
            cached = getattr(timings, "_dummy_barrier_operands", None)
            if cached is None:
                from ignition.preparation.persistent import persistent_zeros

                cached = (
                    persistent_zeros((1,), BARRIER_DTYPE, timings.frame.device),
                    persistent_zeros((1,), BARRIER_DTYPE, timings.frame.device),
                )
                timings._dummy_barrier_operands = cached
            self._dummy_in, self._dummy_out = cached
        else:
            self.input, self.output = self.barrier_operands(timings.frame.device)
            handle = next(_BARRIER_HANDLES)
            _BARRIERS[handle] = barrier
            self.handle = handle + 1
            self._dummy_in = self._dummy_out = None

    def functional(self, *, session):
        if self.barrier is not None and hasattr(self.barrier, "functional"):
            self.barrier.functional(session=session)
        self.input = self.output = None
        return self

    def operands(self, source):
        if self._dummy_in is not None:
            return self._dummy_in, self._dummy_out
        if self.input is not None:
            return self.input, self.output
        barrier_input = torch.zeros(BARRIER_SHAPE, dtype=BARRIER_DTYPE, device=source.device)
        return barrier_input, torch.empty_like(barrier_input)
