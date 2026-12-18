# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Untimed captured forwards with explicit metadata and acceptance destinations."""

from functools import partial
from pathlib import Path


class ObservationForward:
    def __init__(self, forward, *, rows, device, draft=False, acceptance_width=None):
        import torch

        self.forward = forward
        layout = {}
        for role in (("target", "draft") if draft else ("target",)):
            layout.update({f"{role}.{name}": (shape, dtype) for name, shape, dtype in (
                ("live_counts", (2,), torch.int32), ("starts", (rows,), torch.int64),
                ("lengths", (rows,), torch.int32), ("query_start_loc", (rows + 1,), torch.int32))})
        if acceptance_width is not None:
            if type(acceptance_width) is not int or acceptance_width < 2:
                raise ValueError("speculative acceptance width must be an integer >= 2")
            layout.update({
                "acceptance.offered_drafts": ((rows,), torch.int32),
                "acceptance.accepted_drafts": ((rows,), torch.int32),
                "acceptance.survival": ((rows, acceptance_width - 1), torch.float32),
                "acceptance.valid": ((rows,), torch.bool),
            })
            layout.update({f"commit.{name}": (shape, dtype) for name, shape, dtype in (
                ("accepted_drafts", (rows,), torch.int32), ("emitted_count", (rows,), torch.int32),
                ("emitted_ids", (rows, acceptance_width), torch.int64))})
        self.outputs = {name: torch.empty(shape, dtype=dtype, device=device)
                        for name, (shape, dtype) in layout.items()}

    def __call__(self):
        observations = self.forward.observe()
        for name, output in self.outputs.items():
            output.copy_(observations[name])


class CapturedObservers:
    """Own private observation graphs and their kernels until replay has drained."""

    def __init__(self, device, forwards, graphs, compiled, names, *, release_capture_stream=None):
        self.device = device
        self.forwards, self.graphs, self.compiled = forwards, graphs, compiled
        self.observers = {name: partial(self.replay, private) for name, private in names.items()}
        self._release_capture_stream = release_capture_stream
        self._reset_failed = False
        self.closed = False

    def replay(self, name):
        if self.closed or self._reset_failed or not self.graphs:
            raise RuntimeError("benchmark observation graphs are closed")
        self.graphs[name].replay()
        return self.forwards[name].outputs

    def close(self):
        from ignition.preparation.capture import close_captured_graphs

        if self.closed:
            return

        def clear_owners():
            self.compiled.clear()
            for forward in self.forwards.values():
                forward.outputs.clear()
            self.forwards.clear()
            self.observers.clear()

        def retire_stream():
            self._reset_failed = True
            self._release_capture_stream = None

        close_captured_graphs(
            self.device,
            self.graphs,
            clear_owners=clear_owners,
            release_stream=self._release_capture_stream,
            on_reset_error=retire_stream,
        )
        self._release_capture_stream = None
        self.closed = True


def capture_observers(forwards, signatures, *, device, cache_root=None, **kwargs):
    """Capture private metadata graphs alongside an already captured serving catalog."""
    from ignition.preparation.capture import _canonical_device, capture_forwards, isolated_capture_stream

    owner_device = _canonical_device(device)
    names = {name: f"benchmark-observation-{name}" for name in forwards}
    wrappers = {}
    for name, forward in forwards.items():
        signature = signatures[name]
        if signature.kind not in ("prefill", "terminal_prefill", "speculative"):
            raise ValueError("benchmark observations require prefill or speculative graphs")
        wrappers[names[name]] = ObservationForward(forward, rows=signature.batch_capacity, device=owner_device,
            draft=signature.kind == "speculative" and forward.draft is not None)
    private_signatures = {names[name]: signatures[name] for name in forwards}
    root = None if cache_root is None else Path(cache_root) / "benchmark-observations"
    caller_stream = kwargs.get("stream")
    with isolated_capture_stream(owner_device, caller_stream) as (capture_stream, release_stream):
        capture_kwargs = kwargs if capture_stream is None else {**kwargs, "stream": capture_stream}
        graphs, compiled = capture_forwards(wrappers, private_signatures, device=device, cache_root=root,
            report_catalog=False, label="Capture benchmark observations", **capture_kwargs)
    return CapturedObservers(owner_device, wrappers, graphs, compiled, names,
                             release_capture_stream=release_stream)
