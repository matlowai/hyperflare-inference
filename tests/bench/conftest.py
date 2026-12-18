# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared stubs for benchmark capture stream isolation tests."""

from types import SimpleNamespace

import pytest


class _FakeGraph:
    def __init__(self, name, events):
        self.name = name
        self._events = events

    def reset(self):
        self._events.append(("reset", self.name))


@pytest.fixture
def fake_graph_cls():
    return _FakeGraph


@pytest.fixture
def make_dedicated_streams():
    def _factory(
        events,
        *,
        stream_prefix="isolated",
        expected_device=None,
        stream_graph_refs=None,
        fail_first_release_idx=None,
    ):
        created = []
        release_calls = []

        def dedicated(device):
            if expected_device is not None:
                assert device == expected_device
            idx = len(created)
            name = stream_prefix if stream_prefix == "isolated" else f"{stream_prefix}-{idx}"
            wait_tag = "isolated_wait" if stream_prefix == "isolated" else f"study{idx}_wait"
            stream = SimpleNamespace(
                name=name,
                device=device,
                wait_stream=lambda other, tag=wait_tag: events.append((tag, other.name)),
            )
            created.append(stream)
            events.append(("create_stream", device))
            released = False

            def release():
                nonlocal released
                release_calls.append(idx)
                if fail_first_release_idx == idx and release_calls.count(idx) == 1:
                    raise RuntimeError("destroy failed")
                if not released:
                    if stream_graph_refs is not None:
                        refs = (
                            stream_graph_refs.get(stream.name, ())
                            if isinstance(stream_graph_refs, dict)
                            else stream_graph_refs
                        )
                        assert all(ref() is None for ref in refs), "graphs must be dropped before stream destroy"
                    released = True
                    events.append(("release", stream.name))

            return stream, release

        return created, release_calls, dedicated

    return _factory


@pytest.fixture
def noop_capture_forwards():
    def _make(captured):
        def fake_capture(functions, signatures, **kwargs):
            captured["kwargs"] = kwargs
            return {name: SimpleNamespace(reset=lambda: None) for name in functions}, {}

        return fake_capture

    return _make
