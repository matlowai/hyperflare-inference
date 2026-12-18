"""Private benchmark graph capture, replay dispatch, and resource lifetimes."""

from types import SimpleNamespace

import pytest
import torch

from ignition.bench.observations import CapturedObservers, capture_observers
from ignition.preparation.execution import GraphSignature


def test_capture_observers_keeps_private_graphs_out_of_serving_catalog(monkeypatch):
    captured = {}
    replays = []

    def eager_observe():
        raise AssertionError("observation replay must not execute an eager forward")

    forwards = {"prefill128": SimpleNamespace(observe=eager_observe),
                "round2x8": SimpleNamespace(observe=eager_observe, draft=object())}
    signatures = {"prefill128": GraphSignature("prefill", 1, 128),
                  "round2x8": GraphSignature("speculative", 2, 8)}

    def capture(functions, private_signatures, **kwargs):
        captured.update(functions=functions, signatures=private_signatures, kwargs=kwargs)
        graphs = {}
        for name, forward in functions.items():
            def replay(name=name, forward=forward):
                replays.append(name)
                forward.outputs["target.starts"].fill_(512)
            graphs[name] = SimpleNamespace(replay=replay)
        return graphs, {name: object() for name in functions}

    monkeypatch.setattr("ignition.preparation.capture.capture_forwards", capture)
    owner = capture_observers(forwards, signatures, device="cpu", cache_root="/tmp/kernels",
                              session=object(), compile_decoder=True)
    assert set(forwards) == {"prefill128", "round2x8"}
    assert set(owner.observers) == set(forwards)
    assert set(captured["functions"]) == {"benchmark-observation-prefill128", "benchmark-observation-round2x8"}
    assert str(captured["kwargs"]["cache_root"]) == "/tmp/kernels/benchmark-observations"
    assert captured["kwargs"]["report_catalog"] is False
    prefill = owner.observers["prefill128"]()
    round_values = owner.observers["round2x8"]()
    assert prefill["target.starts"].tolist() == [512]
    assert round_values["target.starts"].tolist() == [512, 512]
    assert round_values["draft.starts"].dtype == torch.int64
    assert not any(name.startswith(("acceptance.", "commit.")) for name in round_values)
    assert replays == ["benchmark-observation-prefill128", "benchmark-observation-round2x8"]


def test_observer_close_drains_and_resets_before_releasing_kernel_and_output_owners(monkeypatch):
    events = []

    class Owners(dict):
        def clear(self):
            events.append("kernels")
            super().clear()

    class Outputs(dict):
        def clear(self):
            events.append("outputs")
            super().clear()

    outputs = Outputs(value=torch.ones(1))
    compiled = Owners(private=object())

    def reset():
        assert compiled and outputs
        events.append("reset")

    graph = SimpleNamespace(reset=reset)
    owner = CapturedObservers("cuda:0", {"private": SimpleNamespace(outputs=outputs)},
                              {"private": graph}, compiled, {"round": "private"})
    replay = owner.observers["round"]
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: events.append("drain"))
    owner.close()
    owner.close()
    assert events == ["drain", "reset", "kernels", "outputs"]
    assert owner.closed and not owner.graphs and not owner.compiled and not owner.forwards
    with pytest.raises(RuntimeError, match="closed"):
        replay()


@pytest.mark.parametrize("failure", ["drain", "reset"])
def test_observer_close_retains_resources_when_drain_or_reset_fails(monkeypatch, failure):
    outputs = {"value": torch.ones(1)}
    compiled = {"private": object()}

    def fail():
        raise RuntimeError("cannot close graph")

    graph = SimpleNamespace(reset=fail if failure == "reset" else lambda: None)
    owner = CapturedObservers("cuda:0", {"private": SimpleNamespace(outputs=outputs)},
                              {"private": graph}, compiled, {"round": "private"})
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: fail() if failure == "drain" else None)
    with pytest.raises(RuntimeError, match="cannot close graph"):
        owner.close()
    assert not owner.closed
    assert owner.graphs["private"] is graph and owner.compiled and owner.forwards and outputs and owner.observers


def test_capture_observers_isolates_stream_and_releases_after_reset(
    monkeypatch, fake_graph_cls, make_dedicated_streams
):
    import weakref

    events = []
    graph_refs = []
    serving_stream = SimpleNamespace(
        name="serving",
        wait_stream=lambda other: events.append(("serving_wait", other.name)),
    )
    created, _, fake_dedicated = make_dedicated_streams(
        events,
        stream_prefix="isolated",
        expected_device=torch.device("cpu"),
        stream_graph_refs=graph_refs,
    )
    monkeypatch.setattr("ignition.preparation.capture._dedicated_capture_stream", fake_dedicated)
    captured = {}

    def fake_capture(functions, private_signatures, **kwargs):
        captured["kwargs"] = kwargs
        events.append("capture")
        graphs = {name: fake_graph_cls(name, events) for name in functions}
        graph_refs.extend(weakref.ref(g) for g in graphs.values())
        return graphs, {name: object() for name in functions}

    monkeypatch.setattr("ignition.preparation.capture.capture_forwards", fake_capture)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: events.append("drain"))

    forwards = {"prefill128": SimpleNamespace(observe=lambda: {})}
    signatures = {"prefill128": GraphSignature("prefill", 1, 128)}
    owner = capture_observers(forwards, signatures, device="cpu", stream=serving_stream, session=object())

    assert len(created) == 1
    assert captured["kwargs"]["stream"] is created[0]
    assert captured["kwargs"]["stream"] is not serving_stream
    assert ("release", "isolated") not in events

    owner.close()
    owner.close()
    assert events == [
        ("create_stream", torch.device("cpu")),
        ("isolated_wait", "serving"),
        "capture",
        ("serving_wait", "isolated"),
        "drain",
        ("reset", "benchmark-observation-prefill128"),
        ("release", "isolated"),
    ]
    assert owner._release_capture_stream is None


def test_capture_observers_forwards_explicit_none_stream_unchanged(monkeypatch, noop_capture_forwards):
    captured = {}
    monkeypatch.setattr("ignition.preparation.capture.capture_forwards", noop_capture_forwards(captured))
    forwards = {"prefill128": SimpleNamespace(observe=lambda: {})}
    signatures = {"prefill128": GraphSignature("prefill", 1, 128)}
    capture_observers(forwards, signatures, device="cpu", stream=None, session=object())
    assert "stream" in captured["kwargs"] and captured["kwargs"]["stream"] is None


def test_observer_close_retains_stream_on_drain_failure_and_retires_on_reset_failure(monkeypatch):
    released = []
    owner = CapturedObservers(
        "cuda:0",
        {"private": SimpleNamespace(outputs={"value": torch.ones(1)})},
        {"private": SimpleNamespace(reset=lambda: None)},
        {"private": object()},
        {"round": "private"},
        release_capture_stream=lambda: released.append("drain"),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: (_ for _ in ()).throw(RuntimeError("drain boom")))
    with pytest.raises(RuntimeError, match="drain boom"):
        owner.close()
    assert released == [] and not owner.closed and owner._release_capture_stream is not None

    # On graph.reset() failure, the exception traceback can keep the graph alive
    # across a later successful retry, so the stream handle must never be destroyed.
    attempts = [0]

    def flaky_reset():
        attempts[0] += 1
        if attempts[0] == 1:
            raise RuntimeError("reset boom")

    owner2 = CapturedObservers(
        "cuda:0",
        {"private": SimpleNamespace(outputs={"value": torch.ones(1)})},
        {"private": SimpleNamespace(reset=flaky_reset)},
        {"private": object()},
        {"round": "private"},
        release_capture_stream=lambda: released.append("reset"),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    retained_exc = None
    try:
        owner2.close()
    except RuntimeError as exc:
        retained_exc = exc
    assert retained_exc is not None and not owner2.closed
    assert any("capture stream handle retained after graph reset failure" in n for n in retained_exc.__notes__)
    owner2.close()
    assert owner2.closed and released == []


def test_observer_close_retains_capture_stream_and_retries_on_destroy_failure(monkeypatch):
    attempts = []

    def flaky_release():
        attempts.append(len(attempts) + 1)
        if len(attempts) == 1:
            raise RuntimeError("destroy failed")

    owner = CapturedObservers(
        "cuda:0",
        {"private": SimpleNamespace(outputs={"value": torch.ones(1)})},
        {"private": SimpleNamespace(reset=lambda: None)},
        {"private": object()},
        {"round": "private"},
        release_capture_stream=flaky_release,
    )
    replay = owner.observers["round"]
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    with pytest.raises(RuntimeError, match="destroy failed"):
        owner.close()
    assert not owner.closed and attempts == [1]
    with pytest.raises(RuntimeError, match="closed"):
        replay()

    owner.close()
    assert owner.closed and attempts == [1, 2]


def test_observer_replay_blocked_after_partial_reset_failure(monkeypatch):
    replayed = []
    reset_order = []

    def fail_b():
        reset_order.append("b")
        raise RuntimeError("b reset failed")

    graphs = {
        "a": SimpleNamespace(reset=lambda: reset_order.append("a"), replay=lambda: replayed.append("a")),
        "b": SimpleNamespace(reset=fail_b, replay=lambda: replayed.append("b")),
        "c": SimpleNamespace(reset=lambda: reset_order.append("c"), replay=lambda: replayed.append("c")),
    }
    forwards = {k: SimpleNamespace(outputs={"v": torch.ones(1)}) for k in graphs}
    owner = CapturedObservers(
        "cuda:0",
        forwards,
        graphs,
        {k: object() for k in graphs},
        {"ra": "a", "rb": "b", "rc": "c"},
        release_capture_stream=lambda: None,
    )
    saved_c = owner.observers["rc"]
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    with pytest.raises(RuntimeError, match="b reset failed"):
        owner.close()
    assert reset_order == ["a", "b"] and not owner.closed
    # Even though C was not yet reset and owner.closed is still False, A's reset
    # freed the shared stream workspace so saved_c must not replay C.
    with pytest.raises(RuntimeError, match="closed"):
        saved_c()
    assert replayed == []


def test_capture_observers_pins_unindexed_cuda_device_for_close_and_release(monkeypatch):
    from ignition.preparation import capture as _capture

    current = [0]
    synced = []
    released_on = []
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current[0])
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: synced.append(device))

    def fake_dedicated(device):
        owner_dev = _capture._canonical_device(device)
        stream = SimpleNamespace(name="iso", wait_stream=lambda other: None)
        return stream, lambda: released_on.append(owner_dev)

    monkeypatch.setattr("ignition.preparation.capture._dedicated_capture_stream", fake_dedicated)
    monkeypatch.setattr(
        "ignition.preparation.capture.capture_forwards",
        lambda functions, sigs, **kwargs: ({n: SimpleNamespace(reset=lambda: None) for n in functions}, {}),
    )
    monkeypatch.setattr("ignition.bench.observations.ObservationForward", lambda *a, **k: SimpleNamespace(outputs={}))

    serving = SimpleNamespace(name="serving", wait_stream=lambda other: None)
    owner = capture_observers(
        {"prefill128": SimpleNamespace(observe=lambda: {})},
        {"prefill128": GraphSignature("prefill", 1, 128)},
        device="cuda",
        stream=serving,
        session=object(),
    )
    assert owner.device == torch.device("cuda:0")
    current[0] = 1
    owner.close()
    assert synced == [torch.device("cuda:0")]
    assert released_on == [torch.device("cuda:0")]
