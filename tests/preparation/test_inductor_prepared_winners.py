# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Restored static reduction winners retain their compiled candidate set."""

import threading
import pickle
import copy
from collections import namedtuple
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
import triton

from torch._inductor.codecache import StaticAutotunerFuture

from ignition.preparation.device_binding import _freeze_tuning_winners, bind_device, relocate_inductor
from torch._inductor.runtime.hints import HeuristicType
from torch._inductor.runtime.triton_heuristics import (
    CachingAutotuner,
    StaticTritonCompileResult,
)


def restored_reduction(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("CPU restore regression initialized CUDA")

    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    monkeypatch.setattr(torch.cuda, "synchronize", forbidden)
    tuner = CachingAutotuner.__new__(CachingAutotuner)
    tuner.lock = threading.Lock()
    tuner._plugins = []
    tuner.inductor_meta = {"kernel_name": "restored_reduction"}
    tuner.filename = "/nonexistent/restored_reduction.py"
    tuner.triton_meta = {"device": 0}
    tuner.autotune_cache_info = {"autotune_cache_state": "hit"}
    tuner.device_props = SimpleNamespace(type="cuda", major=10,
        regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048,
        multi_processor_count=152, warp_size=32, warp_size_or_default=32)
    tuner.size_hints = {"x": 16384, "r0_": 4096}
    tuner.heuristic_type = HeuristicType.REDUCTION
    tuner.deterministic_mode = False
    tuner.launchers = []
    tuner.configs = None
    tuner.fn = SimpleNamespace(fn=object())
    tuner._cached_launcher = None

    def compile_config(config):
        return StaticTritonCompileResult(
            SimpleNamespace(n_regs=64), config, {}, tuner.inductor_meta)

    selected = triton.Config({"XBLOCK": 8, "R0_BLOCK": 256}, num_warps=4,
                             num_stages=1)
    tuner.compile_results = [compile_config(selected)]
    # Driver-bound compilation/loading is replaced at its boundary. Cache
    # recheck, precompile ordering and occupancy candidate generation are real.
    tuner._precompile_worker = lambda: None
    tuner._ensure_kernel_loaded = lambda: None
    tuner._precompile_config = compile_config
    tuner._make_launchers = lambda: setattr(tuner, "launchers", [
        SimpleNamespace(config=result.config) for result in tuner.compile_results])
    return tuner, selected


def test_static_restore_reintroduces_candidates_without_preserved_winner(monkeypatch):
    tuner, selected = restored_reduction(monkeypatch)
    future = StaticAutotunerFuture(tuner)
    future.reload_kernel_from_src = lambda: tuner
    assert future.result() is tuner
    assert tuner.autotune_cache_info["autotune_cache_state"] == "miss"
    assert [result.config.kwargs["R0_BLOCK"] for result in tuner.compile_results] == [256, 128, 64]
    assert tuner.compile_results[0].config is selected
    assert len(tuner.launchers) == 3


def test_prepared_winner_does_not_reopen_occupancy_search(monkeypatch):
    tuner, selected = restored_reduction(monkeypatch)
    # Cached eligibility can already exist when the artifact is copied.
    assert tuner._could_rblock_scale
    metadata = tuner.inductor_meta
    _freeze_tuning_winners(SimpleNamespace(static_autotuners=[
        SimpleNamespace(cache_key="reduction-key", kernel=tuner, kernel_name="restored_reduction")]))
    assert metadata.get("dynamic_scale_rblock") is None
    future = StaticAutotunerFuture(tuner)
    future.reload_kernel_from_src = lambda: tuner
    assert future.result() is tuner
    assert len(tuner.launchers) == len(tuner.compile_results) == 1
    assert tuner.compile_results[0].config is selected
    assert tuner.launchers[0].config.kwargs == {"XBLOCK": 8, "R0_BLOCK": 256}


def test_frozen_config_restores_exact_state_after_torch_cache_recheck(monkeypatch):
    tuner, selected = restored_reduction(monkeypatch)
    state = copy.deepcopy(vars(selected))
    tuner.compile_results[0]._flare_config_state = state
    bundle = SimpleNamespace(static_autotuners=[
        SimpleNamespace(cache_key='reduction-key', kernel=tuner, kernel_name='restored_reduction')])
    _freeze_tuning_winners(bundle)
    future = StaticAutotunerFuture(tuner)
    future.reload_kernel_from_src = lambda: tuner
    assert future.result() is tuner
    assert 'found_by_coordesc' not in state
    assert vars(selected)['found_by_coordesc'] is False
    _freeze_tuning_winners(bundle)
    assert vars(selected) == state


@pytest.mark.parametrize("pending", ["multiple", "empty", "coordesc", "combo"])
def test_prepared_winner_rejects_unresolved_selection(monkeypatch, pending):
    tuner, _ = restored_reduction(monkeypatch)
    if pending == "multiple":
        tuner.compile_results *= 2
    elif pending == "empty":
        tuner.compile_results.clear()
    elif pending == "coordesc":
        tuner.inductor_meta["coordinate_descent_tuning"] = True
    else:
        tuner.inductor_meta["combo_tuning_groups"] = [1]
    with pytest.raises(ValueError, match="unresolved|pending"):
        _freeze_tuning_winners(SimpleNamespace(static_autotuners=[
            SimpleNamespace(cache_key="reduction-key", kernel=tuner, kernel_name="restored_reduction")]))


@pytest.mark.parametrize("selection,marker", [
    ("coordinate_descent_tuning", "found_by_coordesc"),
    ("combo_tuning_groups", "found_by_combo_autotune"),
])
def test_prepared_winner_accepts_completed_refinement(monkeypatch, selection, marker):
    tuner, selected = restored_reduction(monkeypatch)
    tuner.inductor_meta[selection] = True
    setattr(selected, marker, True)
    _freeze_tuning_winners(SimpleNamespace(static_autotuners=[
        SimpleNamespace(cache_key="reduction-key", kernel=tuner, kernel_name="restored_reduction")]))
    assert tuner.compile_results[0].config is selected
    assert getattr(selected, marker)


@pytest.mark.parametrize("kind,deterministic", [
    (HeuristicType.TEMPLATE, False), (HeuristicType.USER_AUTOTUNE, False),
    (HeuristicType.FIXED, False), (HeuristicType.REDUCTION, True),
])
def test_ineligible_coordinate_descent_needs_no_completion_marker(monkeypatch, kind, deterministic):
    tuner, selected = restored_reduction(monkeypatch)
    tuner.heuristic_type = kind
    tuner.deterministic_mode = deterministic
    tuner.inductor_meta["coordinate_descent_tuning"] = True
    _freeze_tuning_winners(SimpleNamespace(static_autotuners=[
        SimpleNamespace(cache_key="reduction-key", kernel=tuner, kernel_name="restored_reduction")]))
    assert tuner.compile_results[0].config is selected


def test_frozen_tuning_contract_is_scoped_and_default_binding_is_unchanged():
    from ignition.preparation.device_binding import _FREEZE_TUNING

    entry = object()
    assert relocate_inductor(entry, torch.device("cuda", 0)) is None
    with bind_device("cuda:0"):
        assert relocate_inductor(entry, torch.device("cuda", 0)) is None
        with pytest.raises(RuntimeError, match="binding failed"):
            with bind_device("cuda:0", freeze_tuning=True):
                assert _FREEZE_TUNING.get()
                raise RuntimeError("binding failed")
        assert not _FREEZE_TUNING.get()
    assert not _FREEZE_TUNING.get()
    with pytest.raises(TypeError, match="boolean"):
        with bind_device("cuda:0", freeze_tuning=1):
            pass


def test_forward_cache_load_requests_its_compile_time_contract(tmp_path, monkeypatch):
    from ignition.preparation.aot import ForwardCache, _BindingsChecked, _CHECK_BINDINGS
    from ignition.preparation.device_binding import _FREEZE_TUNING

    path = tmp_path / "artifact.bin"
    path.write_bytes(b"compiled-forward")
    owner = object()
    observed = []
    class Artifact:
        def guard_check(self, bound):
            return bound is owner
        def __call__(self, bound):
            assert _CHECK_BINDINGS.get()
            raise _BindingsChecked
    def load(file):
        observed.append(_FREEZE_TUNING.get())
        return Artifact()
    monkeypatch.setattr(torch.compiler, "load_compiled_function", load)
    monkeypatch.setattr("ignition.preparation.aot.release_unused", lambda **_: None)
    cache = ForwardCache.__new__(ForwardCache)
    cache.device = torch.device("cuda", 0)
    for frozen in (False, True):
        cache.options = {"triton.autotune_at_compile_time": frozen}
        assert cache._load(owner, path).cache_hit
    assert observed == [False, True]
    assert not _FREEZE_TUNING.get()


DeviceProperties = namedtuple("DeviceProperties", "index")


@dataclass
class StoredEntry:
    cache_key: str
    kernel: object
    kernel_name: str


@dataclass
class StoredArtifact:
    device: int


@dataclass
class StoredBundle:
    static_autotuners: list
    kernel_artifacts: list


class StoredTuner:
    is_statically_launchable = CachingAutotuner.is_statically_launchable


@pytest.mark.parametrize("target", [0, 1])
def test_artifact_binding_freezes_an_unpickled_entry_before_deserialization(monkeypatch, target):
    import importlib
    import zlib
    from torch._inductor.output_code import CompiledFxGraph
    from torch.utils._ordered_set import OrderedSet
    from torch._inductor.async_compile import CompiledTritonKernels
    from torch._inductor.codecache import code_hash
    from torch._functorch._aot_autograd import aot_autograd_result
    from torch._functorch._aot_autograd.runtime_wrappers import SerializableCompiledFunction
    from torch._functorch._aot_autograd.utils import simple_wraps
    from ignition.preparation import aot
    standalone_compile = importlib.import_module('torch._inductor.standalone_compile')

    tuner, selected = restored_reduction(monkeypatch)
    stored = StoredTuner()
    stored.compile_results = tuner.compile_results
    stored.compile_results[0].compile_meta["device"] = 0
    stored.inductor_meta = tuner.inductor_meta
    stored.triton_meta = {"device": 0}
    stored.device_props = DeviceProperties(0)
    stored._could_rblock_scale = True
    kernel_source = "device = DeviceProperties(index=0)\n"
    graph = _stored_graph(
        "torch.cuda.set_device(0)\n"
        "stream = get_raw_stream(0)\n"
        "kernel = async_compile.triton('reduction', " + repr(kernel_source) + ")\n",
        StoredBundle(
            static_autotuners=[StoredEntry(CompiledTritonKernels.key(kernel_source), stored, "restored_reduction")],
            kernel_artifacts=[StoredArtifact(0)],
        ),
    )
    entry = SimpleNamespace(compiled_fw=SimpleNamespace(result=graph), compiled_bw=None)
    data = pickle.dumps((entry, {}, {}))
    observed = []
    def deserialize(copied):
        observed.append(copied)
        frozen = copied.compiled_fw.result._triton_bundle.static_autotuners[0].kernel
        assert frozen.inductor_meta["dynamic_scale_rblock"] is False
        assert "_could_rblock_scale" not in vars(frozen)
        owner = SerializableCompiledFunction(lambda args: None, lambda: copied)
        @simple_wraps(owner)
        def compiled(*args):
            return owner(list(args))
        compiled.serialize = owner.serialize
        return compiled
    monkeypatch.setattr(aot_autograd_result, "deserialize_bundled_cache_entry", deserialize)
    monkeypatch.setattr(standalone_compile, "AOTCompiledArtifact", lambda compiled: compiled)
    with bind_device(f"cuda:{target}", freeze_tuning=True):
        compiled, compressed = aot._load_inductor(data, torch.device("cuda", 0))
    copied = observed[0]
    copied_graph = copied.compiled_fw.result
    portable = pickle.loads(zlib.decompress(compressed))[0].compiled_fw.result
    restored = portable._triton_bundle.static_autotuners[0].kernel
    assert copied is not entry
    assert restored.compile_results[0].config.kwargs == selected.kwargs
    assert restored.device_props.index == target
    assert restored.triton_meta["device"] == target
    assert restored.compile_results[0].compile_meta["device"] == target
    assert portable.device_idxs == OrderedSet((target,))
    assert portable._triton_bundle.kernel_artifacts[0].device == target
    assert portable.cache_key == code_hash(portable.source_code)
    if target:
        assert f"torch.cuda.set_device({target})" in portable.source_code
        assert portable._triton_bundle.static_autotuners[0].cache_key != graph._triton_bundle.static_autotuners[0].cache_key
    else:
        assert portable.source_code == graph.source_code
    assert copied_graph._triton_bundle.kernel_artifacts == []
    assert compiled.serialize() is copied
    assert stored._could_rblock_scale is True
    assert "dynamic_scale_rblock" not in stored.inductor_meta
    assert graph._triton_bundle.kernel_artifacts == [StoredArtifact(0)]


def test_effective_last_snapshot_preserves_the_tuned_winner(monkeypatch):
    initial, _ = restored_reduction(monkeypatch)
    initial.compile_results *= 2
    winner, selected = restored_reduction(monkeypatch)
    snapshots = [SimpleNamespace(cache_key="same-key", kernel_name="reduction", kernel=kernel)
                 for kernel in (initial, winner)]
    bundle = SimpleNamespace(static_autotuners=snapshots.copy())
    _freeze_tuning_winners(bundle)
    assert bundle.static_autotuners == snapshots[1:]
    assert bundle.static_autotuners[0].kernel.compile_results[0].config is selected
    assert len(initial.compile_results) == 2
    with pytest.raises(ValueError, match="unresolved"):
        _freeze_tuning_winners(SimpleNamespace(static_autotuners=snapshots[::-1]))


def test_snapshot_and_freeze_prune_or_reject_non_static_triton_compile_results(monkeypatch):
    import zlib
    from torch._inductor.runtime.triton_heuristics import TritonCompileResult
    from triton.compiler import CompiledKernel
    from ignition.preparation.inductor_tuning import (
        InductorSelections,
        _sanitize_static_bundle,
        _snapshot,
    )

    # Simulate a Triton 3.8 CompiledKernel whose local KernelMetadata namedtuple cannot be pickled.
    def _make_non_static(config):
        kernel = CompiledKernel.__new__(CompiledKernel)
        LocalKernelMetadata = namedtuple("KernelMetadata", ["name"])
        kernel.metadata = LocalKernelMetadata("triton_unpicklable")
        kernel.packed_metadata = None
        kernel.module = None
        kernel.function = None
        return TritonCompileResult(kernel, config, {}, {"kernel_name": "restored_reduction"})

    tuner, selected = restored_reduction(monkeypatch)
    tuner.compile_results[0].kernel.cubin_raw = b"cubin-bytes"
    for attr in ("_precompile_worker", "_ensure_kernel_loaded", "_precompile_config", "_make_launchers"):
        tuner.__dict__.pop(attr, None)
    tuner.fn = SimpleNamespace(fn=None, __globals__={}, used_global_vals=None, repr=str)
    tuner.benchmark_failure_reasons = {}
    stored = StoredTuner()
    stored.compile_results = list(tuner.compile_results)
    stored.inductor_meta = dict(tuner.inductor_meta)
    stored.triton_meta = {"device": 0}
    stored.device_props = DeviceProperties(0)
    losing_cfg = triton.Config({"XBLOCK": 16, "R0_BLOCK": 128}, num_warps=4, num_stages=1)
    non_static = _make_non_static(losing_cfg)
    tuner.compile_results.append(non_static)
    tuner.launchers = [SimpleNamespace(config=selected)]

    # When the winning launcher is static, _snapshot prunes away the non-static candidate before deepcopy/pickle.
    entry = StoredEntry("reduction-key", stored, "restored_reduction")
    snapped = _snapshot(entry, tuner)
    assert len(snapped.kernel.compile_results) == 1
    assert isinstance(snapped.kernel.compile_results[0], StaticTritonCompileResult)
    # Pickling the snapped bundle succeeds without hitting KernelMetadata PicklingError.
    bundle = StoredBundle(static_autotuners=[snapped], kernel_artifacts=[])
    _sanitize_static_bundle(bundle, frozen=True)
    _freeze_tuning_winners(bundle)
    assert pickle.dumps(bundle)

    # When the winning launcher itself is non-static, _snapshot and freeze reject it with TypeError.
    bad_tuner, _ = restored_reduction(monkeypatch)
    bad_tuner.compile_results = [_make_non_static(losing_cfg)]
    bad_tuner.launchers = [SimpleNamespace(config=losing_cfg)]
    with pytest.raises(TypeError, match="non-static compile result.*StaticTritonCompileResult"):
        _snapshot(StoredEntry("bad-key", stored, "restored_reduction"), bad_tuner)

    # Unfrozen bundle sanitization drops stray non-static entries when static entries remain,
    # and rejects bundles whose only entry is non-static.
    mixed_stored = StoredTuner()
    mixed_stored.compile_results = [tuner.compile_results[0], _make_non_static(losing_cfg)]
    mixed_stored.inductor_meta = dict(tuner.inductor_meta)
    mixed_bundle = StoredBundle(
        static_autotuners=[StoredEntry("mixed", mixed_stored, "restored_reduction")],
        kernel_artifacts=[],
    )
    _sanitize_static_bundle(mixed_bundle, frozen=False)
    assert len(mixed_stored.compile_results) == 1
    assert isinstance(mixed_stored.compile_results[0], StaticTritonCompileResult)

    only_bad_stored = StoredTuner()
    only_bad_stored.compile_results = [_make_non_static(losing_cfg)]
    only_bad_stored.inductor_meta = dict(tuner.inductor_meta)
    only_bad_bundle = StoredBundle(
        static_autotuners=[StoredEntry("bad", only_bad_stored, "restored_reduction")],
        kernel_artifacts=[],
    )
    with pytest.raises(TypeError, match="non-static compile result"):
        _sanitize_static_bundle(only_bad_bundle, frozen=False)

    # End-to-end InductorSelections.freeze rejects a tuner retaining a non-static winner before pickle.dumps.
    sel = InductorSelections(torch.device("cpu"))
    fake_graph = SimpleNamespace(_triton_bundle=bundle)
    fake_backend = SimpleNamespace(
        _serialized_artifact=zlib.compress(pickle.dumps((SimpleNamespace(compiled_fw=SimpleNamespace(result=fake_graph)), {}, {}))),
        _tuning_frozen=False,
    )
    bound = SimpleNamespace()
    sel.forwards[id(bound)] = (fake_backend, fake_graph, {"bad-key": ("id", entry, bad_tuner)})
    with pytest.raises(TypeError, match="non-static compile result"):
        sel.freeze(bound)


def _stored_graph(source_code, bundle, *, device=0):
    from torch._inductor.codecache import code_hash
    from torch._inductor.output_code import CompiledFxGraph
    from torch.utils._ordered_set import OrderedSet

    graph = CompiledFxGraph.__new__(CompiledFxGraph)
    graph.compiled_fn_runner = None
    graph.device_idxs = OrderedSet((device,))
    graph.source_code = source_code
    graph.cache_key = code_hash(source_code)
    graph._triton_bundle = bundle
    return graph


def _generated_callable(graph, tuners):
    def runner():
        pass

    runner.__code__ = compile("pass", f"/tmp/{graph.cache_key}.py", "exec")
    return type(runner)(runner.__code__, tuners)


def _entry(graph):
    return SimpleNamespace(compiled_fw=SimpleNamespace(result=graph), compiled_bw=None)


def _bound(graph):
    return SimpleNamespace(backend=SimpleNamespace(artifact=SimpleNamespace(_flare_graph=graph)))


def _stored_tuner(tuner=None, *, device=0, kernel_name=None, compile_results=None, inductor_meta=None):
    stored = StoredTuner()
    if tuner is not None:
        stored.compile_results = tuner.compile_results if compile_results is None else compile_results
        for result in stored.compile_results:
            result.compile_meta["device"] = device
        stored.inductor_meta = dict(tuner.inductor_meta) if inductor_meta is None else inductor_meta
    else:
        stored.compile_results = [] if compile_results is None else compile_results
        if inductor_meta is not None:
            stored.inductor_meta = inductor_meta
        elif kernel_name is not None:
            stored.inductor_meta = {"kernel_name": kernel_name}
        else:
            stored.inductor_meta = {}
    stored.triton_meta = {"device": device}
    stored.device_props = DeviceProperties(device)
    return stored


def _stub_deserialize(monkeypatch):
    import importlib
    from torch._functorch._aot_autograd import aot_autograd_result
    from torch._functorch._aot_autograd.runtime_wrappers import SerializableCompiledFunction
    from torch._functorch._aot_autograd.utils import simple_wraps
    standalone_compile = importlib.import_module("torch._inductor.standalone_compile")

    def deserialize(copied):
        owner = SerializableCompiledFunction(lambda args: None, lambda: copied)
        @simple_wraps(owner)
        def compiled(*args):
            return owner(list(args))
        compiled.serialize = owner.serialize
        return compiled

    monkeypatch.setattr(aot_autograd_result, "deserialize_bundled_cache_entry", deserialize)
    monkeypatch.setattr(standalone_compile, "AOTCompiledArtifact", lambda compiled: compiled)


def test_load_inductor_relocation_drops_unreferenced_epilogue_candidates(monkeypatch):
    import zlib
    from torch.utils._ordered_set import OrderedSet
    from torch._inductor.async_compile import CompiledTritonKernels
    from ignition.preparation import aot

    tuner, selected = restored_reduction(monkeypatch)
    bound_tuner = _stored_tuner(tuner)

    unreferenced_cand, _ = restored_reduction(monkeypatch)
    epilogue_tuner = StoredTuner()
    epilogue_tuner.compile_results = unreferenced_cand.compile_results * 2
    for res in epilogue_tuner.compile_results:
        res.compile_meta["device"] = 0
    epilogue_tuner.inductor_meta = {"kernel_name": "triton_tem_fused_epilogue_0"}
    epilogue_tuner.triton_meta = {"device": 0}
    epilogue_tuner.device_props = DeviceProperties(0)

    kernel_source = "device = DeviceProperties(index=0)\n# triton_red_fused_0\n"
    orig_source = (
        "torch.cuda.set_device(0)\n"
        "stream = get_raw_stream(0)\n"
        "triton_red_fused_0 = async_compile.triton('triton_red_fused_0', " + repr(kernel_source) + ")\n"
    )
    orig_key = CompiledTritonKernels.key(kernel_source)
    graph = _stored_graph(
        orig_source,
        StoredBundle(
            static_autotuners=[
                StoredEntry(orig_key, bound_tuner, "triton_red_fused_0"),
                StoredEntry(
                    "unreferenced-epilogue-candidate-key",
                    epilogue_tuner,
                    "triton_tem_fused_epilogue_0",
                ),
            ],
            kernel_artifacts=[StoredArtifact(0)],
        ),
    )
    entry = _entry(graph)
    data = pickle.dumps((entry, {}, {}))

    _stub_deserialize(monkeypatch)
    with bind_device("cuda:1", freeze_tuning=False):
        _, compressed = aot._load_inductor(data, torch.device("cuda", 0), frozen=False)

    portable = pickle.loads(zlib.decompress(compressed))[0].compiled_fw.result
    assert portable.device_idxs == OrderedSet((1,))
    assert "torch.cuda.set_device(1)" in portable.source_code
    assert portable._triton_bundle.kernel_artifacts[0].device == 1
    assert len(portable._triton_bundle.static_autotuners) == 1
    relocated = portable._triton_bundle.static_autotuners[0]
    assert relocated.kernel_name == "triton_red_fused_0"
    assert relocated.cache_key != orig_key
    assert relocated.kernel.device_props.index == 1
    assert relocated.kernel.triton_meta["device"] == 1
    assert relocated.kernel.compile_results[0].compile_meta["device"] == 1
    assert relocated.kernel.compile_results[0].config.kwargs == selected.kwargs


@pytest.mark.parametrize("target,freeze_tuning", [(0, True), (1, False), (1, True)])
def test_relocate_inductor_skips_prefix_colliding_unreferenced_candidate_in_memory(monkeypatch, target, freeze_tuning):
    from torch._inductor.async_compile import CompiledTritonKernels
    from ignition.preparation.inductor_tuning import InductorSelections

    tuner, _ = restored_reduction(monkeypatch)
    bound_tuner = copy.copy(tuner)
    bound_tuner.compile_results = [copy.copy(tuner.compile_results[0])]
    bound_tuner.compile_results[0].compile_meta = {"device": 0}
    bound_tuner.inductor_meta = dict(tuner.inductor_meta)
    bound_tuner.triton_meta = {"device": 0}
    bound_tuner.device_props = DeviceProperties(0)

    cand, _ = restored_reduction(monkeypatch)
    epilogue_tuner = StoredTuner()
    epilogue_tuner.compile_results = [copy.copy(cand.compile_results[0]), copy.copy(cand.compile_results[0])]
    for res in epilogue_tuner.compile_results:
        res.compile_meta = {"device": 0}
    epilogue_tuner.inductor_meta = {"dynamic_scale_rblock": True, "coordinate_descent_tuning": True}
    epilogue_tuner.triton_meta = {"device": 0}
    epilogue_tuner.device_props = DeviceProperties(0)

    kernel_source = "device = DeviceProperties(index=0)\n"
    orig_source = (
        "torch.cuda.set_device(0)\n"
        "triton_tem_fused_10 = async_compile.triton('triton_tem_fused_10', " + repr(kernel_source) + ")\n"
    )
    orig_key = CompiledTritonKernels.key(kernel_source)
    graph = _stored_graph(
        orig_source,
        StoredBundle(
            static_autotuners=[
                StoredEntry(orig_key, bound_tuner, "triton_tem_fused_10"),
                StoredEntry("prefix-colliding-unused-key", epilogue_tuner, "triton_tem_fused_1"),
            ],
            kernel_artifacts=[StoredArtifact(0)],
        ),
    )
    entry = _entry(graph)
    graph.current_callable = _generated_callable(graph, {"triton_tem_fused_10": bound_tuner})
    selections = InductorSelections("cuda:0")
    bound = _bound(graph)
    selections.register(bound)

    with bind_device(f"cuda:{target}", freeze_tuning=freeze_tuning):
        relocate_inductor(entry, torch.device("cuda", 0), freeze_tuning=freeze_tuning)

    assert len(graph._triton_bundle.static_autotuners) == 1
    assert graph._triton_bundle.static_autotuners[0].kernel_name == "triton_tem_fused_10"
    assert bound_tuner.device_props.index == target
    assert bound_tuner.triton_meta["device"] == target
    assert bound_tuner.compile_results[0].compile_meta["device"] == target
    if freeze_tuning:
        assert bound_tuner.inductor_meta["dynamic_scale_rblock"] is False
        assert bound_tuner.inductor_meta["coordinate_descent_tuning"] is False
    assert epilogue_tuner.device_props.index == 0
    assert epilogue_tuner.triton_meta["device"] == 0
    assert all(res.compile_meta["device"] == 0 for res in epilogue_tuner.compile_results)
    assert epilogue_tuner.inductor_meta == {"dynamic_scale_rblock": True, "coordinate_descent_tuning": True}


@pytest.mark.parametrize("target,freeze_tuning", [(0, True), (2, False), (2, True)])
def test_relocate_inductor_rejects_referenced_unbound_kernel_without_partial_mutation(monkeypatch, target, freeze_tuning):
    from torch.utils._ordered_set import OrderedSet
    from torch._inductor.async_compile import CompiledTritonKernels

    tuner, _ = restored_reduction(monkeypatch)
    first_tuner = copy.copy(tuner)
    first_tuner.compile_results = [copy.copy(tuner.compile_results[0])]
    first_tuner.compile_results[0].compile_meta = {"device": 0}
    orig_inductor_meta = {**tuner.inductor_meta, "dynamic_scale_rblock": True, "coordinate_descent_tuning": True}
    first_tuner.inductor_meta = dict(orig_inductor_meta)
    first_tuner.triton_meta = {"device": 0}
    first_tuner.device_props = DeviceProperties(0)

    unbound_tuner = _stored_tuner()

    kernel_source = "device = DeviceProperties(index=0)\n"
    orig_source = (
        "torch.cuda.set_device(0)\n"
        "triton_red_fused_0 = async_compile.triton('triton_red_fused_0', " + repr(kernel_source) + ")\n"
        "triton_poi_missing_1.run(stream=get_raw_stream(0))\n"
    )
    orig_bundle = StoredBundle(
        static_autotuners=[
            StoredEntry(CompiledTritonKernels.key(kernel_source), first_tuner, "triton_red_fused_0"),
            StoredEntry("missing-source-binding-key", unbound_tuner, "triton_poi_missing_1"),
        ],
        kernel_artifacts=[StoredArtifact(0)],
    )
    graph = _stored_graph(orig_source, orig_bundle)
    orig_cache_key = graph.cache_key
    entry = _entry(graph)

    with bind_device(f"cuda:{target}", freeze_tuning=freeze_tuning):
        with pytest.raises(
            ValueError,
            match=r"compiled forward has unbound static Inductor kernels: triton_poi_missing_1 \(missing-source-binding-key\)",
        ):
            relocate_inductor(entry, torch.device("cuda", 0), freeze_tuning=freeze_tuning)

    assert graph.source_code == orig_source
    assert graph.cache_key == orig_cache_key
    assert graph.device_idxs == OrderedSet((0,))
    assert graph._triton_bundle is orig_bundle
    assert orig_bundle.kernel_artifacts[0].device == 0
    assert first_tuner.device_props.index == 0
    assert first_tuner.triton_meta["device"] == 0
    assert first_tuner.compile_results[0].compile_meta["device"] == 0
    assert first_tuner.inductor_meta == orig_inductor_meta


def test_register_and_relocate_reject_aliased_triton_literal_without_partial_mutation(monkeypatch):
    from torch.utils._ordered_set import OrderedSet
    from torch._inductor.async_compile import CompiledTritonKernels
    from ignition.preparation import inductor_tuning
    from ignition.preparation.inductor_tuning import InductorSelections

    tuner, selected = restored_reduction(monkeypatch)
    bound_tuner = copy.copy(tuner)
    orig_result = copy.copy(tuner.compile_results[0])
    orig_result.compile_meta = {"device": 0}
    bound_tuner.compile_results = [orig_result]
    bound_tuner.inductor_meta = dict(tuner.inductor_meta)
    bound_tuner.triton_meta = {"device": 0}
    bound_tuner.device_props = DeviceProperties(0)

    other_tuner, other_selected = restored_reduction(monkeypatch)
    other_result = copy.copy(other_tuner.compile_results[0])
    other_result.config = copy.copy(other_selected)
    other_result.config.num_warps = selected.num_warps + 4
    other_result._flare_config_state = dict(other_result.config.__dict__)
    monkeypatch.setattr(inductor_tuning, "_materialize_selected_cubin", lambda result: None)

    unbound_tuner = _stored_tuner()

    kernel_source = "device = DeviceProperties(index=0)\n"
    orig_source = (
        "torch.cuda.set_device(0)\n"
        "alias = async_compile.triton('kernel_x', " + repr(kernel_source) + ")\n"
    )
    orig_key = CompiledTritonKernels.key(kernel_source)
    graph = _stored_graph(
        orig_source,
        StoredBundle(
            static_autotuners=[
                StoredEntry(orig_key, bound_tuner, "kernel_x"),
                StoredEntry("aliased-unbound-key", unbound_tuner, "kernel_x"),
                StoredEntry("aliased-unbound-key", unbound_tuner, "triton_unused_shadow"),
            ],
            kernel_artifacts=[StoredArtifact(0)],
        ),
    )
    graph.current_callable = _generated_callable(graph, {"alias": bound_tuner})

    selections = InductorSelections("cuda:0")
    identity = CompiledTritonKernels.key(kernel_source)
    selections.winners[identity] = pickle.dumps(other_result)
    bound = _bound(graph)

    with pytest.raises(ValueError, match=r"compiled forward has unbound static Inductor kernels: kernel_x \(aliased-unbound-key\)"):
        selections.register(bound)

    assert selections.instances == {}
    assert selections.forwards == {}
    assert bound_tuner.compile_results == [orig_result]

    entry = _entry(graph)
    with bind_device("cuda:1"):
        with pytest.raises(ValueError, match=r"compiled forward has unbound static Inductor kernels: kernel_x \(aliased-unbound-key\)"):
            relocate_inductor(entry, torch.device("cuda", 0))

    assert graph.device_idxs == OrderedSet((0,))
    assert bound_tuner.device_props.index == 0
    assert bound_tuner.triton_meta["device"] == 0


def test_relocate_inductor_empty_static_autotuners_skips_ast_parse(monkeypatch):
    from torch._inductor.async_compile import CompiledTritonKernels
    from ignition.preparation import device_binding

    def fail_parse(*args, **kwargs):
        raise AssertionError("ast.parse should not be called when static_autotuners is empty without triton defs")

    def fail_symtable(*args, **kwargs):
        raise AssertionError("symtable.symtable should not be called on empty-bundle fast path")

    monkeypatch.setattr(device_binding.ast, "parse", fail_parse)
    monkeypatch.setattr(device_binding.symtable, "symtable", fail_symtable)
    canonical_no_triton = (
        "from torch._inductor.async_compile import AsyncCompile\n"
        "async_compile = AsyncCompile()\n"
        "async_compile.wait(globals())\n"
        "del async_compile\n"
        "def call(args):\n"
        "    torch.cuda.set_device(0)\n"
    )
    for orig_source in ("torch.cuda.set_device(0)\n", canonical_no_triton):
        graph = _stored_graph(orig_source, StoredBundle(static_autotuners=[], kernel_artifacts=[StoredArtifact(0)]))
        with bind_device("cuda:0", freeze_tuning=True):
            relocate_inductor(_entry(graph), torch.device("cuda", 0), freeze_tuning=True)
        assert graph._triton_bundle.static_autotuners == []

    # An empty bundle paired with a canonical or whitespace-spaced async_compile.triton definition
    # still fails closed on the lexical fast path without invoking symtable or full-module ast.parse.
    monkeypatch.undo()
    orig_parse = device_binding.ast.parse
    parsed_sources = []

    def spy_parse(source, *args, **kwargs):
        parsed_sources.append(source)
        return orig_parse(source, *args, **kwargs)

    monkeypatch.setattr(device_binding.ast, "parse", spy_parse)
    monkeypatch.setattr(device_binding.symtable, "symtable", fail_symtable)
    kernel_source = "device = DeviceProperties(index=0)\n"
    expected_key = CompiledTritonKernels.key(kernel_source)
    for call_expr in ("async_compile.triton", "async_compile .triton"):
        triton_source = (
            "from torch._inductor.async_compile import AsyncCompile\n"
            "async_compile = AsyncCompile()\n"
            f"triton_red_fused_0 = {call_expr}('triton_red_fused_0', " + repr(kernel_source) + ")\n"
            "async_compile.wait(globals())\n"
            "del async_compile\n"
            "def call(args):\n"
            "    torch.cuda.set_device(0)\n"
        )
        graph = _stored_graph(triton_source, StoredBundle(static_autotuners=[], kernel_artifacts=[StoredArtifact(0)]))
        with bind_device("cuda:0", freeze_tuning=True):
            with pytest.raises(ValueError, match=f"compiled forward is missing static Inductor kernels: {expected_key}"):
                relocate_inductor(_entry(graph), torch.device("cuda", 0), freeze_tuning=True)
    assert all("def call(" not in src for src in parsed_sources)

    # Non-canonical triton statements (parenthesized, indented, semicolon, annotated) also fail closed on empty bundles.
    for noncanonical in (
        "k = (async_compile.triton('k', " + repr(kernel_source) + "))\n",
        "def helper():\n    k = async_compile.triton('k', " + repr(kernel_source) + ")\n",
        "a = 1; k = async_compile.triton('k', " + repr(kernel_source) + ")\n",
        "k: object = async_compile.triton('k', " + repr(kernel_source) + ")\n",
    ):
        graph = _stored_graph(noncanonical, StoredBundle(static_autotuners=[], kernel_artifacts=[StoredArtifact(0)]))
        with bind_device("cuda:0", freeze_tuning=True):
            with pytest.raises(ValueError, match="unsupported generated Inductor kernel compilation"):
                relocate_inductor(_entry(graph), torch.device("cuda", 0), freeze_tuning=True)


def test_register_preserves_distinct_tuners_sharing_source_key(monkeypatch):
    from torch._inductor.async_compile import CompiledTritonKernels
    from ignition.preparation import inductor_tuning
    from ignition.preparation.inductor_tuning import InductorSelections

    tuner_a, selected = restored_reduction(monkeypatch)
    tuner_a = copy.copy(tuner_a)
    tuner_a.compile_results = [copy.copy(tuner_a.compile_results[0])]
    tuner_a.inductor_meta = dict(tuner_a.inductor_meta)
    tuner_a.triton_meta = {"device": 0}

    tuner_b, _ = restored_reduction(monkeypatch)
    tuner_b = copy.copy(tuner_b)
    tuner_b.compile_results = [copy.copy(tuner_b.compile_results[0])]
    tuner_b.inductor_meta = dict(tuner_b.inductor_meta)
    tuner_b.triton_meta = {"device": 0}

    winner_tuner, winner_selected = restored_reduction(monkeypatch)
    winner_result = copy.copy(winner_tuner.compile_results[0])
    winner_result.config = copy.copy(winner_selected)
    winner_result.config.num_warps = selected.num_warps + 4
    winner_result._flare_config_state = dict(winner_result.config.__dict__)
    monkeypatch.setattr(inductor_tuning, "_materialize_selected_cubin", lambda result: None)

    kernel_source = "device = DeviceProperties(index=0)\n"
    orig_source = (
        "torch.cuda.set_device(0)\n"
        "kernel_a = async_compile.triton('kernel_a', " + repr(kernel_source) + ")\n"
        "kernel_b = async_compile.triton('kernel_b', " + repr(kernel_source) + ")\n"
    )
    orig_key = CompiledTritonKernels.key(kernel_source)
    graph = _stored_graph(
        orig_source,
        StoredBundle(
            static_autotuners=[StoredEntry(orig_key, tuner_a, "kernel_a")],
            kernel_artifacts=[StoredArtifact(0)],
        ),
    )
    graph.current_callable = _generated_callable(graph, {"kernel_a": tuner_a, "kernel_b": tuner_b})

    selections = InductorSelections("cuda:0")
    identity = CompiledTritonKernels.key(kernel_source)
    selections.winners[identity] = pickle.dumps(winner_result)
    bound = _bound(graph)
    selections.register(bound)

    assert set(selections.instances[identity]) == {id(tuner_a), id(tuner_b)}
    assert tuner_a.compile_results[0].config.num_warps == selected.num_warps + 4
    assert tuner_b.compile_results[0].config.num_warps == selected.num_warps + 4


@pytest.mark.parametrize("use_bind_device", [False, True])
def test_load_inductor_same_device_unfrozen_drops_unreferenced_non_static_candidate(monkeypatch, use_bind_device):
    import zlib
    from contextlib import nullcontext
    from torch._inductor.async_compile import CompiledTritonKernels
    from ignition.preparation import aot

    tuner, _ = restored_reduction(monkeypatch)
    bound_tuner = _stored_tuner(tuner)

    empty_unreferenced = _stored_tuner(kernel_name="triton_tem_fused_epilogue_0")

    kernel_source = "device = DeviceProperties(index=0)\n# triton_red_fused_0\n"
    orig_source = (
        "torch.cuda.set_device(0)\n"
        "stream = get_raw_stream(0)\n"
        "triton_red_fused_0 = async_compile.triton('triton_red_fused_0', " + repr(kernel_source) + ")\n"
    )
    orig_key = CompiledTritonKernels.key(kernel_source)
    graph = _stored_graph(
        orig_source,
        StoredBundle(
            static_autotuners=[
                StoredEntry(orig_key, bound_tuner, "triton_red_fused_0"),
                StoredEntry("unreferenced-empty-key", empty_unreferenced, "triton_tem_fused_epilogue_0"),
            ],
            kernel_artifacts=[StoredArtifact(0)],
        ),
    )
    entry = _entry(graph)
    data = pickle.dumps((entry, {}, {}))

    _stub_deserialize(monkeypatch)

    ctx = bind_device("cuda:0", freeze_tuning=False) if use_bind_device else nullcontext()
    with ctx:
        _, compressed = aot._load_inductor(data, torch.device("cuda", 0), frozen=False)

    portable = pickle.loads(zlib.decompress(compressed))[0].compiled_fw.result
    assert len(portable._triton_bundle.static_autotuners) == 1
    assert portable._triton_bundle.static_autotuners[0].cache_key == orig_key
    assert portable._triton_bundle.static_autotuners[0].kernel_name == "triton_red_fused_0"


@pytest.mark.parametrize("target,frozen", [(0, False), (1, False), (1, True)])
def test_load_inductor_keeps_effective_last_snapshot_for_duplicate_bound_key(monkeypatch, target, frozen):
    import zlib
    from torch._inductor.async_compile import CompiledTritonKernels
    from ignition.preparation import aot, inductor_tuning

    tuner, selected = restored_reduction(monkeypatch)
    final_tuner = _stored_tuner(tuner)

    stale_tuner = _stored_tuner(kernel_name="triton_red_fused_0")

    kernel_source = "device = DeviceProperties(index=0)\n"
    orig_source = (
        "torch.cuda.set_device(0)\n"
        "stream = get_raw_stream(0)\n"
        "triton_red_fused_0 = async_compile.triton('triton_red_fused_0', " + repr(kernel_source) + ")\n"
    )
    orig_key = CompiledTritonKernels.key(kernel_source)
    graph = _stored_graph(
        orig_source,
        StoredBundle(
            static_autotuners=[
                StoredEntry(orig_key, stale_tuner, "triton_red_fused_0"),
                StoredEntry(orig_key, final_tuner, "triton_red_fused_0"),
            ],
            kernel_artifacts=[StoredArtifact(0)],
        ),
    )
    entry = _entry(graph)
    data = pickle.dumps((entry, {}, {}))

    _stub_deserialize(monkeypatch)
    monkeypatch.setattr(inductor_tuning, "_materialize_selected_cubin", lambda result: None)

    with bind_device(f"cuda:{target}", freeze_tuning=frozen):
        _, compressed = aot._load_inductor(data, torch.device("cuda", 0), frozen=frozen)

    portable = pickle.loads(zlib.decompress(compressed))[0].compiled_fw.result
    assert len(portable._triton_bundle.static_autotuners) == 1
    surviving = portable._triton_bundle.static_autotuners[0]
    assert len(surviving.kernel.compile_results) == 1
    assert surviving.kernel.compile_results[0].config.num_warps == selected.num_warps
    assert surviving.kernel.device_props.index == target


def test_freeze_tuning_winners_rejects_invalid_second_kernel_without_mutating_first(monkeypatch):
    first, selected = restored_reduction(monkeypatch)
    first._could_rblock_scale = True
    first.inductor_meta = {**first.inductor_meta, "dynamic_scale_rblock": True, "coordinate_descent_tuning": False}
    orig_meta = dict(first.inductor_meta)
    first.compile_results[0]._flare_config_state = {**vars(selected), "num_warps": selected.num_warps + 4}
    orig_config_dict = dict(vars(first.compile_results[0].config))

    second, _ = restored_reduction(monkeypatch)
    second.compile_results = second.compile_results * 2

    entries = [
        StoredEntry("first-key", first, "kernel_first"),
        StoredEntry("second-key", second, "kernel_second"),
    ]
    bundle = StoredBundle(static_autotuners=list(entries), kernel_artifacts=[])

    with pytest.raises(ValueError, match="unresolved"):
        _freeze_tuning_winners(bundle)

    assert first.inductor_meta == orig_meta
    assert getattr(first, "_could_rblock_scale", False) is True
    assert vars(first.compile_results[0].config) == orig_config_dict
    assert bundle.static_autotuners == entries


def test_register_install_failure_does_not_poison_instances_on_retry(monkeypatch):
    from torch._inductor.async_compile import CompiledTritonKernels
    from ignition.preparation import inductor_tuning
    from ignition.preparation.inductor_tuning import InductorSelections

    tuner_a, selected = restored_reduction(monkeypatch)
    tuner_a = copy.copy(tuner_a)
    tuner_a.compile_results = [copy.copy(tuner_a.compile_results[0])]
    tuner_a.inductor_meta = dict(tuner_a.inductor_meta)
    tuner_a.triton_meta = {"device": 0}

    tuner_b, _ = restored_reduction(monkeypatch)
    tuner_b = copy.copy(tuner_b)
    tuner_b.compile_results = [copy.copy(tuner_b.compile_results[0])]
    tuner_b.inductor_meta = dict(tuner_b.inductor_meta)
    tuner_b.triton_meta = {"device": 0}

    winner_tuner, winner_selected = restored_reduction(monkeypatch)
    winner_result = copy.copy(winner_tuner.compile_results[0])
    winner_result.config = copy.copy(winner_selected)
    winner_result.config.num_warps = selected.num_warps + 4
    winner_result._flare_config_state = dict(winner_result.config.__dict__)
    monkeypatch.setattr(inductor_tuning, "_materialize_selected_cubin", lambda result: None)

    kernel_source = "device = DeviceProperties(index=0)\n"
    orig_source = (
        "torch.cuda.set_device(0)\n"
        "kernel_a = async_compile.triton('kernel_a', " + repr(kernel_source) + ")\n"
        "kernel_b = async_compile.triton('kernel_b', " + repr(kernel_source) + ")\n"
    )
    orig_key = CompiledTritonKernels.key(kernel_source)
    graph = _stored_graph(
        orig_source,
        StoredBundle(
            static_autotuners=[StoredEntry(orig_key, tuner_a, "kernel_a")],
            kernel_artifacts=[StoredArtifact(0)],
        ),
    )
    graph.current_callable = _generated_callable(graph, {"kernel_a": tuner_a, "kernel_b": tuner_b})

    selections = InductorSelections("cuda:0")
    identity = CompiledTritonKernels.key(kernel_source)
    selections.winners[identity] = pickle.dumps(winner_result)
    bound = _bound(graph)

    real_install = inductor_tuning._install
    attempts = []

    def flaky_install(target_tuner, encoded):
        attempts.append(target_tuner)
        result = real_install(target_tuner, encoded)
        # Mutate both tuner_a and tuner_b before failing so rollback must restore both live tuners.
        if len(attempts) == 2:
            raise RuntimeError("transient install error")
        return result

    monkeypatch.setattr(inductor_tuning, "_install", flaky_install)

    with pytest.raises(RuntimeError, match="transient install error"):
        selections.register(bound)

    assert selections.instances == {}
    assert selections.forwards == {}
    assert tuner_a.compile_results[0].config.num_warps == selected.num_warps
    assert tuner_b.compile_results[0].config.num_warps == selected.num_warps

    selections.register(bound)
    assert len(attempts) == 4
    assert set(selections.instances[identity]) == {id(tuner_a), id(tuner_b)}
    assert tuner_a.compile_results[0].config.num_warps == selected.num_warps + 4
    assert tuner_b.compile_results[0].config.num_warps == selected.num_warps + 4


def test_relocate_inductor_dedup_preserves_last_occurrence_order_on_rebound_collision(monkeypatch):
    from torch._inductor.async_compile import CompiledTritonKernels

    def make_tuner(warps):
        tuner, selected = restored_reduction(monkeypatch)
        stored = StoredTuner()
        result = copy.copy(tuner.compile_results[0])
        result.config = copy.copy(selected)
        result.config.num_warps = warps
        result.compile_meta = {**result.compile_meta, "device": 0}
        stored.compile_results = [result]
        stored.inductor_meta = dict(tuner.inductor_meta)
        stored.triton_meta = {"device": 0}
        stored.device_props = DeviceProperties(0)
        return stored

    source_a = "device = DeviceProperties(index=0)\n"
    source_b = "device = DeviceProperties(index=0x0)\n"
    key_a = CompiledTritonKernels.key(source_a)
    key_b = CompiledTritonKernels.key(source_b)
    assert key_a != key_b

    orig_source = (
        "torch.cuda.set_device(0)\n"
        "kernel_a = async_compile.triton('kernel_a', " + repr(source_a) + ")\n"
        "kernel_b = async_compile.triton('kernel_b', " + repr(source_b) + ")\n"
    )
    graph = _stored_graph(
        orig_source,
        StoredBundle(
            static_autotuners=[
                StoredEntry(key_a, make_tuner(2), "kernel_a"),
                StoredEntry(key_b, make_tuner(4), "kernel_b"),
                StoredEntry(key_a, make_tuner(8), "kernel_a"),
            ],
            kernel_artifacts=[StoredArtifact(0)],
        ),
    )
    entry = _entry(graph)

    with bind_device("cuda:1", freeze_tuning=False):
        relocate_inductor(entry, torch.device("cuda", 0), freeze_tuning=False)

    rebound = graph._triton_bundle.static_autotuners
    assert len(rebound) == 2
    assert rebound[0].cache_key == rebound[1].cache_key
    assert [item.kernel.compile_results[0].config.num_warps for item in rebound] == [4, 8]


@pytest.mark.parametrize("frozen", [False, True])
def test_load_inductor_same_device_accepts_keyword_source_code_triton_binding(monkeypatch, frozen):
    import zlib
    from torch._inductor.async_compile import CompiledTritonKernels
    from ignition.preparation import aot, inductor_tuning

    tuner, _ = restored_reduction(monkeypatch)
    bound_tuner = _stored_tuner(tuner)

    kernel_source = "device = DeviceProperties(index=0)\n"
    orig_source = (
        "torch.cuda.set_device(0)\n"
        "triton_red_fused_0 = async_compile.triton(kernel_name='triton_red_fused_0', source_code="
        + repr(kernel_source) + ")\n"
    )
    orig_key = CompiledTritonKernels.key(kernel_source)
    graph = _stored_graph(
        orig_source,
        StoredBundle(
            static_autotuners=[StoredEntry(orig_key, bound_tuner, "triton_red_fused_0")],
            kernel_artifacts=[StoredArtifact(0)],
        ),
    )
    entry = _entry(graph)
    data = pickle.dumps((entry, {}, {}))

    _stub_deserialize(monkeypatch)
    monkeypatch.setattr(inductor_tuning, "_materialize_selected_cubin", lambda result: None)

    with bind_device("cuda:0", freeze_tuning=frozen):
        _, compressed = aot._load_inductor(data, torch.device("cuda", 0), frozen=frozen)

    portable = pickle.loads(zlib.decompress(compressed))[0].compiled_fw.result
    assert len(portable._triton_bundle.static_autotuners) == 1
    assert portable._triton_bundle.static_autotuners[0].cache_key == orig_key


@pytest.mark.parametrize("wrapper_kind", [
    "variable_source",
    "aliased_compile",
    "compiler_alias",
    "getattr_compile",
    "import_triton",
    "starred_args",
    "renamed_async_compile",
    "aliased_async_compile_import",
    "qualified_async_compile",
    "annotated_assignment",
    "dunder_getattribute",
    "variable_name",
    "duplicate_source_arg",
    "duplicate_device_str_arg",
    "metaclass_mro",
    "function_local_triton",
    "qualified_module_triton",
    "duplicate_target_rebinding",
    "default_arg_walrus_rebinding",
    "nested_global_write_rebinding",
    "nested_global_import_rebinding",
    "rebound_async_compile",
    "foreign_async_compile_module",
    "relative_async_compile_import",
    "wildcard_import",
])
def test_unsupported_async_compile_forms_fail_closed_across_load_relocate_and_register(monkeypatch, wrapper_kind):
    from torch.utils._ordered_set import OrderedSet
    from torch._inductor.async_compile import CompiledTritonKernels
    from ignition.preparation import aot
    from ignition.preparation.inductor_tuning import InductorSelections

    tuner, _ = restored_reduction(monkeypatch)
    winner_tuner = _stored_tuner(tuner)

    kernel_source = "device = DeviceProperties(index=0)\n"
    orig_key = CompiledTritonKernels.key(kernel_source)
    wrappers = {
        "variable_source": (
            "torch.cuda.set_device(0)\n"
            "src = " + repr(kernel_source) + "\n"
            "kernel = async_compile.triton('reduction', src)\n"
        ),
        "aliased_compile": (
            "torch.cuda.set_device(0)\n"
            "compile_triton = async_compile.triton\n"
            "kernel = compile_triton('reduction', " + repr(kernel_source) + ")\n"
        ),
        "compiler_alias": (
            "torch.cuda.set_device(0)\n"
            "compiler = async_compile\n"
            "kernel = compiler.triton('reduction', " + repr(kernel_source) + ")\n"
        ),
        "getattr_compile": (
            "torch.cuda.set_device(0)\n"
            "kernel = getattr(async_compile, 'triton')('reduction', " + repr(kernel_source) + ")\n"
        ),
        "import_triton": (
            "from torch._inductor.async_compile import triton\n"
            "torch.cuda.set_device(0)\n"
            "kernel = triton('reduction', " + repr(kernel_source) + ")\n"
        ),
        "starred_args": (
            "torch.cuda.set_device(0)\n"
            "args = ('reduction',)\n"
            "kernel = async_compile.triton(*args, " + repr(kernel_source) + ")\n"
        ),
        "renamed_async_compile": (
            "from torch._inductor.async_compile import AsyncCompile\n"
            "compiler = AsyncCompile()\n"
            "torch.cuda.set_device(0)\n"
            "kernel = compiler.triton('reduction', " + repr(kernel_source) + ")\n"
            "compiler.wait(globals())\n"
        ),
        "aliased_async_compile_import": (
            "from torch._inductor.async_compile import AsyncCompile as AC\n"
            "async_compile = AC()\n"
            "torch.cuda.set_device(0)\n"
            "kernel = async_compile.triton('reduction', " + repr(kernel_source) + ")\n"
        ),
        "qualified_async_compile": (
            "from torch._inductor import async_compile\n"
            "compiler = async_compile.AsyncCompile()\n"
            "torch.cuda.set_device(0)\n"
            "kernel = compiler.triton('reduction', " + repr(kernel_source) + ")\n"
            "compiler.wait(globals())\n"
        ),
        "annotated_assignment": (
            "torch.cuda.set_device(0)\n"
            "kernel: object = async_compile.triton('reduction', " + repr(kernel_source) + ")\n"
        ),
        "dunder_getattribute": (
            "torch.cuda.set_device(0)\n"
            "compile_triton = async_compile.__getattribute__('triton')\n"
            "alias = compile_triton('reduction', " + repr(kernel_source) + ")\n"
        ),
        "variable_name": (
            "torch.cuda.set_device(0)\n"
            "name = 'reduction'\n"
            "alias = async_compile.triton(name, " + repr(kernel_source) + ")\n"
        ),
        "duplicate_source_arg": (
            "torch.cuda.set_device(0)\n"
            "kernel = async_compile.triton('reduction', " + repr(kernel_source)
            + ", source_code=" + repr(kernel_source) + ")\n"
        ),
        "duplicate_device_str_arg": (
            "torch.cuda.set_device(0)\n"
            "kernel = async_compile.triton('reduction', " + repr(kernel_source)
            + ", 'cuda', device_str='cuda')\n"
        ),
        "metaclass_mro": (
            "from torch._inductor.async_compile import AsyncCompile\n"
            "async_compile = AsyncCompile()\n"
            "torch.cuda.set_device(0)\n"
            "async_compile.mro()\n"
        ),
        "function_local_triton": (
            "torch.cuda.set_device(0)\n"
            "def helper():\n"
            "    kernel = async_compile.triton('reduction', " + repr(kernel_source) + ")\n"
            "    return kernel\n"
        ),
        "qualified_module_triton": (
            "import torch\n"
            "torch.cuda.set_device(0)\n"
            "kernel = torch._inductor.async_compile.triton('reduction', " + repr(kernel_source) + ")\n"
        ),
        "duplicate_target_rebinding": (
            "torch.cuda.set_device(0)\n"
            "kernel = async_compile.triton('a', " + repr(kernel_source) + ")\n"
            "saved = kernel\n"
            "kernel = async_compile.triton('b', " + repr(kernel_source + "# b\n") + ")\n"
        ),
        "default_arg_walrus_rebinding": (
            "torch.cuda.set_device(0)\n"
            "kernel = async_compile.triton('a', " + repr(kernel_source) + ")\n"
            "other = async_compile.triton('b', " + repr(kernel_source + "# b\n") + ")\n"
            "def helper(x=(kernel := other)):\n"
            "    return x\n"
        ),
        "nested_global_write_rebinding": (
            "torch.cuda.set_device(0)\n"
            "kernel = async_compile.triton('a', " + repr(kernel_source) + ")\n"
            "def helper():\n"
            "    global kernel\n"
            "    kernel = None\n"
        ),
        "nested_global_import_rebinding": (
            "torch.cuda.set_device(0)\n"
            "kernel = async_compile.triton('a', " + repr(kernel_source) + ")\n"
            "def helper():\n"
            "    global kernel\n"
            "    import math as kernel\n"
        ),
        "rebound_async_compile": (
            "from torch._inductor.async_compile import AsyncCompile\n"
            "async_compile = AsyncCompile()\n"
            "torch.cuda.set_device(0)\n"
            "kernel = async_compile.triton('a', " + repr(kernel_source) + ")\n"
            "async_compile = object()\n"
        ),
        "foreign_async_compile_module": (
            "from evil.async_compile import AsyncCompile\n"
            "async_compile = AsyncCompile()\n"
            "torch.cuda.set_device(0)\n"
            "kernel = async_compile.triton('reduction', " + repr(kernel_source) + ")\n"
        ),
        "relative_async_compile_import": (
            "from .async_compile import AsyncCompile\n"
            "async_compile = AsyncCompile()\n"
            "torch.cuda.set_device(0)\n"
            "kernel = async_compile.triton('reduction', " + repr(kernel_source) + ")\n"
        ),
        "wildcard_import": (
            "torch.cuda.set_device(0)\n"
            "gamma = async_compile.triton('gamma', " + repr(kernel_source) + ")\n"
            "from math import *\n"
        ),
    }
    orig_source = wrappers[wrapper_kind]
    unused_tuner = _stored_tuner(kernel_name="unused_epilogue_candidate")
    static_entries = [
        StoredEntry(orig_key, winner_tuner, "restored_reduction"),
        StoredEntry("unbound-candidate-key", unused_tuner, "unused_epilogue_candidate"),
    ]
    live_globals = {"kernel": tuner, "gamma": tuner}
    if wrapper_kind == "default_arg_walrus_rebinding":
        other_key = CompiledTritonKernels.key(kernel_source + "# b\n")
        static_entries.insert(1, StoredEntry(other_key, winner_tuner, "other"))
        live_globals["other"] = tuner
    graph = _stored_graph(
        orig_source,
        StoredBundle(
            static_autotuners=static_entries,
            kernel_artifacts=[StoredArtifact(0)],
        ),
    )
    entry = _entry(graph)
    data = pickle.dumps((entry, {}, {}))

    _stub_deserialize(monkeypatch)

    # Same-device unfrozen and frozen _load_inductor fail closed before dropping any entry.
    for frozen in (False, True):
        with bind_device("cuda:0", freeze_tuning=frozen):
            with pytest.raises(ValueError, match="unsupported generated Inductor kernel compilation"):
                aot._load_inductor(data, torch.device("cuda", 0), frozen=frozen)

    # Cross-device relocate_inductor fails closed without mutating the graph.
    with bind_device("cuda:1", freeze_tuning=False):
        with pytest.raises(ValueError, match="unsupported generated Inductor kernel compilation"):
            relocate_inductor(entry, torch.device("cuda", 0), freeze_tuning=False)
    assert graph.device_idxs == OrderedSet((0,))
    assert graph.source_code == orig_source
    assert winner_tuner.device_props.index == 0

    # InductorSelections.register fails closed without mutating instances or forwards.
    graph.current_callable = _generated_callable(graph, live_globals)
    selections = InductorSelections("cuda:0")
    bound = _bound(graph)
    with pytest.raises(ValueError, match="unsupported generated Inductor kernel compilation"):
        selections.register(bound)
    assert selections.instances == {}
    assert selections.forwards == {}


def test_bound_only_paths_skip_full_module_ast_parse_and_symtable(monkeypatch):
    import zlib
    from torch.utils._ordered_set import OrderedSet
    from torch._inductor.async_compile import CompiledTritonKernels
    from ignition.preparation import aot, device_binding, inductor_tuning
    from ignition.preparation.inductor_tuning import InductorSelections

    tuner, selected = restored_reduction(monkeypatch)
    bound_tuner = _stored_tuner(tuner)
    kernel_source = "device = DeviceProperties(index=0)\n"
    canonical_source = (
        "from torch._inductor.async_compile import AsyncCompile\n"
        "async_compile = AsyncCompile()\n"
        "triton_red_fused_0 = async_compile.triton('triton_red_fused_0', "
        + repr(kernel_source) + ", device_str='cuda')\n"
        "async_compile.wait(globals())\n"
        "del async_compile\n"
        "def call(args):\n"
        "    with torch.cuda._DeviceGuard(0):\n"
        "        torch.cuda.set_device(0)\n"
        "        stream0 = get_raw_stream(0)\n"
        "        triton_red_fused_0.run(stream=stream0)\n"
    )
    orig_key = CompiledTritonKernels.key(kernel_source)
    graph = _stored_graph(
        canonical_source,
        StoredBundle(
            static_autotuners=[StoredEntry(orig_key, bound_tuner, "triton_red_fused_0")],
            kernel_artifacts=[StoredArtifact(0)],
        ),
    )
    data = pickle.dumps((_entry(graph), {}, {}))

    _stub_deserialize(monkeypatch)
    monkeypatch.setattr(inductor_tuning, "_materialize_selected_cubin", lambda result: None)

    orig_parse = device_binding.ast.parse
    orig_symtable = device_binding.symtable.symtable
    parsed_sources = []
    symtable_calls = []

    def spy_parse(source, *args, **kwargs):
        parsed_sources.append(source)
        return orig_parse(source, *args, **kwargs)

    def spy_symtable(source, *args, **kwargs):
        symtable_calls.append(source)
        return orig_symtable(source, *args, **kwargs)

    monkeypatch.setattr(device_binding.ast, "parse", spy_parse)
    monkeypatch.setattr(device_binding.symtable, "symtable", spy_symtable)

    for target, frozen in ((0, False), (0, True), (1, False), (1, True)):
        with bind_device(f"cuda:{target}", freeze_tuning=frozen):
            _, compressed = aot._load_inductor(data, torch.device("cuda", 0), frozen=frozen)
        portable = pickle.loads(zlib.decompress(compressed))[0].compiled_fw.result
        assert portable.device_idxs == OrderedSet((target,))
        assert len(portable._triton_bundle.static_autotuners) == 1
        assert portable._triton_bundle.static_autotuners[0].kernel.compile_results[0].config.num_warps == selected.num_warps

    graph.current_callable = _generated_callable(graph, {"triton_red_fused_0": tuner})
    selections = InductorSelections("cuda:0")
    bound = _bound(graph)
    selections.register(bound)
    assert orig_key in selections.forwards[id(bound)][2]

    # Common bound-only load/relocate/register paths must never parse the full module or run symtable.
    assert symtable_calls == []
    assert all("def call(" not in src and "AsyncCompile" not in src for src in parsed_sources)

    # Introducing an unbound candidate engages the AST/symtable slow path and prunes unreferenced entries.
    unused_tuner = _stored_tuner(kernel_name="triton_tem_fused_unused_0")
    slow_graph = _stored_graph(
        canonical_source,
        StoredBundle(
            static_autotuners=[
                StoredEntry(orig_key, bound_tuner, "triton_red_fused_0"),
                StoredEntry("unused-epilogue-key", unused_tuner, "triton_tem_fused_unused_0"),
            ],
            kernel_artifacts=[StoredArtifact(0)],
        ),
    )
    with bind_device("cuda:1", freeze_tuning=True):
        relocate_inductor(_entry(slow_graph), torch.device("cuda", 0), freeze_tuning=True)
    assert len(symtable_calls) == 1
    assert len(slow_graph._triton_bundle.static_autotuners) == 1
    assert slow_graph._triton_bundle.static_autotuners[0].kernel_name == "triton_red_fused_0"


@pytest.mark.parametrize("bad_source", [
    "torch.cuda.set_device(0)\nsrc = 'x'\nkernel = async_compile.triton('reduction', src)\n",
    "torch.cuda.set_device(0)\nargs = ('reduction',)\nkernel = async_compile.triton(*args, 'x')\n",
    "torch.cuda.set_device(0)\nname = 'reduction'\nkernel = async_compile.triton(name, 'x')\n",
    "torch.cuda.set_device(0)\nkernel = async_compile.triton('reduction', 'x', source_code='x')\n",
    "torch.cuda.set_device(0)\nkernel = async_compile.triton('a', 'x')\nkernel = async_compile.triton('b', 'y')\n",
    "torch.cuda.set_device(0)\nother = async_compile.triton('b', 'y')\nkernel = async_compile.triton('a', 'x'); kernel = other\n",
])
def test_bound_only_lexical_fast_path_rejects_malformed_triton_calls(monkeypatch, bad_source):
    from torch._inductor.async_compile import CompiledTritonKernels
    from ignition.preparation import aot
    from ignition.preparation.inductor_tuning import InductorSelections

    tuner, _ = restored_reduction(monkeypatch)
    bound_tuner = _stored_tuner(tuner)
    key_x = CompiledTritonKernels.key("x")
    key_y = CompiledTritonKernels.key("y")
    entries = [StoredEntry(key_x, bound_tuner, "reduction")]
    if "'y'" in bad_source:
        entries.append(StoredEntry(key_y, _stored_tuner(tuner), "b"))
    graph = _stored_graph(
        bad_source,
        StoredBundle(
            static_autotuners=entries,
            kernel_artifacts=[StoredArtifact(0)],
        ),
    )
    data = pickle.dumps((_entry(graph), {}, {}))
    _stub_deserialize(monkeypatch)

    with bind_device("cuda:0", freeze_tuning=False):
        with pytest.raises(ValueError, match="unsupported generated Inductor kernel compilation"):
            aot._load_inductor(data, torch.device("cuda", 0), frozen=False)

    with bind_device("cuda:1", freeze_tuning=False):
        with pytest.raises(ValueError, match="unsupported generated Inductor kernel compilation"):
            relocate_inductor(_entry(graph), torch.device("cuda", 0), freeze_tuning=False)
    assert bound_tuner.device_props.index == 0

    graph.current_callable = _generated_callable(graph, {"kernel": tuner, "other": tuner})
    selections = InductorSelections("cuda:0")
    with pytest.raises(ValueError, match="unsupported generated Inductor kernel compilation"):
        selections.register(_bound(graph))


def test_canonical_inductor_wrapper_passes_validation_load_relocate_and_register(monkeypatch):
    import zlib
    from torch.utils._ordered_set import OrderedSet
    from torch._inductor.async_compile import CompiledTritonKernels
    from ignition.preparation import aot, inductor_tuning
    from ignition.preparation.device_binding import _device_source, _source_kernel_refs
    from ignition.preparation.inductor_tuning import InductorSelections

    tuner, selected = restored_reduction(monkeypatch)
    bound_tuner = _stored_tuner(tuner)

    unused_tuner = _stored_tuner(kernel_name="triton_tem_fused_unused_0")

    kernel_source = "device = DeviceProperties(index=0)\n"
    canonical_source = (
        "from torch._inductor.async_compile import AsyncCompile\n"
        "async_compile = AsyncCompile()\n"
        "triton_red_fused_0 = async_compile.triton('triton_red_fused_0', "
        + repr(kernel_source) + ", device_str='cuda')\n"
        "cpp_helper = async_compile.cpp_pybinding(('const float*',), 'void f(){}')\n"
        "async_compile.wait(globals())\n"
        "del async_compile\n"
        "def call(args):\n"
        "    global triton_red_fused_0\n"
        "    with torch.cuda._DeviceGuard(0):\n"
        "        torch.cuda.set_device(0)\n"
        "        stream0 = get_raw_stream(0)\n"
        "        triton_red_fused_0.run(stream=stream0)\n"
    )
    orig_key = CompiledTritonKernels.key(kernel_source)

    names, keys = _source_kernel_refs(canonical_source, include_keys=True)
    assert "triton_red_fused_0" in names
    assert keys == {orig_key}

    kernel_keys = {}
    rebound_source = _device_source(canonical_source, 0, 1, kernel_keys)
    assert orig_key in kernel_keys
    assert "torch.cuda.set_device(1)" in rebound_source
    assert "torch.cuda._DeviceGuard(1)" in rebound_source

    graph = _stored_graph(
        canonical_source,
        StoredBundle(
            static_autotuners=[
                StoredEntry(orig_key, bound_tuner, "triton_red_fused_0"),
                StoredEntry("unused-epilogue-key", unused_tuner, "triton_tem_fused_unused_0"),
            ],
            kernel_artifacts=[StoredArtifact(0)],
        ),
    )
    entry = _entry(graph)
    data = pickle.dumps((entry, {}, {}))

    _stub_deserialize(monkeypatch)
    monkeypatch.setattr(inductor_tuning, "_materialize_selected_cubin", lambda result: None)

    for target, frozen in ((0, False), (0, True), (1, False), (1, True)):
        with bind_device(f"cuda:{target}", freeze_tuning=frozen):
            _, compressed = aot._load_inductor(data, torch.device("cuda", 0), frozen=frozen)
        portable = pickle.loads(zlib.decompress(compressed))[0].compiled_fw.result
        assert portable.device_idxs == OrderedSet((target,))
        assert len(portable._triton_bundle.static_autotuners) == 1
        assert portable._triton_bundle.static_autotuners[0].kernel.compile_results[0].config.num_warps == selected.num_warps

    graph.current_callable = _generated_callable(graph, {"triton_red_fused_0": tuner})
    selections = InductorSelections("cuda:0")
    bound = _bound(graph)
    selections.register(bound)
    assert orig_key in selections.forwards[id(bound)][2]


def test_inspect_forward_kernels_parses_keyword_source_code(tmp_path, monkeypatch, capsys):
    import importlib.util
    import json
    import sys
    from pathlib import Path
    from torch._dynamo.aot_compile import AOTCompileUnpickler
    from torch._inductor.async_compile import CompiledTritonKernels
    from ignition.cli.config import Configuration
    from ignition.preparation.aot import StorageBackend

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "inspect_forward_kernels.py"
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    spec = importlib.util.spec_from_file_location("inspect_forward_kernels_test_mod", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    kernel_source = "device = DeviceProperties(index=0)\n"
    orig_source = (
        "torch.cuda.set_device(0)\n"
        "triton_red_fused_0 = async_compile.triton(kernel_name='triton_red_fused_0', source_code="
        + repr(kernel_source) + ")\n"
    )
    orig_key = CompiledTritonKernels.key(kernel_source)
    graph = _stored_graph(
        orig_source,
        StoredBundle(
            static_autotuners=[StoredEntry(orig_key, StoredTuner(), "triton_red_fused_0")],
            kernel_artifacts=[StoredArtifact(0)],
        ),
    )
    compiled = pickle.dumps((_entry(graph), {}, {}))
    serialized = pickle.dumps((compiled, None, None, None, False, None))
    artifact_file = tmp_path / "fwd.bin"
    artifact_file.write_bytes(b"placeholder")

    monkeypatch.setattr(Configuration, "load", lambda path: None)
    monkeypatch.setattr("ignition.cli.environment.apply", lambda cfg, devices: None)
    monkeypatch.setattr(
        AOTCompileUnpickler,
        "load",
        lambda self: {"compiled_fn": (StorageBackend.deserialize_compile_artifacts, serialized)},
    )
    monkeypatch.setattr(sys, "argv", ["inspect_forward_kernels.py", str(artifact_file)])

    assert mod.main() is False
    report = json.loads(capsys.readouterr().out.strip())
    assert report["generated"] == 1
    assert report["static_entries"] == 1
    assert report["missing_static"] == []
    assert report["unused_static"] == []


@pytest.mark.parametrize("bundle_kind", ["stale", "empty", "missing"])
@pytest.mark.parametrize("target,frozen", [(0, False), (0, True), (1, False), (1, True)])
def test_load_inductor_rejects_missing_source_key_before_deserialization(monkeypatch, target, frozen, bundle_kind):
    import importlib
    from torch._inductor.async_compile import CompiledTritonKernels
    from torch._functorch._aot_autograd import aot_autograd_result
    from ignition.preparation import aot
    standalone_compile = importlib.import_module("torch._inductor.standalone_compile")

    tuner, _ = restored_reduction(monkeypatch)
    stale_tuner = StoredTuner()
    stale_tuner.compile_results = tuner.compile_results
    stale_tuner.compile_results[0].compile_meta["device"] = 0
    stale_tuner.inductor_meta = dict(tuner.inductor_meta)
    stale_tuner.triton_meta = {"device": 0}
    stale_tuner.device_props = DeviceProperties(0)

    kernel_source = "device = DeviceProperties(index=0)\n"
    orig_source = (
        "torch.cuda.set_device(0)\n"
        "alias = async_compile.triton('reduction', " + repr(kernel_source) + ")\n"
    )
    expected_key = CompiledTritonKernels.key(kernel_source)
    graph = _stored_graph(
        orig_source,
        None if bundle_kind == "missing" else StoredBundle(
            static_autotuners=[] if bundle_kind == "empty" else [
                StoredEntry("stale-unrelated-key", stale_tuner, "restored_reduction")
            ],
            kernel_artifacts=[StoredArtifact(0)],
        ),
    )
    entry = _entry(graph)
    data = pickle.dumps((entry, {}, {}))

    def fail_deserialize(copied):
        raise AssertionError("deserialize_bundled_cache_entry must not run when a source key is missing")

    monkeypatch.setattr(aot_autograd_result, "deserialize_bundled_cache_entry", fail_deserialize)
    monkeypatch.setattr(standalone_compile, "AOTCompiledArtifact", lambda compiled: compiled)

    with bind_device(f"cuda:{target}", freeze_tuning=frozen):
        with pytest.raises(ValueError, match=f"compiled forward is missing static Inductor kernels: {expected_key}"):
            aot._load_inductor(data, torch.device("cuda", 0), frozen=frozen)


def test_inspect_forward_kernels_rejects_annotated_triton_assignment(tmp_path, monkeypatch):
    import importlib.util
    import sys
    from pathlib import Path
    from torch._dynamo.aot_compile import AOTCompileUnpickler
    from torch._inductor.async_compile import CompiledTritonKernels
    from ignition.cli.config import Configuration
    from ignition.preparation.aot import StorageBackend

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "inspect_forward_kernels.py"
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    spec = importlib.util.spec_from_file_location("inspect_forward_kernels_ann_mod", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    kernel_source = "device = DeviceProperties(index=0)\n"
    orig_source = (
        "torch.cuda.set_device(0)\n"
        "triton_red_fused_0: object = async_compile.triton('triton_red_fused_0', "
        + repr(kernel_source) + ")\n"
    )
    orig_key = CompiledTritonKernels.key(kernel_source)
    graph = _stored_graph(
        orig_source,
        StoredBundle(
            static_autotuners=[StoredEntry(orig_key, StoredTuner(), "triton_red_fused_0")],
            kernel_artifacts=[StoredArtifact(0)],
        ),
    )
    compiled = pickle.dumps((_entry(graph), {}, {}))
    serialized = pickle.dumps((compiled, None, None, None, False, None))
    artifact_file = tmp_path / "fwd_ann.bin"
    artifact_file.write_bytes(b"placeholder")

    monkeypatch.setattr(Configuration, "load", lambda path: None)
    monkeypatch.setattr("ignition.cli.environment.apply", lambda cfg, devices: None)
    monkeypatch.setattr(
        AOTCompileUnpickler,
        "load",
        lambda self: {"compiled_fn": (StorageBackend.deserialize_compile_artifacts, serialized)},
    )
    monkeypatch.setattr(sys, "argv", ["inspect_forward_kernels.py", str(artifact_file)])

    with pytest.raises(ValueError, match="unsupported generated Inductor kernel compilation"):
        mod.main()


def test_filter_drops_unused_candidate_shadowed_only_by_function_local(monkeypatch):
    from torch._inductor.async_compile import CompiledTritonKernels
    from ignition.preparation.inductor_tuning import InductorSelections

    tuner, _ = restored_reduction(monkeypatch)
    bound_tuner = _stored_tuner(tuner)

    unused_tuner = _stored_tuner(kernel_name="candidate")

    kernel_source = "device = DeviceProperties(index=0)\n"
    orig_source = (
        "torch.cuda.set_device(0)\n"
        "triton_red_fused_0 = async_compile.triton('triton_red_fused_0', " + repr(kernel_source) + ")\n"
        "values = [(lambda: (triton_red_fused_0 := 1))() for _ in (0,)]\n"
        "def helper(candidate):\n"
        "    return candidate\n"
        "def decl():\n"
        "    global bare_unused\n"
    )
    orig_key = CompiledTritonKernels.key(kernel_source)
    graph = _stored_graph(
        orig_source,
        StoredBundle(
            static_autotuners=[
                StoredEntry(orig_key, bound_tuner, "triton_red_fused_0"),
                StoredEntry("unused-local-name-key", unused_tuner, "candidate"),
                StoredEntry("unused-bare-global-key", unused_tuner, "bare_unused"),
            ],
            kernel_artifacts=[StoredArtifact(0)],
        ),
    )

    graph.current_callable = _generated_callable(graph, {"triton_red_fused_0": tuner})
    selections = InductorSelections("cuda:0")
    bound = _bound(graph)
    selections.register(bound)
    assert orig_key in selections.forwards[id(bound)][2]

    entry = _entry(graph)
    with bind_device("cuda:1", freeze_tuning=True):
        relocate_inductor(entry, torch.device("cuda", 0), freeze_tuning=True)

    assert len(graph._triton_bundle.static_autotuners) == 1
    assert graph._triton_bundle.static_autotuners[0].kernel_name == "triton_red_fused_0"


def test_filter_rejects_unbound_candidate_referenced_in_class_body_rhs(monkeypatch):
    from torch._inductor.async_compile import CompiledTritonKernels
    from ignition.preparation.device_binding import _filter_static_autotuners

    tuner, _ = restored_reduction(monkeypatch)
    bound_tuner = _stored_tuner(tuner)

    kernel_source = "device = DeviceProperties(index=0)\n"
    header = (
        "torch.cuda.set_device(0)\n"
        "triton_red_fused_0 = async_compile.triton('triton_red_fused_0', " + repr(kernel_source) + ")\n"
    )
    orig_key = CompiledTritonKernels.key(kernel_source)
    bundle = StoredBundle(
        static_autotuners=[
            StoredEntry(orig_key, bound_tuner, "triton_red_fused_0"),
            StoredEntry("unbound-class-rhs-key", bound_tuner, "candidate"),
        ],
        kernel_artifacts=[StoredArtifact(0)],
    )

    global_read_bodies = [
        "class Wrapper:\n    candidate = candidate\n",
        "class Wrapper:\n    candidate = lambda x=candidate: x\n",
        "class Wrapper:\n    def f(x: candidate): pass\n    candidate = 1\n",
        "class Wrapper:\n    candidate = 1\n    try:\n        raise ValueError\n    except ValueError as candidate:\n        pass\n    copied = candidate\n",
        "class Wrapper:\n    candidate = 1\n    match 0:\n        case _:\n            del candidate\n    copied = candidate\n",
        "class Wrapper:\n    candidate = 1\n    for _ in (1, 2):\n        x = candidate\n        del candidate\n",
        "class Wrapper:\n    candidate = 1\n    del (candidate,)\n    copied = candidate\n",
        "class Wrapper:\n    candidate = 1\n    del [candidate]\n    copied = candidate\n",
        "class Wrapper:\n    candidate = 1\n    values = [candidate for _ in (1,)]\n",
        "class Wrapper:\n    candidate = 0\n    slots = {0: None}\n    del candidate, slots[candidate]\n",
        "def helper(candidate):\n    class Wrapper:\n        candidate = candidate\n    return Wrapper\n",
        "def helper():\n    candidate = 0\n    class Wrapper:\n        copied = candidate\n        candidate = 1\n    return Wrapper.copied\n",
        "def helper(candidate):\n    class Wrapper:\n        candidate += 1\n    return Wrapper\n",
        "class Wrapper:\n    try:\n        candidate = 1\n    finally:\n        copied = candidate\n",
        "class Wrapper:\n    candidate = 1\n    try:\n        raise ExceptionGroup('g', [ValueError(), TypeError()])\n    except* ValueError:\n        del candidate\n    except* TypeError:\n        copied = candidate\n",
    ]
    for body in global_read_bodies:
        with pytest.raises(ValueError, match=r"compiled forward has unbound static Inductor kernels: candidate"):
            _filter_static_autotuners(bundle, header + body)

    # Enclosing-function closure free variables inside a class body are provably non-global via symtable.
    closure_body = "def helper(candidate):\n    class Wrapper:\n        copied = candidate\n    return Wrapper.copied\n"
    retained = _filter_static_autotuners(bundle, header + closure_body)
    assert len(retained) == 1
    assert retained[0].kernel_name == "triton_red_fused_0"

    # Non-closure loads inside class bodies fail closed conservatively without modeling class-body CFG.
    conservative_class_bodies = [
        "class Wrapper:\n    candidate = 1\n    copied = candidate\n",
        "class Wrapper:\n    values = [candidate for candidate in (1,)]\n",
    ]
    for body in conservative_class_bodies:
        with pytest.raises(ValueError, match=r"compiled forward has unbound static Inductor kernels: candidate"):
            _filter_static_autotuners(bundle, header + body)


def test_filter_handles_class_body_name_mangling(monkeypatch):
    from torch._inductor.async_compile import CompiledTritonKernels
    from ignition.preparation.device_binding import _filter_static_autotuners

    tuner, _ = restored_reduction(monkeypatch)
    bound_tuner = _stored_tuner(tuner)
    kernel_source = "device = DeviceProperties(index=0)\n"
    header = (
        "torch.cuda.set_device(0)\n"
        "triton_red_fused_0 = async_compile.triton('triton_red_fused_0', " + repr(kernel_source) + ")\n"
    )
    orig_key = CompiledTritonKernels.key(kernel_source)
    bundle = StoredBundle(
        static_autotuners=[
            StoredEntry(orig_key, bound_tuner, "triton_red_fused_0"),
            StoredEntry("unbound-mangled-key", bound_tuner, "_Wrapper__candidate"),
        ],
        kernel_artifacts=[StoredArtifact(0)],
    )

    mangled_global_read = "class Wrapper:\n    __candidate = __candidate\n"
    with pytest.raises(ValueError, match=r"compiled forward has unbound static Inductor kernels: _Wrapper__candidate"):
        _filter_static_autotuners(bundle, header + mangled_global_read)

    mangled_closure_read = (
        "def helper(_Wrapper__candidate):\n"
        "    class Wrapper:\n"
        "        x = __candidate\n"
        "    return Wrapper.x\n"
    )
    retained = _filter_static_autotuners(bundle, header + mangled_closure_read)
    assert len(retained) == 1
    assert retained[0].kernel_name == "triton_red_fused_0"


def test_relocate_inductor_stages_per_entry_replacements_before_mutating_graph_or_tuners(monkeypatch):
    from torch.utils._ordered_set import OrderedSet
    from torch._inductor.async_compile import CompiledTritonKernels

    class FailingDeviceProps:
        index = 0

        def _replace(self, **kwargs):
            raise RuntimeError("boom replacing device_props")

    tuner_a, _ = restored_reduction(monkeypatch)
    first_tuner = _stored_tuner(tuner_a)
    first_meta = dict(first_tuner.inductor_meta)

    tuner_b, _ = restored_reduction(monkeypatch)
    second_tuner = _stored_tuner(tuner_b)
    second_tuner.device_props = FailingDeviceProps()
    second_meta = dict(second_tuner.inductor_meta)

    src_a = "device = DeviceProperties(index=0)\n# a\n"
    src_b = "device = DeviceProperties(index=0)\n# b\n"
    orig_source = (
        "torch.cuda.set_device(0)\n"
        "kernel_a = async_compile.triton('kernel_a', " + repr(src_a) + ")\n"
        "kernel_b = async_compile.triton('kernel_b', " + repr(src_b) + ")\n"
    )
    orig_bundle = StoredBundle(
        static_autotuners=[
            StoredEntry(CompiledTritonKernels.key(src_a), first_tuner, "kernel_a"),
            StoredEntry(CompiledTritonKernels.key(src_b), second_tuner, "kernel_b"),
        ],
        kernel_artifacts=[StoredArtifact(0)],
    )
    graph = _stored_graph(orig_source, orig_bundle)
    orig_cache_key = graph.cache_key

    with bind_device("cuda:1", freeze_tuning=True):
        with pytest.raises(RuntimeError, match="boom replacing device_props"):
            relocate_inductor(_entry(graph), torch.device("cuda", 0), freeze_tuning=True)

    assert graph.source_code == orig_source
    assert graph.cache_key == orig_cache_key
    assert graph.device_idxs == OrderedSet((0,))
    assert graph._triton_bundle is orig_bundle
    assert first_tuner.device_props.index == 0
    assert first_tuner.triton_meta["device"] == 0
    assert first_tuner.compile_results[0].compile_meta["device"] == 0
    assert first_tuner.inductor_meta == first_meta
    assert second_tuner.triton_meta["device"] == 0
    assert second_tuner.compile_results[0].compile_meta["device"] == 0
    assert second_tuner.inductor_meta == second_meta
