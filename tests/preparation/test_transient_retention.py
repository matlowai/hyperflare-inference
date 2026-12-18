# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Physical backing retention spans compiled preparation and excludes capture."""
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest

from ignition.preparation.core_storage import CoreStorage
from ignition.preparation import capture


@pytest.mark.parametrize('fail', [False, True])
def test_retention_scope_completion_and_exception(fail):
    events = []
    def operation(name):
        events.append(name)
        return 0
    storage = CoreStorage.__new__(CoreStorage)
    storage._retention_scope = False
    storage._retention_pool = None
    storage.library = SimpleNamespace(
        flare_core_retention_begin=lambda: operation('begin'),
        flare_core_retention_finish=lambda: operation('finish'),
        flare_core_retention_abort=lambda: operation('abort'),
        flare_core_error=lambda: None)
    try:
        with storage.retain_transient_backing():
            assert storage._retention_scope
            with pytest.raises(RuntimeError, match='nested'):
                with storage.retain_transient_backing():
                    pass
            events.append('body')
            if fail:
                raise ValueError('preparation failed')
    except ValueError:
        assert fail
    assert not storage._retention_scope
    assert events == ['begin', 'body', 'abort' if fail else 'finish']


def test_retention_scope_preserves_sync_error_and_live_pool(monkeypatch):
    import torch

    events = []
    sync_error = RuntimeError('device synchronization failed')
    pool = object()
    storage = CoreStorage.__new__(CoreStorage)
    storage._retention_scope = False
    storage._retention_pool = pool
    storage.device = 0
    storage.library = SimpleNamespace(
        flare_core_retention_begin=lambda: events.append('begin') or 0,
        flare_core_retention_finish=lambda: events.append('finish') or 0,
        flare_core_retention_abort=lambda: events.append('abort'),
        flare_core_error=lambda: None)

    def synchronize(device):
        events.append('sync')
        raise sync_error

    monkeypatch.setattr(torch.cuda, 'synchronize', synchronize)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: events.append('empty_cache'))
    with pytest.raises(RuntimeError, match='device synchronization failed') as raised:
        with storage.retain_transient_backing():
            pass

    assert raised.value is sync_error
    assert storage._retention_pool is pool
    assert not storage._retention_scope
    assert events == ['begin', 'sync', 'sync', 'abort']
    assert any('transient pool synchronization failed' in note for note in raised.value.__notes__)


def test_retention_scope_preserves_body_error_when_pool_cleanup_fails(monkeypatch):
    import torch

    events = []
    body_error = ValueError('preparation failed')
    cleanup_error = RuntimeError('pool cache cleanup failed')
    storage = CoreStorage.__new__(CoreStorage)
    storage._retention_scope = False
    storage._retention_pool = object()
    storage.device = 0
    storage.library = SimpleNamespace(
        flare_core_retention_begin=lambda: events.append('begin') or 0,
        flare_core_retention_finish=lambda: events.append('finish') or 0,
        flare_core_retention_abort=lambda: events.append('abort'),
        flare_core_error=lambda: None)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda device: events.append('sync'))

    def empty_cache():
        events.append('empty_cache')
        raise cleanup_error

    monkeypatch.setattr(torch.cuda, 'empty_cache', empty_cache)
    with pytest.raises(ValueError, match='preparation failed') as raised:
        with storage.retain_transient_backing():
            raise body_error

    assert raised.value is body_error
    assert storage._retention_pool is None
    assert not storage._retention_scope
    assert events == ['begin', 'sync', 'empty_cache', 'abort']
    assert any('transient pool cleanup failed' in note for note in raised.value.__notes__)


def test_capture_drains_after_prepare_and_sync_before_capture(monkeypatch):
    events = []
    @contextmanager
    def retention():
        events.append('begin')
        yield
        events.append('finish')
    def forward():
        events.append('run')
    forward.prepare_capture = lambda: events.append('prepare_capture') or 0
    forward.capture_allocation_sizes = ()
    forward.retire_after_capture = lambda: None
    class Cache:
        def __init__(self, **kwargs):
            pass
        def prepare_many(self, functions, signatures, **kwargs):
            events.append('prepare_many')
            return functions
    stream = SimpleNamespace(wait_stream=lambda value: None,
                             synchronize=lambda: events.append('sync'))
    monkeypatch.setattr(capture, 'ForwardCache', Cache)
    monkeypatch.setattr(capture.torch.cuda, 'current_stream', lambda device: stream)
    monkeypatch.setattr(capture, "_warmup_stream", lambda device: stream)
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda stream, device: None)

    monkeypatch.setattr(capture.torch.cuda, 'stream', lambda stream: nullcontext())
    monkeypatch.setattr(capture.torch.cuda, 'synchronize', lambda device: None)
    monkeypatch.setattr(capture.torch.cuda, 'CUDAGraph', lambda: 'graph')
    monkeypatch.setattr(capture.torch.cuda, 'graph', lambda *args, **kwargs: nullcontext())
    capture.capture_forwards({'speculative': forward},
        {'speculative': SimpleNamespace(kind='speculative')},
        session=SimpleNamespace(namespace=SimpleNamespace(to_dict=lambda: {}), capture=nullcontext),
        device='cuda:0', stream=stream, pool=None,
        warmup_storage=SimpleNamespace(transient=nullcontext, retain_transient_backing=retention))
    assert events[:5] == ['begin', 'prepare_many', 'sync', 'finish', 'prepare_capture']


def test_uncompiled_warmup_retains_transient_backing_before_capture(monkeypatch):
    events = []

    @contextmanager
    def retention():
        events.append('retain_begin')
        yield
        events.append('retain_finish')

    def forward(label):
        def _run():
            events.append(f'run:{label}')
        return _run

    stream = SimpleNamespace(wait_stream=lambda value: None,
                             synchronize=lambda: events.append('sync'))
    monkeypatch.setattr(capture.torch.cuda, 'current_stream', lambda device: stream)
    monkeypatch.setattr(capture, '_warmup_stream', lambda device: stream)
    monkeypatch.setattr(capture, '_seed_warmup_workspaces', lambda stream, device: None)
    monkeypatch.setattr(capture, '_seed_auxiliary_workspaces', lambda *args, **kwargs: None)
    monkeypatch.setattr(capture, '_track_capture_min_compute_sms', lambda: nullcontext({}))
    monkeypatch.setattr(capture.torch.cuda, 'stream', lambda stream: nullcontext())
    monkeypatch.setattr(capture.torch.cuda, 'synchronize', lambda device: None)
    monkeypatch.setattr(capture.torch.cuda, 'CUDAGraph', lambda: 'graph')

    @contextmanager
    def record_graph(*args, **kwargs):
        events.append('capture_begin')
        yield
        events.append('capture_end')

    monkeypatch.setattr(capture.torch.cuda, 'graph', record_graph)
    capture.capture_forwards(
        {'decode1': forward('decode1'), 'spec1x6': forward('spec1x6')},
        {'decode1': SimpleNamespace(kind='decode'), 'spec1x6': SimpleNamespace(kind='speculative')},
        session=SimpleNamespace(capture=nullcontext),
        device='cuda:0', stream=stream, pool=None,
        warmup_storage=SimpleNamespace(transient=nullcontext, retain_transient_backing=retention),
        compile_decoder=False,
    )
    # Retention spans all uncompiled warmups and finishes before the first graph capture.
    assert events.index('retain_begin') < events.index('run:decode1') < events.index('run:spec1x6')
    assert events.index('run:spec1x6') < events.index('retain_finish') < events.index('capture_begin')


def _make_stub_storage():
    from ignition.preparation.tensor_metadata import NumericStorage

    storage = CoreStorage.__new__(CoreStorage)
    storage.device, storage.rank, storage.world = 0, 0, 1
    storage._scope, storage.numeric_storage = nullcontext(), NumericStorage()
    storage._persistent_arena = None
    storage._persistent_closed = False
    storage._persistent_model_owned = False
    storage.library = SimpleNamespace(flare_core_error=lambda: None)
    storage.cuda = SimpleNamespace(call=lambda *args: None)
    return storage


def test_core_storage_binds_b12x_device_constant_allocator_and_clears_on_close(monkeypatch):
    import torch
    device_constants = pytest.importorskip('b12x._lib.device_constants')
    from b12x._lib.dense_gemm import buffers as dense_buffers
    from ignition.preparation import persistent

    allocations = []
    storage = _make_stub_storage()

    def fake_persistent_empty(shape, dtype, device):
        allocations.append((tuple(shape), dtype, torch.device(device)))
        return torch.empty(shape, dtype=dtype, device='cpu')

    monkeypatch.setattr(persistent, 'persistent_empty', fake_persistent_empty)

    with storage:
        alpha = dense_buffers._cached_alpha_one('cpu')
        assert dense_buffers.alpha_one_resident('cpu') is alpha
        assert float(alpha.item()) == 1.0
        assert len(allocations) == 1
        assert device_constants.active_scope() is storage._device_constant_scope

    # Exiting CoreStorage restores the outer scope without leaking entries.
    assert device_constants.active_scope() is not storage._device_constant_scope
    assert dense_buffers.alpha_one_resident('cpu') is not alpha

    # Re-entering the same storage reuses its constant scope until close().
    with storage:
        assert dense_buffers._cached_alpha_one('cpu') is alpha
        assert len(allocations) == 1

    storage.close()
    assert len(storage._device_constant_scope) == 0


def test_core_storage_device_constant_scope_import_error_fallback_and_enter_unwind(monkeypatch):
    import sys
    from ignition.preparation.persistent import active_core_storage

    monkeypatch.setitem(sys.modules, 'b12x._lib.device_constants', None)
    storage = _make_stub_storage()
    with storage:
        assert active_core_storage() is storage
        assert getattr(storage, '_device_constant_scope', None) is None
    assert active_core_storage() is None
    storage.close()
    assert storage._persistent_closed

    # A failure entering the constant scope unwinds prior contexts and _ACTIVE_STORAGE.
    events = []

    class TrackingScope:
        def __enter__(self):
            events.append('scope_enter')
            return self

        def __exit__(self, *exc):
            events.append('scope_exit')

    failing = _make_stub_storage()
    failing._scope = TrackingScope()
    monkeypatch.setattr(
        failing, '_device_constant_allocator_cm',
        lambda: (_ for _ in ()).throw(RuntimeError('constant hook failed')),
    )
    with pytest.raises(RuntimeError, match='constant hook failed'):
        with failing:
            pass
    assert events == ['scope_enter', 'scope_exit']
    assert active_core_storage() is None


def test_transient_exit_asserts_no_pinned_allocations(monkeypatch):
    import torch

    active_snapshot = [
        {'device': 0, 'segment_pool_id': (0, 77),
         'blocks': [{'address': 0x1000, 'requested_size': 256, 'state': 'active_allocated'}]}
    ]
    inactive_snapshot = [
        {'device': 0, 'segment_pool_id': (0, 77),
         'blocks': [{'address': 0x1000, 'requested_size': 0, 'state': 'inactive'}]}
    ]
    cleaned = []

    class FakePool:
        def __init__(self, _allocator):
            self.id = (0, 77)

    storage = CoreStorage.__new__(CoreStorage)
    storage.device = 0
    storage._retention_scope = False
    storage._retention_pool = None
    storage._allocator = SimpleNamespace(allocator=lambda: object())
    storage._preparation_pools = set()
    storage.seal_low_window = lambda: cleaned.append('seal')

    monkeypatch.setattr(torch.cuda, 'MemPool', FakePool)
    monkeypatch.setattr(torch.cuda, 'use_mem_pool', lambda pool, device=None: nullcontext())
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda device: cleaned.append('sync'))
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: cleaned.append('empty_cache'))
    monkeypatch.setattr(
        torch.cuda, 'memory_snapshot', lambda pool_id=None, include_traces=False: active_snapshot
    )

    # Pinned active block raises on normal exit while still releasing the pool.
    with pytest.raises(RuntimeError, match='pinned allocation'):
        with storage.transient():
            pass
    assert cleaned == ['sync', 'sync', 'empty_cache', 'seal']

    # Exceptions inside the body are preserved without being masked.
    cleaned.clear()
    with pytest.raises(ValueError, match='inner failure'):
        with storage.transient():
            raise ValueError('inner failure')
    assert cleaned == ['sync', 'empty_cache', 'seal']

    # Retired-pool tuning fixtures opt in via allow_pinned=True outside retention.
    cleaned.clear()
    with storage.transient(allow_pinned=True):
        pass
    assert cleaned == ['sync', 'empty_cache', 'seal']

    # Inside retain_transient_backing(), allow_pinned=True is rejected.
    storage._retention_scope = True
    with pytest.raises(ValueError, match='retain_transient_backing'):
        with storage.transient(allow_pinned=True):
            pass

    # Inactive blocks pass cleanly.
    storage._retention_scope = False
    monkeypatch.setattr(
        torch.cuda, 'memory_snapshot', lambda pool_id=None, include_traces=False: inactive_snapshot
    )
    cleaned.clear()
    with storage.transient():
        pass
    assert cleaned == ['sync', 'empty_cache', 'seal']


def test_retained_storage_uses_distinct_reentrant_preparation_pool(monkeypatch):
    import torch
    from contextlib import contextmanager
    from types import SimpleNamespace

    from ignition.preparation.core_storage import CoreStorage

    created = []
    entered = []

    class FakePool:
        def __init__(self, allocator):
            self.id = (0, 500 + len(created))
            created.append(self)

    @contextmanager
    def fake_use_mem_pool(pool, *, device=None):
        entered.append((pool.id, device))
        yield

    monkeypatch.setattr(torch.cuda, 'MemPool', FakePool)
    monkeypatch.setattr(torch.cuda, 'use_mem_pool', fake_use_mem_pool)

    storage = CoreStorage.__new__(CoreStorage)
    storage.device = 0
    storage._allocator = SimpleNamespace(allocator=lambda: 'alloc')
    storage.pool = SimpleNamespace(id=(0, 1))
    storage._preparation_pools = {storage.pool.id}
    storage._retained_pool = None
    storage._retained_storage_depth = 0

    with storage.retained_storage():
        with storage.retained_storage():
            assert storage._retained_storage_depth == 1
    assert len(created) == 1
    assert storage._retained_pool.id != storage.pool.id
    assert storage._retained_pool.id in storage._preparation_pools
    assert entered == [(storage._retained_pool.id, 0)]
    assert storage._retained_storage_depth == 0


@pytest.mark.parametrize(
    ("candidate_bytes", "selected_bytes", "retention_scope"),
    [
        (1024, 256, False),
        (512, 512, False),
        (512, 512, True),
    ],
)
def test_recorded_session_tune_under_strict_transient_rehomes_scratch_and_finalizers(
    monkeypatch, candidate_bytes, selected_bytes, retention_scope
):
    import gc
    import threading
    import weakref
    from contextlib import contextmanager
    from types import SimpleNamespace

    import torch
    from b12x.preparation.types import MemoryRequirements
    from b12x._lib.scratch import ScratchBufferSpec

    from ignition.preparation import persistent as persistent_mod
    from ignition.preparation import tuning as tuning_mod
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    created = []
    pool_stack = []
    pool_allocations = {}
    real_empty = torch.empty

    class FakePool:
        def __init__(self, allocator):
            self.id = (0, 600 + len(created))
            created.append(self)
            pool_allocations[self.id] = []

    @contextmanager
    def fake_use_mem_pool(pool, *, device=None):
        pool_stack.append(pool.id)
        try:
            yield
        finally:
            pool_stack.pop()

    def tracked_empty(*size, **kwargs):
        tensor = real_empty(*size, **kwargs)
        if pool_stack and tensor.nbytes > 0:
            pool_allocations.setdefault(pool_stack[-1], []).append(
                (weakref.ref(tensor), tensor.data_ptr(), tensor.nbytes)
            )
        return tensor

    def fake_memory_snapshot(*args, **kwargs):
        segments = []
        for pool_id, entries in pool_allocations.items():
            blocks = []
            for ref, addr, nbytes in entries:
                state = "active_allocated" if ref() is not None else "inactive"
                blocks.append({"address": addr, "requested_size": nbytes, "size": nbytes, "state": state})
            segments.append({"device": 0, "segment_pool_id": pool_id, "blocks": blocks})
        return segments

    monkeypatch.setattr(torch.cuda, "MemPool", FakePool)
    monkeypatch.setattr(torch.cuda, "use_mem_pool", fake_use_mem_pool)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "device", lambda device=None: contextmanager(lambda: (yield))())
    monkeypatch.setattr(torch.accelerator.memory, "empty_host_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_snapshot", fake_memory_snapshot)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device=None: SimpleNamespace(is_integrated=False),
    )
    monkeypatch.setattr(torch, "empty", tracked_empty)
    monkeypatch.setattr(tuning_mod, "release_unused", lambda: None)
    monkeypatch.setattr(tuning_mod, "tuning_limits", lambda *args, **kwargs: (0, 0))
    monkeypatch.setattr(tuning_mod, "cpu_workers", lambda *args, **kwargs: 0)

    storage = CoreStorage.__new__(CoreStorage)
    storage.device = 0
    storage._allocator = SimpleNamespace(allocator=lambda: "alloc")
    storage._transient_allocator = SimpleNamespace(allocator=lambda: "transient_alloc")
    storage.pool = SimpleNamespace(id=(0, 1))
    storage._preparation_pools = {storage.pool.id}
    storage._retention_scope = retention_scope
    storage._retention_pool = None
    storage._retained_pool = None
    storage._retained_storage_depth = 0
    storage.seal_low_window = lambda: None

    arena = ScratchArena("cpu")
    owner = SimpleNamespace()
    arena.register_finalizer(lambda: setattr(owner, "scratch_view", arena.views(((64,), torch.uint8))[0]))

    def make_spec(nbytes):
        return ScratchBufferSpec(name="workspace", shape=(nbytes,), dtype=torch.uint8, device=torch.device("cpu"))

    contract = SimpleNamespace(
        component_id="demo.tuned",
        query_schema_version=1,
        config_schema_version=1,
        semantic_version=1,
        candidate_contract_version=1,
        source_fingerprint="fp",
        encode_query=lambda query: {"q": query},
        config_payload=lambda config: SimpleNamespace(to_dict=lambda: {"cfg": config}),
    )
    selection = SimpleNamespace(source="measured", config="best")
    plan = SimpleNamespace(
        component_id="demo.tuned",
        contract=contract,
        query="q",
        invocation=(),
        override=None,
        _device="cpu",
        selection=selection,
        memory_requirements=lambda: MemoryRequirements(scratch=(make_spec(selected_bytes),)),
    )
    request = SimpleNamespace(name="op", plan=plan, dependencies=())

    session = RecordedPreparationSession.__new__(RecordedPreparationSession)
    session._thread = threading.get_ident()
    session.state = "OPEN"
    session._tune_status = "collecting"
    session._recorded_requests = {"op": request}
    session._scratch_arena = arena
    session._coordinator = None
    session._replica_coordinator = None
    session.tuning_replica = None
    session.device = SimpleNamespace(ordinal=0)
    session.headroom_bytes = 0
    session.autotune = False
    session.autotune_effort = "off"
    session.native_dense_activations = False
    session.requested_compile_workers = None
    session.compile_workers = 0
    session.race_budget = 0
    session._workload_schema = "test"
    session.namespace = SimpleNamespace(to_dict=lambda: {})
    session._benchmark_resources = {}
    session._search_limits = {}
    session._finalizers = [lambda: setattr(owner, "retained_tensor", torch.empty(128, dtype=torch.uint8))]
    session.is_cancelled = lambda: False
    session.candidate_memory_envelope = lambda group: MemoryRequirements(scratch=(make_spec(candidate_bytes),))
    session.configure_compile_workers = lambda workers: None
    session._jobs = lambda requests: ()
    session._tuning_clocks = lambda: contextmanager(lambda: (yield))()
    session._restore_benchmark_resources = lambda: None
    session.synchronize = lambda: None

    token = persistent_mod._ACTIVE_STORAGE.set(storage)
    try:
        with storage.transient():
            transient_pool_id = pool_stack[-1]
            session.tune()
            # Drop any local references before strict transient() exit verification.
            gc.collect()
    finally:
        persistent_mod._ACTIVE_STORAGE.reset(token)

    if retention_scope:
        storage._assert_no_pinned_transient_allocations(storage._retention_pool)

    retained_pool_id = storage._retained_pool.id
    assert retained_pool_id != transient_pool_id
    retained_ptrs = {
        addr for ref, addr, _ in pool_allocations[retained_pool_id] if ref() is not None
    }
    assert arena.nbytes == selected_bytes
    assert arena.tensor.data_ptr() in retained_ptrs
    assert owner.scratch_view.untyped_storage().data_ptr() == arena.tensor.data_ptr()
    assert owner.retained_tensor.data_ptr() in retained_ptrs


def test_record_export_graph_retains_retained_pool():
    from types import SimpleNamespace
    from ignition.preparation import runtime_core

    pool = SimpleNamespace(id=(0, 1))
    graph_pool = SimpleNamespace(id=(0, 2))
    ws_pool = SimpleNamespace(id=(0, 3))
    retained_pool = SimpleNamespace(id=(0, 4))
    storage = SimpleNamespace(
        pool=pool,
        graph_pool=graph_pool,
        _cublas_workspace_pool=ws_pool,
        _retained_pool=retained_pool,
    )

    retained = []

    class FakeGraph:
        def pools(self):
            return [retained_pool.id, graph_pool.id]

        def retain_object(self, obj, *, synchronize_before_release=False):
            retained.append((obj, synchronize_before_release))

        def instantiate(self):
            pass

    runtime_core.record_export_graph(FakeGraph(), storage, owners=("owner-a",), instantiation_flags=None)
    assert retained == [(((pool, graph_pool, ws_pool, retained_pool), ("owner-a",)), True)]
