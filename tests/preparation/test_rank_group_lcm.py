# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Real spawned-worker propagation of ExportOptions and LCM shard context across ranks and replicas."""

from __future__ import annotations

from contextlib import nullcontext
import json
import multiprocessing
from pathlib import Path
import sys
from types import MappingProxyType, SimpleNamespace

import pytest

from helios.tests.signing import publisher
from ignition.declaration import Checkpoint, RankCosts, Recipe, SamplingDefaults
from ignition.parameters import RecipeParameters
from ignition.planning import Gpu, Plan
from ignition.preparation import core_snapshot, model_core, rank_group, runtime_core, tuning_replicas
from tests.preparation.payload_fixture import manifest, rank_source


def _snapshot_options() -> dict:
    opts = core_snapshot._OPTIONS.get()
    return {
        "current_lcm_shards": core_snapshot.current_lcm_shards(),
        "options": None
        if opts is None
        else {
            "cache": None if opts.cache is None else str(opts.cache),
            "no_weights": opts.no_weights,
            "reuse_weights": opts.reuse_weights,
            "kernel_cache": None if opts.kernel_cache is None else str(opts.kernel_cache),
            "remote_cache": opts.remote_cache,
            "lcm_atom_dir": None if opts.lcm_atom_dir is None else str(opts.lcm_atom_dir),
            "lcm_shards": opts.lcm_shards,
        },
        "cache_options": runtime_core._cache_options(opts),
    }


def _dummy_recipe() -> Recipe:
    return Recipe(
        name="lcm-rank-group-test",
        served_model_name="lcm-rank-group-test",
        checkpoints=(
            Checkpoint(
                alias="lcm-test",
                repository="example/lcm-test",
                revision="ab12cd34" + "0" * 32,
                architecture="LcmTestForCausalLM",
                stored_bytes=1 << 30,
                device_bytes=1 << 30,
            ),
        ),
        context=8192,
        page_tokens=64,
        parameters=RecipeParameters(max_concurrency=1, max_concurrency_limit=4, prefill_chunk=4096),
        ranks=MappingProxyType({1: RankCosts(1 << 20, 1 << 16, 1 << 28)}),
        plain_ranks=MappingProxyType({}),
        prepare=lambda *args, **kwargs: None,
        usage=lambda prepared: (),
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1),
    )


def _export_recording_options(model, images, storage, path, **kwargs):
    rank = getattr(model, "rank", 0)
    record_dir = Path(model.record_dir)
    (record_dir / f"export-rank-{rank}.json").write_text(json.dumps(_snapshot_options()))
    source = rank_source(path.parent / path.stem, data=f"rank-{rank}-weights".encode())
    path.write_bytes(source.read_bytes())
    return SimpleNamespace(memory_inventory={"rank": rank})


def _cpu_peer_entry(*args):
    import torch
    from ignition.preparation import core_storage, module_images

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.cuda, "set_device", lambda _: None)
        patch.setattr(module_images, "ModuleImages", nullcontext)
        patch.setattr(core_storage, "CoreStorage", lambda **kwargs: nullcontext())
        patch.setattr(runtime_core, "export_model", _export_recording_options)
        rank_group._peer(*args)


def _prepare_recording_options(directory, config, *, rank, core_storage, **kwargs):
    recipe = _dummy_recipe()
    gpu = Gpu(rank, "Test GPU", f"GPU-{rank:04d}", 16 << 30, 15 << 30, (12, 0))
    plan = Plan(
        recipe=recipe,
        checkpoint=recipe.checkpoints[0],
        gpus=(gpu,),
        parameters=recipe.parameters,
        cache_target=8192,
        cache_states=8,
        pages=128,
        weights_bytes=1 << 30,
        graph_bytes=1 << 28,
    )
    record = _snapshot_options()
    record["plan_context_lcm_shards"] = plan.parameter_context.lcm_shards
    (Path(directory) / f"prep-rank-{rank}.json").write_text(json.dumps(record))

    core_storage.world = len(config.devices)
    core_storage.peer_storage = SimpleNamespace(owned={}, reset=lambda: None)
    core_storage.host_regions = []
    return SimpleNamespace(
        rank=rank,
        record_dir=str(directory),
        manifest=lambda: {},
        memory_report={"rank": rank},
        close=lambda: None,
    )


def _coordinator_run(directory: Path, cache_dir: Path | None, remote_cache: bool, output_name: str):
    from ignition.preparation import module_images

    kernel_cache = directory / "kernels"
    atom_dir = directory / "atoms"
    config = SimpleNamespace(devices=(0, 1))
    root = SimpleNamespace()
    with (
        pytest.MonkeyPatch.context() as patch,
        core_snapshot.export_options(
            cache_dir,
            kernel_cache=kernel_cache,
            remote_cache=remote_cache,
            lcm_atom_dir=atom_dir,
            lcm_shards=4,
        ),
    ):
        patch.setattr(rank_group, "_peer", _cpu_peer_entry)
        patch.setattr(module_images.ModuleImages, "current", staticmethod(lambda: True))
        patch.setattr(model_core, "export_model", _export_recording_options)
        patch.setattr(model_core, "print_inventory", lambda *args, **kwargs: None)
        with rank_group.prepare_group(directory, config, _prepare_recording_options, core_storage=root) as group:
            model_core.export_core(
                group,
                None,
                root,
                directory / output_name,
                options={},
                publisher=publisher(),
            )
    assert not multiprocessing.active_children()


@pytest.mark.skipif(sys.platform != "linux", reason="local rank supervision requires Linux pidfds")
def test_prepare_group_propagates_export_options_and_lcm_shards_to_spawned_peers(tmp_path):
    pytest.importorskip("flare_heliopause")
    cache_dir = tmp_path / "core-cache"
    process = multiprocessing.get_context("spawn").Process(
        target=_coordinator_run,
        args=(tmp_path, cache_dir, True, "core-cached"),
    )
    process.start()
    try:
        process.join(timeout=60)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.kill()
        process.join()

    expected_opts = {
        "cache": str(cache_dir),
        "no_weights": False,
        "reuse_weights": None,
        "kernel_cache": str(tmp_path / "kernels"),
        "remote_cache": True,
        "lcm_atom_dir": str(tmp_path / "atoms"),
        "lcm_shards": 4,
    }
    for rank in (0, 1):
        prep = json.loads((tmp_path / f"prep-rank-{rank}.json").read_text())
        assert prep["current_lcm_shards"] == 4
        assert prep["plan_context_lcm_shards"] == 4
        assert prep["options"] == expected_opts

        exp = json.loads((tmp_path / f"export-rank-{rank}.json").read_text())
        assert exp["current_lcm_shards"] == 4
        assert exp["options"] == expected_opts
        assert exp["cache_options"]["cache"] == str(cache_dir)
        assert exp["cache_options"]["remote_cache"] is True
        assert exp["cache_options"]["lcm_atom_dir"] == str(tmp_path / "atoms")
        assert exp["cache_options"]["lcm_shards"] == 4

    assert len(manifest(tmp_path / "core-cached").ranks) == 2


@pytest.mark.skipif(sys.platform != "linux", reason="local rank supervision requires Linux pidfds")
def test_prepare_group_child_export_with_cache_none_publishes_directly_without_cache_writes(tmp_path):
    pytest.importorskip("flare_heliopause")
    process = multiprocessing.get_context("spawn").Process(
        target=_coordinator_run,
        args=(tmp_path, None, False, "child-core"),
    )
    process.start()
    try:
        process.join(timeout=60)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.kill()
        process.join()

    expected_opts = {
        "cache": None,
        "no_weights": False,
        "reuse_weights": None,
        "kernel_cache": str(tmp_path / "kernels"),
        "remote_cache": False,
        "lcm_atom_dir": str(tmp_path / "atoms"),
        "lcm_shards": 4,
    }
    for rank in (0, 1):
        prep = json.loads((tmp_path / f"prep-rank-{rank}.json").read_text())
        assert prep["current_lcm_shards"] == 4
        assert prep["plan_context_lcm_shards"] == 4
        assert prep["options"] == expected_opts

        exp = json.loads((tmp_path / f"export-rank-{rank}.json").read_text())
        assert exp["current_lcm_shards"] == 4
        assert exp["options"] == expected_opts
        assert exp["cache_options"]["cache"] is None
        assert exp["cache_options"]["lcm_atom_dir"] == str(tmp_path / "atoms")
        assert exp["cache_options"]["lcm_shards"] == 4

    assert (tmp_path / "child-core" / "model.safetensors").is_file()
    assert len(manifest(tmp_path / "child-core").ranks) == 2


def _record_replica_lcm_options(snapshot, plan, **options):
    record = _snapshot_options()
    record["plan_context_lcm_shards"] = plan.parameter_context.lcm_shards
    (Path(snapshot) / f"replica-{plan.tuning_replica.index}.json").write_text(json.dumps(record))
    if plan.tuning_replica.index > 0:
        raise tuning_replicas.TuningComplete()
    return SimpleNamespace(close=lambda: None)


_REPLICA_LCM_RECIPE = Recipe(
    name="replica-lcm-options-test",
    served_model_name="replica-lcm-options-test",
    checkpoints=(
        Checkpoint(
            alias="replica-lcm-test",
            repository="example/replica-lcm-test",
            revision="ab12cd34" + "0" * 32,
            architecture="ReplicaLcmTestForCausalLM",
            stored_bytes=1 << 30,
            device_bytes=1 << 30,
        ),
    ),
    context=8192,
    page_tokens=64,
    parameters=RecipeParameters(max_concurrency=1, max_concurrency_limit=4, prefill_chunk=4096),
    ranks=MappingProxyType({1: RankCosts(1 << 20, 1 << 16, 1 << 28)}),
    plain_ranks=MappingProxyType({}),
    prepare=_record_replica_lcm_options,
    usage=lambda prepared: (),
    sampling_defaults=SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1),
)


def _cpu_replica_entry(*args):
    import torch
    from ignition.preparation import core_storage

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.cuda, "set_device", lambda _: None)
        patch.setattr(torch.cuda, "synchronize", lambda: None)
        patch.setattr(core_storage, "CoreStorage", lambda **kwargs: nullcontext())
        tuning_replicas._replica(*args)


@pytest.mark.skipif(sys.platform != "linux", reason="tuning replica supervision requires Linux pidfds")
def test_prepare_recipe_propagates_export_options_to_spawned_tuning_replica(tmp_path, monkeypatch):
    pytest.importorskip("flare_heliopause")
    gpus = (
        Gpu(0, "Test GPU", "GPU-0000", 16 << 30, 15 << 30, (12, 0)),
        Gpu(1, "Test GPU", "GPU-0001", 16 << 30, 15 << 30, (12, 0)),
    )
    monkeypatch.setattr(tuning_replicas, "_replica", _cpu_replica_entry)
    atom_dir = tmp_path / "atoms"
    kernel_cache = tmp_path / "kernels"

    with core_snapshot.export_options(
        None, kernel_cache=kernel_cache, lcm_atom_dir=atom_dir, lcm_shards=4,
    ):
        plan = Plan(
            recipe=_REPLICA_LCM_RECIPE,
            checkpoint=_REPLICA_LCM_RECIPE.checkpoints[0],
            gpus=(gpus[0],),
            parameters=_REPLICA_LCM_RECIPE.parameters,
            cache_target=8192,
            cache_states=8,
            pages=128,
            weights_bytes=1 << 30,
            graph_bytes=1 << 28,
            tuning_gpus=gpus,
        )
        prepared = tuning_replicas.prepare_recipe(_record_replica_lcm_options, tmp_path, plan)
    prepared.close()

    for idx in (0, 1):
        rec = json.loads((tmp_path / f"replica-{idx}.json").read_text())
        assert rec["current_lcm_shards"] == 4
        assert rec["plan_context_lcm_shards"] == 4
        assert rec["options"]["cache"] is None
        assert rec["options"]["kernel_cache"] == str(kernel_cache)
        assert rec["options"]["lcm_atom_dir"] == str(atom_dir)
        assert rec["options"]["lcm_shards"] == 4
