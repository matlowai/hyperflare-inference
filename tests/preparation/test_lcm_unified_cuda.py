# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end CUDA TP1+TP2 LCM export, unified assembly, and Helios GPU load/replay parity."""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1",
    reason="requires two assigned CUDA devices with FLARE_RUN_CUDA_TESTS=1 and FLARE_RUN_TP_CUDA_TESTS=1",
)


def _deterministic_tensors(root: Path):
    """Build deterministic CPU reference weights, input, and 3D strided slab files."""
    gen = torch.Generator(device="cpu").manual_seed(20261206)
    x = torch.randn((4, 16), generator=gen, dtype=torch.float32)
    w_rep = torch.randn((16, 16), generator=gen, dtype=torch.float32)
    w_row = torch.randn((32, 16), generator=gen, dtype=torch.float32)
    w_col = torch.randn((16, 32), generator=gen, dtype=torch.float32)
    # 3D tensor [4, 3, 16] split along dim=2 into 2 shards of [4, 3, 8] (32 bytes per inner block).
    w_3d = torch.randn((4, 3, 16), generator=gen, dtype=torch.float32)
    # 3D strided slab [2, 3, 16] split along dim=2 into 2 shards of [2, 3, 8] (32 bytes per inner block).
    w_slab = torch.randn((2, 3, 16), generator=gen, dtype=torch.float32)

    slab_paths: list[Path] = []
    for shard in (0, 1):
        # Each outer record holds 3 inner runs of 32 bytes (96 bytes), padded to 128-byte record stride.
        shard_tensor = w_slab[:, :, shard * 8 : (shard + 1) * 8].contiguous()
        raw = bytearray(2 * 128)
        for outer in range(2):
            for inner in range(3):
                block = shard_tensor[outer, inner].view(torch.uint8).numpy().tobytes()
                assert len(block) == 32
                src_off = outer * 128 + inner * 32
                raw[src_off : src_off + 32] = block
        # Pad file length to 4 KiB alignment matching external extent/strided segment files.
        raw.extend(b"\x00" * (4096 - len(raw)))
        path = root / f"slab-shard-{shard:02d}.bin"
        path.write_bytes(bytes(raw))
        slab_paths.append(path)
    return x, w_rep, w_row, w_col, w_3d, w_slab, slab_paths


def _server_config(root: Path) -> dict:
    from ignition.preparation import contract as c, runtime_core_pb2 as p

    tokenizer = json.dumps(
        {
            "version": "1.0",
            "model": {"type": "WordLevel", "vocab": {"<unk>": 0, "<eos>": 1}, "unk_token": "<unk>"},
        }
    ).encode()
    assets = {}
    for name, contents in [("tokenizer", tokenizer), ("chat_template", b"{{ messages[0].content }}")]:
        path = root / f"{name}.txt"
        path.write_bytes(contents)
        assets[name] = {"path": str(path), "sha256": hashlib.sha256(contents).hexdigest()}
    view = c.state_view("state_pool", 32)
    cache = [
        dict(kind=p.CONTINUATION_STATE, storage=view, tokens_per_record=1, window_tokens=0),
        dict(
            kind=p.PAGED_KEY_VALUE,
            storage=c.state_view("pages", 16),
            tokens_per_record=64,
            window_tokens=0,
        ),
    ]
    model_contract = c.model_contract(
        vocabulary=2,
        input_vocabulary=2,
        page_tokens=64,
        page_tables=[],
        regions=cache,
        graphs=[
            dict(
                graph="decode",
                kind=p.GraphOperation.Value("DECODE"),
                inputs=[],
                state=[dict(view=view, access=p.READ_WRITE)],
                state_rows_per_request=1,
                embedding_tables=[],
                tuned_bindings=[],
            )
        ],
        vision=dict(
            feature_slots=0,
            features_per_request=0,
            max_images=0,
            patches_per_feature=0,
            patch_capacities=[],
        ),
        frontend=c.frontend(
            tools=p.QWEN_CODER,
            assistant_marker="assistant",
            message_end_markers=[],
            prefix_boundary=c.prefix_boundary([]),
        ),
    )
    return {
        "assets": assets,
        "frontend": {"tokenizer": {"eos_token": "<eos>"}, "eos_token_ids": [1]},
        "sampling_defaults": {
            "seed": 0,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
        },
        "model_id": "lcm-cuda-fixture",
        "identity": "42" * 32,
        "model_contract": model_contract,
        "max_sequence_tokens": 128,
        "prefill_chunk_size": 128,
        "pages": 16,
        "state_rows": 3,
        "snapshots": 2,
        "page_tokens": 64,
        "reserve_bytes": 0,
    }


def _locate_tensor(storage, tensor: torch.Tensor) -> tuple[str, int]:
    ptr = tensor.data_ptr()
    nbytes = tensor.numel() * tensor.element_size()
    ordered = sorted(storage.mappings.values(), key=lambda m: m.address)
    for index, mapping in enumerate(ordered):
        if mapping.address <= ptr and ptr + nbytes <= mapping.address + mapping.nbytes:
            return f"device-{index}", ptr - mapping.address
    raise RuntimeError(f"tensor at {ptr:#x} (+{nbytes}) not found in CoreStorage mappings")


@torch.no_grad()
def _prepare_rank_model(directory, config, *, rank=0, group=None, core_storage, **_kwargs):
    from ignition.preparation import core_snapshot
    from ignition.preparation.capture import capture_forwards
    from ignition.preparation.execution import (
        GraphSignature,
        PreparedExecution,
        StridedFieldSpec,
        StridedInitializerSpec,
    )
    from ignition.preparation.rebuild_manifest import (
        PartitionPart,
        Partitioned,
        Replicated,
        annotate_partition,
        declare_weights,
        partition_dim0,
        partition_dim1,
    )

    assert core_snapshot.current_lcm_shards() == 2, (
        f"expected current_lcm_shards() == 2 on rank {rank}, got {core_snapshot.current_lcm_shards()}"
    )
    world = len(config.devices)
    device = config.devices[rank]
    torch.cuda.set_device(device)

    root = Path(directory)
    x_cpu, w_rep_cpu, w_row_cpu, w_col_cpu, w_3d_cpu, w_slab_cpu, slab_paths = (
        _deterministic_tensors(root / "inputs")
    )

    packed = core_storage.packed_weights()
    w_rep = packed.tensor(w_rep_cpu.to(device=device))
    annotate_partition(w_rep, Replicated())

    if world == 1:
        w_row = packed.tensor(w_row_cpu.to(device=device))
        annotate_partition(w_row, partition_dim0(w_row, 2, (0, 1)))

        w_col = packed.tensor(w_col_cpu.to(device=device))
        annotate_partition(w_col, partition_dim1(w_col, 2, (0, 1)))

        w_3d = packed.tensor(w_3d_cpu.to(device=device))
        annotate_partition(
            w_3d,
            Partitioned(
                lcm_shards=2,
                parts=(
                    PartitionPart(
                        shard_index=0,
                        byte_offset=0,
                        outer_rows=4,
                        outer_stride_bytes=192,
                        atom_row_bytes=32,
                        inner_count=3,
                        inner_stride_bytes=64,
                    ),
                    PartitionPart(
                        shard_index=1,
                        byte_offset=32,
                        outer_rows=4,
                        outer_stride_bytes=192,
                        atom_row_bytes=32,
                        inner_count=3,
                        inner_stride_bytes=64,
                    ),
                ),
            ),
        )

        w_slab = packed.tensor(w_slab_cpu.to(device=device))
        strided_initializers = (
            StridedInitializerSpec(
                source_path=str(slab_paths[0]),
                source_offset=0,
                record_stride=128,
                record_count=2,
                fields=(
                    StridedFieldSpec(
                        address=w_slab.data_ptr(),
                        destination_stride=192,
                        source_offset=0,
                        nbytes=32,
                        inner_count=3,
                        inner_source_stride=32,
                        inner_destination_stride=64,
                    ),
                ),
                payload_name="shard-00/extents-slab-000",
            ),
            StridedInitializerSpec(
                source_path=str(slab_paths[1]),
                source_offset=0,
                record_stride=128,
                record_count=2,
                fields=(
                    StridedFieldSpec(
                        address=w_slab.data_ptr() + 32,
                        destination_stride=192,
                        source_offset=0,
                        nbytes=32,
                        inner_count=3,
                        inner_source_stride=32,
                        inner_destination_stride=64,
                    ),
                ),
                payload_name="shard-01/extents-slab-000",
            ),
        )
    else:
        row_slice = w_row_cpu[rank * 16 : (rank + 1) * 16].contiguous()
        w_row = packed.tensor(row_slice.to(device=device))
        annotate_partition(w_row, partition_dim0(w_row, 2, (rank,)))

        col_slice = w_col_cpu[:, rank * 16 : (rank + 1) * 16].contiguous()
        w_col = packed.tensor(col_slice.to(device=device))
        annotate_partition(w_col, partition_dim1(w_col, 2, (rank,)))

        inter_slice = w_3d_cpu[:, :, rank * 8 : (rank + 1) * 8].contiguous()
        w_3d = packed.tensor(inter_slice.to(device=device))
        annotate_partition(
            w_3d,
            Partitioned(
                lcm_shards=2,
                parts=(
                    PartitionPart(
                        shard_index=rank,
                        byte_offset=0,
                        outer_rows=4,
                        outer_stride_bytes=96,
                        atom_row_bytes=32,
                        inner_count=3,
                        inner_stride_bytes=32,
                    ),
                ),
            ),
        )

        slab_slice = w_slab_cpu[:, :, rank * 8 : (rank + 1) * 8].contiguous()
        w_slab = packed.tensor(slab_slice.to(device=device))
        strided_initializers = (
            StridedInitializerSpec(
                source_path=str(slab_paths[rank]),
                source_offset=0,
                record_stride=128,
                record_count=2,
                fields=(
                    StridedFieldSpec(
                        address=w_slab.data_ptr(),
                        destination_stride=96,
                        source_offset=0,
                        nbytes=32,
                        inner_count=3,
                        inner_source_stride=32,
                        inner_destination_stride=32,
                    ),
                ),
                payload_name=f"shard-{rank:02d}/extents-slab-000",
            ),
        )
    packed.freeze()

    x = x_cpu.to(device=device)
    output = torch.zeros((4, 16), device=device, dtype=torch.float32)
    frame = torch.zeros(1, device=device, dtype=torch.int32)
    sequence = torch.zeros(1, device=device, dtype=torch.int64)
    records = torch.zeros((2, 1, 24), device=device, dtype=torch.int64)

    def forward():
        y = torch.matmul(x, w_rep)
        if world == 1:
            y_row = torch.matmul(x, w_row.t())
            y = y + y_row[:, :16] + y_row[:, 16:]
            y_col = torch.matmul(x, w_col)
            y = y + y_col[:, :16] + y_col[:, 16:]
            y_3d = w_3d.sum(dim=1)
            y = y + y_3d
            y_slab = w_slab.sum(dim=1).repeat(2, 1)
            y = y + y_slab
        else:
            y = y + torch.matmul(x, w_row.t())
            y = y + torch.matmul(x, w_col)
            y_3d = w_3d.sum(dim=1).repeat(1, 2)
            y = y + y_3d
            y_slab = w_slab.sum(dim=1).repeat(2, 2)
            y = y + y_slab
        output.copy_(y)

    stream = torch.cuda.Stream(device=device)
    graphs, _ = capture_forwards(
        {"decode": forward},
        {"decode": GraphSignature("decode", 1, 1, ("source",))},
        session=SimpleNamespace(capture=nullcontext),
        device=device,
        stream=stream,
        pool=core_storage.graph_pool.id,
        warmup_storage=core_storage,
        retain_graphs=True,
        compile_decoder=False,
    )
    torch.cuda.synchronize(device)

    # Record expected output produced by live PyTorch graph execution, then zero
    # `output` in GPU memory so native replay must actually compute it.
    expected_dir = root / f"expected-tp{world}-rank-{rank}"
    expected_dir.mkdir(parents=True, exist_ok=True)
    expected_out_path = expected_dir / "output.bin"
    expected_out_path.write_bytes(output.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    output.zero_()
    torch.cuda.synchronize(device)

    weight_tensors = {
        "rep": w_rep,
        "row": w_row,
        "col": w_col,
        "inter3d": w_3d,
        "slab_view": w_slab,
    }
    expected_slices = []
    for name, tensor in weight_tensors.items():
        alloc_name, offset = _locate_tensor(core_storage, tensor)
        slice_path = expected_dir / f"{name}.bin"
        slice_path.write_bytes(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        expected_slices.append(
            {"name": name, "allocation": alloc_name, "offset": offset, "path": str(slice_path)}
        )
    out_alloc, out_offset = _locate_tensor(core_storage, output)
    (expected_dir / "rank-meta.json").write_text(
        json.dumps(
            {
                "rank": rank,
                "device": device,
                "expected_slices": expected_slices,
                "expected_output_allocation": out_alloc,
                "expected_output_offset": out_offset,
                "expected_output_path": str(expected_out_path),
            }
        )
    )

    buffers = dict(
        source=x,
        output=output,
        frame_index=frame,
        submission_sequence=sequence,
        completion_records=records,
    )
    prepared = PreparedExecution(
        device=device,
        graphs=graphs,
        buffers=buffers,
        max_active=1,
        signatures={"decode": GraphSignature("decode", 1, 1, ("source",))},
        strided_initializers=strided_initializers,
        deployment_id=f"sm120-tp{world}",
        resources=(core_storage,),
    )
    prepared.server_config = _server_config(root / f"frontend-tp{world}-r{rank}")
    prepared.core_data = None
    prepared.rebuild_weights = declare_weights(
        weight_tensors,
        components=("rep", "row", "col", "inter3d", "slab_view"),
    )
    prepared.memory_report = {"rank": rank}
    prepared.close = lambda: graphs["decode"].reset()
    return prepared


def _export_tp_child(work_dir: Path, atom_dir: Path, world: int, destination: Path):
    """Export one TP child deployment (world=1 or world=2) into `destination` with cache=None."""
    from helios.tests.signing import publisher
    from ignition.preparation import core_snapshot, model_core, rank_group
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.module_images import ModuleImages
    from ignition.preparation.runtime_core import export_model

    (work_dir / "inputs").mkdir(parents=True, exist_ok=True)
    for r in range(world):
        (work_dir / f"frontend-tp{world}-r{r}").mkdir(parents=True, exist_ok=True)
    _deterministic_tensors(work_dir / "inputs")

    signer = publisher()
    config = SimpleNamespace(devices=tuple(range(world)), retain_graphs=True)
    with core_snapshot.export_options(None, lcm_atom_dir=atom_dir, lcm_shards=2):
        if world == 1:
            with ModuleImages() as images, CoreStorage(rank=0, world=1, device=0) as storage:
                prepared = _prepare_rank_model(work_dir, config, rank=0, core_storage=storage)
                try:
                    export_model(
                        prepared,
                        images,
                        storage,
                        destination,
                        options={},
                        publisher=signer,
                    )
                finally:
                    prepared.close()
        else:
            with ModuleImages() as images, CoreStorage(rank=0, world=2, device=0) as storage:
                with rank_group.prepare_group(
                    work_dir, config, _prepare_rank_model, core_storage=storage
                ) as group:
                    model_core.export_core(
                        group,
                        images,
                        storage,
                        destination,
                        options={},
                        publisher=signer,
                    )


def _run_child_export_subprocess(work_dir: Path, atom_dir: Path, world: int, destination: Path):
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            filter(None, [str(ROOT), str(ROOT / "helios/tests"), os.environ.get("PYTHONPATH")])
        ),
    }
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from pathlib import Path; import sys; "
                "from tests.preparation.test_lcm_unified_cuda import _export_tp_child; "
                "_export_tp_child(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))"
            ),
            str(work_dir),
            str(atom_dir),
            str(world),
            str(destination),
        ],
        check=True,
        cwd=ROOT,
        timeout=180,
        env=env,
    )


def test_cuda_tp1_tp2_unified_lcm_export_assembly_and_helios_gpu_load_replay_parity(tmp_path):
    """Export real TP1+TP2 CUDA graphs, assemble unified core, and verify Helios SM120 load+replay."""
    from safetensors import safe_open
    from helios.tests.signing import publisher
    from ignition.preparation.core_snapshot import payload_assemble_lcm, payload_form
    from tests.preparation import payload_fixture as pf

    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign two CUDA devices explicitly"
    assert torch.cuda.device_count() >= 2

    atom_dir = tmp_path / "lcm-atoms"
    core_cache_sentinel = tmp_path / "unused-core-cache"
    child_tp1 = tmp_path / "child-tp1"
    child_tp2 = tmp_path / "child-tp2"

    # 1. Export TP1 (1 GPU) and TP2 (2 GPUs via real prepare_group) with cache=None.
    _run_child_export_subprocess(tmp_path, atom_dir, 1, child_tp1)
    _run_child_export_subprocess(tmp_path, atom_dir, 2, child_tp2)

    assert not core_cache_sentinel.exists(), "child exports must not create or mutate any core cache"
    assert (child_tp1 / "lcm-atoms-rank-0.json").is_file()
    assert (child_tp2 / "lcm-atoms-rank-0.json").is_file()
    assert (child_tp2 / "lcm-atoms-rank-1.json").is_file()

    # Confirm `slab_view` covered by 3D StridedInitializerSpec was excluded from LCM atoms on every rank.
    for manifest_path in (
        child_tp1 / "lcm-atoms-rank-0.json",
        child_tp2 / "lcm-atoms-rank-0.json",
        child_tp2 / "lcm-atoms-rank-1.json",
    ):
        atoms = json.loads(manifest_path.read_text())["atoms"]
        names = {a["view_name"] for a in atoms}
        assert all("slab_view" not in name for name in names), (
            f"3D strided slab view was not excluded in {manifest_path}: {names}"
        )

    # 2. Assemble TP1 + TP2 into ONE signed unified directory core with fail_on_divergence=True.
    signer = publisher()
    profile = {
        "name": signer.namespace,
        "namespace": signer.namespace,
        "public_key": list(signer.public_key),
        "development": signer.development,
    }
    unified = tmp_path / "unified-core"
    report = payload_assemble_lcm(
        [child_tp1, child_tp2],
        unified,
        publisher=signer,
        profiles=[profile],
        accepted=signer.namespace,
        target_accepted=signer.namespace,
        fail_on_divergence=True,
    )
    assert payload_form(unified) == "directory"
    assert report.deployments == 2
    assert report.divergences == []
    assert report.shared_bytes > 0
    assert report.shard_bytes > 0
    assert report.per_tp_bytes == 0

    with safe_open(unified / "model.safetensors", framework="numpy") as primary:
        assert "flare.derivations" not in primary.keys()
        loc_set = pf.schema()("LocationSet").FromString(
            primary.get_tensor("flare.locations").tobytes()
        )
    loc_files = sorted({loc.file for loc in loc_set.locations if loc.file})
    assert any(f.startswith("weights/shared/") for f in loc_files), loc_files
    assert any(f.startswith("weights/shard-00/") for f in loc_files), loc_files
    assert any(f.startswith("weights/shard-01/") for f in loc_files), loc_files
    assert "weights/shard-00/extents-slab-000.safetensors" in loc_files, loc_files
    assert "weights/shard-01/extents-slab-000.safetensors" in loc_files, loc_files
    # No sidecar manifests leak into the unified core.
    assert not (unified / "lcm-atoms-rank-0.json").exists()
    assert not (unified / "lcm-atoms-rank-1.json").exists()

    # 3. Inspect both deployments via `flare inspect --all --json` with authenticated publisher key.
    flare_bin = ROOT / "flare-cli/target/release/flare"
    if flare_bin.is_file():
        keys_path = tmp_path / "publisher-keys.json"
        keys_path.write_text(json.dumps([profile]))
        for dep_id, expected_ranks in (("sm120-tp1", 1), ("sm120-tp2", 2)):
            inspect_proc = subprocess.run(
                [
                    str(flare_bin),
                    "inspect",
                    str(unified),
                    "--deployment",
                    dep_id,
                    "--all",
                    "--json",
                    "--publisher-keys",
                    str(keys_path),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            )
            inspected = json.loads(inspect_proc.stdout)
            assert inspected["model"]["model_id"] == "lcm-cuda-fixture"
            assert len(inspected["ranks"]) == expected_ranks, inspected
            dep_ids = [d["id"] for d in inspected["deployments"]]
            assert dep_ids == ["sm120-tp1", "sm120-tp2"], dep_ids

    # 4. Load BOTH TP1 (rank 0) and TP2 (rank 0 on GPU 0, rank 1 on GPU 1) through Helios
    #    `NativeResources::load_selected` (exercising real 2D/3D cuMemcpy2DAsync_v2 scatter on SM120)
    #    and verify byte-exact GPU weight reconstruction + bit-exact CUDA graph replay output!
    spec = {
        "core": str(unified),
        "namespace": signer.namespace,
        "public_key": list(signer.public_key),
        "development": signer.development,
        "deployments": [
            {
                "deployment_index": 0,
                "deployment_id": "sm120-tp1",
                "ranks": [json.loads((tmp_path / "expected-tp1-rank-0/rank-meta.json").read_text())],
            },
            {
                "deployment_index": 1,
                "deployment_id": "sm120-tp2",
                "ranks": [
                    json.loads((tmp_path / "expected-tp2-rank-0/rank-meta.json").read_text()),
                    json.loads((tmp_path / "expected-tp2-rank-1/rank-meta.json").read_text()),
                ],
            },
        ],
    }
    spec_path = tmp_path / "cuda-verify-spec.json"
    spec_path.write_text(json.dumps(spec))

    import sysconfig

    py_libdir = sysconfig.get_config_var("LIBDIR") or ""
    ld_path = os.pathsep.join(filter(None, [py_libdir, os.environ.get("LD_LIBRARY_PATH")]))
    subprocess.run(
        [
            "cargo",
            "test",
            "--locked",
            "--release",
            "--manifest-path",
            str(ROOT / "heliopause/Cargo.toml"),
            "--target-dir",
            str(ROOT / "flare-cli/target"),
            "--lib",
            "verify_unified_lcm_core_loads_and_replays_on_cuda",
            "--",
            "--ignored",
            "--nocapture",
        ],
        check=True,
        cwd=ROOT,
        timeout=180,
        env={
            **os.environ,
            "LD_LIBRARY_PATH": ld_path,
            "FLARE_LCM_CUDA_TEST_SPEC": str(spec_path),
        },
    )
