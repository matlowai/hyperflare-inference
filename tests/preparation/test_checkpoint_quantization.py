# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Indexed checkpoint total_size bounds and ModelOpt quantization declarations."""

import json
import struct

import pytest

from ignition.preparation.checkpoint import CheckpointError, inspect_indexed_checkpoint
from ignition.preparation.quantization import projection_group_format, quantized_layers


def _write_indexed(directory, total_size):
    payload = bytes(range(16))
    header = json.dumps({
        "weight": {"dtype": "U8", "shape": [4, 4], "data_offsets": [0, len(payload)]},
    }).encode()
    (directory / "weights.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header + payload
    )
    index = {"weight_map": {"weight": "weights.safetensors"}}
    if total_size is not ...:
        index["metadata"] = {"total_size": total_size}
    (directory / "model.safetensors.index.json").write_text(json.dumps(index))
    return len(payload)


@pytest.mark.parametrize("delta", [0, 23_372_872])
def test_indexed_checkpoint_accepts_total_size_at_or_above_payload_bytes(tmp_path, delta):
    payload_bytes = _write_indexed(tmp_path, 16 + delta)
    manifest = inspect_indexed_checkpoint(tmp_path)
    assert manifest.tensors["weight"].nbytes == payload_bytes


@pytest.mark.parametrize("metadata", [..., None, {}])
def test_indexed_checkpoint_accepts_omitted_total_size(tmp_path, metadata):
    payload_bytes = _write_indexed(tmp_path, ...)
    if metadata is not ...:
        index_path = tmp_path / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())
        index["metadata"] = metadata
        index_path.write_text(json.dumps(index))
    manifest = inspect_indexed_checkpoint(tmp_path)
    assert manifest.tensors["weight"].nbytes == payload_bytes


@pytest.mark.parametrize("metadata", [[], 123, "bad"])
def test_indexed_checkpoint_rejects_non_dict_metadata(tmp_path, metadata):
    _write_indexed(tmp_path, ...)
    index_path = tmp_path / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["metadata"] = metadata
    index_path.write_text(json.dumps(index))
    with pytest.raises(CheckpointError, match="invalid safetensors metadata"):
        inspect_indexed_checkpoint(tmp_path)


@pytest.mark.parametrize("declared", [None, True, False, "16", 16.0, 15, 0, -1])
def test_indexed_checkpoint_rejects_invalid_or_undersized_total_size(tmp_path, declared):
    _write_indexed(tmp_path, declared)
    with pytest.raises(CheckpointError, match="index total_size is invalid"):
        inspect_indexed_checkpoint(tmp_path)


def _sample_plain_recipe():
    from types import MappingProxyType

    from ignition.declaration import Checkpoint, RankCosts, Recipe, SamplingDefaults

    return Recipe(
        name="plain_toy",
        served_model_name="Plain-Toy",
        checkpoints=(Checkpoint(
            alias="plain-toy",
            repository="example/Plain-Toy",
            revision="1" * 40,
            architecture="PlainToyArch",
            stored_bytes=10 << 30,
            device_bytes=10 << 30,
        ),),
        context=32768,
        page_tokens=128,
        ranks=MappingProxyType({1: RankCosts(1 << 20, 1 << 20, 1 << 28)}),
        prepare=lambda *args, **kwargs: None,
        usage=lambda prepared: (),
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=0.95, top_k=20),
    )


def test_registry_resolve_verify_and_stored_bytes_when_total_size_omitted(tmp_path):
    from ignition.cli.config import Configuration
    from ignition.cli.preparation import resolve_model
    from ignition.errors import UsageError
    from ignition.registry import _snapshot_cached, _stored_bytes, resolve

    recipe = _sample_plain_recipe()
    hub_cache = tmp_path / "hub"
    config = Configuration(tmp_path / "cfg" / "config.toml", {"paths": {"hub_cache": str(hub_cache)}}, False)

    # Local directory with omitted metadata.total_size and multiple tensors sharing a shard.
    local_dir = tmp_path / "local-valid"
    local_dir.mkdir()
    _write_indexed(local_dir, ...)
    (local_dir / "shard2.safetensors").write_bytes(b"\x01" * 40)
    (local_dir / "config.json").write_text(json.dumps({"architectures": ["PlainToyArch"]}))
    (local_dir / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": None,
        "weight_map": {
            "w1": "weights.safetensors",
            "w2": "weights.safetensors",
            "w3": "shard2.safetensors",
        },
    }))
    expected = (local_dir / "weights.safetensors").stat().st_size + 40
    assert _stored_bytes(local_dir / "model.safetensors.index.json", str(local_dir)) == expected
    model = resolve_model(config, str(local_dir), recipes=(recipe,))
    assert model.checkpoint.stored_bytes == expected
    assert model.cached(hub_cache) is True

    # Directory named *.safetensors is not treated as a regular shard file.
    dir_shard = tmp_path / "dir-shard"
    dir_shard.mkdir()
    (dir_shard / "config.json").write_text(json.dumps({"architectures": ["PlainToyArch"]}))
    (dir_shard / "weights.safetensors").mkdir()
    (dir_shard / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"w": "weights.safetensors"},
    }))
    assert _snapshot_cached(dir_shard) is False
    with pytest.raises(UsageError, match="lacks shard weights.safetensors"):
        resolve(str(dir_shard), recipes=(recipe,))

    # Empty (zero-byte) shard file is rejected.
    empty_shard = tmp_path / "empty-shard"
    empty_shard.mkdir()
    (empty_shard / "config.json").write_text(json.dumps({"architectures": ["PlainToyArch"]}))
    (empty_shard / "weights.safetensors").write_bytes(b"")
    (empty_shard / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"w": "weights.safetensors"},
    }))
    assert _snapshot_cached(empty_shard) is False
    with pytest.raises(UsageError, match="empty safetensors shard"):
        resolve(str(empty_shard), recipes=(recipe,))

    # Malformed weight_map and metadata are rejected by both _stored_bytes and ResolvedModel.verify.
    bad_cases = [
        ({"metadata": [], "weight_map": {"w": "weights.safetensors"}}, "invalid safetensors metadata"),
        ({"metadata": 123, "weight_map": {"w": "weights.safetensors"}}, "invalid safetensors metadata"),
        ({"weight_map": {}}, "invalid safetensors weight_map"),
        ({}, "invalid safetensors weight_map"),
        ({"weight_map": {"w": "../escape.safetensors"}}, "invalid indexed safetensors shard path"),
        ({"weight_map": {"w": "weights.bin"}}, "invalid indexed safetensors shard path"),
        ({"weight_map": {"w": ["weights.safetensors"]}}, "invalid indexed safetensors shard path"),
        ({"weight_map": {"w": 42}}, "invalid indexed safetensors shard path"),
    ]
    for idx, (payload, pattern) in enumerate(bad_cases):
        bad_dir = tmp_path / f"bad-{idx}"
        bad_dir.mkdir()
        (bad_dir / "model.safetensors.index.json").write_text(json.dumps(payload))
        with pytest.raises(UsageError, match=pattern):
            _stored_bytes(bad_dir / "model.safetensors.index.json", str(bad_dir))
        bad_model = resolve_model(config, str(local_dir), recipes=(recipe,))
        bad_model = type(bad_model)(bad_model.recipe, bad_model.checkpoint, bad_dir)
        with pytest.raises(UsageError, match=pattern):
            bad_model.verify(hub_cache)


def test_hub_resolution_omitted_total_size_queries_paths_info(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError
    from huggingface_hub.hf_api import RepoFile, RepoFolder

    from ignition.cli.config import Configuration
    from ignition.cli.preparation import resolve_model
    from ignition.errors import FetchError, UsageError
    from ignition.registry import resolve

    recipe = _sample_plain_recipe()
    hub_cache = tmp_path / "hub"
    config = Configuration(tmp_path / "cfg" / "config.toml", {"paths": {"hub_cache": str(hub_cache)}}, False)
    commit = "abcdef0123456789abcdef0123456789abcdef01"

    # Cold metadata-only Hub snapshot: only config.json and model.safetensors.index.json exist.
    snap = hub_cache / "models--other--Cold-Plain" / "snapshots" / commit
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps({"architectures": ["PlainToyArch"]}))
    (snap / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {},
        "weight_map": {
            "a": "shard-00001.safetensors",
            "b": "shard-00001.safetensors",
            "c": "shard-00002.safetensors",
        },
    }))

    def fake_download(repo_id, filename, *, revision=None, cache_dir=None):
        target = snap / filename
        if not target.is_file():
            raise EntryNotFoundError(f"missing {filename}")
        return str(target)

    path_info_calls = []
    remote_entries = [
        RepoFile(
            path="shard-00001.safetensors",
            size=128,
            oid="a" * 40,
            lfs={"size": 4096, "oid": "b" * 64, "pointerSize": 128},
        ),
        RepoFile(path="shard-00002.safetensors", size=2048, oid="c" * 40),
    ]

    def fake_get_paths_info(repo_id, paths, *, revision=None, **kwargs):
        path_info_calls.append((repo_id, list(paths), revision))
        return list(remote_entries)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(huggingface_hub, "get_paths_info", fake_get_paths_info)

    model = resolve_model(config, f"other/Cold-Plain@{commit}", recipes=(recipe,))
    assert model.directory is None
    assert model.checkpoint.revision == commit
    assert model.checkpoint.stored_bytes == 4096 + 2048
    assert model.cached(hub_cache) is False
    assert path_info_calls == [
        ("other/Cold-Plain", ["shard-00001.safetensors", "shard-00002.safetensors"], commit)
    ]

    # Missing remote shard or RepoFolder instead of RepoFile fails with UsageError.
    remote_entries[:] = [
        RepoFile(path="shard-00001.safetensors", size=4096, oid="a" * 40),
        RepoFolder(path="shard-00002.safetensors", oid="d" * 40),
    ]
    with pytest.raises(UsageError, match="lacks shard shard-00002.safetensors"):
        resolve(f"other/Cold-Plain@{commit}", hub_cache, recipes=(recipe,))

    # Zero-byte remote shard fails with UsageError.
    remote_entries[:] = [
        RepoFile(path="shard-00001.safetensors", size=4096, oid="a" * 40),
        RepoFile(path="shard-00002.safetensors", size=0, oid="c" * 40),
    ]
    with pytest.raises(UsageError, match="empty safetensors shard: shard-00002.safetensors"):
        resolve(f"other/Cold-Plain@{commit}", hub_cache, recipes=(recipe,))

    # Hub availability and network errors surface as UsageError / FetchError.
    from types import SimpleNamespace

    fake_response = SimpleNamespace(status_code=404, headers={}, request=None)

    def raise_repo_missing(*args, **kwargs):
        raise RepositoryNotFoundError("gone", response=fake_response)

    monkeypatch.setattr(huggingface_hub, "get_paths_info", raise_repo_missing)
    with pytest.raises(UsageError, match="RepositoryNotFoundError"):
        resolve(f"other/Cold-Plain@{commit}", hub_cache, recipes=(recipe,))

    def raise_network_error(*args, **kwargs):
        raise RuntimeError("timeout")

    monkeypatch.setattr(huggingface_hub, "get_paths_info", raise_network_error)
    with pytest.raises(FetchError, match="cannot read other/Cold-Plain"):
        resolve(f"other/Cold-Plain@{commit}", hub_cache, recipes=(recipe,))

    # Once shards are cached locally, resolution reads local sizes without calling get_paths_info.
    path_info_calls.clear()
    (snap / "shard-00001.safetensors").write_bytes(b"\x01" * 100)
    (snap / "shard-00002.safetensors").write_bytes(b"\x02" * 200)
    monkeypatch.setattr(huggingface_hub, "get_paths_info", fake_get_paths_info)
    warm = resolve_model(config, f"other/Cold-Plain@{commit}", recipes=(recipe,))
    assert warm.checkpoint.stored_bytes == 300
    assert warm.cached(hub_cache) is True
    assert path_info_calls == []


@pytest.mark.parametrize("method", ["modelopt", "modelopt_mixed"])
def test_quantized_layers_accepts_modelopt_and_modelopt_mixed(method):
    layers = {"proj": {"quant_algo": "FP8"}}
    config = {"quantization_config": {
        "quant_method": method,
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": layers,
    }}
    assert quantized_layers(config) is layers


@pytest.mark.parametrize("override", [
    {"quant_method": "fp8"},
    {"quant_algo": "FP8"},
    {"kv_cache_quant_algo": "FP8"},
])
def test_quantized_layers_rejects_unsupported_config(override):
    quant = {
        "quant_method": "modelopt_mixed",
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {},
    } | override
    with pytest.raises(ValueError, match="expected modelopt MIXED_PRECISION"):
        quantized_layers({"quantization_config": quant})


def test_projection_group_format_allows_uniform_tensor_fp8_and_rejects_mixed():
    layers = {
        "q": {"quant_algo": "FP8"},
        "k": {"quant_algo": "FP8"},
        "v": {"quant_algo": "FP8"},
        "nv": {"quant_algo": "NVFP4", "group_size": 16},
    }
    assert projection_group_format(layers, ("q", "k", "v")) == "tensor_fp8"
    with pytest.raises(ValueError, match="same quantization format"):
        projection_group_format(layers, ("q", "nv"))
    with pytest.raises(ValueError, match="nonempty"):
        projection_group_format(layers, ())
