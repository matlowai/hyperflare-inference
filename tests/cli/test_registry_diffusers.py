# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native Diffusers checkpoint metadata and component weight resolution."""

import json
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest

from ignition.declaration import Checkpoint, CheckpointOverlay, RankCosts, Recipe, SamplingDefaults
from ignition.errors import UsageError
from ignition.registry import _checkpoint_architectures, resolve


COMMIT = "abcdef0123456789abcdef0123456789abcdef01"


def _recipe(*, overlays: tuple[Checkpoint, ...] = ()):
    checkpoints = (
        Checkpoint(
            alias="plain-toy",
            repository="example/Plain-Toy",
            revision="1" * 40,
            architecture="PlainToyArch",
            stored_bytes=1024,
            device_bytes=1024,
        ),
        Checkpoint(
            alias="diffusers-toy",
            repository="example/Diffusers-Toy",
            revision="2" * 40,
            architecture="ZImagePipeline",
            stored_bytes=2048,
            device_bytes=2048,
        ),
        Checkpoint(
            alias="sdxl-toy",
            repository="example/SDXL-Toy",
            revision="3" * 40,
            architecture="StableDiffusionXLPipeline",
            stored_bytes=4096,
            device_bytes=4096,
        ),
        *overlays,
    )
    return Recipe(
        name="registry_toy",
        served_model_name="Registry-Toy",
        checkpoints=checkpoints,
        context=32768,
        page_tokens=128,
        ranks=MappingProxyType({1: RankCosts(1 << 20, 1 << 20, 1 << 28)}),
        prepare=lambda *args, **kwargs: None,
        usage=lambda prepared: (),
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=0.95, top_k=20),
    )


def _write_index(directory: Path, stem: str, shards: dict[str, int], *, total_size: int | None = None) -> int:
    directory.mkdir(parents=True, exist_ok=True)
    for name, size in shards.items():
        (directory / name).write_bytes(b"\x01" * size)
    weight_map = {f"weight_{index}": name for index, name in enumerate(shards)}
    metadata = {} if total_size is None else {"total_size": total_size}
    (directory / f"{stem}.safetensors.index.json").write_text(json.dumps({
        "metadata": metadata,
        "weight_map": weight_map,
    }))
    return sum(shards.values())


def _write_remote_index(snapshot: Path, filename: str, shard_names: list[str]):
    path = snapshot / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "metadata": {},
        "weight_map": {f"weight_{index}": name for index, name in enumerate(shard_names)},
    }))


def test_local_model_index_resolution_sizes_dynamic_and_non_hardcoded_components(tmp_path):
    checkpoint = tmp_path / "diffusers"
    checkpoint.mkdir()
    (checkpoint / "model_index.json").write_text(json.dumps({
        "_class_name": "StableDiffusionXLPipeline",
        "_diffusers_version": "0.36.0",
        "unet": ["diffusers", "UNet2DConditionModel"],
        "text_encoder": ["transformers", "CLIPTextModel"],
        "text_encoder_3": ["transformers", "T5EncoderModel"],
        "transformer_2": ["diffusers", "WanTransformer3DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
        "scheduler": ["diffusers", "EulerDiscreteScheduler"],
        "tokenizer": ["transformers", "CLIPTokenizer"],
        "safety_checker": [None, None],
        "sample_sigmas": [1.0, 0.5],
        "force_zeros_for_empty_prompt": True,
    }))

    expected = _write_index(
        checkpoint / "unet", "diffusion_pytorch_model",
        {"diffusion_pytorch_model-00001-of-00002.safetensors": 11,
         "diffusion_pytorch_model-00002-of-00002.safetensors": 22},
    )
    (checkpoint / "unet/config.json").write_text("{}")
    expected += _write_index(checkpoint / "text_encoder", "model", {"model-00001-of-00001.safetensors": 33})
    (checkpoint / "text_encoder/config.json").write_text("{}")
    expected += _write_index(
        checkpoint / "text_encoder_3", "model",
        {"model-00001-of-00002.safetensors": 40, "model-00002-of-00002.safetensors": 44},
    )
    (checkpoint / "text_encoder_3/config.json").write_text("{}")
    t2 = checkpoint / "transformer_2"
    t2.mkdir()
    (t2 / "config.json").write_text("{}")
    (t2 / "diffusion_pytorch_model.safetensors").write_bytes(b"\x03" * 77)
    expected += 77
    vae = checkpoint / "vae"
    vae.mkdir()
    (vae / "config.json").write_text("{}")
    (vae / "diffusion_pytorch_model.safetensors").write_bytes(b"\x02" * 55)
    expected += 55
    # Non-weight components have configs without config.json or safetensors.
    (checkpoint / "scheduler").mkdir()
    (checkpoint / "scheduler/scheduler_config.json").write_text("{}")
    (checkpoint / "tokenizer").mkdir()
    (checkpoint / "tokenizer/tokenizer_config.json").write_text("{}")

    model = resolve(str(checkpoint), recipes=(_recipe(),))

    assert model.recipe.name == "registry_toy"
    assert model.checkpoint.alias == "sdxl-toy"
    assert model.checkpoint.architecture == "StableDiffusionXLPipeline"
    assert model.checkpoint.stored_bytes == expected
    assert model.directory == checkpoint.resolve()
    assert model.cached(tmp_path)
    model.verify(tmp_path, complete=True)


def test_local_cache_requires_all_declared_components_and_indexed_shards(tmp_path):
    (tmp_path / "model_index.json").write_text(json.dumps({
        "_class_name": "ZImagePipeline",
        "vae": ["diffusers", "VAE"],
        "unet": ["diffusers", "UNet2DConditionModel"],
        "scheduler": ["diffusers", "EulerDiscreteScheduler"],
        "text_encoder_2": [None, None],
    }))
    _write_index(tmp_path / "unet", "model", {"first.safetensors": 12}, total_size=12)
    (tmp_path / "unet/config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"root")
    _write_index(tmp_path / "vae", "diffusion_pytorch_model", {"vae.safetensors": 5})
    (tmp_path / "vae/config.json").write_text("{}")
    (tmp_path / "scheduler").mkdir()
    (tmp_path / "scheduler/scheduler_config.json").write_text("{}")

    model = resolve(str(tmp_path), recipes=(_recipe(),))
    assert model.checkpoint.stored_bytes == 21
    assert model.cached(tmp_path)
    model.verify(tmp_path, complete=True)

    # Missing indexed shard even when metadata.total_size is declared.
    shard = tmp_path / "unet/first.safetensors"
    shard.unlink()
    assert not model.cached(tmp_path)
    with pytest.raises(UsageError, match="first.safetensors"):
        resolve(str(tmp_path), recipes=(_recipe(),))
    with pytest.raises(UsageError, match="first.safetensors"):
        model.verify(tmp_path, complete=True)
    shard.write_bytes(b"x" * 12)

    # Weight-bearing component with config.json but missing safetensors.
    (tmp_path / "vae/diffusion_pytorch_model.safetensors.index.json").unlink()
    (tmp_path / "vae/vae.safetensors").unlink()
    assert not model.cached(tmp_path)
    with pytest.raises(UsageError, match="lacks safetensors for component vae"):
        resolve(str(tmp_path), recipes=(_recipe(),))
    with pytest.raises(UsageError, match="lacks safetensors for component vae"):
        model.verify(tmp_path, complete=True)

    # Declared component directory missing completely.
    (tmp_path / "vae").rename(tmp_path / "removed")
    assert not model.cached(tmp_path)
    with pytest.raises(UsageError, match="lacks declared component directory vae"):
        resolve(str(tmp_path), recipes=(_recipe(),))
    with pytest.raises(UsageError, match="lacks declared component directory vae"):
        model.verify(tmp_path, complete=True)


def test_single_stem_per_component_avoids_double_counting(tmp_path):
    (tmp_path / "model_index.json").write_text(json.dumps({
        "_class_name": "ZImagePipeline",
        "transformer": ["diffusers", "Transformer"],
        "vae": ["diffusers", "VAE"],
    }))
    # Component has both model.safetensors.index.json and diffusion_pytorch_model.safetensors.
    _write_index(tmp_path / "transformer", "model", {"diffusion_pytorch_model.safetensors": 30})
    vae = tmp_path / "vae"
    vae.mkdir()
    (vae / "model.safetensors").write_bytes(b"\x01" * 20)
    (vae / "diffusion_pytorch_model.safetensors").write_bytes(b"\x02" * 50)

    model = resolve(str(tmp_path), recipes=(_recipe(),))
    assert model.checkpoint.stored_bytes == 50


@pytest.mark.parametrize("bad_component", ["../escape", "nested/dir", "/abs", "a\\b", ""])
def test_invalid_model_index_component_name_rejected(tmp_path, bad_component):
    (tmp_path / "model_index.json").write_text(json.dumps({
        "_class_name": "ZImagePipeline",
        bad_component: ["diffusers", "UNet2DConditionModel"],
    }))
    with pytest.raises(UsageError, match="invalid model_index.json component"):
        resolve(str(tmp_path), recipes=(_recipe(),))


def test_config_json_precedes_model_index_for_standard_llm_checkpoint(tmp_path):
    checkpoint = tmp_path / "plain"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({"architectures": ["PlainToyArch"]}))
    (checkpoint / "model_index.json").write_text(json.dumps({
        "_class_name": "ZImagePipeline",
        "transformer": ["diffusers", "Transformer"],
    }))
    (checkpoint / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 99},
        "weight_map": {"weight": "model-00001-of-00001.safetensors"},
    }))

    model = resolve(str(checkpoint), recipes=(_recipe(),))

    assert model.checkpoint.alias == "plain-toy"
    assert model.checkpoint.stored_bytes == 99


@pytest.mark.parametrize("document", [
    "{not json",
    "[]",
    {},
    {"_class_name": None},
    {"_class_name": ""},
    {"_class_name": "   "},
    {"_class_name": 7},
    {"_class_name": ["ZImagePipeline"]},
])
def test_local_model_index_requires_nonempty_class_name(tmp_path, document):
    checkpoint = tmp_path / "broken"
    checkpoint.mkdir()
    if isinstance(document, str):
        (checkpoint / "model_index.json").write_text(document)
    else:
        (checkpoint / "model_index.json").write_text(json.dumps(document))

    with pytest.raises(UsageError, match="has no readable model_index.json architecture"):
        resolve(str(checkpoint), recipes=(_recipe(),))


def test_missing_local_architecture_metadata_keeps_existing_error(tmp_path):
    checkpoint = tmp_path / "missing"
    checkpoint.mkdir()

    with pytest.raises(UsageError, match="has no readable config.json architecture"):
        resolve(str(checkpoint), recipes=(_recipe(),))


def test_predownload_verify_validates_model_index_component_indexes_and_zero_byte_shards(tmp_path):
    # Cold metadata-only Diffusers snapshot with valid index passes pre-download verify.
    hub = tmp_path / "hub"
    snapshot = hub / "models--other--Diffusers-Toy" / "snapshots" / COMMIT
    snapshot.mkdir(parents=True)
    (snapshot / "model_index.json").write_text(json.dumps({
        "_class_name": "ZImagePipeline",
        "transformer": ["diffusers", "Transformer"],
        "vae": ["diffusers", "VAE"],
    }))
    _write_remote_index(snapshot, "transformer/diffusion_pytorch_model.safetensors.index.json", ["shard.safetensors"])
    (snapshot / "vae").mkdir()
    (snapshot / "vae/diffusion_pytorch_model.safetensors").write_bytes(b"\x01" * 16)

    recipe = _recipe()
    from ignition.registry import ResolvedModel

    model = ResolvedModel(
        recipe,
        Checkpoint(
            alias="diffusers-toy",
            repository="other/Diffusers-Toy",
            revision=COMMIT,
            architecture="ZImagePipeline",
            stored_bytes=16,
            device_bytes=16,
        ),
    )
    model.verify(hub, complete=False)
    model.verify(hub, complete=None)

    # Zero-byte local weight file rejected pre-download.
    (snapshot / "vae/diffusion_pytorch_model.safetensors").write_bytes(b"")
    with pytest.raises(UsageError, match="empty safetensors shard"):
        model.verify(hub, complete=False)
    (snapshot / "vae/diffusion_pytorch_model.safetensors").write_bytes(b"\x01" * 16)

    # Path-escaping shard in component index rejected pre-download.
    _write_remote_index(
        snapshot, "transformer/diffusion_pytorch_model.safetensors.index.json", ["../escape.safetensors"],
    )
    with pytest.raises(UsageError):
        model.verify(hub, complete=False)

    # Corrupt component index JSON rejected pre-download.
    (snapshot / "transformer/diffusion_pytorch_model.safetensors.index.json").write_text("{bad")
    with pytest.raises(UsageError, match="unreadable safetensors index"):
        model.verify(hub, complete=False)

    # Corrupt model_index.json classified as model_index.json (not safetensors index) for both modes.
    (snapshot / "model_index.json").write_text("{corrupt")
    with pytest.raises(UsageError, match="unreadable model_index.json"):
        model.verify(hub, complete=False)
    with pytest.raises(UsageError, match="unreadable model_index.json"):
        model.verify(hub, complete=True)


def test_hub_model_index_resolution_batches_discovery_and_downloads_only_existing_indexes(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError
    from huggingface_hub.hf_api import RepoFile

    repository = "other/Diffusers-Toy"
    snapshot = tmp_path / "hub" / "models--other--Diffusers-Toy" / "snapshots" / COMMIT
    snapshot.mkdir(parents=True)
    (snapshot / "model_index.json").write_text(json.dumps({
        "_class_name": "StableDiffusionXLPipeline",
        "unet": ["diffusers", "UNet2DConditionModel"],
        "text_encoder": ["transformers", "CLIPTextModel"],
        "text_encoder_3": ["transformers", "T5EncoderModel"],
        "vae": ["diffusers", "AutoencoderKL"],
        "scheduler": ["diffusers", "EulerDiscreteScheduler"],
    }))
    remote_indexes = {
        "unet/diffusion_pytorch_model.safetensors.index.json": [
            "diffusion_pytorch_model-00001-of-00002.safetensors",
            "diffusion_pytorch_model-00002-of-00002.safetensors",
        ],
        "text_encoder/model.safetensors.index.json": ["model.safetensors"],
        "text_encoder_3/model.safetensors.index.json": ["model-00001-of-00001.safetensors"],
    }
    remote_sizes = {
        "unet/diffusion_pytorch_model.safetensors.index.json": 120,
        "text_encoder/model.safetensors.index.json": 80,
        "text_encoder_3/model.safetensors.index.json": 90,
        "unet/diffusion_pytorch_model-00001-of-00002.safetensors": 10,
        "unet/diffusion_pytorch_model-00002-of-00002.safetensors": 20,
        "text_encoder/model.safetensors": 30,
        "text_encoder_3/model-00001-of-00001.safetensors": 40,
        "vae/diffusion_pytorch_model.safetensors": 50,
    }
    downloads = []
    path_queries = []

    def fake_download(repo_id, filename, *, revision=None, cache_dir=None):
        assert repo_id == repository
        assert revision == COMMIT
        downloads.append(filename)
        if filename in remote_indexes:
            _write_remote_index(snapshot, filename, remote_indexes[filename])
            return str(snapshot / filename)
        target = snapshot / filename
        if not target.is_file():
            raise EntryNotFoundError(f"missing {filename}")
        return str(target)

    def fake_get_paths_info(repo_id, paths, *, revision=None, **kwargs):
        assert repo_id == repository
        assert revision == COMMIT
        path_queries.append(list(paths))
        return [
            RepoFile(path=path, size=remote_sizes[path], oid="a" * 40)
            for path in paths if path in remote_sizes
        ]

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(huggingface_hub, "get_paths_info", fake_get_paths_info)

    model = resolve(f"{repository}@{COMMIT}", tmp_path / "hub", recipes=(_recipe(),))

    assert model.checkpoint.alias == "sdxl-toy"
    assert model.checkpoint.revision == COMMIT
    assert model.checkpoint.stored_bytes == 10 + 20 + 30 + 40 + 50
    # Only config.json (404), model_index.json, and the 3 existing indexes are requested (zero 404 index probes).
    assert downloads == [
        "config.json",
        "model_index.json",
        "unet/diffusion_pytorch_model.safetensors.index.json",
        "text_encoder/model.safetensors.index.json",
        "text_encoder_3/model.safetensors.index.json",
    ]
    assert not any(path.endswith(".safetensors") for path in downloads)
    # First get_paths_info call is the single batched component discovery call.
    assert "unet/diffusion_pytorch_model.safetensors.index.json" in path_queries[0]
    assert "vae/diffusion_pytorch_model.safetensors" in path_queries[0]


def test_warm_cached_hub_diffusers_snapshot_resolves_offline_without_paths_info(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError

    repository = "other/Warm-Diffusers"
    snapshot = tmp_path / "hub" / "models--other--Warm-Diffusers" / "snapshots" / COMMIT
    snapshot.mkdir(parents=True)
    (snapshot / "model_index.json").write_text(json.dumps({
        "_class_name": "ZImagePipeline",
        "transformer": ["diffusers", "ZImageTransformer2DModel"],
        "text_encoder": ["transformers", "Qwen3Model"],
        "vae": ["diffusers", "AutoencoderKL"],
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "tokenizer": ["transformers", "Qwen2Tokenizer"],
    }))
    expected = _write_index(
        snapshot / "transformer", "diffusion_pytorch_model",
        {"diffusion_pytorch_model-00001-of-00001.safetensors": 100},
    )
    (snapshot / "transformer/config.json").write_text("{}")
    expected += _write_index(snapshot / "text_encoder", "model", {"model-00001-of-00001.safetensors": 60})
    (snapshot / "text_encoder/config.json").write_text("{}")
    (snapshot / "vae").mkdir()
    (snapshot / "vae/config.json").write_text("{}")
    (snapshot / "vae/diffusion_pytorch_model.safetensors").write_bytes(b"\x01" * 25)
    expected += 25
    (snapshot / "scheduler").mkdir()
    (snapshot / "scheduler/scheduler_config.json").write_text("{}")
    (snapshot / "tokenizer").mkdir()
    (snapshot / "tokenizer/tokenizer_config.json").write_text("{}")

    def fake_download(repo_id, filename, *, revision=None, cache_dir=None):
        target = snapshot / filename
        if not target.is_file():
            raise EntryNotFoundError(f"missing {filename}")
        return str(target)

    def unexpected_paths_info(*args, **kwargs):
        raise AssertionError("warm-cached Hub Diffusers snapshot must not call get_paths_info")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(huggingface_hub, "get_paths_info", unexpected_paths_info)

    model = resolve(f"{repository}@{COMMIT}", tmp_path / "hub", recipes=(_recipe(),))
    assert model.checkpoint.alias == "diffusers-toy"
    assert model.checkpoint.stored_bytes == expected
    assert model.cached(tmp_path / "hub")
    model.verify(tmp_path / "hub", complete=True)


def test_hub_config_json_precedence_skips_model_index_and_component_probes(tmp_path, monkeypatch):
    import huggingface_hub

    repository = "other/Plain-Toy"
    snapshot = tmp_path / "hub" / "models--other--Plain-Toy" / "snapshots" / COMMIT
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text(json.dumps({"architectures": ["PlainToyArch"]}))
    (snapshot / "model_index.json").write_text(json.dumps({"_class_name": "ZImagePipeline"}))
    (snapshot / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 321},
        "weight_map": {"weight": "model.safetensors"},
    }))
    downloads = []

    def fake_download(repo_id, filename, *, revision=None, cache_dir=None):
        downloads.append(filename)
        return str(snapshot / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)

    model = resolve(f"{repository}@{COMMIT}", tmp_path / "hub", recipes=(_recipe(),))

    assert model.checkpoint.alias == "plain-toy"
    assert model.checkpoint.stored_bytes == 321
    assert downloads == ["config.json", "model.safetensors.index.json"]


@pytest.mark.parametrize("document,expected_error", [
    ("{}", "has no readable model_index.json architecture"),
    (json.dumps({"_class_name": "UnknownDiffusionPipeline"}), "no recipe supports architecture"),
])
def test_hub_malformed_or_unsupported_model_index_makes_no_component_downloads_or_size_queries(
    tmp_path, monkeypatch, document, expected_error,
):
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError

    repository = "other/Broken-Diffusers"
    snapshot = tmp_path / "hub" / "models--other--Broken-Diffusers" / "snapshots" / COMMIT
    snapshot.mkdir(parents=True)
    (snapshot / "model_index.json").write_text(document)
    downloads = []

    def fake_download(repo_id, filename, *, revision=None, cache_dir=None):
        downloads.append(filename)
        target = snapshot / filename
        if not target.is_file():
            raise EntryNotFoundError(f"missing {filename}")
        return str(target)

    def unexpected_paths_info(*args, **kwargs):
        raise AssertionError("weight sizes must not be queried before recipe matching succeeds")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(huggingface_hub, "get_paths_info", unexpected_paths_info)

    with pytest.raises(UsageError, match=expected_error):
        resolve(f"{repository}@{COMMIT}", tmp_path / "hub", recipes=(_recipe(),))
    assert downloads == ["config.json", "model_index.json"]


def test_hub_root_overlay_does_not_bypass_allow_model_index_false(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError

    overlay = CheckpointOverlay(
        manifest="overlay.manifest",
        schema="toy-overlay/1",
        assets_subdir="",
        required_files=("sidecar.bin",),
    )
    overlay_checkpoint = Checkpoint(
        alias="overlay-toy",
        repository="example/Overlay-Toy",
        revision="4" * 40,
        architecture="ZImagePipeline",
        stored_bytes=2048,
        device_bytes=2048,
        overlay=overlay,
    )
    recipe = Recipe(
        name="overlay_only",
        served_model_name="Overlay-Only",
        checkpoints=(overlay_checkpoint,),
        context=32768,
        page_tokens=128,
        ranks=MappingProxyType({1: RankCosts(1 << 20, 1 << 20, 1 << 28)}),
        prepare=lambda *args, **kwargs: None,
        usage=lambda prepared: (),
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=0.95, top_k=20),
    )

    repository = "other/Root-Overlay-Diffusers"
    snapshot = tmp_path / "hub" / "models--other--Root-Overlay-Diffusers" / "snapshots" / COMMIT
    snapshot.mkdir(parents=True)
    (snapshot / "model_index.json").write_text(json.dumps({"_class_name": "ZImagePipeline"}))
    (snapshot / "overlay.manifest").write_text(json.dumps({
        "schema": "toy-overlay/1",
        "files": [{"path": "sidecar.bin", "bytes": 16}],
    }))
    # Even if a root safetensors index exists, root overlay MUST require carrier config.json.
    (snapshot / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 64},
        "weight_map": {"w": "model.safetensors"},
    }))

    with pytest.raises(FileNotFoundError):
        _checkpoint_architectures(snapshot / "model_index.json", allow_model_index=False)

    def fake_download(repo_id, filename, *, revision=None, cache_dir=None):
        target = snapshot / filename
        if not target.is_file():
            raise EntryNotFoundError(f"missing {filename}")
        return str(target)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)

    with pytest.raises(UsageError, match="declares overlay toy-overlay/1 but lacks carrier metadata"):
        resolve(f"{repository}@{COMMIT}", tmp_path / "hub", recipes=(recipe,))


def test_csf_container_takes_precedence_over_root_model_index_in_resolve_cached_and_verify(tmp_path):
    import hashlib
    import struct

    root = tmp_path / "csf-with-model-index"
    metadata = root / "metadata"
    tensors = root / "tensors"
    metadata.mkdir(parents=True)
    tensors.mkdir(parents=True)

    # Build a minimal valid safetensors shard inside tensors/.
    shard_name = "model-00001-of-00001.safetensors"
    header = json.dumps({"embed.weight": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]}}).encode()
    shard_bytes = struct.pack("<Q", len(header)) + header + bytes(8)
    (tensors / shard_name).write_bytes(shard_bytes)

    meta_files = {
        "config.json": json.dumps({"architectures": ["PlainToyArch"]}).encode(),
        "tokenizer.json": b"{}",
        "tokenizer_config.json": b"{}",
        "model.safetensors.index.json": json.dumps({"weight_map": {"embed.weight": shard_name}}).encode(),
    }
    meta_hashes = {}
    for name, raw in meta_files.items():
        (metadata / name).write_bytes(raw)
        meta_hashes[name] = hashlib.sha256(raw).hexdigest()

    (root / "manifest.json").write_text(json.dumps({
        "schema": "lil-mxfp4-csf-checkpoint/1",
        "codec": "row-base-offset1-u24-exceptions/1",
        "compressed_weight_file_bytes": len(shard_bytes),
        "compressed_scale_count": 0,
        "metadata_sha256": meta_hashes,
        "shards": [{"file": shard_name, "target_file_bytes": len(shard_bytes)}],
    }))
    # Add a root model_index.json declaring a missing component; CSF must take precedence.
    (root / "model_index.json").write_text(json.dumps({
        "_class_name": "ZImagePipeline",
        "transformer": ["diffusers", "MissingTransformer"],
    }))

    assert _checkpoint_architectures(root / "model_index.json") == ["ZImagePipeline"]
    model = resolve(str(root), recipes=(_recipe(),))
    assert model.checkpoint.alias == "plain-toy"
    assert model.checkpoint.stored_bytes == len(shard_bytes)
    assert model.cached(tmp_path) is True
    model.verify(tmp_path, complete=False)
    model.verify(tmp_path, complete=True)

    # Corrupt manifest.json must fail closed in verify() rather than falling back to model_index.json.
    (root / "manifest.json").write_text("{broken")
    with pytest.raises(UsageError, match="unreadable checkpoint manifest"):
        model.verify(tmp_path, complete=True)


def test_hub_cold_diffusers_batches_missing_shard_sizes_across_components(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError

    repository = "example/Cold-Batched-Diffusers"
    snapshot = tmp_path / "hub" / "models--example--Cold-Batched-Diffusers" / "snapshots" / COMMIT
    snapshot.mkdir(parents=True)
    (snapshot / "model_index.json").write_text(json.dumps({
        "_class_name": "ZImagePipeline",
        "transformer": ["diffusers", "Transformer"],
        "text_encoder": ["transformers", "TextEncoder"],
        "scheduler": ["diffusers", "Scheduler"],
    }))

    remote_indexes = {
        "transformer/diffusion_pytorch_model.safetensors.index.json": {
            "weight_map": {
                "a": "diffusion_pytorch_model-00001-of-00002.safetensors",
                "b": "diffusion_pytorch_model-00002-of-00002.safetensors",
            },
        },
        "text_encoder/model.safetensors.index.json": {
            "weight_map": {
                "c": "model-00001-of-00002.safetensors",
                "d": "model-00002-of-00002.safetensors",
            },
        },
    }
    remote_sizes = {
        "transformer/diffusion_pytorch_model.safetensors.index.json": 120,
        "text_encoder/model.safetensors.index.json": 120,
        "transformer/diffusion_pytorch_model-00001-of-00002.safetensors": 111,
        "transformer/diffusion_pytorch_model-00002-of-00002.safetensors": 222,
        "text_encoder/model-00001-of-00002.safetensors": 333,
        "text_encoder/model-00002-of-00002.safetensors": 444,
    }
    paths_info_calls: list[list[str]] = []

    def fake_download(repo_id, filename, *, revision=None, cache_dir=None):
        if filename == "model_index.json":
            return str(snapshot / "model_index.json")
        if filename in remote_indexes:
            target = snapshot / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(remote_indexes[filename]))
            return str(target)
        raise EntryNotFoundError(f"missing {filename}")

    def fake_get_paths_info(repo_id, paths, *, revision=None, **kwargs):
        paths_info_calls.append(list(paths))
        entries = []
        for path in paths:
            if path in remote_sizes:
                entries.append(SimpleNamespace(path=path, size=remote_sizes[path], lfs=None))
        return entries

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(huggingface_hub, "get_paths_info", fake_get_paths_info)

    model = resolve(f"{repository}@{COMMIT}", tmp_path / "hub", recipes=(_recipe(),))
    assert model.checkpoint.stored_bytes == 111 + 222 + 333 + 444
    # Exactly 2 get_paths_info calls total: 1 batched component discovery + 1 batched missing-shard lookup.
    assert len(paths_info_calls) == 2
    assert set(paths_info_calls[1]) == {
        "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
        "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
        "text_encoder/model-00001-of-00002.safetensors",
        "text_encoder/model-00002-of-00002.safetensors",
    }
