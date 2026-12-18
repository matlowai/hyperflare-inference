# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for declarative CheckpointOverlay declarations, resolution, verification, frontend assets, and licenses."""

from dataclasses import replace
import hashlib
import json
import pickle
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest

from ignition.cli.config import Configuration
from ignition.cli.preparation import resolve_model
from ignition.cli.serve import _publisher
from ignition.declaration import (
    Checkpoint,
    CheckpointOverlay,
    RankCosts,
    Recipe,
    SamplingDefaults,
    validate_relative_path,
)
from ignition.errors import UsageError
from ignition.preparation import checkpoint as checkpoint_mod
from ignition.preparation.checkpoint import (
    CheckpointError,
    _overlay_manifest_files,
    check_overlay,
    checkpoint_assets_root,
    read_overlay_manifest,
)
from ignition.preparation.checkpoint_source import relative_name
from ignition.preparation.frontend import prepare_frontend
from ignition.preparation.protection import License
from ignition.registry import _snapshot_cached, resolve


SAMPLE_OVERLAY = CheckpointOverlay(
    manifest="overlay-manifest.json",
    schema="example.overlay.v1",
    assets_subdir="carrier",
    required_files=("meta/transform.json",),
)


def _sample_recipe(*, overlay_first=False, overlay=SAMPLE_OVERLAY, architecture="SynthModelForCausalLM", name="synth_model"):
    plain = Checkpoint(
        alias=f"{name}-plain",
        repository=f"example/{name}-Plain",
        revision="1111111111111111111111111111111111111111",
        architecture=architecture,
        stored_bytes=10 << 30,
        device_bytes=10 << 30,
        draft_bytes=1 << 30,
    )
    tp4_ranks = MappingProxyType({4: RankCosts(1 << 20, 1 << 20, 1 << 28)})
    overlaid = Checkpoint(
        alias=f"{name}-overlay",
        repository=f"example/{name}-Overlay",
        revision="2222222222222222222222222222222222222222",
        architecture=architecture,
        stored_bytes=12 << 30,
        device_bytes=12 << 30,
        expansion_bytes=1 << 30,
        draft_bytes=2 << 30,
        ranks=tp4_ranks,
        plain_ranks=tp4_ranks,
        overlay=overlay,
    )
    checkpoints = (overlaid, plain) if overlay_first else (plain, overlaid)
    return Recipe(
        name=name,
        served_model_name="Synth-Model",
        checkpoints=checkpoints,
        context=32768,
        page_tokens=128,
        ranks=MappingProxyType({
            1: RankCosts(1 << 20, 1 << 20, 1 << 28),
            2: RankCosts(1 << 20, 1 << 20, 1 << 28),
            4: RankCosts(1 << 20, 1 << 20, 1 << 28),
        }),
        prepare=lambda *args, **kwargs: None,
        usage=lambda prepared: (),
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=0.95, top_k=20),
    )


def _write_safetensors(path: Path, payload: bytes = b"\x01" * 16) -> int:
    header = json.dumps({
        "weight": {"dtype": "U8", "shape": [len(payload)], "data_offsets": [0, len(payload)]},
    }).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)
    return len(payload)


def _build_overlay_dir(
    root: Path,
    *,
    overlay=SAMPLE_OVERLAY,
    architecture="SynthModelForCausalLM",
    manifest_doc=None,
    root_config=None,
    single_file_carrier=False,
    carrier_readme=None,
    sidecars=(("parts/part-0.bin", b"abcd"), ("parts/part-1.bin", b"efghij")),
    write_payloads=True,
):
    carrier = root / overlay.assets_subdir if overlay.assets_subdir else root
    carrier.mkdir(parents=True, exist_ok=True)
    config_text = json.dumps({"architectures": [architecture], "model_type": "synth"})
    (carrier / "config.json").write_text(config_text)
    (carrier / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>", "eos_token": "</s>"}))
    if root_config is not None and overlay.assets_subdir:
        (root / "config.json").write_text(json.dumps(root_config))
    if single_file_carrier:
        _write_safetensors(carrier / "model.safetensors", b"\x02" * 24)
        carrier_bytes = (carrier / "model.safetensors").stat().st_size
    else:
        payload_bytes = 24
        if write_payloads:
            payload_bytes = _write_safetensors(carrier / "shard-00001.safetensors", b"\x02" * 24)
        (carrier / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {"total_size": payload_bytes},
            "weight_map": {"weight": "shard-00001.safetensors"},
        }))
        carrier_bytes = payload_bytes
    if carrier_readme is not None:
        (carrier / "README.md").write_text(carrier_readme)
    if write_payloads:
        for req in overlay.required_files:
            req_path = root / req
            req_path.parent.mkdir(parents=True, exist_ok=True)
            req_path.write_text("{}")
    files_list = []
    for rel, content in sidecars:
        if write_payloads:
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        files_list.append({"path": rel, "bytes": len(content)})
    if manifest_doc is None:
        manifest_doc = {"schema": overlay.schema, "files": files_list}
    (root / overlay.manifest).write_text(json.dumps(manifest_doc))
    return root, carrier_bytes, sum(len(content) for _, content in sidecars)


@pytest.mark.parametrize("bad_path", ["", ".", "..", "/abs/file", "dir/", "a//b", "a/./b", "../escape", "a\\b"])
def test_validate_relative_path_and_relative_name_share_canonical_posix_rule(bad_path):
    with pytest.raises(ValueError):
        validate_relative_path(bad_path)
    with pytest.raises(ValueError):
        relative_name(bad_path)


@pytest.mark.parametrize("kwargs", [
    dict(manifest="", schema="v1"),
    dict(manifest="../manifest.json", schema="v1"),
    dict(manifest="manifest.json", schema=""),
    dict(manifest="manifest.json", schema="v1", assets_subdir=123),
    dict(manifest="manifest.json", schema="v1", assets_subdir="/carrier"),
    dict(manifest="manifest.json", schema="v1", assets_subdir="carrier/"),
    dict(manifest="manifest.json", schema="v1", required_files=["meta/transform.json"]),
    dict(manifest="manifest.json", schema="v1", required_files=("../secret.json",)),
])
def test_checkpoint_overlay_validation_rejects_malformed_specs(kwargs):
    with pytest.raises(ValueError):
        CheckpointOverlay(**kwargs)


def test_checkpoint_overlay_is_declarative_and_picklable():
    overlaid = Checkpoint(
        alias="picklable-overlay",
        repository="example/Picklable-Overlay",
        revision="3" * 40,
        architecture="SynthModelForCausalLM",
        stored_bytes=1024,
        device_bytes=1024,
        overlay=SAMPLE_OVERLAY,
    )
    assert pickle.loads(pickle.dumps(overlaid)) == overlaid
    assert hash(SAMPLE_OVERLAY) == hash(replace(SAMPLE_OVERLAY))
    with pytest.raises(ValueError, match="CheckpointOverlay"):
        Checkpoint(
            alias="bad-overlay",
            repository="example/Bad-Overlay",
            revision="3" * 40,
            architecture="SynthModelForCausalLM",
            stored_bytes=1024,
            device_bytes=1024,
            overlay="not-an-overlay",
        )


def test_overlay_assets_root_and_check_overlay(tmp_path):
    import ignition.preparation as prep_pkg

    # Package root keeps its minimal export surface; overlay helpers live in ignition.preparation.checkpoint.
    assert "overlay_stored_bytes" not in prep_pkg.__all__
    assert "overlay_manifest_files" not in prep_pkg.__all__
    assert not hasattr(checkpoint_mod, "overlay_stored_bytes")

    root, carrier_bytes, sidecar_bytes = _build_overlay_dir(tmp_path / "release")
    assert checkpoint_assets_root(root, SAMPLE_OVERLAY) == root / "carrier"
    assert checkpoint_assets_root(root, None) == root
    assert check_overlay(root, SAMPLE_OVERLAY) == (root / "carrier", carrier_bytes + sidecar_bytes)

    single_root, single_carrier, single_sidecars = _build_overlay_dir(
        tmp_path / "single-release", single_file_carrier=True
    )
    assert checkpoint_assets_root(single_root, SAMPLE_OVERLAY) == single_root / "carrier"
    assert check_overlay(single_root, SAMPLE_OVERLAY) == (single_root / "carrier", single_carrier + single_sidecars)

    # Speculative probe returns None on missing or mismatched schema; strict checkpoint_assets_root fails closed.
    plain = tmp_path / "plain"
    plain.mkdir()
    assert read_overlay_manifest(plain, SAMPLE_OVERLAY) is None
    with pytest.raises(CheckpointError, match="missing overlay manifest"):
        checkpoint_assets_root(plain, SAMPLE_OVERLAY)

    other = tmp_path / "other-schema"
    other.mkdir()
    (other / SAMPLE_OVERLAY.manifest).write_text(json.dumps({"schema": "other.overlay.v1"}))
    assert read_overlay_manifest(other, SAMPLE_OVERLAY) is None
    with pytest.raises(CheckpointError, match="does not declare schema"):
        checkpoint_assets_root(other, SAMPLE_OVERLAY)

    # Strict failure also applies to root-carrier overlays (assets_subdir="").
    root_overlay = CheckpointOverlay(manifest="root-overlay.json", schema="example.root.v1", assets_subdir="")
    with pytest.raises(CheckpointError, match="missing overlay manifest"):
        checkpoint_assets_root(plain, root_overlay)
    (other / root_overlay.manifest).write_text(json.dumps({"schema": root_overlay.schema}))
    with pytest.raises(CheckpointError, match="lacks safetensors assets"):
        checkpoint_assets_root(other, root_overlay)

    # Invalid argument types raise TypeError.
    with pytest.raises(TypeError, match="CheckpointOverlay"):
        read_overlay_manifest(root, "not-an-overlay")
    with pytest.raises(TypeError, match="CheckpointOverlay"):
        checkpoint_assets_root(root, "not-an-overlay")
    with pytest.raises(TypeError, match="mapping"):
        checkpoint_assets_root(root, SAMPLE_OVERLAY, manifest=["bad"])

    no_carrier = tmp_path / "no-carrier-index"
    no_carrier.mkdir()
    (no_carrier / SAMPLE_OVERLAY.manifest).write_text(json.dumps({"schema": SAMPLE_OVERLAY.schema}))
    with pytest.raises(CheckpointError, match="lacks safetensors assets"):
        checkpoint_assets_root(no_carrier, SAMPLE_OVERLAY)

    corrupt = tmp_path / "corrupt"
    corrupt.mkdir()
    (corrupt / SAMPLE_OVERLAY.manifest).write_text("{not json")
    with pytest.raises(CheckpointError):
        checkpoint_assets_root(corrupt, SAMPLE_OVERLAY)

    non_object = tmp_path / "non-object"
    non_object.mkdir()
    (non_object / SAMPLE_OVERLAY.manifest).write_text("[]")
    with pytest.raises(CheckpointError, match="JSON object"):
        read_overlay_manifest(non_object, SAMPLE_OVERLAY)


def test_overlay_resolution_assets_subdir_precedence_and_frontend_wiring(tmp_path):
    recipe = _sample_recipe(overlay_first=True)
    overlaid, plain = recipe.checkpoints
    hub_cache = tmp_path / "hub-cache"

    # Alias and pinned repository resolution preserve declared checkpoint identity.
    for name in (
        "synth_model-overlay",
        "example/synth_model-Overlay",
        "example/synth_model-Overlay@" + overlaid.revision,
    ):
        resolved = resolve(name, recipes=(recipe,))
        assert resolved.checkpoint is overlaid
        assert resolved.checkpoint.overlay is SAMPLE_OVERLAY

    # Carrier-only config/tokenizer layout resolves, verifies, exposes assets(), and runs prepare_frontend().
    release, carrier_bytes, sidecar_bytes = _build_overlay_dir(tmp_path / "carrier-cfg-only")
    assert not (release / "config.json").exists()
    assert not (release / "tokenizer_config.json").exists()
    model = resolve(str(release), recipes=(recipe,))
    assert model.directory == release.resolve()
    assert model.checkpoint.alias == "synth_model-overlay"
    assert model.checkpoint.stored_bytes == carrier_bytes + sidecar_bytes
    assert model.checkpoint.draft_bytes == overlaid.draft_bytes
    assert model.recipe.checkpoint_tensor_parallel(model.checkpoint) == (4,)
    assert model.cached(hub_cache) is True
    model.verify(hub_cache)
    assert model.assets(hub_cache) == release.resolve() / "carrier"
    frontend = prepare_frontend(model.snapshot(hub_cache), eos_token_ids=[2], overlay=model.checkpoint.overlay)
    assert frontend["eos_token_ids"] == [2]

    # When both root/config.json and carrier/config.json exist, overlay resolution reads carrier/config.json.
    both_cfgs, _, _ = _build_overlay_dir(
        tmp_path / "both-configs",
        root_config={"architectures": ["WrongRootArchitecture"]},
    )
    resolved_both = resolve(str(both_cfgs), recipes=(recipe,))
    assert resolved_both.checkpoint.alias == "synth_model-overlay"

    # Plain directory matches the plain checkpoint even when the overlay checkpoint is listed first.
    plain_dir = tmp_path / "plain-dir"
    plain_dir.mkdir()
    (plain_dir / "config.json").write_text(json.dumps({"architectures": ["SynthModelForCausalLM"]}))
    plain_model = resolve(str(plain_dir), recipes=(recipe,))
    assert plain_model.checkpoint.alias == "synth_model-plain"
    assert plain_model.checkpoint.overlay is None
    assert plain_model.checkpoint.stored_bytes == plain.stored_bytes

    # Unrelated manifest schema does not divert plain directory resolution.
    (plain_dir / SAMPLE_OVERLAY.manifest).write_text(json.dumps({"schema": "unrelated.overlay.v9"}))
    assert resolve(str(plain_dir), recipes=(recipe,)).checkpoint.alias == "synth_model-plain"

    # Hub-cache symlinked overlay snapshot: pre-download verify passes; cached symlink passes cached/verify.
    by_alias = resolve("synth_model-overlay", hub_cache, recipes=(recipe,))
    assert by_alias.cached(hub_cache) is False
    by_alias.verify(hub_cache)
    snapshot = by_alias.snapshot(hub_cache)
    snapshot.parent.mkdir(parents=True)
    snapshot.symlink_to(release)
    assert by_alias.cached(hub_cache) is True
    by_alias.verify(hub_cache, complete=True)
    assert by_alias.assets(hub_cache) == snapshot / "carrier"


def test_overlay_operations_parse_manifest_once_per_call(tmp_path, monkeypatch):
    recipe = _sample_recipe()
    release, _, _ = _build_overlay_dir(tmp_path / "single-parse")
    reads = []
    original_read = checkpoint_mod._read_manifest_json

    def counting_read(path):
        reads.append(path)
        return original_read(path)

    monkeypatch.setattr(checkpoint_mod, "_read_manifest_json", counting_read)

    model = resolve(str(release), recipes=(recipe,))
    assert len(reads) == 1

    reads.clear()
    assert model.cached(tmp_path / "hub") is True
    assert len(reads) == 1

    reads.clear()
    model.verify(tmp_path / "hub")
    assert len(reads) == 1


def test_csf_container_takes_precedence_over_overlay_detection(tmp_path):
    recipe = _sample_recipe(overlay_first=True)
    root, _, _ = _build_overlay_dir(tmp_path / "csf-plus-overlay")
    metadata = root / "metadata"
    metadata.mkdir()
    config = json.dumps({"architectures": ["SynthModelForCausalLM"]}).encode()
    (metadata / "config.json").write_bytes(config)
    (root / "manifest.json").write_text(json.dumps({
        "schema": "lil-mxfp4-csf-checkpoint/1",
        "compressed_weight_file_bytes": 4096,
        "metadata_sha256": {"config.json": hashlib.sha256(config).hexdigest()},
    }))

    model = resolve(str(root), recipes=(recipe,))
    assert model.checkpoint.alias == "synth_model-plain"
    assert model.checkpoint.overlay is None
    assert model.checkpoint.stored_bytes == 4096


def test_overlay_and_plain_cached_verify_agree_on_damage_truncation_and_shard_paths(tmp_path):
    recipe = _sample_recipe()

    # Unreadable manifest never falls back to a plain checkpoint.
    corrupt, _, _ = _build_overlay_dir(tmp_path / "corrupt-release")
    (corrupt / SAMPLE_OVERLAY.manifest).write_text("{broken")
    with pytest.raises(UsageError, match="unreadable overlay manifest"):
        resolve(str(corrupt), recipes=(recipe,))
    assert _snapshot_cached(corrupt, SAMPLE_OVERLAY) is False

    # Missing required file, missing/short sidecar, missing/zero-byte carrier shard, escaping shard path,
    # non-safetensors shard, and unhashable weight_map value all cause cached() == False and verify() to fail
    # with diagnostic file names.
    expected_patterns = {
        "missing-required": r"meta/transform\.json",
        "missing-sidecar": r"parts/part-1\.bin",
        "short-sidecar": r"parts/part-1\.bin.*expected 6 bytes, got 5",
        "missing-carrier-shard": r"shard-00001\.safetensors",
        "truncated-carrier-shard": r"shard-00001\.safetensors",
        "escaping-carrier-shard": r"\.\./escape\.safetensors",
        "non-safetensors-shard": r"weights\.bin",
        "unhashable-weight-map-value": r"invalid carrier shard path",
    }
    for damage, pattern in expected_patterns.items():
        root, _, _ = _build_overlay_dir(tmp_path / damage)
        model = resolve(str(root), recipes=(recipe,))
        if damage == "missing-required":
            (root / "meta" / "transform.json").unlink()
        elif damage == "missing-sidecar":
            (root / "parts" / "part-1.bin").unlink()
        elif damage == "short-sidecar":
            (root / "parts" / "part-1.bin").write_bytes(b"short")
        elif damage == "missing-carrier-shard":
            (root / "carrier" / "shard-00001.safetensors").unlink()
        elif damage == "truncated-carrier-shard":
            (root / "carrier" / "shard-00001.safetensors").write_bytes(b"")
        elif damage == "escaping-carrier-shard":
            (root / "carrier" / "model.safetensors.index.json").write_text(json.dumps({
                "metadata": {"total_size": 24},
                "weight_map": {"weight": "../escape.safetensors"},
            }))
        elif damage == "non-safetensors-shard":
            (root / "carrier" / "model.safetensors.index.json").write_text(json.dumps({
                "metadata": {"total_size": 24},
                "weight_map": {"weight": "weights.bin"},
            }))
        else:
            (root / "carrier" / "model.safetensors.index.json").write_text(json.dumps({
                "metadata": {"total_size": 24},
                "weight_map": {"weight": ["shard-00001.safetensors"]},
            }))
        assert model.cached(tmp_path) is False
        with pytest.raises(UsageError, match=pattern):
            model.verify(tmp_path)

    # Combined missing and size-mismatched sidecars report both lists in check_overlay.
    both_bad, _, _ = _build_overlay_dir(tmp_path / "both-missing-and-short")
    (both_bad / "parts" / "part-0.bin").unlink()
    (both_bad / "parts" / "part-1.bin").write_bytes(b"x")
    with pytest.raises(CheckpointError, match=r"missing: parts/part-0\.bin; size mismatch: parts/part-1\.bin"):
        check_overlay(both_bad, SAMPLE_OVERLAY)

    # Escaping shard path on a plain indexed checkpoint is also rejected by _snapshot_cached.
    plain_escape = tmp_path / "plain-escape"
    plain_escape.mkdir()
    (plain_escape / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 24},
        "weight_map": {"weight": "../escape.safetensors"},
    }))
    assert _snapshot_cached(plain_escape) is False

    # Generic manifest file-list checks reject absent/empty lists, duplicates, respelled/escaping paths, and non-positive bytes.
    with pytest.raises(CheckpointError, match="nonempty list"):
        _overlay_manifest_files({"schema": SAMPLE_OVERLAY.schema})
    for bad_files in (
        [],
        [{"path": "parts/part-0.bin", "bytes": 4}, {"path": "parts/part-0.bin", "bytes": 4}],
        [{"path": "parts/./part-0.bin", "bytes": 4}],
        [{"path": "../escape.bin", "bytes": 4}],
        [{"path": "parts/part-0.bin", "bytes": 0}],
        [{"path": "parts/part-0.bin", "bytes": True}],
    ):
        with pytest.raises(CheckpointError):
            _overlay_manifest_files({"schema": SAMPLE_OVERLAY.schema, "files": bad_files})

    # Pre-download remote verify allows an empty/interrupted snapshot directory, while complete=True rejects it;
    # a wrong manifest schema is rejected in both modes.
    hub_cache = tmp_path / "bad-hub"
    by_alias = resolve("synth_model-overlay", hub_cache, recipes=(recipe,))
    snap = by_alias.snapshot(hub_cache)
    snap.mkdir(parents=True)
    by_alias.verify(hub_cache)
    with pytest.raises(UsageError, match="missing overlay manifest"):
        by_alias.verify(hub_cache, complete=True)
    (snap / SAMPLE_OVERLAY.manifest).write_text(json.dumps({"schema": "wrong.schema.v1"}))
    with pytest.raises(UsageError, match="does not declare schema"):
        by_alias.verify(hub_cache)

    # Multiple active recipes matching the same directory with conflicting assets_subdir raise UsageError.
    valid_overlay, _, _ = _build_overlay_dir(tmp_path / "valid-conflict")
    alt_overlay = CheckpointOverlay(
        manifest=SAMPLE_OVERLAY.manifest,
        schema=SAMPLE_OVERLAY.schema,
        assets_subdir="alt_carrier",
    )
    alt_recipe = replace(_sample_recipe(overlay=alt_overlay), name="alt_synth_model")
    with pytest.raises(UsageError, match="conflicting assets_subdir"):
        resolve(str(valid_overlay), recipes=(recipe, alt_recipe))


def test_overlay_verify_rejects_missing_snapshot_when_complete_is_required(tmp_path):
    recipe = _sample_recipe()
    hub_cache = tmp_path / "missing-hub"

    # Remote overlay snapshot that does not exist yet: pre-download verify() returns cleanly,
    # while post-download verify(complete=True) must raise UsageError.
    by_alias = resolve("synth_model-overlay", hub_cache, recipes=(recipe,))
    assert not by_alias.snapshot(hub_cache).exists()
    by_alias.verify(hub_cache)
    with pytest.raises(UsageError, match="missing overlay manifest"):
        by_alias.verify(hub_cache, complete=True)

    # Local overlay directory deleted after resolve(): verify() defaults to complete=True and must raise UsageError.
    local_root, _, _ = _build_overlay_dir(tmp_path / "deleted-local")
    local_model = resolve(str(local_root), recipes=(recipe,))
    shutil.rmtree(local_root)
    assert not local_model.snapshot(hub_cache).exists()
    with pytest.raises(UsageError, match="missing overlay manifest"):
        local_model.verify(hub_cache)


def test_hub_overlay_resolution_metadata_only_verify_root_carrier_and_multi_match(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError

    hub_cache = tmp_path / "hub"
    commit = "abcdef0123456789abcdef0123456789abcdef01"
    config = Configuration(tmp_path / "cfg" / "config.toml", {"paths": {"hub_cache": str(hub_cache)}}, False)

    # Case 1: Metadata-only Hub snapshot (no shards/sidecars/required files yet) with stray root config/index.
    # resolve_model() must succeed before fetch(), report cached()==False, and reject verify(complete=True).
    snap_sub = hub_cache / "models--other--Overlay-Repo" / "snapshots" / commit
    _, carrier_bytes, sidecar_bytes = _build_overlay_dir(
        snap_sub,
        root_config={"architectures": ["SynthModelForCausalLM"]},
        write_payloads=False,
    )
    # Stray root index would misclassify this repo as plain if root metadata were checked first.
    (snap_sub / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 999},
        "weight_map": {"weight": "root.safetensors"},
    }))

    # Case 2: Undeclared Hub overlay repo with assets_subdir="" (root carrier + sidecars).
    root_overlay = CheckpointOverlay(manifest="root-overlay.json", schema="example.root-overlay.v2", assets_subdir="")
    snap_root_carrier = hub_cache / "models--other--Root-Overlay" / "snapshots" / commit
    _, root_carrier_bytes, root_sidecar_bytes = _build_overlay_dir(
        snap_root_carrier,
        overlay=root_overlay,
        write_payloads=False,
    )

    # Case 3: Matching overlay manifest whose carrier metadata is missing must raise UsageError, never fall back.
    snap_broken = hub_cache / "models--other--Broken-Overlay" / "snapshots" / commit
    snap_broken.mkdir(parents=True)
    (snap_broken / SAMPLE_OVERLAY.manifest).write_text(json.dumps({
        "schema": SAMPLE_OVERLAY.schema,
        "files": [{"path": "parts/part-0.bin", "bytes": 4}],
    }))
    (snap_broken / "config.json").write_text(json.dumps({"architectures": ["SynthModelForCausalLM"]}))
    (snap_broken / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 999},
        "weight_map": {"weight": "root.safetensors"},
    }))

    # Case 4: Two overlays sharing manifest/schema/assets_subdir with different architectures: all matched overlays reach _supporting.
    second_overlay = CheckpointOverlay(
        manifest=SAMPLE_OVERLAY.manifest,
        schema=SAMPLE_OVERLAY.schema,
        assets_subdir=SAMPLE_OVERLAY.assets_subdir,
        required_files=("meta/other.json",),
    )
    snap_second_arch = hub_cache / "models--other--Second-Arch" / "snapshots" / commit
    _, second_carrier, second_sidecars = _build_overlay_dir(
        snap_second_arch,
        overlay=second_overlay,
        architecture="SecondSynthArch",
        write_payloads=False,
    )

    # Case 5: Undeclared plain repo for a non-overlay architecture fetches config.json first with zero overlay probes.
    plain_only_recipe = Recipe(
        name="plain_only",
        served_model_name="Plain-Only",
        checkpoints=(Checkpoint(
            alias="plain-only",
            repository="example/Plain-Only",
            revision="3" * 40,
            architecture="PlainOnlyArch",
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
    snap_plain_only = hub_cache / "models--other--Plain-Only" / "snapshots" / commit
    snap_plain_only.mkdir(parents=True)
    (snap_plain_only / "config.json").write_text(json.dumps({"architectures": ["PlainOnlyArch"]}))
    (snap_plain_only / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 512},
        "weight_map": {"weight": "shard.safetensors"},
    }))

    repo_dirs = {
        "example/synth_model-Overlay": snap_sub,
        "other/Overlay-Repo": snap_sub,
        "other/Root-Overlay": snap_root_carrier,
        "other/Broken-Overlay": snap_broken,
        "other/Second-Arch": snap_second_arch,
        "other/Plain-Only": snap_plain_only,
    }
    requests = []

    def fake_download(repo_id, filename, *, revision=None, cache_dir=None):
        requests.append((repo_id, filename))
        target = repo_dirs[repo_id] / filename
        if not target.is_file():
            raise EntryNotFoundError(f"missing {filename}")
        return str(target)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)

    recipe1 = _sample_recipe()
    recipe2 = _sample_recipe(overlay=second_overlay, architecture="SecondSynthArch", name="second_synth")
    recipe_root = _sample_recipe(overlay=root_overlay, name="root_synth")
    all_recipes = (recipe1, recipe2, recipe_root, plain_only_recipe)

    # Plain non-overlay architecture fetches config.json first and never probes any overlay manifest.
    requests.clear()
    plain_hub = resolve(f"other/Plain-Only@{commit}", hub_cache, recipes=all_recipes)
    assert plain_hub.checkpoint.overlay is None
    assert plain_hub.checkpoint.stored_bytes == 512
    assert requests == [("other/Plain-Only", "config.json"), ("other/Plain-Only", "model.safetensors.index.json")]

    # resolve_model() on metadata-only Hub overlay snapshot succeeds pre-download and enforces completeness post-download.
    model = resolve_model(config, f"other/Overlay-Repo@{commit}", recipes=(recipe1,))
    assert model.directory is None
    assert model.checkpoint.revision == commit
    assert model.checkpoint.overlay is SAMPLE_OVERLAY
    assert model.checkpoint.stored_bytes == carrier_bytes + sidecar_bytes
    assert model.cached(hub_cache) is False
    with pytest.raises(UsageError):
        model.verify(hub_cache, complete=True)

    # Declared overlay repo at non-pinned revision resolves as overlay with carrier + sidecars.
    pinned_alt = resolve(f"example/synth_model-Overlay@{commit}", hub_cache, recipes=(recipe1,))
    assert pinned_alt.checkpoint.overlay is SAMPLE_OVERLAY
    assert pinned_alt.checkpoint.stored_bytes == carrier_bytes + sidecar_bytes

    # Root-carrier overlay (assets_subdir="") is detected instead of misclassified as plain.
    root_model = resolve(f"other/Root-Overlay@{commit}", hub_cache, recipes=(recipe_root,))
    assert root_model.checkpoint.overlay is root_overlay
    assert root_model.checkpoint.stored_bytes == root_carrier_bytes + root_sidecar_bytes

    # Broken overlay declaring schema without carrier metadata raises UsageError instead of falling back to root.
    with pytest.raises(UsageError, match="lacks carrier metadata"):
        resolve(f"other/Broken-Overlay@{commit}", hub_cache, recipes=(recipe1,))

    # Second matched overlay with matching architecture is selected cleanly by _supporting.
    second_model = resolve(f"other/Second-Arch@{commit}", hub_cache, recipes=all_recipes)
    assert second_model.checkpoint.overlay is second_overlay
    assert second_model.checkpoint.stored_bytes == second_carrier + second_sidecars


def test_overlay_requires_manifest_files_inventory_across_local_and_hub(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError

    minimal = CheckpointOverlay(
        manifest="overlay.json",
        schema="example.minimal.v1",
        assets_subdir="",
        required_files=(),
    )
    recipe = _sample_recipe(overlay=minimal, name="minimal_overlay")
    root = tmp_path / "missing-files-key"
    root.mkdir()
    (root / "config.json").write_text(json.dumps({"architectures": ["SynthModelForCausalLM"]}))
    payload_bytes = _write_safetensors(root / "weights.safetensors", b"\x03" * 32)
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": payload_bytes},
        "weight_map": {"weight": "weights.safetensors"},
    }))
    (root / "overlay.json").write_text(json.dumps({"schema": minimal.schema}))

    with pytest.raises(CheckpointError, match="nonempty list"):
        check_overlay(root, minimal, complete=True)
    with pytest.raises(CheckpointError, match="nonempty list"):
        check_overlay(root, minimal, complete=False)
    assert _snapshot_cached(root, minimal) is False
    with pytest.raises(UsageError, match="nonempty list"):
        resolve(str(root), recipes=(recipe,))

    hub_cache = tmp_path / "hub"
    by_alias = resolve("minimal_overlay-overlay", hub_cache, recipes=(recipe,))
    snap = by_alias.snapshot(hub_cache)
    snap.parent.mkdir(parents=True)
    snap.symlink_to(root)
    assert by_alias.cached(hub_cache) is False
    with pytest.raises(UsageError, match="nonempty list"):
        by_alias.verify(hub_cache, complete=True)
    with pytest.raises(UsageError, match="nonempty list"):
        by_alias.verify(hub_cache, complete=False)

    # Hub resolution also rejects manifests omitting 'files'.
    commit = "1234567890abcdef1234567890abcdef12345678"
    hub_snap = hub_cache / "models--other--NoFiles" / "snapshots" / commit
    hub_snap.parent.mkdir(parents=True, exist_ok=True)
    hub_snap.symlink_to(root)

    def fake_download(repo_id, filename, *, revision=None, cache_dir=None):
        target = hub_snap / filename
        if not target.is_file():
            raise EntryNotFoundError(f"missing {filename}")
        return str(target)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    with pytest.raises(UsageError, match="nonempty list"):
        resolve(f"other/NoFiles@{commit}", hub_cache, recipes=(recipe,))

    # Adding a valid 'files' list makes root-carrier overlay validation enforce sidecar presence and sizes.
    (root / "sidecar.bin").write_bytes(b"12345678")
    (root / "overlay.json").write_text(json.dumps({
        "schema": minimal.schema,
        "files": [{"path": "sidecar.bin", "bytes": 8}],
    }))
    resolved = resolve(str(root), recipes=(recipe,))
    assert resolved.checkpoint.stored_bytes == payload_bytes + 8
    assert resolved.cached(hub_cache) is True
    resolved.verify(hub_cache, complete=True)
    (root / "sidecar.bin").write_bytes(b"123")
    assert resolved.cached(hub_cache) is False
    with pytest.raises(UsageError, match=r"sidecar\.bin.*expected 8 bytes, got 3"):
        resolved.verify(hub_cache, complete=True)


def test_fail_closed_overlay_assets_publisher_and_prepare_frontend(tmp_path):
    recipe = _sample_recipe()
    card = "---\nlicense: apache-2.0\n---\n# Synthetic Carrier\n"
    root_card = "---\nlicense: mit\n---\n# Wrong Root License\n"
    config = Configuration(tmp_path / "cfg" / "config.toml", {}, False)
    args = SimpleNamespace(official_source=None)
    hub_cache = tmp_path / "hub"

    # Deleting overlay.manifest or changing its schema must fail closed in assets(), _publisher(), and prepare_frontend()
    # even when root README.md, config.json, and tokenizer_config.json are present.
    for mutation, pattern in (
        ("delete-manifest", "missing overlay manifest"),
        ("wrong-schema", "does not declare schema"),
    ):
        release, _, _ = _build_overlay_dir(
            tmp_path / mutation,
            carrier_readme=card,
            root_config={"architectures": ["SynthModelForCausalLM"]},
        )
        (release / "README.md").write_text(root_card)
        (release / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<root>", "eos_token": "</root>"}))
        model = resolve(str(release), recipes=(recipe,))
        if mutation == "delete-manifest":
            (release / SAMPLE_OVERLAY.manifest).unlink()
        else:
            (release / SAMPLE_OVERLAY.manifest).write_text(json.dumps({"schema": "other.overlay.v9"}))
        with pytest.raises(UsageError, match=pattern):
            model.assets(hub_cache)
        with pytest.raises(UsageError, match=pattern):
            _publisher(config, args, model, hub_cache)
        with pytest.raises(CheckpointError, match=pattern):
            prepare_frontend(release, eos_token_ids=[2], overlay=SAMPLE_OVERLAY)

    # prepare_frontend rejects non-CheckpointOverlay values with TypeError.
    valid, _, _ = _build_overlay_dir(tmp_path / "frontend-type-check")
    with pytest.raises(TypeError, match="CheckpointOverlay"):
        prepare_frontend(valid, eos_token_ids=[2], overlay="not-an-overlay")


def test_declared_repo_non_pinned_revision_matches_all_overlays_sharing_manifest(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError

    hub_cache = tmp_path / "hub"
    rev2 = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
    overlay_a = CheckpointOverlay(
        manifest="shared-manifest.json",
        schema="example.shared.v1",
        assets_subdir="carrier",
        required_files=("meta/a.json",),
    )
    overlay_b = CheckpointOverlay(
        manifest="shared-manifest.json",
        schema="example.shared.v1",
        assets_subdir="carrier",
        required_files=("meta/b.json",),
    )
    overlay_v2 = CheckpointOverlay(
        manifest="shared-manifest.json",
        schema="example.shared.v2",
        assets_subdir="carrier",
        required_files=("meta/v2.json",),
    )
    overlay_conflict = CheckpointOverlay(
        manifest="shared-manifest.json",
        schema="example.shared.v1",
        assets_subdir="other_carrier",
    )
    overlay_distinct = CheckpointOverlay(
        manifest="second-manifest.json",
        schema="example.distinct.v1",
        assets_subdir="carrier",
    )

    recipe_a = _sample_recipe(overlay=overlay_a, architecture="ArchA", name="shared_a")
    recipe_b = _sample_recipe(overlay=overlay_b, architecture="ArchB", name="shared_b")
    recipe_v2 = _sample_recipe(overlay=overlay_v2, architecture="ArchV2", name="shared_v2")
    recipe_conflict = _sample_recipe(overlay=overlay_conflict, architecture="ArchB", name="shared_conflict")
    recipe_distinct = _sample_recipe(overlay=overlay_distinct, architecture="ArchD", name="distinct_d")
    declared_repo = recipe_a.checkpoints[1].repository

    snap_b = hub_cache / "models--example--shared-b" / "snapshots" / rev2
    _, b_carrier, b_sidecars = _build_overlay_dir(snap_b, overlay=overlay_b, architecture="ArchB", write_payloads=False)

    snap_v2 = hub_cache / "models--example--shared-v2" / "snapshots" / rev2
    _, v2_carrier, v2_sidecars = _build_overlay_dir(
        snap_v2, overlay=overlay_v2, architecture="ArchV2", write_payloads=False
    )

    snap_plain = hub_cache / "models--example--shared-plain" / "snapshots" / rev2
    snap_plain.mkdir(parents=True)
    (snap_plain / "config.json").write_text(json.dumps({"architectures": ["ArchA"]}))
    (snap_plain / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 768},
        "weight_map": {"weight": "shard.safetensors"},
    }))

    snap_distinct = hub_cache / "models--example--shared-distinct" / "snapshots" / rev2
    _, d_carrier, d_sidecars = _build_overlay_dir(
        snap_distinct, overlay=overlay_distinct, architecture="ArchD", write_payloads=False
    )

    active_snap = {"dir": snap_b}
    calls: list[tuple[str, str, str | None]] = []

    def fake_download(repo_id, filename, *, revision=None, cache_dir=None):
        calls.append((repo_id, filename, revision))
        target = active_snap["dir"] / filename
        if not target.is_file():
            raise EntryNotFoundError(f"missing {filename}")
        return str(target)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)

    # 1. Same manifest + same schema, Recipe B architecture: resolves Recipe B in 3 calls (no extra probes).
    calls.clear()
    resolved_b = resolve(f"{declared_repo}@{rev2}", hub_cache, recipes=(recipe_a, recipe_b))
    assert resolved_b.recipe is recipe_b
    assert resolved_b.checkpoint.overlay is overlay_b
    assert resolved_b.checkpoint.stored_bytes == b_carrier + b_sidecars
    assert [name for _, name, _ in calls] == [
        "shared-manifest.json",
        "carrier/config.json",
        "carrier/model.safetensors.index.json",
    ]

    # 2. Same manifest + different schema (v2): resolves Recipe V2 directly on the single manifest fetch.
    active_snap["dir"] = snap_v2
    calls.clear()
    resolved_v2 = resolve(f"{declared_repo}@{rev2}", hub_cache, recipes=(recipe_a, recipe_v2))
    assert resolved_v2.recipe is recipe_v2
    assert resolved_v2.checkpoint.overlay is overlay_v2
    assert resolved_v2.checkpoint.stored_bytes == v2_carrier + v2_sidecars
    assert [name for _, name, _ in calls] == [
        "shared-manifest.json",
        "carrier/config.json",
        "carrier/model.safetensors.index.json",
    ]

    # 3. Same manifest + conflicting assets_subdir in another recipe raises UsageError before carrier fetch.
    active_snap["dir"] = snap_b
    calls.clear()
    with pytest.raises(UsageError, match="conflicting assets_subdir"):
        resolve(f"{declared_repo}@{rev2}", hub_cache, recipes=(recipe_a, recipe_conflict))
    assert [name for _, name, _ in calls] == ["shared-manifest.json"]

    # 4. REV2 without overlay manifest resolves plain without re-probing shared-manifest.json.
    active_snap["dir"] = snap_plain
    calls.clear()
    resolved_plain = resolve(f"{declared_repo}@{rev2}", hub_cache, recipes=(recipe_a, recipe_b))
    assert resolved_plain.recipe is recipe_a
    assert resolved_plain.checkpoint.overlay is None
    assert resolved_plain.checkpoint.stored_bytes == 768
    assert [name for _, name, _ in calls] == [
        "shared-manifest.json",
        "config.json",
        "model.safetensors.index.json",
    ]

    # 5. REV2 with another recipe's distinct manifest filename falls back cleanly without re-probing shared-manifest.json.
    active_snap["dir"] = snap_distinct
    calls.clear()
    resolved_distinct = resolve(f"{declared_repo}@{rev2}", hub_cache, recipes=(recipe_a, recipe_distinct))
    assert resolved_distinct.recipe is recipe_distinct
    assert resolved_distinct.checkpoint.overlay is overlay_distinct
    assert resolved_distinct.checkpoint.stored_bytes == d_carrier + d_sidecars
    assert calls.count((declared_repo, "shared-manifest.json", rev2)) == 1


def test_hub_overlay_pins_mutable_revision_and_fails_fast_on_missing_repo_or_revision(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError

    hub_cache = tmp_path / "hub"
    commit1 = "1111111111111111111111111111111111111111"
    commit2 = "2222222222222222222222222222222222222222"

    nested_overlay = CheckpointOverlay(
        manifest="meta/overlay-manifest.json",
        schema="example.nested.v1",
        assets_subdir="carrier",
    )
    root_overlay = CheckpointOverlay(
        manifest="root-overlay.json",
        schema="example.root-pin.v1",
        assets_subdir="",
    )
    recipe_nested = _sample_recipe(overlay=nested_overlay, name="nested_pin")
    recipe_root = _sample_recipe(overlay=root_overlay, name="root_pin")

    snap1 = hub_cache / "models--other--Advancing" / "snapshots" / commit1
    (snap1 / "meta").mkdir(parents=True)
    _, c1_carrier, c1_sidecars = _build_overlay_dir(
        snap1, overlay=nested_overlay, sidecars=(("parts/p0.bin", b"1234"),), write_payloads=False
    )
    snap2 = hub_cache / "models--other--Advancing" / "snapshots" / commit2
    snap2.mkdir(parents=True)
    (snap2 / "carrier").mkdir()
    (snap2 / "carrier" / "config.json").write_text(json.dumps({"architectures": ["WrongArch"]}))
    (snap2 / "carrier" / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 999999},
        "weight_map": {"weight": "shard.safetensors"},
    }))

    snap_root1 = hub_cache / "models--other--AdvancingRoot" / "snapshots" / commit1
    _, r1_carrier, r1_sidecars = _build_overlay_dir(
        snap_root1, overlay=root_overlay, sidecars=(("parts/r0.bin", b"123456"),), write_payloads=False
    )
    snap_root2 = hub_cache / "models--other--AdvancingRoot" / "snapshots" / commit2
    snap_root2.mkdir(parents=True)
    (snap_root2 / "config.json").write_text(json.dumps({"architectures": ["SynthModelForCausalLM"]}))
    (snap_root2 / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 888888},
        "weight_map": {"weight": "shard.safetensors"},
    }))

    # Mutable revision advances from commit1 to commit2 immediately after the first download succeeds.
    state = {"branch_head": commit1, "calls": []}

    def advancing_download(repo_id, filename, *, revision=None, cache_dir=None):
        state["calls"].append((repo_id, filename, revision))
        chosen = revision if revision in (commit1, commit2) else state["branch_head"]
        if repo_id == "other/Advancing":
            base = snap1 if chosen == commit1 else snap2
        else:
            base = snap_root1 if chosen == commit1 else snap_root2
        target = base / filename
        if not target.is_file():
            raise EntryNotFoundError(f"missing {filename}")
        if revision not in (commit1, commit2):
            state["branch_head"] = commit2
        return str(target)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", advancing_download)

    # Unpinned (None) and mutable (@main) nested-manifest overlay both pin carrier fetches to commit1.
    for target_spec in ("other/Advancing", "other/Advancing@main"):
        state["branch_head"] = commit1
        state["calls"].clear()
        model = resolve(target_spec, hub_cache, recipes=(recipe_nested,))
        assert model.checkpoint.revision == commit1
        assert model.checkpoint.stored_bytes == c1_carrier + c1_sidecars
        carrier_revisions = [rev for _, fname, rev in state["calls"] if fname.startswith("carrier/")]
        assert carrier_revisions == [commit1, commit1]

    # Unpinned root-carrier overlay pins index and overlay manifest to commit1 after config.json resolves.
    state["branch_head"] = commit1
    state["calls"].clear()
    root_model = resolve("other/AdvancingRoot", hub_cache, recipes=(recipe_root,))
    assert root_model.checkpoint.revision == commit1
    assert root_model.checkpoint.stored_bytes == r1_carrier + r1_sidecars
    assert state["calls"] == [
        ("other/AdvancingRoot", "config.json", None),
        ("other/AdvancingRoot", "model.safetensors.index.json", commit1),
        ("other/AdvancingRoot", "root-overlay.json", commit1),
    ]

    # Case A: Declared overlay repo at mutable @main whose first probe downloads a non-matching
    # manifest at commit1 keeps subsequent root metadata fetches pinned to commit1.
    declared_root_repo = recipe_root.checkpoints[1].repository
    snap_decl1 = hub_cache / "models--declared--CaseA" / "snapshots" / commit1
    snap_decl1.mkdir(parents=True)
    (snap_decl1 / "root-overlay.json").write_text(json.dumps({"schema": "unrelated.draft.v0"}))
    (snap_decl1 / "config.json").write_text(json.dumps({"architectures": ["SynthModelForCausalLM"]}))
    (snap_decl1 / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 333},
        "weight_map": {"weight": "shard.safetensors"},
    }))
    snap_decl2 = hub_cache / "models--declared--CaseA" / "snapshots" / commit2
    _, d2_carrier, d2_sidecars = _build_overlay_dir(
        snap_decl2, overlay=root_overlay, sidecars=(("parts/d2.bin", b"12345678"),), write_payloads=False
    )

    state["branch_head"] = commit1
    state["calls"].clear()

    def case_a_download(repo_id, filename, *, revision=None, cache_dir=None):
        state["calls"].append((repo_id, filename, revision))
        chosen = revision if revision in (commit1, commit2) else state["branch_head"]
        base = snap_decl1 if chosen == commit1 else snap_decl2
        target = base / filename
        if not target.is_file():
            raise EntryNotFoundError(f"missing {filename}")
        if revision not in (commit1, commit2):
            state["branch_head"] = commit2
        return str(target)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", case_a_download)
    resolved_a = resolve(f"{declared_root_repo}@main", hub_cache, recipes=(recipe_root,))
    assert resolved_a.checkpoint.revision == commit1
    assert resolved_a.checkpoint.overlay is None
    assert resolved_a.checkpoint.stored_bytes == 333
    assert state["calls"] == [
        (declared_root_repo, "root-overlay.json", "main"),
        (declared_root_repo, "config.json", commit1),
        (declared_root_repo, "model.safetensors.index.json", commit1),
    ]

    # Case B: Declared overlay repo at mutable @main where initial repo_probe gets EntryNotFoundError
    # at commit1, then @main advances to commit2 (which adds the overlay manifest) before config.json
    # downloads: pre-pin negative cache entries are cleared once commit2 is pinned so commit2 resolves
    # atomically as an overlay.
    snap_b1 = hub_cache / "models--declared--CaseB" / "snapshots" / commit1
    snap_b1.mkdir(parents=True)
    state["branch_head"] = commit1
    state["calls"].clear()

    def case_b_download(repo_id, filename, *, revision=None, cache_dir=None):
        state["calls"].append((repo_id, filename, revision))
        chosen = revision if revision in (commit1, commit2) else state["branch_head"]
        base = snap_b1 if chosen == commit1 else snap_decl2
        target = base / filename
        if not target.is_file():
            if revision not in (commit1, commit2):
                state["branch_head"] = commit2
            raise EntryNotFoundError(f"missing {filename}")
        return str(target)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", case_b_download)
    resolved_b = resolve(f"{declared_root_repo}@main", hub_cache, recipes=(recipe_root,))
    assert resolved_b.checkpoint.revision == commit2
    assert resolved_b.checkpoint.overlay is root_overlay
    assert resolved_b.checkpoint.stored_bytes == d2_carrier + d2_sidecars
    assert state["calls"] == [
        (declared_root_repo, "root-overlay.json", "main"),
        (declared_root_repo, "config.json", "main"),
        (declared_root_repo, "model.safetensors.index.json", commit2),
        (declared_root_repo, "root-overlay.json", commit2),
    ]

    # Missing repo or missing revision fails fast in exactly 1 Hub request (no redundant probes).
    fake_response = SimpleNamespace(status_code=404, headers={}, request=None)
    for exc_cls, repo_spec in (
        (RevisionNotFoundError, f"{recipe_nested.checkpoints[1].repository}@nonexistent-ref"),
        (RepositoryNotFoundError, "other/DoesNotExist"),
        (RevisionNotFoundError, "other/Undeclared@nonexistent-ref"),
    ):
        probe_calls = []

        def failing_download(repo_id, filename, *, revision=None, cache_dir=None, exc=exc_cls):
            probe_calls.append((repo_id, filename, revision))
            raise exc(f"{repo_id}@{revision}", response=fake_response)

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", failing_download)
        with pytest.raises(UsageError, match=exc_cls.__name__):
            resolve(repo_spec, hub_cache, recipes=(recipe_nested, recipe_root))
        assert len(probe_calls) == 1


def test_overlay_inspect_replacement_receives_assets_subdir_on_local_and_hub(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError

    seen_dirs: list[Path] = []

    def inspect_fn(metadata_dir: Path, replacement: Checkpoint) -> Checkpoint | None:
        seen_dirs.append(metadata_dir)
        return None

    recipe = replace(_sample_recipe(), inspect_replacement=inspect_fn)
    release, _, _ = _build_overlay_dir(tmp_path / "inspect-local")
    resolve(str(release), recipes=(recipe,))
    assert seen_dirs == [release.resolve() / "carrier"]

    seen_dirs.clear()
    hub_cache = tmp_path / "hub"
    commit = "abcdef0123456789abcdef0123456789abcdef01"
    snap = hub_cache / "models--other--Inspect-Overlay" / "snapshots" / commit
    _build_overlay_dir(snap, write_payloads=False)

    def fake_download(repo_id, filename, *, revision=None, cache_dir=None):
        target = snap / filename
        if not target.is_file():
            raise EntryNotFoundError(f"missing {filename}")
        return str(target)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    resolve(f"other/Inspect-Overlay@{commit}", hub_cache, recipes=(recipe,))
    assert seen_dirs == [snap / "carrier"]


def test_publisher_reads_model_license_through_overlay_assets_root(tmp_path):
    recipe = _sample_recipe()
    card = "---\nlicense: apache-2.0\n---\n# Synthetic Carrier\n"
    release, _, _ = _build_overlay_dir(tmp_path / "licensed-release", carrier_readme=card)
    (release / "carrier" / "LICENSE").write_text("Apache-2.0 text")

    config = Configuration(tmp_path / "cfg" / "config.toml", {}, False)
    args = SimpleNamespace(official_source=None)

    local_model = resolve(str(release), recipes=(recipe,))
    assert _publisher(config, args, local_model, tmp_path / "hub").license == License("apache-2.0", "")

    hub_cache = tmp_path / "hub"
    repo_model = resolve("synth_model-overlay", hub_cache, recipes=(recipe,))
    snapshot = repo_model.snapshot(hub_cache)
    snapshot.parent.mkdir(parents=True)
    snapshot.symlink_to(release)
    assert _publisher(config, args, repo_model, hub_cache).license == License(
        "apache-2.0",
        f"https://huggingface.co/{repo_model.checkpoint.repository}/blob/{repo_model.checkpoint.revision}/carrier/LICENSE",
    )

    (release / "carrier" / "README.md").write_text(
        "---\nlicense: other\nlicense_name: carrier-terms\nlicense_link: TERMS.md\n---\n# Carrier\n"
    )
    assert _publisher(config, args, repo_model, hub_cache).license == License(
        "carrier-terms",
        f"https://huggingface.co/{repo_model.checkpoint.repository}/blob/{repo_model.checkpoint.revision}/carrier/TERMS.md",
    )

    # Missing carrier assets raises UsageError instead of silently reading a root README.md license.
    missing_carrier, _, _ = _build_overlay_dir(tmp_path / "missing-carrier-pub", carrier_readme=card)
    missing_carrier_model = resolve(str(missing_carrier), recipes=(recipe,))
    (missing_carrier / "README.md").write_text("---\nlicense: mit\n---\n# Wrong Root License\n")
    (missing_carrier / "carrier" / "model.safetensors.index.json").unlink()
    with pytest.raises(UsageError, match="lacks safetensors assets"):
        _publisher(config, args, missing_carrier_model, hub_cache)


def test_overlay_carrier_index_without_total_size_across_local_and_hub(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError
    from huggingface_hub.hf_api import RepoFile

    recipe = _sample_recipe()
    hub_cache = tmp_path / "hub"
    config = Configuration(tmp_path / "cfg" / "config.toml", {"paths": {"hub_cache": str(hub_cache)}}, False)

    # Local overlay whose carrier index omits metadata.total_size sums carrier shard file sizes.
    local_root, _, sidecar_bytes = _build_overlay_dir(tmp_path / "local-no-total-size")
    carrier_index = local_root / "carrier" / "model.safetensors.index.json"
    carrier_shard = local_root / "carrier" / "shard-00001.safetensors"
    carrier_index.write_text(json.dumps({"weight_map": {"weight": "shard-00001.safetensors"}}))
    carrier_file_bytes = carrier_shard.stat().st_size

    assert check_overlay(local_root, SAMPLE_OVERLAY) == (
        local_root / "carrier",
        carrier_file_bytes + sidecar_bytes,
    )
    local_model = resolve_model(config, str(local_root), recipes=(recipe,))
    assert local_model.checkpoint.stored_bytes == carrier_file_bytes + sidecar_bytes
    assert local_model.cached(hub_cache) is True

    # Missing carrier shard on a local omitted-total_size overlay fails resolve() and verify(complete=True).
    carrier_shard.unlink()
    assert local_model.cached(hub_cache) is False
    with pytest.raises(UsageError, match="shard-00001.safetensors"):
        resolve(str(local_root), recipes=(recipe,))
    with pytest.raises(UsageError, match="shard-00001.safetensors"):
        local_model.verify(hub_cache, complete=True)

    # Cold metadata-only Hub overlay omitting metadata.total_size queries prefixed carrier shard paths.
    commit = "fedcba9876543210fedcba9876543210fedcba98"
    snap = hub_cache / "models--other--Cold-Overlay" / "snapshots" / commit
    _, _, hub_sidecar_bytes = _build_overlay_dir(snap, write_payloads=False)
    (snap / "carrier" / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {"weight": "shard-00001.safetensors"}})
    )

    def fake_download(repo_id, filename, *, revision=None, cache_dir=None):
        target = snap / filename
        if not target.is_file():
            raise EntryNotFoundError(f"missing {filename}")
        return str(target)

    path_info_calls = []

    def fake_get_paths_info(repo_id, paths, *, revision=None, **kwargs):
        path_info_calls.append((repo_id, list(paths), revision))
        return [RepoFile(path="carrier/shard-00001.safetensors", size=8192, oid="e" * 40)]

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(huggingface_hub, "get_paths_info", fake_get_paths_info)

    hub_model = resolve_model(config, f"other/Cold-Overlay@{commit}", recipes=(recipe,))
    assert hub_model.directory is None
    assert hub_model.checkpoint.overlay is SAMPLE_OVERLAY
    assert hub_model.checkpoint.stored_bytes == 8192 + hub_sidecar_bytes
    assert hub_model.cached(hub_cache) is False
    assert path_info_calls == [("other/Cold-Overlay", ["carrier/shard-00001.safetensors"], commit)]
    with pytest.raises(UsageError):
        hub_model.verify(hub_cache, complete=True)

    # Malformed carrier weight_map without total_size fails pre-download verify() as well.
    (snap / "carrier" / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"weight": "../escape.safetensors"}})
    )
    with pytest.raises(UsageError, match="invalid carrier shard path"):
        hub_model.verify(hub_cache, complete=False)


def test_core_declaration_and_overlay_imports_stay_model_dependency_free():
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import ignition.declaration, ignition.registry, ignition.planning, "
            "ignition.cli.help, ignition.preparation.checkpoint; "
            "assert not {'torch', 'transformers', 'flare_heliopause'} & set(sys.modules)",
        ],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
