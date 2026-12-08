# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Payload cache conversion, combination, promotion, and native replay."""

import json
import os
from pathlib import Path
import subprocess

import pytest

from helios.tests.signing import publisher
from tests.preparation import test_core_protection as fixtures


@pytest.fixture(scope='module')
def native():
    root = Path(__file__).resolve().parents[2]
    subprocess.run(['cargo', 'build', '--manifest-path', str(root / 'helios/Cargo.toml'),
                    '--features', 'runtime-core,test-tools', '--bin', 'test_core_protection'],
                   check=True, capture_output=True, text=True)
    return root / 'helios/target/debug/test_core_protection'


def profile():
    signer = publisher()
    return {'namespace': signer.namespace, 'development': False, 'public_key': list(signer.public_key)}


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                    reason="payload fixture generation requires explicit CUDA test opt-in")
def test_payload_cache_convert_combine_and_promote(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    from ignition.preparation.core_snapshot import (
        payload_combine, payload_convert_cache, payload_form, payload_promote)

    root = Path(__file__).resolve().parents[2]
    original = tmp_path / "original"
    result = subprocess.run([
        sys.executable, str(root / "helios/tests/runtime_core_fixture.py"), str(original),
    ], cwd=root, text=True, capture_output=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    source = original / "core"
    assert payload_form(source) == "directory"

    subprocess.run([
        "cargo", "build", "--manifest-path", str(root / "helios/Cargo.toml"),
        "--no-default-features", "--features", "runtime-core,test-tools",
        "--bin", "test_runtime_core",
    ], check=True, cwd=root, timeout=180)

    def replay(artifact, name):
        import shutil
        run = tmp_path / f"run-{name}"
        shutil.copytree(artifact, run / "core")
        for fixture_file in original.iterdir():
            if fixture_file.is_file():
                shutil.copyfile(fixture_file, run / fixture_file.name)
        result = subprocess.run(
            [str(root / "helios/target/debug/test_runtime_core"), str(run)],
            cwd=root, text=True, capture_output=True, timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr
        assert "192 graph launches" in result.stdout

    cache = tmp_path / "cache"
    exported = tmp_path / "exported"
    entry = payload_convert_cache(source, cache, exported, profiles=[profile()])
    entry_path = Path(entry.entry_path)
    assert entry_path.is_dir() and entry.entry and entry.model
    assert not entry.entry.startswith("entry-")
    assert (entry_path / "model.safetensors").is_file()
    # The exported directory is a hardlink view of the committed cache entry.
    assert os.stat(exported / "model.safetensors").st_ino ==         os.stat(entry_path / "model.safetensors").st_ino
    companions = [path for path in entry_path.rglob("*.safetensors")
                  if path.name != "model.safetensors"]
    assert companions
    for companion in companions:
        relative = companion.relative_to(entry_path)
        assert os.stat(exported / relative).st_ino == os.stat(companion).st_ino
    assert payload_form(exported) == "directory"

    # A native conversion whose standalone export fails must not select the new
    # entry or disturb the prior default. Call the Pyfunction directly to bypass
    # the Python wrapper's FileExistsError preflight.
    import flare_heliopause
    ref = cache / "refs" / entry.model
    versions_before = sorted(path.name for path in (cache / "models" / entry.model).iterdir())
    assert ref.read_text().strip() == entry.entry
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "keep").write_bytes(b"keep")
    with pytest.raises(ValueError) as error:
        flare_heliopause.export_payload_convert_cache(
            str(source), str(cache), str(occupied), json.dumps([profile()]), "directory")
    assert str(error.value) == f"export destination {occupied} already exists"
    assert (occupied / "keep").read_bytes() == b"keep"
    assert ref.read_text().strip() == entry.entry
    assert sorted(path.name for path in (cache / "models" / entry.model).iterdir()) == versions_before

    replay(exported, "exported")

    # Packed and primary-file inputs are accepted directly by the shared cache
    # import, and concurrent same-minute imports reserve distinct readable names.
    from ignition.preparation.core_snapshot import convert

    packed_source = tmp_path / "source-packed.safetensors"
    convert(source, packed_source, profiles=[profile()], cache=cache, form="packed")
    packed_entry = payload_convert_cache(packed_source, cache, profiles=[profile()])
    assert Path(packed_entry.entry_path).is_dir()
    primary_entry = payload_convert_cache(
        source / "model.safetensors", cache, profiles=[profile()])
    assert Path(primary_entry.entry_path).is_dir()
    assert packed_entry.entry != primary_entry.entry
    with pytest.raises(ValueError, match="directory"):
        payload_convert_cache(source, cache, form="packed", profiles=[profile()])
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(payload_convert_cache, source, cache, profiles=[profile()]),
            pool.submit(payload_convert_cache, packed_source, cache, profiles=[profile()]),
        ]
        concurrent = [future.result() for future in futures]
    assert len({entry.entry_path for entry in concurrent}) == 2
    assert all(not entry.entry.startswith("entry-") for entry in concurrent)
    assert all(Path(entry.entry_path).is_dir() for entry in concurrent)

    combined = tmp_path / "combined"
    payload_combine([exported], combined, publisher=publisher(), profiles=[profile()],
                    accepted=publisher().namespace, target_accepted=publisher().namespace)
    assert (combined / "model.safetensors").is_file()
    assert payload_form(combined) == "directory"
    replay(combined, "combined")

    promoted = tmp_path / "promoted"
    target = {
        "namespace": publisher().namespace,
        "official_source": publisher().official_source,
        "development": False,
    }
    payload_promote(combined, promoted, publisher=publisher(), profiles=[profile()],
                    accepted=publisher().namespace, target_accepted=publisher().namespace,
                    target_publisher=target)
    assert (promoted / "model.safetensors").is_file()
    assert payload_form(promoted) == "directory"
    replay(promoted, "promoted")


def assert_native(native, path):
    result = fixtures.read(native, path, weights=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(
    not (os.environ.get("FLARE_TEST_PAYLOAD_CORE") and os.environ.get("FLARE_TEST_SOURCE_PROFILE")),
    reason="requires an actual payload core and its source publisher profile",
)
def test_payload_sign_uses_external_source_profile_namespace(native, tmp_path):
    """The source profile namespace authenticates the source; target stays distinct."""
    import subprocess
    import sys
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    source = Path(os.environ["FLARE_TEST_PAYLOAD_CORE"])
    source_profile = Path(os.environ["FLARE_TEST_SOURCE_PROFILE"])
    target_key = Ed25519PrivateKey.generate()
    key_path = tmp_path / "target-key.pem"
    key_path.write_bytes(target_key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption()))
    key_path.chmod(0o600)
    target_profile = tmp_path / "target-profile.json"
    target_profile.write_text(json.dumps([{
        "name": "Production target",
        "namespace": "production-target",
        "public_key": list(target_key.public_key().public_bytes_raw()),
        "development": False,
    }]))
    config = tmp_path / "config.toml"
    config.write_text(
        '[publishing]\nnamespace = "production-target"\n'
        'official_source = "https://huggingface.co/production-target/model"\n'
        '[paths]\ncore_cache = "' + str(tmp_path / "cache") + '"\n')
    output = tmp_path / "promoted"
    result = subprocess.run([
        sys.executable, "-m", "ignition", "sign", str(source),
        "--output", str(output), "--config", str(config),
        "--signing-key", str(key_path), "--namespace", "production-target",
        "--official-source", "https://huggingface.co/production-target/model",
        "--development-publisher", str(source_profile),
    ], cwd=Path(__file__).resolve().parents[2], text=True, capture_output=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    core = output / "model.safetensors"
    assert core.is_file()
    verified = fixtures.read(native, core, namespace="production-target",
                             weights=True, profile=target_profile)
    assert verified.returncode == 0, verified.stdout + verified.stderr


def test_payload_assemble_lcm_and_relocate_weights_cli_cpu(tmp_path):
    """Exercise Python->Heliopause LCM assembly and keyless relocate-weights without GPUs."""
    from types import SimpleNamespace
    from safetensors import safe_open
    from ignition.cli import publishing
    from ignition.preparation.core_snapshot import payload_assemble_lcm, payload_form
    from tests.preparation import payload_fixture as pf

    signer = publisher()
    src_a = pf.publish(tmp_path / "src-a", signer)
    # Publish a second TP2 deployment sharing weight bytes with TP1.
    src_b_r0 = pf.rank_source(tmp_path / "src-b" / "r0", data=b"weight-bytes")
    src_b_r1 = pf.rank_source(tmp_path / "src-b" / "r1", data=b"weight-bytes")
    src_b = tmp_path / "src-b" / "core"
    from ignition.preparation.core_file import combine
    combine(src_b, [src_b_r0, src_b_r1], [], publisher=signer)

    assembled = tmp_path / "assembled"
    report = payload_assemble_lcm(
        [src_a, src_b],
        assembled,
        publisher=signer,
        profiles=[profile()],
        accepted=signer.namespace,
        target_accepted=signer.namespace,
        fail_on_divergence=True,
    )
    assert payload_form(assembled) == "directory"
    assert report.deployments == 2
    assert report.divergences == []
    with safe_open(assembled / "model.safetensors", framework="numpy") as primary:
        assert "flare.derivations" not in primary.keys()
        manifest_before = primary.get_tensor("flare.manifest").tobytes()

    # Keyless relocation via CLI handler must keep flare.manifest byte-for-byte identical
    # and omit relocated companion files under the selected prefix.
    relocated_dir = tmp_path / "relocated"
    commit = "0123456789abcdef0123456789abcdef01234567"
    publishing.relocate_weights(
        SimpleNamespace(
            core=assembled,
            weight_repo=f"example-org/example-weights@{commit}",
            output=relocated_dir,
            prefix="deployments/",
        )
    )
    assert payload_form(relocated_dir) == "directory"
    with safe_open(relocated_dir / "model.safetensors", framework="numpy") as primary:
        assert primary.get_tensor("flare.manifest").tobytes() == manifest_before
        loc_bytes = primary.get_tensor("flare.locations").tobytes()
    locations = pf.schema()("LocationSet").FromString(loc_bytes)
    assert len(locations.external_repositories) == 1
    assert locations.external_repositories[0].repository == "example-org/example-weights"
    assert locations.external_repositories[0].commit_sha == commit
    relocated_files = [
        loc.file for loc in locations.locations if loc.external_repository_id == 1
    ]
    assert relocated_files
    for rel in relocated_files:
        assert not (relocated_dir / rel).exists()


def test_chained_relocate_weights_allocates_distinct_hint_ids_and_validates_prefix(tmp_path):
    """Two-step relocate-weights preserves flare.manifest, assigns hint ids 1 and 2, and rejects invalid prefixes."""
    from types import SimpleNamespace
    from safetensors import safe_open
    from ignition.cli import publishing
    from ignition.errors import UsageError
    from ignition.preparation.core_file import combine
    from ignition.preparation.core_snapshot import payload_assemble_lcm, payload_form, payload_relocate
    from tests.preparation import payload_fixture as pf

    signer = publisher()
    src_tp1 = pf.publish(tmp_path / "src-tp1", signer)
    src_tp2_r0 = pf.rank_source(tmp_path / "src-tp2" / "r0", data=b"tp2-rank0-weights")
    src_tp2_r1 = pf.rank_source(tmp_path / "src-tp2" / "r1", data=b"tp2-rank1-weights")
    src_tp2 = tmp_path / "src-tp2" / "core"
    combine(src_tp2, [src_tp2_r0, src_tp2_r1], [], publisher=signer)

    assembled = tmp_path / "assembled"
    payload_assemble_lcm(
        [src_tp1, src_tp2],
        assembled,
        publisher=signer,
        profiles=[profile()],
        accepted=signer.namespace,
        target_accepted=signer.namespace,
        fail_on_divergence=True,
    )
    with safe_open(assembled / "model.safetensors", framework="numpy") as primary:
        manifest_orig = primary.get_tensor("flare.manifest").tobytes()
        loc_orig = pf.schema()("LocationSet").FromString(primary.get_tensor("flare.locations").tobytes())

    companion_dirs = sorted({loc.file.split("/", 1)[0] + "/" for loc in loc_orig.locations if "/" in loc.file})
    # Pick two distinct companion prefixes from the assembled core (e.g. distinct deployment subtrees).
    deployment_prefixes = sorted({
        "/".join(loc.file.split("/")[:2]) + "/"
        for loc in loc_orig.locations
        if loc.file.startswith("deployments/") and loc.file.count("/") >= 2
    })
    assert len(deployment_prefixes) >= 2, f"expected >=2 deployment prefixes, got {companion_dirs} / {deployment_prefixes}"
    prefix_a, prefix_b = deployment_prefixes[0], deployment_prefixes[1]

    commit_a = "1111111111111111111111111111111111111111"
    commit_b = "2222222222222222222222222222222222222222"

    step1 = tmp_path / "step1"
    publishing.relocate_weights(
        SimpleNamespace(
            core=assembled,
            weight_repo=f"example-org/weights-a@{commit_a}",
            output=step1,
            prefix=prefix_a,
        )
    )
    assert payload_form(step1) == "directory"

    step2 = tmp_path / "step2"
    publishing.relocate_weights(
        SimpleNamespace(
            core=step1,
            weight_repo=f"example-org/weights-b@{commit_b}",
            output=step2,
            prefix=prefix_b,
        )
    )
    assert payload_form(step2) == "directory"

    with safe_open(step2 / "model.safetensors", framework="numpy") as primary:
        assert primary.get_tensor("flare.manifest").tobytes() == manifest_orig
        loc_final = pf.schema()("LocationSet").FromString(primary.get_tensor("flare.locations").tobytes())

    hints_by_id = {h.id: (h.repository, h.commit_sha) for h in loc_final.external_repositories}
    assert hints_by_id == {
        1: ("example-org/weights-a", commit_a),
        2: ("example-org/weights-b", commit_b),
    }
    relocated_a = [loc.file for loc in loc_final.locations if loc.external_repository_id == 1]
    relocated_b = [loc.file for loc in loc_final.locations if loc.external_repository_id == 2]
    assert relocated_a and all(f.startswith(prefix_a) for f in relocated_a)
    assert relocated_b and all(f.startswith(prefix_b) for f in relocated_b)
    for rel in (*relocated_a, *relocated_b):
        assert not (step2 / rel).exists()

    # Re-relocating a remaining prefix to the same repository and commit reuses existing hint id 1.
    remaining_local = [loc.file for loc in loc_final.locations if loc.file and loc.external_repository_id == 0]
    if remaining_local:
        step3 = tmp_path / "step3"
        publishing.relocate_weights(
            SimpleNamespace(
                core=step2,
                weight_repo=f"example-org/weights-a@{commit_a}",
                output=step3,
                prefix=remaining_local[0],
            )
        )
        with safe_open(step3 / "model.safetensors", framework="numpy") as primary:
            assert primary.get_tensor("flare.manifest").tobytes() == manifest_orig
            loc_step3 = pf.schema()("LocationSet").FromString(primary.get_tensor("flare.locations").tobytes())
        assert {h.id: (h.repository, h.commit_sha) for h in loc_step3.external_repositories} == hints_by_id

    # Invalid prefixes and zero-matching prefixes must be rejected cleanly.
    for bad_prefix in ("", "/weights/", "weights/../escape/", "weights\\bad"):
        with pytest.raises(UsageError, match="--prefix"):
            publishing.relocate_weights(
                SimpleNamespace(
                    core=assembled,
                    weight_repo=f"example-org/weights-a@{commit_a}",
                    output=tmp_path / f"bad-{abs(hash(bad_prefix))}",
                    prefix=bad_prefix,
                )
            )

    with pytest.raises(UsageError, match="no companion payloads match --prefix"):
        publishing.relocate_weights(
            SimpleNamespace(
                core=assembled,
                weight_repo=f"example-org/weights-a@{commit_a}",
                output=tmp_path / "zero-match",
                prefix="nonexistent-prefix/",
            )
        )

    # Conflicting explicit relocated map + relocate_prefix is rejected.
    with pytest.raises(ValueError, match="relocate_prefix"):
        payload_relocate(
            assembled,
            tmp_path / "conflict",
            external_repositories=[{"id": 1, "repository": "example-org/weights-a", "commit_sha": commit_a}],
            relocated={"00" * 32: [1, "weights/a.safetensors"]},
            relocate_prefix="weights/",
        )
