# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation setup synchronizes, links, inspects, and upgrades dependencies cleanly."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("setup_preparation", ROOT / "scripts/setup_preparation.py")
setup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(setup)


def test_setup_defaults_to_sync(monkeypatch):
    calls = []
    monkeypatch.setattr(setup.subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert setup.main([]) == 0
    assert len(calls) == 1
    command = calls[0][0][0]
    assert command == ["uv", "sync", "--extra", "prepare", "--extra", "test"]
    assert calls[0][1]["env"]["BUILD_NVEP"] == "0"
    assert calls[0][1]["env"]["FLASHINFER_BUILD_NO_PIP"] == "1"
    assert calls[0][1]["cwd"] == ROOT
    assert calls[0][1]["check"] is True


def test_setup_sync_qualification_rebuilds_heliopause_with_feature(monkeypatch):
    calls = []
    monkeypatch.setattr(setup.subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert setup.main(["sync", "--qualification"]) == 0
    assert len(calls) == 2
    assert calls[0][0][0] == ["uv", "sync", "--extra", "prepare", "--extra", "test"]
    assert calls[1][0][0] == [
        "uv",
        "pip",
        "install",
        "--python",
        str(ROOT / ".venv" / "bin" / "python"),
        "--no-deps",
        "--reinstall",
        "--config-settings",
        "build-args=--features=qualification",
        "./heliopause",
    ]


def test_setup_upgrade_advances_flashinfer_and_rebuilds_heliopause(monkeypatch):
    calls = []
    monkeypatch.setattr(setup.subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert setup.main(["upgrade"]) == 0
    assert len(calls) == 1
    assert calls[0][0][0] == [
        "uv",
        "sync",
        "--extra",
        "prepare",
        "--extra",
        "test",
        "--upgrade-package",
        "flashinfer-python",
        "--reinstall-package",
        "flare-heliopause",
    ]


def test_setup_upgrade_qualification_builds_heliopause_once(monkeypatch):
    calls = []
    monkeypatch.setattr(setup.subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert setup.main(["upgrade", "--qualification"]) == 0
    assert len(calls) == 2
    assert calls[0][0][0] == [
        "uv",
        "sync",
        "--extra",
        "prepare",
        "--extra",
        "test",
        "--upgrade-package",
        "flashinfer-python",
    ]
    assert "--reinstall-package" not in calls[0][0][0]
    assert calls[1][0][0] == [
        "uv",
        "pip",
        "install",
        "--python",
        str(ROOT / ".venv" / "bin" / "python"),
        "--no-deps",
        "--reinstall",
        "--config-settings",
        "build-args=--features=qualification",
        "./heliopause",
    ]


def test_setup_link_overlays_editable_flashinfer(monkeypatch, tmp_path):
    fi_dir = tmp_path / "flashinfer"
    fi_dir.mkdir()
    (fi_dir / "pyproject.toml").write_text("[project]\nname='flashinfer-python'\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr(setup.subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert setup.main(["link", "--flashinfer", str(fi_dir), "--no-sync"]) == 0
    assert len(calls) == 1
    cmd = calls[0][0][0]
    assert cmd[:4] == ["uv", "pip", "install", "--python"]
    assert "--no-deps" in cmd and "-e" in cmd and str(fi_dir.resolve()) in cmd


@pytest.mark.parametrize("error", [OSError("uv unavailable"), subprocess.CalledProcessError(1, "uv")])
def test_failed_sync_reports_error(monkeypatch, capsys, error):
    calls = 0

    def fail(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        raise error

    monkeypatch.setattr(setup.subprocess, "run", fail)
    assert setup.main([]) == 1
    assert calls == 1
    assert str(error) in capsys.readouterr().err


def test_depends_on_resolves_open_merged_and_untrusted_flashinfer_pr():
    spec = importlib.util.spec_from_file_location(
        "flare_depends_on", ROOT / "scripts/depends_on.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["flare_depends_on"] = mod
    spec.loader.exec_module(mod)

    open_sha = "b" * 40
    merged_sha = "a" * 40
    non_main_sha = "c" * 40

    def fake_api(path: str, _token: str | None) -> dict:
        if path == "repos/local-inference-lab/flashinfer/pulls/301":
            return {
                "state": "open",
                "merged": False,
                "author_association": "MEMBER",
                "head": {"sha": open_sha},
            }
        if path == "repos/local-inference-lab/flashinfer/pulls/303":
            return {
                "state": "open",
                "merged": False,
                "author_association": "NONE",
                "head": {"sha": open_sha},
            }
        if path == "repos/local-inference-lab/flashinfer/pulls/302":
            return {
                "state": "closed",
                "merged": True,
                "base": {"ref": "main"},
                "merge_commit_sha": merged_sha,
                "head": {"sha": merged_sha},
            }
        if path == f"repos/local-inference-lab/flashinfer/compare/{merged_sha}...main":
            return {"status": "identical"}
        if path == "repos/local-inference-lab/flashinfer/pulls/304":
            return {
                "state": "closed",
                "merged": True,
                "base": {"ref": "release/0.6"},
                "merge_commit_sha": non_main_sha,
                "head": {"sha": non_main_sha},
            }
        if path == f"repos/local-inference-lab/flashinfer/compare/{non_main_sha}...main":
            return {"status": "diverged"}
        if path == "repos/local-inference-lab/flashinfer/pulls/305":
            return {
                "state": "closed",
                "merged": True,
                "base": {"ref": "main"},
                "merge_commit_sha": None,
                "head": {"sha": merged_sha},
            }
        raise AssertionError(f"unexpected path {path}")

    open_res = mod.resolve_dependencies(
        "Depends-On: local-inference-lab/flashinfer#301\n",
        api_get=fake_api,
    )
    assert len(open_res) == 1
    assert open_res[0].status == "needs_override"
    assert open_res[0].fetch_ref == "refs/pull/301/head"

    untrusted_res = mod.resolve_dependencies(
        "Depends-On: local-inference-lab/flashinfer#303\n",
        api_get=fake_api,
    )
    assert len(untrusted_res) == 1 and untrusted_res[0].status == "blocked"

    merged_res = mod.resolve_dependencies(
        "Depends-On: https://github.com/local-inference-lab/flashinfer/pull/302\n",
        api_get=fake_api,
    )
    assert len(merged_res) == 1 and merged_res[0].status == "satisfied"

    non_main_res = mod.resolve_dependencies(
        "Depends-On: local-inference-lab/flashinfer#304\n",
        api_get=fake_api,
    )
    assert len(non_main_res) == 1 and non_main_res[0].status == "blocked"

    missing_sha_res = mod.resolve_dependencies(
        "Depends-On: local-inference-lab/flashinfer#305\n",
        api_get=fake_api,
    )
    assert len(missing_sha_res) == 1 and missing_sha_res[0].status == "blocked"

    bad_res = mod.resolve_dependencies(
        "Depends-On: other-org/other-repo#9\n",
        api_get=fake_api,
    )
    assert len(bad_res) == 1 and bad_res[0].status == "blocked"


def test_depends_on_resolve_fails_closed_on_missing_body_file(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location(
        "flare_depends_on_cli", ROOT / "scripts/depends_on.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["flare_depends_on_cli"] = mod
    spec.loader.exec_module(mod)

    missing = tmp_path / "does_not_exist.md"
    out_file = tmp_path / "plan.json"
    rc = mod.main(
        [
            "resolve",
            "--body-file",
            str(missing),
            "--repo",
            "NVIDIA/hyperflare-inference",
            "--pr-number",
            "943",
            "--output",
            str(out_file),
        ]
    )
    assert rc == 2
    assert not out_file.exists()
    assert "--body-file" in capsys.readouterr().err


def test_depends_on_gate_blocks_non_main_merged_plan(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location(
        "flare_depends_on_gate", ROOT / "scripts/depends_on.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["flare_depends_on_gate"] = mod
    spec.loader.exec_module(mod)

    non_main_sha = "d" * 40

    def fake_api(path: str, _token: str | None) -> dict:
        if path == "repos/local-inference-lab/flashinfer/pulls/410":
            return {
                "state": "closed",
                "merged": True,
                "base": {"ref": "release/0.6"},
                "merge_commit_sha": non_main_sha,
                "head": {"sha": non_main_sha},
            }
        if path == f"repos/local-inference-lab/flashinfer/compare/{non_main_sha}...main":
            return {"status": "diverged"}
        raise AssertionError(f"unexpected path {path}")

    monkeypatch.setattr(mod, "_gh_api_json", fake_api)
    body_file = tmp_path / "pr_body.md"
    body_file.write_text("Depends-On: local-inference-lab/flashinfer#410\n", encoding="utf-8")
    plan_file = tmp_path / "plan.json"

    resolve_rc = mod.main(["resolve", "--body-file", str(body_file), "--output", str(plan_file)])
    assert resolve_rc == 1
    assert plan_file.is_file()

    gate_rc = mod.main(["gate", "--plan", str(plan_file)])
    assert gate_rc == 1
    assert "release/0.6" in capsys.readouterr().err
