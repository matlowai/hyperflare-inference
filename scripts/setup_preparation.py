# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Synchronize, inspect, link sibling checkouts, or refresh the Flare preparation `.venv`."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BUILD_ENV = {"BUILD_NVEP": "0", "FLASHINFER_BUILD_NO_PIP": "1"}


def _env() -> dict[str, str]:
    return dict(os.environ, **BUILD_ENV)


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, cwd=ROOT, env=_env(), check=True)


def _venv_python() -> Path:
    return ROOT / ".venv" / "bin" / "python"


def _sync(*, extra_args: tuple[str, ...] = (), qualification: bool = False) -> None:
    _run(["uv", "sync", "--extra", "prepare", "--extra", "test", *extra_args])
    if qualification:
        _run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(_venv_python()),
                "--no-deps",
                "--reinstall",
                "--config-settings",
                "build-args=--features=qualification",
                "./heliopause",
            ]
        )


def _cmd_sync(*, qualification: bool = False) -> None:
    _sync(qualification=qualification)


def _cmd_link(*, flashinfer: Path | None, qualification: bool, skip_sync: bool) -> None:
    if not skip_sync:
        _cmd_sync(qualification=qualification)
    if flashinfer is not None:
        target = flashinfer.resolve()
        if not (target / "pyproject.toml").is_file():
            raise FileNotFoundError(f"FlashInfer checkout missing pyproject.toml: {target}")
        _run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(_venv_python()),
                "--no-deps",
                "-e",
                str(target),
            ]
        )


def _cmd_upgrade(*, qualification: bool = False) -> None:
    extra_args = ["--upgrade-package", "flashinfer-python"]
    if not qualification:
        extra_args.extend(["--reinstall-package", "flare-heliopause"])
    _sync(extra_args=tuple(extra_args), qualification=qualification)


def _cmd_status() -> None:
    py = _venv_python()
    if not py.is_file():
        print("No .venv found; run `python3 scripts/setup_preparation.py sync`.")
        return
    probe = (
        "import importlib.metadata as m, json\n"
        "for name in ('ignition', 'flare-heliopause', 'flashinfer-python'):\n"
        "  try:\n"
        "    d = m.distribution(name)\n"
        "    raw = d.read_text('direct_url.json')\n"
        "    print(json.dumps({'name': name, 'version': d.version, 'direct_url': json.loads(raw) if raw else None}))\n"
        "  except m.PackageNotFoundError:\n"
        "    print(json.dumps({'name': name, 'missing': True}))\n"
    )
    out = subprocess.check_output([str(py), "-c", probe], cwd=ROOT, text=True)
    for line in out.splitlines():
        info = json.loads(line)
        name = info["name"]
        if info.get("missing"):
            print(f"{name:20s} MISSING")
            continue
        du = info.get("direct_url") or {}
        url = du.get("url", "")
        if "vcs_info" in du:
            commit = du["vcs_info"].get("commit_id", "")[:12]
            print(f"{name:20s} git   {commit} {url}")
        elif "dir_info" in du:
            editable = "editable" if du["dir_info"].get("editable") else "local"
            print(f"{name:20s} {editable:8s} {url}")
        else:
            print(f"{name:20s} wheel {info.get('version')}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")

    p_sync = sub.add_parser("sync", help="Sync prepare+test environment from pyproject.toml")
    p_sync.add_argument("--qualification", action="store_true")

    p_link = sub.add_parser("link", help="Overlay editable sibling FlashInfer checkout on .venv")
    p_link.add_argument("--flashinfer", type=Path, default=None)
    p_link.add_argument("--qualification", action="store_true")
    p_link.add_argument("--no-sync", action="store_true")

    p_up = sub.add_parser(
        "upgrade",
        help="Upgrade flashinfer-python to upstream main head and rebuild heliopause",
    )
    p_up.add_argument("--qualification", action="store_true")

    sub.add_parser("status", help="Show installed package origins")

    args = parser.parse_args(argv)
    try:
        cmd = args.command or "sync"
        if cmd == "sync":
            _cmd_sync(qualification=getattr(args, "qualification", False))
        elif cmd == "link":
            _cmd_link(
                flashinfer=args.flashinfer,
                qualification=args.qualification,
                skip_sync=args.no_sync,
            )
        elif cmd == "upgrade":
            _cmd_upgrade(qualification=args.qualification)
        elif cmd == "status":
            _cmd_status()
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"preparation environment setup failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
