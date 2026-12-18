# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compile standalone CUDA modules for inclusion in a signed rank."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

_CACHE: dict[tuple[Path, tuple[int, int], Path | None], Path] = {}


def _find_nvcc() -> str:
    try:
        from torch.utils.cpp_extension import CUDA_HOME
    except Exception:
        CUDA_HOME = None
    candidates = []
    if CUDA_HOME:
        candidates.append(Path(CUDA_HOME) / "bin" / "nvcc")
    which = shutil.which("nvcc")
    if which:
        candidates.append(Path(which))
    candidates.append(Path("/usr/local/cuda/bin/nvcc"))
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    raise RuntimeError(
        "nvcc is required during core export to compile standalone CUDA modules"
    )


def _target_arch(capability: tuple[int, int]) -> str:
    major, minor = capability
    suffix = "a" if (major, minor) >= (9, 0) else ""
    return f"sm_{major}{minor}{suffix}"


def compile_cubin(
    source: Path, capability: tuple[int, int], cache_dir: Path | None, cache_name: str
) -> Path:
    cache_key = (source, capability, None if cache_dir is None else Path(cache_dir))
    cached = _CACHE.get(cache_key)
    if cached is not None and cached.is_file():
        return cached

    if not source.is_file():
        raise FileNotFoundError(f"missing CUDA kernel source: {source}")
    source_bytes = source.read_bytes()
    nvcc = _find_nvcc()
    version = subprocess.run(
        [nvcc, "--version"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    arch = _target_arch(capability)
    digest = hashlib.sha256(
        arch.encode() + b"\0" + version.encode() + b"\0" + source_bytes
    ).hexdigest()[:24]

    resolved_dir: Path | None = None
    if cache_dir is not None:
        candidate = Path(cache_dir) / cache_name
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            resolved_dir = candidate
        except OSError:
            pass
    if resolved_dir is None and hasattr(os, "getuid"):
        uid = os.getuid()
        candidate = Path(tempfile.gettempdir()) / f"flare-{cache_name.replace('_', '-')}-cubins-{uid}"
        try:
            candidate.mkdir(mode=0o700, parents=True, exist_ok=True)
            st = os.lstat(candidate)
            if not os.path.islink(candidate) and st.st_uid == uid and (st.st_mode & 0o077) == 0:
                resolved_dir = candidate
        except OSError:
            pass
    if resolved_dir is None:
        resolved_dir = Path(tempfile.mkdtemp(prefix=f"flare-{cache_name}-cubins-"))
    out = resolved_dir / f"{source.stem}-{arch}-{digest}.cubin"
    if out.is_file():
        cached_data = out.read_bytes()
        if cached_data.startswith(b"\x7fELF"):
            _CACHE[cache_key] = out
            return out
    with tempfile.NamedTemporaryFile(dir=resolved_dir, prefix=f".{out.name}.", delete=False) as scratch:
        tmp = Path(scratch.name)
    try:
        subprocess.run(
            [
                nvcc,
                "-O3",
                "--cubin",
                f"-arch={arch}",
                "-o",
                str(tmp),
                str(source),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        data = tmp.read_bytes()
        if not data.startswith(b"\x7fELF"):
            raise RuntimeError(
                f"compiled {source.name} for {arch} is not an ELF cubin"
            )
        os.replace(tmp, out)
    except subprocess.CalledProcessError as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"nvcc failed compiling {source.name} for {arch}:\n{exc.stderr}"
        ) from exc
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _CACHE[cache_key] = out
    return out
