# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Install compiler fixes in fresh dependency worker processes."""

from torch._inductor.compile_worker.subproc_pool import SubprocPickler
from torch._inductor.compile_worker.utils import _async_compile_initializer

from . import _replace, apply, apply_triton


class CompilerPickler(SubprocPickler):
    def __init__(self):
        apply_triton()

    def loads(self, data):
        apply()
        return super().loads(data)


def initialize_inductor_worker(orig_ppid, close_fds=()):
    _async_compile_initializer(orig_ppid, close_fds)
    apply()


def _optional_b12x_preparation_hook(name: str):
    try:
        import b12x.preparation as b12x_preparation
    except ModuleNotFoundError as error:
        if error.name in ("b12x", "b12x.preparation"):
            return None
        raise
    return getattr(b12x_preparation, name)


def register_hooks() -> None:
    hook = _optional_b12x_preparation_hook("register_worker_initializer")
    if hook is not None:
        hook(apply_triton)


def unregister_hooks() -> None:
    hook = _optional_b12x_preparation_hook("unregister_worker_initializer")
    if hook is not None:
        hook(apply_triton)


def replacements():
    from torch._inductor import async_compile, autotune_process, cpu_vec_isa, utils as inductor_utils
    from torch._inductor.compile_worker import subproc_pool, utils

    patched_env = _replace(
        inductor_utils.python_subprocess_env,
        (("os.pathsep.join((torch_package_root, *sys.path))",
          "os.pathsep.join((*sys.path, torch_package_root))"),),
    )
    return (
        (subproc_pool, "SubprocPickler", CompilerPickler),
        (inductor_utils, "python_subprocess_env", patched_env),
        (subproc_pool, "python_subprocess_env", patched_env),
        (autotune_process, "python_subprocess_env", patched_env),
        (cpu_vec_isa, "python_subprocess_env", patched_env),
        (utils, "_async_compile_initializer", initialize_inductor_worker),
        (async_compile, "_async_compile_initializer", initialize_inductor_worker),
        (subproc_pool, "_async_compile_initializer", initialize_inductor_worker),
    )
