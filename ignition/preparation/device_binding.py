# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Bind single-device compiled forwards to a tensor-parallel rank's CUDA ordinal."""

import ast
import inspect
import re
import symtable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace

import torch

_DEVICE = ContextVar("flare_compiled_device", default=None)
_FREEZE_TUNING = ContextVar("flare_compiled_tuning_winners", default=False)

# Non-backtracking marker scan for generated Inductor modules: matches only triple-quoted
# string openers (so string bodies are skipped without regex backtracking) and the five
# call prefixes that carry CUDA device ordinals or nested Triton kernel sources.
_DEVICE_MARKERS = re.compile(
    r"(?P<tstr>'''|\"\"\")"
    r"|(?P<triton>\basync_compile\s*\.\s*triton\s*\()"
    r"|(?P<call>\b(?:torch\.cuda\.(?:set_device|_DeviceGuard)|get_raw_stream|DeviceProperties)\s*\()"
)
_TRITON_ASSIGN_MARKERS = re.compile(
    r"(?P<tstr>'''|\"\"\")"
    r"|(?P<triton>\basync_compile\s*\.\s*triton\s*\()"
)
_LINE_GUARD = re.compile(
    r"#[^\n]*"
    r"|'(?:\\.|[^'\\\n])*'|\"(?:\\.|[^\"\\\n])*\""
)
_SKIP_EXPR = re.compile(
    r"#[^\n]*"
    r"|'''|\"\"\""
    r"|'(?:\\.|[^'\\\n])*'|\"(?:\\.|[^\"\\\n])*\""
    r"|[()]"
)


@contextmanager
def bind_device(device, *, freeze_tuning=False):
    if type(freeze_tuning) is not bool:
        raise TypeError("freeze_tuning must be a boolean")
    token = _DEVICE.set(torch.device(device))
    tuning_token = _FREEZE_TUNING.set(freeze_tuning)
    try:
        yield
    finally:
        _FREEZE_TUNING.reset(tuning_token)
        _DEVICE.reset(token)


def restore_device(kind, index):
    target = _DEVICE.get()
    return target if kind == "cuda" and target is not None else torch.device(kind, index)


def restore_prepared_device(kind, state):
    value = object.__new__(kind)
    target = _DEVICE.get()
    if target is not None:
        state["ordinal"] = target.index
        if isinstance(state.get("uuid"), str):
            state["uuid"] = str(torch.cuda.get_device_properties(target).uuid).strip()
    value.__dict__.update(state)
    return value


def _line_comment_or_string_end(source, pos):
    line_start = source.rfind("\n", 0, pos) + 1
    for match in _LINE_GUARD.finditer(source, line_start):
        if match.start() >= pos:
            return None
        if match.end() > pos:
            return match.end()
    return None


def _find_triple_string_end(source, start, quote):
    pos = start + 3
    while True:
        idx = source.find(quote, pos)
        if idx < 0:
            raise SyntaxError("unterminated triple-quoted string in compiled forward source")
        backslashes = 0
        cursor = idx - 1
        while cursor >= start + 3 and source[cursor] == "\\":
            backslashes += 1
            cursor -= 1
        if backslashes % 2 == 0:
            return idx + 3
        pos = idx + 1


def _find_call_end(source, open_paren):
    depth = 1
    pos = open_paren + 1
    n = len(source)
    while pos < n:
        match = _SKIP_EXPR.search(source, pos)
        if match is None:
            break
        token = match.group(0)
        if token in ("'''", '"""'):
            pos = _find_triple_string_end(source, match.start(), token)
            continue
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
            if depth == 0:
                return match.end()
        pos = match.end()
    raise SyntaxError("unclosed call in compiled forward source")


def _line_byte_offsets(source):
    offsets, offset = [], 0
    for line in source.splitlines(keepends=True):
        offsets.append(offset)
        offset += len(line.encode())
    return offsets


def _parse_triton_assignment(source, line_start, call_end, seen_targets):
    """Validate a top-level `name = async_compile.triton(...)` statement and return `(name, call_node)`."""
    line_end = source.find("\n", call_end)
    trailing = source[call_end:(len(source) if line_end == -1 else line_end)].lstrip()
    if trailing and not trailing.startswith("#"):
        raise _unsupported_kernel_compilation(source[line_start:(len(source) if line_end == -1 else line_end)].strip())
    raw_stmt = source[line_start:call_end]
    if raw_stmt[:1] in (" ", "\t"):
        raise _unsupported_kernel_compilation(raw_stmt.strip())
    try:
        parsed = ast.parse(raw_stmt).body
    except SyntaxError as error:
        raise _unsupported_kernel_compilation(raw_stmt.strip()) from error
    if (len(parsed) != 1 or not isinstance(parsed[0], ast.Assign)
            or not isinstance(parsed[0].value, ast.Call)
            or ast.unparse(parsed[0].value.func) != "async_compile.triton"):
        raise _unsupported_kernel_compilation(raw_stmt.strip())
    node = parsed[0]
    if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
        raise ValueError("unsupported generated Inductor kernel assignment")
    target_name = node.targets[0].id
    if target_name in seen_targets:
        raise _unsupported_kernel_compilation(f"duplicate target {target_name!r}")
    seen_targets.add(target_name)
    return target_name, node.value


def _iter_triton_assignments(source):
    """Yield `(target_name, kernel_source)` for every top-level `name = async_compile.triton(...)` assignment."""
    if "async_compile" not in source or "triton" not in source:
        return
    seen_targets = set()
    pos, n = 0, len(source)
    while pos < n:
        match = _TRITON_ASSIGN_MARKERS.search(source, pos)
        if match is None:
            break
        if match.lastgroup == "tstr":
            guard_end = _line_comment_or_string_end(source, match.start())
            if guard_end is not None:
                pos = guard_end
                continue
            pos = _find_triple_string_end(source, match.start(), match.group(0))
            continue
        guard_end = _line_comment_or_string_end(source, match.start())
        if guard_end is not None:
            pos = guard_end
            continue
        if match.start() > 0 and source[match.start() - 1] == ".":
            pos = match.end()
            continue
        line_start = source.rfind("\n", 0, match.start()) + 1
        call_end = _find_call_end(source, match.end() - 1)
        target_name, call_node = _parse_triton_assignment(source, line_start, call_end, seen_targets)
        _, source_arg = _triton_call_args(call_node)
        yield target_name, source_arg.value
        pos = call_end


def _lexical_triton_keys(source):
    if "async_compile" not in source or "triton" not in source:
        return set()
    from torch._inductor.async_compile import CompiledTritonKernels

    return {
        CompiledTritonKernels.key(kernel_source)
        for _, kernel_source in _iter_triton_assignments(source)
    }


def _device_source(source, original, target, kernel_keys=None):
    if (
        ("async_compile" not in source or "triton" not in source)
        and "set_device" not in source
        and "_DeviceGuard" not in source
        and "get_raw_stream" not in source
        and "DeviceProperties" not in source
    ):
        return source
    parts, pos, n = [], 0, len(source)
    orig_str, target_str = str(original), str(target)
    seen_targets = set() if kernel_keys is not None else None
    while pos < n:
        match = _DEVICE_MARKERS.search(source, pos)
        if match is None:
            parts.append(source[pos:])
            break
        kind = match.lastgroup
        if kind == "tstr":
            guard_end = _line_comment_or_string_end(source, match.start())
            if guard_end is not None:
                parts.append(source[pos:guard_end])
                pos = guard_end
                continue
            end = _find_triple_string_end(source, match.start(), match.group(0))
            parts.append(source[pos:end])
            pos = end
            continue
        call_start = match.start()
        guard_end = _line_comment_or_string_end(source, call_start)
        if guard_end is not None:
            parts.append(source[pos:guard_end])
            pos = guard_end
            continue
        if call_start > 0 and source[call_start - 1] == ".":
            parts.append(source[pos:match.end()])
            pos = match.end()
            continue
        open_paren = match.end() - 1
        # Fast path for single-integer device calls such as `get_raw_stream(0)`.
        if kind == "call" and not source.startswith("DeviceProperties", call_start):
            close = source.find(")", open_paren + 1)
            if close > open_paren:
                inner = source[open_paren + 1:close].strip()
                if inner.isdigit() and "(" not in inner and "\n" not in inner:
                    if inner != orig_str:
                        raise ValueError(
                            f"unsupported compiled CUDA device binding: {source[call_start:close + 1]}"
                        )
                    if original == target:
                        parts.append(source[pos:close + 1])
                    else:
                        arg_start = source.index(inner, open_paren + 1, close)
                        parts.append(source[pos:arg_start])
                        parts.append(target_str)
                        parts.append(source[arg_start + len(inner):close + 1])
                    pos = close + 1
                    continue
        call_end = _find_call_end(source, open_paren)
        if kind == "triton":
            from torch._inductor.async_compile import CompiledTritonKernels

            if kernel_keys is not None:
                line_start = source.rfind("\n", 0, call_start) + 1
                raw_stmt = source[line_start:call_end]
                _, node = _parse_triton_assignment(source, line_start, call_end, seen_targets)
                _, kernel = _triton_call_args(node)
                rebound = _device_source(kernel.value, original, target)
                kernel_keys[CompiledTritonKernels.key(kernel.value)] = CompiledTritonKernels.key(rebound)
                offsets = _line_byte_offsets(raw_stmt)
                data = raw_stmt.encode()
                prefix_bytes = len(raw_stmt[:call_start - line_start].encode())
                start = offsets[kernel.lineno - 1] + kernel.col_offset
                end = offsets[kernel.end_lineno - 1] + kernel.end_col_offset
                rebuilt = (data[prefix_bytes:start] + repr(rebound).encode() + data[end:]).decode()
            else:
                call_src = source[call_start:call_end]
                node = ast.parse(call_src, mode="eval").body
                if not isinstance(node, ast.Call):
                    parts.append(source[pos:call_end])
                    pos = call_end
                    continue
                _, kernel = _triton_call_args(node)
                rebound = _device_source(kernel.value, original, target)
                offsets = _line_byte_offsets(call_src)
                data = call_src.encode()
                start = offsets[kernel.lineno - 1] + kernel.col_offset
                end = offsets[kernel.end_lineno - 1] + kernel.end_col_offset
                rebuilt = (data[:start] + repr(rebound).encode() + data[end:]).decode()
        else:
            call_src = source[call_start:call_end]
            node = ast.parse(call_src, mode="eval").body
            if not isinstance(node, ast.Call):
                parts.append(source[pos:call_end])
                pos = call_end
                continue
            name = ast.unparse(node.func)
            offsets = _line_byte_offsets(call_src)
            replacements = []
            if name in ("torch.cuda.set_device", "torch.cuda._DeviceGuard", "get_raw_stream"):
                if len(node.args) != 1 or not isinstance(node.args[0], ast.Constant) or node.args[0].value != original:
                    raise ValueError(f"unsupported compiled CUDA device binding: {ast.unparse(node)}")
                arg = node.args[0]
                replacements.append((
                    offsets[arg.lineno - 1] + arg.col_offset,
                    offsets[arg.end_lineno - 1] + arg.end_col_offset,
                    target_str.encode(),
                ))
            elif name == "DeviceProperties":
                for keyword in node.keywords:
                    if keyword.arg == "index":
                        if not isinstance(keyword.value, ast.Constant) or keyword.value.value != original:
                            raise ValueError("compiled kernel spans multiple CUDA devices")
                        val = keyword.value
                        replacements.append((
                            offsets[val.lineno - 1] + val.col_offset,
                            offsets[val.end_lineno - 1] + val.end_col_offset,
                            target_str.encode(),
                        ))
            data = call_src.encode()
            sub, sub_off = [], 0
            for start, end, value in sorted(replacements):
                sub.extend((data[sub_off:start], value))
                sub_off = end
            sub.append(data[sub_off:])
            rebuilt = b"".join(sub).decode()
        parts.append(source[pos:call_start])
        parts.append(rebuilt)
        pos = call_end
    return "".join(parts)


def _unsupported_kernel_compilation(detail):
    return ValueError(f"unsupported generated Inductor kernel compilation: {detail}")


def _triton_call_args(call):
    """Return (kernel_name_str, source_code_ast_node) of an async_compile.triton call."""
    from torch._inductor.async_compile import AsyncCompile

    if any(isinstance(arg, ast.Starred) for arg in call.args) or any(kw.arg is None for kw in call.keywords):
        raise _unsupported_kernel_compilation(ast.unparse(call))
    keywords = {}
    for kw in call.keywords:
        if kw.arg in keywords:
            raise _unsupported_kernel_compilation(ast.unparse(call))
        keywords[kw.arg] = kw.value
    try:
        bound = inspect.signature(AsyncCompile.triton).bind(None, *call.args, **keywords)
    except TypeError as error:
        raise _unsupported_kernel_compilation(ast.unparse(call)) from error
    name_arg = bound.arguments.get("kernel_name")
    source_arg = bound.arguments.get("source_code")
    if not (isinstance(name_arg, ast.Constant) and isinstance(name_arg.value, str)):
        raise _unsupported_kernel_compilation(ast.unparse(call))
    if not (isinstance(source_arg, ast.Constant) and isinstance(source_arg.value, str)):
        raise _unsupported_kernel_compilation(ast.unparse(call))
    return name_arg.value, source_arg


def _def_header_exprs(node):
    """Yield header expressions evaluated in the enclosing scope of a def, class, or lambda."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        yield from node.decorator_list
        yield from node.args.defaults
        yield from (expr for expr in node.args.kw_defaults if expr is not None)
        if node.returns is not None:
            yield node.returns
        yield from getattr(node, "type_params", ())
        for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
            if arg.annotation is not None:
                yield arg.annotation
        if node.args.vararg is not None and node.args.vararg.annotation is not None:
            yield node.args.vararg.annotation
        if node.args.kwarg is not None and node.args.kwarg.annotation is not None:
            yield node.args.kwarg.annotation
    elif isinstance(node, ast.ClassDef):
        yield from node.decorator_list
        yield from node.bases
        yield from (kw.value for kw in node.keywords)
        yield from getattr(node, "type_params", ())
    elif isinstance(node, ast.Lambda):
        yield from node.args.defaults
        yield from (expr for expr in node.args.kw_defaults if expr is not None)


def _is_allowed_async_compile_method(attr):
    if attr.startswith("_"):
        return False
    from torch._inductor.async_compile import AsyncCompile

    for cls in AsyncCompile.__mro__:
        if attr in cls.__dict__:
            return callable(getattr(AsyncCompile, attr))
    return False


def _validate_async_compile_ast(tree, source, *, _table=None):
    """Fail closed on unsupported static async_compile forms in generated Inductor modules.

    Validates PyTorch Inductor's canonical top-level AsyncCompile / async_compile.triton
    structure against static AST/symtable rebinding; arbitrary dynamic metaprogramming
    (such as exec() or globals() mutation) is outside this trusted-artifact check.
    """
    direct_receivers = set()
    direct_constructors = set()
    direct_triton_calls = set()
    allowed_stores = {}
    allowed_imports = set()
    allowed_dels = set()
    protected = {"async_compile", "AsyncCompile"}
    for stmt in tree.body:
        if (isinstance(stmt, ast.ImportFrom)
                and stmt.level == 0 and stmt.module == "torch._inductor.async_compile"):
            for alias in stmt.names:
                if alias.name == "AsyncCompile" and alias.asname is None:
                    allowed_imports.add(alias)
        elif isinstance(stmt, ast.Delete):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == "async_compile":
                    allowed_dels.add(target)
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            target = stmt.targets[0]
            if (target.id == "async_compile"
                    and isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Name)
                    and stmt.value.func.id == "AsyncCompile"):
                if "async_compile" in allowed_stores:
                    raise _unsupported_kernel_compilation("duplicate target 'async_compile'")
                allowed_stores["async_compile"] = target
                direct_constructors.add(stmt.value.func)
            elif (isinstance(stmt.value, ast.Call)
                  and isinstance(stmt.value.func, ast.Attribute)
                  and isinstance(stmt.value.func.value, ast.Name)
                  and stmt.value.func.value.id == "async_compile"
                  and stmt.value.func.attr == "triton"):
                if target.id in protected:
                    raise _unsupported_kernel_compilation(f"duplicate target {target.id!r}")
                allowed_stores[target.id] = target
                protected.add(target.id)
                direct_triton_calls.add(stmt.value)

    def _check_comp_walrus(expr):
        if expr is None:
            return
        if isinstance(expr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            _check_rebind(expr)
            return
        if isinstance(expr, ast.NamedExpr):
            _check_rebind(expr.target)
            _check_comp_walrus(expr.value)
            return
        for child in ast.iter_child_nodes(expr):
            _check_comp_walrus(child)

    def _check_rebind(node):
        if node is None:
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in protected:
                raise _unsupported_kernel_compilation(f"rebound target {node.name!r}")
            for expr in _def_header_exprs(node):
                _check_rebind(expr)
            return
        if isinstance(node, ast.Lambda):
            for expr in _def_header_exprs(node):
                _check_rebind(expr)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            _check_rebind(node.generators[0].iter)
            for child in ast.iter_child_nodes(node):
                if child is node.generators[0]:
                    for if_expr in child.ifs:
                        _check_comp_walrus(if_expr)
                else:
                    _check_comp_walrus(child)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            if node.id in protected and node is not allowed_stores.get(node.id):
                raise _unsupported_kernel_compilation(f"rebound target {node.id!r}")
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Del):
            if node.id in protected and node not in allowed_dels:
                raise _unsupported_kernel_compilation(f"rebound target {node.id!r}")
        elif isinstance(node, ast.alias):
            if node.name == "*":
                raise _unsupported_kernel_compilation("wildcard import")
            bound = node.asname or node.name.split(".")[0]
            if bound in protected and node not in allowed_imports:
                raise _unsupported_kernel_compilation(f"rebound target {bound!r}")
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name in protected:
            raise _unsupported_kernel_compilation(f"rebound target {node.name!r}")
        elif isinstance(node, ast.MatchMapping) and node.rest in protected:
            raise _unsupported_kernel_compilation(f"rebound target {node.rest!r}")
        for child in ast.iter_child_nodes(node):
            _check_rebind(child)

    for stmt in tree.body:
        _check_rebind(stmt)

    table = _table if _table is not None else symtable.symtable(source, "<generated>", "exec")

    def _check_nested_global_writes(scope):
        for child in scope.get_children():
            for symbol in child.get_symbols():
                if (symbol.is_global()
                        and (symbol.is_assigned() or symbol.is_imported())
                        and symbol.get_name() in protected):
                    raise _unsupported_kernel_compilation(f"rebound target {symbol.get_name()!r}")
            _check_nested_global_writes(child)

    _check_nested_global_writes(table)

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module == "torch._inductor.async_compile":
                for alias in node.names:
                    if alias.name in ("triton", "*") or (alias.name == "AsyncCompile" and alias.asname):
                        raise _unsupported_kernel_compilation(ast.unparse(node))
            elif any(alias.name in ("async_compile", "AsyncCompile") for alias in node.names):
                raise _unsupported_kernel_compilation(ast.unparse(node))
            elif node.module and node.module.endswith("async_compile"):
                raise _unsupported_kernel_compilation(ast.unparse(node))
        elif isinstance(node, ast.Import):
            if any(alias.name.endswith(".async_compile") or alias.name == "async_compile" for alias in node.names):
                raise _unsupported_kernel_compilation(ast.unparse(node))
        elif isinstance(node, ast.Attribute) and node.attr in ("AsyncCompile", "async_compile"):
            raise _unsupported_kernel_compilation(ast.unparse(node))
        elif (isinstance(node, ast.Call)
              and isinstance(node.func, ast.Attribute)
              and isinstance(node.func.value, ast.Name)
              and node.func.value.id == "async_compile"):
            if not _is_allowed_async_compile_method(node.func.attr):
                raise _unsupported_kernel_compilation(ast.unparse(node))
            direct_receivers.add(node.func.value)
            if node.func.attr == "triton":
                _triton_call_args(node)
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "async_compile"
                and node.func.attr == "triton"
                and node not in direct_triton_calls):
            raise _unsupported_kernel_compilation(ast.unparse(node))
        if not (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)):
            continue
        if node.id == "async_compile" and node not in direct_receivers:
            raise _unsupported_kernel_compilation("indirect async_compile reference")
        if node.id == "AsyncCompile" and node not in direct_constructors:
            raise _unsupported_kernel_compilation("unsupported AsyncCompile binding")


def _mangle_class_name(cls_name, ident):
    if ident.startswith("__") and not ident.endswith("__"):
        prefix = cls_name.lstrip("_")
        if prefix:
            return f"_{prefix}{ident}"
    return ident


def _class_global_reads(tree, table):
    """Conservatively collect names loaded in class bodies (excluding enclosing closure vars)."""
    free_by_class = {}

    def _collect_class_free(scope):
        if scope.get_type() == "class":
            key = (scope.get_lineno(), scope.get_name())
            free = frozenset(sym.get_name() for sym in scope.get_symbols() if sym.is_free())
            free_by_class[key] = free_by_class[key] & free if key in free_by_class else free
        for child in scope.get_children():
            _collect_class_free(child)

    _collect_class_free(table)
    reads = set()

    def _scan_body(node, cls_name, class_free):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            for expr in _def_header_exprs(node):
                _scan_body(expr, cls_name, class_free)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            eff_name = _mangle_class_name(cls_name, node.id)
            if eff_name not in class_free:
                reads.add(eff_name)
            return
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            eff_name = _mangle_class_name(cls_name, node.target.id)
            if eff_name not in class_free:
                reads.add(eff_name)
        for child in ast.iter_child_nodes(node):
            _scan_body(child, cls_name, class_free)

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            class_free = free_by_class.get((node.lineno, node.name), frozenset())
            for stmt in node.body:
                _scan_body(stmt, node.name, class_free)
    return reads


def _module_global_names(table, tree):
    names = set()

    def walk(scope):
        is_module = scope.get_type() == "module"
        for symbol in scope.get_symbols():
            if (is_module or symbol.is_global()) and (
                symbol.is_referenced() or symbol.is_assigned() or symbol.is_imported()
            ):
                names.add(symbol.get_name())
        for child in scope.get_children():
            walk(child)

    walk(table)
    names.update(_class_global_reads(tree, table))
    return names


def _source_kernel_refs(source, *, include_keys=False):
    """Collect module-level kernel names, async_compile.triton names, and optionally cache keys."""
    if include_keys:
        from torch._inductor.async_compile import CompiledTritonKernels

    tree = ast.parse(source)
    table = symtable.symtable(source, "<generated>", "exec")
    _validate_async_compile_ast(tree, source, _table=table)
    names = _module_global_names(table, tree)
    keys = set() if include_keys else None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "async_compile.triton":
            kernel_name, source_arg = _triton_call_args(node)
            names.add(kernel_name)
            if include_keys:
                keys.add(CompiledTritonKernels.key(source_arg.value))
    return (names, keys) if include_keys else names


def _needs_relocate_or_freeze(original, freeze_tuning):
    target = _DEVICE.get()
    return (target is not None and target != original) or freeze_tuning or _FREEZE_TUNING.get()


def _dedup_last_by_key(entries):
    """Keep the final snapshot per cache_key, preserving last-occurrence key order."""
    deduped = {}
    for entry in entries:
        deduped.pop(entry.cache_key, None)
        deduped[entry.cache_key] = entry
    return deduped


def _selected_flag(config, config_state, name):
    if config_state is not None:
        return config_state.get(name, getattr(type(config), name, False))
    return getattr(config, name, False)


def _filter_static_autotuners(bundle, source, bound_keys=None):
    # Epilogue-fusion benchmarking bundles template candidates that final code never names;
    # only static autotuners still named in the generated module require an async_compile binding.
    entries = () if bundle is None else bundle.static_autotuners
    if bound_keys is None:
        bound_keys = _lexical_triton_keys(source)
    if not entries:
        if bound_keys:
            raise ValueError(
                "compiled forward is missing static Inductor kernels: "
                + ", ".join(sorted(bound_keys))
            )
        return []
    # Torch loads duplicate cache keys in list order (last snapshot wins); keep only the
    # effective snapshot per bound key while validating every unbound entry against source refs.
    referenced_names = None
    bound_entries = []
    for entry_kernel in entries:
        if entry_kernel.cache_key in bound_keys:
            bound_entries.append(entry_kernel)
            continue
        if referenced_names is None:
            referenced_names = _source_kernel_refs(source)
        if entry_kernel.kernel_name in referenced_names:
            raise ValueError(
                "compiled forward has unbound static Inductor kernels: "
                f"{entry_kernel.kernel_name} ({entry_kernel.cache_key})"
            )
    retained = _dedup_last_by_key(bound_entries)
    missing = [key for key in bound_keys if key not in retained]
    if missing:
        raise ValueError(
            "compiled forward is missing static Inductor kernels: "
            + ", ".join(sorted(missing))
        )
    return list(retained.values())


def _freeze_tuning_winners(bundle):
    """Preserve completed compile-time selections while rebuilding launchers.

    Torch rechecks a serialized static winner as a one-config cache entry and
    can reopen occupancy search when it rebuilds launchers. Prepared forwards
    retain the selected config; all search and optional refinement must finish
    before serialization.
    """
    # Torch loads duplicate cache keys in list order. Only the final snapshot
    # for each key is effective; preceding snapshots can predate autotuning.
    entries = _dedup_last_by_key(bundle.static_autotuners)
    validated = []
    for entry in entries.values():
        kernel = entry.kernel
        if len(kernel.compile_results) != 1 or not kernel.is_statically_launchable():
            raise ValueError(f"compiled kernel {entry.kernel_name} has unresolved tuning candidates")
        result, = kernel.compile_results
        config = result.config
        config_state = result._flare_config_state if hasattr(result, "_flare_config_state") else None
        metadata = kernel.inductor_meta
        found_by_coordesc = _selected_flag(config, config_state, "found_by_coordesc")
        found_by_combo = _selected_flag(config, config_state, "found_by_combo_autotune")
        if (metadata.get("coordinate_descent_tuning", False)
                and kernel._should_coordesc_tune
                and not found_by_coordesc):
            raise ValueError(f"compiled kernel {entry.kernel_name} has pending coordinate-descent tuning")
        if (metadata.get("combo_tuning_groups")
                and not found_by_combo):
            raise ValueError(f"compiled kernel {entry.kernel_name} has pending combo tuning")
        validated.append((kernel, config, config_state, metadata))
    for kernel, config, config_state, metadata in validated:
        if config_state is not None:
            config.__dict__.clear()
            config.__dict__.update(config_state)
        kernel.inductor_meta = {**metadata, "dynamic_scale_rblock": False,
                                "coordinate_descent_tuning": False}
        kernel.__dict__.pop("_could_rblock_scale", None)
    bundle.static_autotuners[:] = entries.values()


def relocate_inductor(entry, original, *, freeze_tuning=False):
    if not _needs_relocate_or_freeze(original, freeze_tuning):
        return
    target = _DEVICE.get()
    relocate = target is not None and target != original
    freeze_tuning = freeze_tuning or _FREEZE_TUNING.get()
    from torch._inductor.codecache import code_hash
    from torch._inductor.output_code import CompiledFxGraph
    from torch.utils._ordered_set import OrderedSet

    graph = entry.compiled_fw.result
    if entry.compiled_bw is not None or not isinstance(graph, CompiledFxGraph):
        raise ValueError("device binding requires a compiled inference forward")
    if graph.device_idxs != OrderedSet((original.index,)):
        raise ValueError("compiled forward must use one CUDA device")
    if not relocate:
        bundle = graph._triton_bundle
        retained = _filter_static_autotuners(bundle, graph.source_code)
        if bundle is not None:
            retained_bundle = replace(bundle, static_autotuners=retained)
            _freeze_tuning_winners(retained_bundle)
            graph._triton_bundle = retained_bundle
        return
    kernel_keys = {}
    rebound_source = _device_source(graph.source_code, original.index, target.index, kernel_keys)
    bundle = graph._triton_bundle
    retained = _filter_static_autotuners(bundle, rebound_source, kernel_keys)
    staged = None
    rebound_artifacts = None
    if bundle:
        staged = [
            (
                entry_kernel.kernel,
                entry_kernel.kernel.device_props._replace(index=target.index),
                replace(entry_kernel, cache_key=kernel_keys[entry_kernel.cache_key]),
            )
            for entry_kernel in retained
        ]
        rebound_artifacts = [replace(item, device=target.index) for item in bundle.kernel_artifacts]
    if bundle is not None and freeze_tuning:
        frozen_bundle = replace(bundle, static_autotuners=retained)
        _freeze_tuning_winners(frozen_bundle)
    graph.source_code = rebound_source
    graph.cache_key = code_hash(rebound_source)
    graph.device_idxs = OrderedSet((target.index,))
    if bundle:
        for kernel, new_props, _ in staged:
            kernel.device_props = new_props
            kernel.triton_meta["device"] = target.index
            for result in kernel.compile_results:
                result.compile_meta["device"] = target.index
        graph._triton_bundle = replace(
            bundle,
            kernel_artifacts=rebound_artifacts,
            static_autotuners=[rebound_entry for _, _, rebound_entry in staged],
        )
