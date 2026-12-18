# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Final tensor destinations packed into core-owned device mappings."""

from contextvars import ContextVar
import ctypes as C
import math
from threading import RLock

import torch


_ACTIVE_STORAGE = ContextVar("flare_persistent_storage", default=None)
_DLPACK_CPU = 1
_DLPACK_CUDA = 2
_DLPACK_UINT = 1
_LIVE_DLPACK_LOCK = RLock()
_LIVE_DLPACK: dict[int, tuple] = {}


class _DLDevice(C.Structure):
    _fields_ = [("device_type", C.c_int), ("device_id", C.c_int32)]


class _DLDataType(C.Structure):
    _fields_ = [("code", C.c_uint8), ("bits", C.c_uint8), ("lanes", C.c_uint16)]


class _DLTensor(C.Structure):
    _fields_ = [
        ("data", C.c_void_p),
        ("device", _DLDevice),
        ("ndim", C.c_int32),
        ("dtype", _DLDataType),
        ("shape", C.POINTER(C.c_int64)),
        ("strides", C.POINTER(C.c_int64)),
        ("byte_offset", C.c_uint64),
    ]


class _DLManagedTensor(C.Structure):
    pass


_DLPACK_DELETER = C.CFUNCTYPE(None, C.POINTER(_DLManagedTensor))
_DLManagedTensor._fields_ = [
    ("dl_tensor", _DLTensor),
    ("manager_ctx", C.c_void_p),
    ("deleter", _DLPACK_DELETER),
]
_CAPSULE_DESTRUCTOR = C.PYFUNCTYPE(None, C.c_void_p)
_PYCAPSULE_NEW = C.pythonapi.PyCapsule_New
_PYCAPSULE_NEW.argtypes = [C.c_void_p, C.c_char_p, _CAPSULE_DESTRUCTOR]
_PYCAPSULE_NEW.restype = C.py_object
_PYCAPSULE_IS_VALID = C.pythonapi.PyCapsule_IsValid
_PYCAPSULE_IS_VALID.argtypes = [C.c_void_p, C.c_char_p]
_PYCAPSULE_IS_VALID.restype = C.c_int
_PYCAPSULE_GET_POINTER = C.pythonapi.PyCapsule_GetPointer
_PYCAPSULE_GET_POINTER.argtypes = [C.c_void_p, C.c_char_p]
_PYCAPSULE_GET_POINTER.restype = C.c_void_p


@_DLPACK_DELETER
def _release_dlpack_managed(managed_ptr):
    address = C.addressof(managed_ptr.contents)
    with _LIVE_DLPACK_LOCK:
        _LIVE_DLPACK.pop(address, None)


@_CAPSULE_DESTRUCTOR
def _release_unused_dlpack_capsule(capsule):
    if _PYCAPSULE_IS_VALID(capsule, b"dltensor"):
        address = _PYCAPSULE_GET_POINTER(capsule, b"dltensor")
        with _LIVE_DLPACK_LOCK:
            _LIVE_DLPACK.pop(address, None)


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    stride = 1
    result = []
    for extent in reversed(shape):
        result.append(stride)
        stride *= max(1, int(extent))
    return tuple(reversed(result))


def _storage_from_pointer_dlpack(pointer: int, device: torch.device, nbytes: int):
    """Wrap an externally owned host or CUDA address in a non-owning Torch UntypedStorage via DLPack.

    Used as a fallback on PyTorch builds (such as older JetPack/Jetson wheels) that do not expose
    the private ``torch._C._construct_storage_from_data_pointer`` binding.
    """
    if device.type == "cpu":
        dl_device = (_DLPACK_CPU, 0)
    elif device.type == "cuda":
        index = torch.cuda.current_device() if device.index is None else int(device.index)
        dl_device = (_DLPACK_CUDA, index)
    else:
        raise ValueError(f"unsupported device type for external storage: {device}")

    shape_arr = (C.c_int64 * 1)(int(nbytes))
    strides_arr = (C.c_int64 * 1)(1)
    managed = _DLManagedTensor(
        dl_tensor=_DLTensor(
            data=C.c_void_p(int(pointer)),
            device=_DLDevice(*dl_device),
            ndim=1,
            dtype=_DLDataType(_DLPACK_UINT, 8, 1),
            shape=shape_arr,
            strides=strides_arr,
            byte_offset=0,
        ),
        manager_ctx=None,
        deleter=_release_dlpack_managed,
    )
    entry = (managed, shape_arr, strides_arr)
    address = C.addressof(managed)

    class _ExternalDLPack:
        def __dlpack__(self, stream=None):
            del stream
            with _LIVE_DLPACK_LOCK:
                _LIVE_DLPACK[address] = entry
            try:
                return _PYCAPSULE_NEW(address, b"dltensor", _release_unused_dlpack_capsule)
            except BaseException:
                with _LIVE_DLPACK_LOCK:
                    _LIVE_DLPACK.pop(address, None)
                raise

        def __dlpack_device__(self):
            return dl_device

    return torch.from_dlpack(_ExternalDLPack()).untyped_storage()


def tensor_from_pointer(
    pointer: int,
    *,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    nbytes: int,
) -> torch.Tensor:
    """Create a contiguous non-owning tensor view over an externally managed address."""
    resolved = torch.device(device)
    constructor = getattr(torch._C, "_construct_storage_from_data_pointer", None)
    if constructor is not None:
        storage = constructor(int(pointer), resolved, int(nbytes))
    else:
        storage = _storage_from_pointer_dlpack(int(pointer), resolved, int(nbytes))
    return torch.empty(0, dtype=dtype, device=resolved).set_(
        storage, 0, shape, _contiguous_strides(shape)
    )


def active_core_storage():
    """Return the core storage owning persistent destinations in this context."""
    return _ACTIVE_STORAGE.get()


def allocated_tensor_bytes(device=None):
    """Count active Torch allocations and packed model tensor destinations."""
    allocated = torch.cuda.memory_allocated(device)
    storage = active_core_storage()
    if storage is None:
        return allocated
    arenas = getattr(storage, "_persistent_arenas", None)
    if arenas is None:
        arena = getattr(storage, "_persistent_arena", None)
        arenas = () if arena is None else (arena,)
    active = [arena for arena in arenas if not arena.closed]
    if not active:
        return allocated
    target = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    if target.type == "cuda" and (target.index is None or target.index == storage.device):
        allocated += sum(arena.used for arena in active)
    return allocated


def _layout(shape, dtype, stride):
    shape = (shape,) if type(shape) is int else tuple(shape)
    if any(type(size) is not int or size < 0 for size in shape):
        raise ValueError("persistent tensor dimensions must be nonnegative integers")
    if not isinstance(dtype, torch.dtype):
        raise TypeError("persistent tensors require a torch dtype")
    if stride is None:
        strides, step = [], 1
        for size in reversed(shape):
            strides.append(step)
            step *= max(1, size)
        stride = tuple(reversed(strides))
    else:
        stride = tuple(stride)
        if len(stride) != len(shape) or any(type(step) is not int or step < 0 for step in stride):
            raise ValueError("persistent tensor strides must match the shape and be nonnegative integers")
    if not math.prod(shape):
        return shape, stride, 0
    span = 1
    for step, size in sorted((step, size) for size, step in zip(shape, stride) if size > 1):
        if step < span:
            raise ValueError("persistent tensors require nonoverlapping strides")
        span += (size - 1) * step
    return shape, stride, span * dtype.itemsize


def persistent_empty(shape, dtype, device, *, stride=None, alignment=256):
    """Allocate a final destination, using packed storage during core preparation."""
    if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
        raise ValueError("persistent tensor alignment must be a positive power of two")
    shape, stride, nbytes = _layout(shape, dtype, stride)
    device = torch.device(device)
    storage = active_core_storage()
    if storage is None or device.type != "cuda" or not nbytes:
        return torch.empty_strided(shape, stride, dtype=dtype, device=device)
    ordinal = torch.cuda.current_device() if device.index is None else device.index
    if ordinal != storage.device:
        raise ValueError("persistent tensor device must match the core rank")
    return storage._persistent_empty(shape, stride, dtype, nbytes, alignment)


def persistent_zeros(shape, dtype, device, *, stride=None, alignment=256):
    """Allocate and zero a final tensor destination."""
    return persistent_empty(shape, dtype, device, stride=stride, alignment=alignment).zero_()


def persistent_full(shape, fill_value, dtype, device, *, stride=None, alignment=256):
    """Allocate and fill a final tensor destination."""
    return persistent_empty(shape, dtype, device, stride=stride, alignment=alignment).fill_(fill_value)


def _in_active_host_region(tensor, storage):
    if storage is None or tensor.numel() == 0:
        return False
    regions = getattr(storage, "host_regions", None)
    if not regions:
        return False
    ptr = tensor.data_ptr()
    _, _, nbytes = _layout(tensor.shape, tensor.dtype, tensor.stride())
    end = ptr + nbytes
    return any(
        not getattr(region, "closed", False)
        and region.address <= ptr
        and end <= region.address + region.extent
        for region in regions
    )


def persistent_copy(tensor, *, alignment=256, preserve_host: bool = False):
    """Copy a final tensor into packed device storage while preserving its shape and strides.

    When ``preserve_host=True`` and ``tensor`` is already backed by an active ``CoreStorage``
    ``MappedHost`` region, it is retained in place rather than copied back into device VRAM.
    Default ``preserve_host=False`` guarantees callers always materialize a true VRAM copy.
    """
    if preserve_host:
        storage = active_core_storage()
        if _in_active_host_region(tensor, storage):
            return tensor
    return persistent_empty(tensor.shape, tensor.dtype, tensor.device,
                            stride=tensor.stride(), alignment=alignment).copy_(tensor)


def persistent_cat(tensors, dim=0):
    """Concatenate matching final tensors directly into a packed destination."""
    tensors = tuple(tensors)
    if not tensors:
        raise ValueError("persistent concatenation requires at least one tensor")
    first = tensors[0]
    if type(dim) is not int or first.ndim == 0 or not -first.ndim <= dim < first.ndim:
        raise ValueError("persistent concatenation requires a valid tensor dimension")
    dim %= first.ndim
    if any(tensor.ndim != first.ndim or tensor.dtype != first.dtype or tensor.device != first.device
           or any(size != other for axis, (size, other) in enumerate(zip(first.shape, tensor.shape))
                  if axis != dim) for tensor in tensors):
        raise ValueError("persistent concatenation requires matching shapes, dtypes, and devices")
    shape = list(first.shape)
    shape[dim] = sum(tensor.shape[dim] for tensor in tensors)
    output = persistent_empty(shape, first.dtype, first.device)
    offset = 0
    for tensor in tensors:
        output.narrow(dim, offset, tensor.shape[dim]).copy_(tensor)
        offset += tensor.shape[dim]
    return output


class PersistentTensorArena:
    """Map a stable virtual prefix and pack final, nonoverlapping tensor destinations."""

    def __init__(self, region, capacity, granularity):
        self.region, self.capacity, self.granularity = region, capacity, granularity
        self.used = 0
        self.padding = []
        self.closed = False

    def can_fit(self, dtype, nbytes, alignment):
        if self.closed:
            return False
        alignment = max(alignment, dtype.itemsize)
        start = -(-(self.region.address + self.used) // alignment) * alignment
        end = start + nbytes - self.region.address
        return end <= self.capacity

    def empty(self, shape, stride, dtype, nbytes, alignment):
        if self.closed:
            raise RuntimeError("persistent tensor storage is closed")
        alignment = max(alignment, dtype.itemsize)
        start = -(-(self.region.address + self.used) // alignment) * alignment
        end = start + nbytes - self.region.address
        if end > self.capacity:
            raise MemoryError("persistent tensor storage exceeds its reserved device capacity")
        backed = -(-end // self.granularity) * self.granularity
        self.region.grow(backed)
        tensor = tensor_from_pointer(start, shape=(nbytes // dtype.itemsize,), dtype=dtype,
            device=torch.device("cuda", self.region.device), nbytes=nbytes).as_strided(shape, stride)
        if start > self.region.address + self.used:
            self.padding.append((self.region.address + self.used, start))
        self.used = end
        return tensor

    def unused_ranges(self):
        if self.closed:
            return []
        result = list(self.padding)
        if self.used < self.region.nbytes:
            result.append((self.region.address + self.used, self.region.address + self.region.nbytes))
        return result

    def close(self):
        self.region.close()
        self.closed = True
