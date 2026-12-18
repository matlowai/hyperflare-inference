# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Symmetric VMM mappings for collective storage during rank preparation."""

import ctypes as C
from copy import copy
import inspect
import math
import os
import pickle
import struct

try:
    from multiprocessing.reduction import DupFd
except ImportError:
    # The forward pickler imports this module on Windows; descriptor passing is POSIX-only.
    DupFd = None


def _find_loaded_cudart() -> str | None:
    try:
        with open("/proc/self/maps", encoding="utf-8") as handle:
            for line in handle:
                if "libcudart" in line and "/" in line:
                    return line[line.index("/") :].strip()
    except OSError:
        return None
    return None


class _CudaRuntimeBridge:
    """Minimal libcudart runtime bridge needed alongside VMM peer allocations."""

    _LIB_CACHE: dict[str, C.CDLL] = {}

    def __init__(self, so_file: str | None = None):
        if so_file is None:
            so_file = _find_loaded_cudart()
            if so_file is None:
                raise RuntimeError("libcudart is not loaded in the current process")
        lib = self._LIB_CACHE.get(so_file)
        if lib is None:
            lib = C.CDLL(so_file)
            lib.cudaGetErrorString.restype = C.c_char_p
            lib.cudaGetErrorString.argtypes = [C.c_int]
            lib.cudaSetDevice.restype = C.c_int
            lib.cudaSetDevice.argtypes = [C.c_int]
            lib.cudaMemset.restype = C.c_int
            lib.cudaMemset.argtypes = [C.c_void_p, C.c_int, C.c_size_t]
            lib.cudaDeviceSynchronize.restype = C.c_int
            lib.cudaDeviceSynchronize.argtypes = []
            lib.cudaMemcpyAsync.restype = C.c_int
            lib.cudaMemcpyAsync.argtypes = [
                C.c_void_p,
                C.c_void_p,
                C.c_size_t,
                C.c_int,
                C.c_void_p,
            ]
            self._LIB_CACHE[so_file] = lib
        self.lib = lib

    def _check(self, result: int, operation: str) -> None:
        if result != 0:
            detail = self.lib.cudaGetErrorString(result).decode("utf-8", errors="replace")
            raise RuntimeError(f"CUDART {operation} error {result}: {detail}")

    @staticmethod
    def _void_p(ptr) -> C.c_void_p:
        return ptr if isinstance(ptr, C.c_void_p) else C.c_void_p(int(ptr))

    def cudaSetDevice(self, device: int) -> None:
        self._check(self.lib.cudaSetDevice(int(device)), "cudaSetDevice")

    def cudaMemset(self, ptr, value: int, count: int) -> None:
        self._check(self.lib.cudaMemset(self._void_p(ptr), int(value), int(count)), "cudaMemset")

    def cudaDeviceSynchronize(self) -> None:
        self._check(self.lib.cudaDeviceSynchronize(), "cudaDeviceSynchronize")

    def cudaMemcpyAsync(self, dst: int, src: int, count: int, stream: int) -> None:
        cuda_memcpy_default = 4
        self._check(
            self.lib.cudaMemcpyAsync(
                self._void_p(dst),
                self._void_p(src),
                int(count),
                cuda_memcpy_default,
                self._void_p(stream),
            ),
            "cudaMemcpyAsync",
        )


DEFAULT_PEER_SLAB_BYTES = 2 << 20
DEFAULT_PEER_SLAB_ALIGNMENT = 256
_PEER_SLAB_HANDLE_MAGIC = b"FPSLAB1\x00"
_PEER_SLAB_HANDLE_STRUCT = struct.Struct("<8sQQQQ")


def _validate_alignment(alignment: int) -> int:
    if type(alignment) is not int or alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment must be a positive power of two, got {alignment!r}")
    return alignment


class CudaByteBufferView:
    """Minimal __cuda_array_interface__ view over a raw device pointer as uint8 bytes."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (int(nbytes),),
            "typestr": "|u1",
            "data": (int(ptr), False),
            "version": 3,
        }


class _Location(C.Structure):
    _fields_ = [("kind", C.c_int), ("device", C.c_int)]


class _Access(C.Structure):
    _fields_ = [("location", _Location), ("flags", C.c_uint32)]


class PeerStorage(_CudaRuntimeBridge):
    """Use rank arenas and descriptor passing for the collective shared-buffer API."""

    def __init__(self, storage):
        super().__init__()
        self.storage = storage
        self._export_ranks = tuple(range(storage.world))
        self.owned = {}
        self.imported = {}
        self.imported_mappings = {}
        self.dynamic = {}
        storage.library.flare_core_allocate.restype = C.c_void_p

    def cudaMalloc(self, size):
        pointer = self.storage.library.flare_core_allocate(
            C.c_size_t(size), C.c_int(self.storage.device), None)
        if pointer is None:
            raise self.storage.error or MemoryError("collective allocation failed")
        self.owned[pointer] = self.storage.mappings[pointer].nbytes
        return pointer

    def cudaFree(self, pointer):
        self.storage.library.flare_core_free(C.c_void_p(pointer), C.c_size_t(0),
                                               C.c_int(self.storage.device), None)
        if self.storage.error:
            raise self.storage.error
        del self.owned[pointer]

    def for_group(self, group):
        """Share allocation ownership while exporting descriptors only to group members."""
        import torch.distributed as dist

        ranks = tuple(dist.get_process_group_ranks(group))
        if (not ranks or self.storage.rank not in ranks or len(set(ranks)) != len(ranks)
                or any(rank < 0 or rank >= self.storage.world for rank in ranks)):
            raise ValueError("peer storage group must contain the local rank and valid global ranks")
        scoped = copy(self)
        scoped._export_ranks = ranks
        return scoped

    def cudaIpcGetMemHandleBytes(self, pointer, *, ranks=None):
        if DupFd is None:
            raise RuntimeError("peer storage requires POSIX descriptor passing")
        cuda = self.storage.cuda
        ranks = self._export_ranks if ranks is None else tuple(ranks)
        region = self.dynamic.get(pointer)
        mappings = [(pointer, self.owned[pointer])] if region is None else region.mappings
        parts = []
        for address, size in mappings:
            physical, descriptor = C.c_uint64(), C.c_int()
            cuda.call("cuMemRetainAllocationHandle", C.byref(physical), C.c_void_p(address))
            try:
                cuda.call("cuMemExportToShareableHandle", C.byref(descriptor), physical,
                          C.c_int(1), C.c_uint64(0))
            finally:
                cuda.call("cuMemRelease", physical)
            try:
                descriptors = [None if rank == self.storage.rank or rank not in ranks else DupFd(descriptor.value)
                               for rank in range(self.storage.world)]
                parts.append((address, size, descriptors))
            finally:
                os.close(descriptor.value)
        return pickle.dumps((pointer, self.owned[pointer], parts))

    def cudaIpcOpenMemHandleBytes(self, data):
        base, extent, parts = pickle.loads(data)
        cuda = self.storage.cuda
        mapped = []
        try:
            for address, size, descriptors in parts:
                descriptor = descriptors[self.storage.rank].detach()
                physical = C.c_uint64()
                try:
                    cuda.call("cuMemImportFromShareableHandle", C.byref(physical),
                              C.c_void_p(descriptor), C.c_int(1))
                finally:
                    os.close(descriptor)
                try:
                    cuda.call("cuMemMap", C.c_uint64(address), C.c_size_t(size), C.c_size_t(0),
                              physical, C.c_uint64(0))
                finally:
                    cuda.call("cuMemRelease", physical)
                mapped.append((address, size))
                access = _Access(_Location(1, self.storage.device), 3)
                cuda.call("cuMemSetAccess", C.c_uint64(address), C.c_size_t(size), C.byref(access), C.c_size_t(1))
        except BaseException:
            for address, size in reversed(mapped):
                cuda.call("cuMemUnmap", C.c_uint64(address), C.c_size_t(size))
            raise
        self.imported[base] = extent
        self.imported_mappings[base] = mapped
        return base

    def cudaIpcCloseMemHandle(self, pointer):
        for address, size in self.imported_mappings.pop(pointer):
            self.storage.cuda.call("cuMemUnmap", C.c_uint64(address), C.c_size_t(size))
        del self.imported[pointer]

    def share_regions(self, group, regions):
        """Map every rank's backed cache prefixes, retaining their full virtual extents for export."""
        import torch.distributed as dist

        global_ranks = dist.get_process_group_ranks(group)
        payloads = []
        for region in regions:
            self.dynamic[region.address] = region
            self.owned[region.address] = region.extent
            payloads.append(self.cudaIpcGetMemHandleBytes(region.address, ranks=global_ranks))
        gathered = [None] * len(global_ranks)
        dist.all_gather_object(gathered, payloads, group=group)
        addresses = [[region.address] * len(global_ranks) for region in regions]
        for group_rank, (global_rank, payloads) in enumerate(zip(global_ranks, gathered, strict=True)):
            if len(payloads) != len(regions):
                raise ValueError("ranks must share the same cache regions")
            if global_rank != self.storage.rank:
                for index, payload in enumerate(payloads):
                    addresses[index][group_rank] = self.cudaIpcOpenMemHandleBytes(payload)
        return addresses

    def reset(self):
        """Reset all local signals and generation-tagged payloads after group drain."""
        import flare_heliopause

        context, _ = flare_heliopause.current_context()
        ranges = [(address, size) for address, size in self.owned.items() if address not in self.dynamic]
        flare_heliopause.export_reset_peer_storage(context, ranges, self)


class PeerSlabSlice(_CudaRuntimeBridge):
    """Suballocated slice inside a shared :class:`PeerSlab` VMM IPC buffer.

    Exposes ``.owned``, ``.peers``, ``.device_ptr``, ``.byte_offset``, ``.nbytes``,
    ``.tensor(...)`` and the ``PeerStorage``/``_CudaRuntimeBridge`` IPC interface while
    keeping ``owned`` pointing to the parent ``PeerStorage.owned`` dict so memory
    inventory accounts for the parent slab only once.
    """

    def __init__(self, slab: "PeerSlab", *, byte_offset: int, nbytes: int):
        self.slab = slab
        self.storage = slab.storage
        self.lib = slab.lib
        self.byte_offset = int(byte_offset)
        self.nbytes = int(nbytes)
        self.device_ptr = slab.device_ptr + self.byte_offset
        self.peers = tuple(base + self.byte_offset for base in slab.peers)
        self.rank = slab.rank
        self.world_size = slab.world_size
        self._allocated = False

    @property
    def peer_storage(self):
        return self.slab.peer_storage

    @property
    def owned(self):
        return self.slab.owned

    @property
    def imported(self):
        return self.slab.imported

    @property
    def imported_mappings(self):
        return self.slab.imported_mappings

    @property
    def dynamic(self):
        return self.slab.dynamic

    def tensor(self, shape, dtype, *, rank: int | None = None, device=None):
        """Return a zero-copy ``torch.Tensor`` view over this slice on ``rank`` (default local)."""
        import torch
        from ignition.preparation.persistent import tensor_from_pointer

        if self.slab._closed:
            raise RuntimeError("cannot create a tensor view from a closed PeerSlab")
        shape = tuple(int(dim) for dim in shape)
        if any(dim < 0 for dim in shape):
            raise ValueError(f"tensor shape dimensions must be non-negative, got {shape}")
        numel = math.prod(shape) if shape else 1
        needed = numel * dtype.itemsize
        if needed > self.nbytes:
            raise ValueError(
                f"tensor view of shape {shape} ({dtype}, {needed} bytes) exceeds slice size {self.nbytes}"
            )
        if rank is None:
            ptr = self.device_ptr
        else:
            if type(rank) is not int or not (0 <= rank < len(self.peers)):
                raise IndexError(f"rank {rank!r} out of range for world {len(self.peers)}")
            ptr = self.peers[rank]
        if device is None:
            dev_index = getattr(self.storage, "device", None)
            device = torch.device("cuda", dev_index) if dev_index is not None else torch.device("cuda")
        return tensor_from_pointer(ptr, shape=shape, dtype=dtype, device=device, nbytes=needed)

    def cudaMalloc(self, size: int) -> int:
        if self.slab._closed:
            raise RuntimeError("cannot allocate from a closed PeerSlab")
        if type(size) is not int or size <= 0:
            raise ValueError(f"allocation size must be a positive int, got {size!r}")
        if self._allocated:
            raise MemoryError(
                "PeerSlabSlice already has an active allocation; free it before allocating again"
            )
        if size > self.nbytes:
            raise MemoryError(f"requested {size} bytes exceeds PeerSlabSlice size {self.nbytes}")
        self._allocated = True
        return self.device_ptr

    def cudaFree(self, pointer: int) -> None:
        if int(pointer) != self.device_ptr:
            raise KeyError(f"pointer {int(pointer):#x} does not belong to this PeerSlabSlice")
        self._allocated = False

    def cudaIpcGetMemHandleBytes(self, pointer: int, *, ranks=None) -> bytes:
        if self.slab._closed:
            raise RuntimeError("cannot export handle from a closed PeerSlab")
        if int(pointer) != self.device_ptr:
            raise KeyError(f"pointer {int(pointer):#x} does not belong to this PeerSlabSlice")
        return self.slab.cudaIpcGetMemHandleBytes(self.device_ptr, ranks=ranks)

    def cudaIpcOpenMemHandleBytes(self, data: bytes) -> int:
        return self.slab.cudaIpcOpenMemHandleBytes(data)

    def cudaIpcCloseMemHandle(self, pointer: int) -> None:
        self.slab.cudaIpcCloseMemHandle(pointer)


class PeerSlab(_CudaRuntimeBridge):
    """Pack multiple small symmetric peer-IPC buffers into ONE VMM allocation.

    Allocates a single ``capacity_bytes`` (default 2 MiB) VMM IPC buffer via
    ``peer_storage.cudaMalloc(capacity_bytes)`` and exchanges its IPC descriptor
    once across ``group``.

    Supports two backwards-compatible usage modes:
    1. Explicit carving via :meth:`suballocate` returning a :class:`PeerSlabSlice`.
    2. Passing the ``PeerSlab`` directly as ``ipc=`` to b12x collectives; small
       ``cudaMalloc`` requests bump-allocate out of the slab with zero extra VMM
       allocations or IPC descriptor exchanges, while oversized requests fall back
       to ``peer_storage`` when ``fallback=True``.

    ``peer_storage.owned`` records only the single parent slab allocation so
    ``memory_inventory`` never double-counts suballocated slices.
    """

    def __init__(
        self,
        peer_storage,
        group=None,
        capacity_bytes: int = DEFAULT_PEER_SLAB_BYTES,
        *,
        alignment: int = DEFAULT_PEER_SLAB_ALIGNMENT,
        fallback: bool = True,
        zero_init: bool = False,
    ):
        if type(capacity_bytes) is not int or capacity_bytes <= 0:
            raise ValueError(f"capacity_bytes must be a positive int, got {capacity_bytes!r}")
        self.alignment = _validate_alignment(alignment)
        self.peer_storage = peer_storage
        self.storage = getattr(peer_storage, "storage", None)
        self.lib = getattr(peer_storage, "lib", None)
        self.group = group
        self.capacity_bytes = capacity_bytes
        self.fallback = bool(fallback)
        self.zero_init = bool(zero_init)
        self._group_ranks: tuple[int, ...] | None = None
        export_fn = getattr(peer_storage, "cudaIpcGetMemHandleBytes", None)
        try:
            self._export_accepts_ranks = bool(
                callable(export_fn) and "ranks" in inspect.signature(export_fn).parameters
            )
        except (TypeError, ValueError):
            self._export_accepts_ranks = False
        local_id = int.from_bytes(os.urandom(8), "little")

        self.device_ptr = int(peer_storage.cudaMalloc(capacity_bytes))
        self._remote_ptrs: tuple[int, ...] = ()
        remote_ptrs: list[int] = []
        try:
            if self.zero_init:
                self._zero_memory(self.device_ptr, capacity_bytes)

            if group is not None:
                import torch.distributed as dist

                self.rank = dist.get_rank(group=group)
                self.world_size = dist.get_world_size(group=group)
                if self.world_size == 1:
                    self._slab_id = local_id
                    self.peers = (self.device_ptr,)
                else:
                    get_ranks = getattr(dist, "get_process_group_ranks", None)
                    group_ranks = None
                    if callable(get_ranks):
                        try:
                            group_ranks = tuple(get_ranks(group))
                        except Exception:
                            group_ranks = None
                    self._group_ranks = group_ranks
                    local_handle = self._export_peer_handle(self.device_ptr)
                    gathered = [None] * self.world_size
                    dist.all_gather_object(gathered, (local_id, capacity_bytes, local_handle), group=group)
                    expected_id = gathered[0][0]
                    for peer_rank, (_, peer_cap, _) in enumerate(gathered):
                        if peer_cap != capacity_bytes:
                            raise ValueError(
                                f"PeerSlab capacity mismatch on rank {peer_rank}: {peer_cap} != {capacity_bytes}"
                            )
                    self._slab_id = expected_id
                    peers = []
                    for peer_rank, (_, _, handle) in enumerate(gathered):
                        if peer_rank == self.rank:
                            peers.append(self.device_ptr)
                        else:
                            opened = int(peer_storage.cudaIpcOpenMemHandleBytes(handle))
                            peers.append(opened)
                            remote_ptrs.append(opened)
                    self.peers = tuple(peers)
                    self._remote_ptrs = tuple(remote_ptrs)
            else:
                self._slab_id = local_id
                self.rank = 0
                self.world_size = 1
                self.peers = (self.device_ptr,)
        except BaseException as exc:
            for ptr in reversed(remote_ptrs):
                try:
                    peer_storage.cudaIpcCloseMemHandle(ptr)
                except BaseException as cleanup_error:
                    exc.add_note(f"PeerSlab init cleanup failed closing handle {ptr:#x}: {cleanup_error!r}")
            try:
                peer_storage.cudaFree(self.device_ptr)
            except BaseException as cleanup_error:
                exc.add_note(f"PeerSlab init cleanup failed freeing slab {self.device_ptr:#x}: {cleanup_error!r}")
            raise

        self._cursor = 0
        self._suballocs: dict[int, PeerSlabSlice] = {}
        self._opened_suballocs: dict[int, int] = {}
        self._fallback_ptrs: set[int] = set()
        self._fallback_remote_ptrs: dict[int, int] = {}
        self._closed = False

    def _export_peer_handle(self, ptr: int, *, ranks=None) -> bytes:
        export_fn = self.peer_storage.cudaIpcGetMemHandleBytes
        resolved_ranks = self._group_ranks if ranks is None else ranks
        if resolved_ranks is not None and self._export_accepts_ranks:
            return export_fn(ptr, ranks=resolved_ranks)
        return export_fn(ptr)

    def _zero_memory(self, ptr: int, nbytes: int) -> None:
        if self.lib is not None:
            self.cudaMemset(ptr, 0, nbytes)
            self.cudaDeviceSynchronize()
        elif callable(getattr(self.peer_storage, "cudaMemset", None)) and (
            not isinstance(self.peer_storage, _CudaRuntimeBridge)
            or "cudaMemset" in getattr(self.peer_storage, "__dict__", ())
        ):
            self.peer_storage.cudaMemset(ptr, 0, nbytes)
            peer_sync = getattr(self.peer_storage, "cudaDeviceSynchronize", None)
            if callable(peer_sync):
                peer_sync()
            elif self.storage is not None and getattr(self.storage, "cuda", None) is not None:
                self.storage.cuda.call("cuCtxSynchronize")
            else:
                raise RuntimeError(
                    "PeerSlab(zero_init=True) cannot synchronize zero-init: peer_storage lacks "
                    "cudaDeviceSynchronize and storage.cuda is unavailable"
                )
        elif self.storage is not None and getattr(self.storage, "cuda", None) is not None:
            self.storage.cuda.call("cuMemsetD8_v2", C.c_uint64(ptr), C.c_ubyte(0), C.c_size_t(nbytes))
            self.storage.cuda.call("cuCtxSynchronize")
        else:
            raise RuntimeError(
                "PeerSlab(zero_init=True) cannot zero memory: neither cudart cudaMemset "
                "nor storage.cuda cuMemsetD8_v2 is available"
            )

    @property
    def owned(self):
        return self.peer_storage.owned

    @property
    def imported(self):
        return self.peer_storage.imported

    @property
    def imported_mappings(self):
        return self.peer_storage.imported_mappings

    @property
    def dynamic(self):
        return self.peer_storage.dynamic

    @property
    def used_bytes(self) -> int:
        return self._cursor

    @property
    def remaining_bytes(self) -> int:
        return self.capacity_bytes - self._cursor

    @property
    def closed(self) -> bool:
        return self._closed

    def _carve(self, nbytes: int, align: int) -> tuple[int, PeerSlabSlice | None]:
        offset = (self._cursor + align - 1) & ~(align - 1)
        if offset + nbytes > self.capacity_bytes:
            return offset, None
        self._cursor = offset + nbytes
        sl = PeerSlabSlice(self, byte_offset=offset, nbytes=nbytes)
        self._suballocs[sl.device_ptr] = sl
        return offset, sl

    def suballocate(self, nbytes: int, alignment: int | None = None) -> PeerSlabSlice:
        """Carve an aligned slice out of this slab without creating a new VMM allocation."""
        if self._closed:
            raise RuntimeError("cannot suballocate from a closed PeerSlab")
        if type(nbytes) is not int or nbytes <= 0:
            raise ValueError(f"nbytes must be a positive int, got {nbytes!r}")
        align = self.alignment if alignment is None else _validate_alignment(alignment)
        offset, sl = self._carve(nbytes, align)
        if sl is None:
            raise MemoryError(
                f"PeerSlab exhausted: requested {nbytes} bytes at aligned offset {offset} "
                f"exceeds capacity {self.capacity_bytes}"
            )
        return sl

    def cudaMalloc(self, size: int) -> int:
        if self._closed:
            raise RuntimeError("cannot allocate from a closed PeerSlab")
        if type(size) is not int or size <= 0:
            raise ValueError(f"size must be a positive int, got {size!r}")
        offset, sl = self._carve(size, self.alignment)
        if sl is not None:
            return sl.device_ptr
        if self.fallback:
            ptr = int(self.peer_storage.cudaMalloc(size))
            if self.zero_init:
                try:
                    self._zero_memory(ptr, size)
                except BaseException as exc:
                    try:
                        self.peer_storage.cudaFree(ptr)
                    except BaseException as cleanup_error:
                        exc.add_note(f"PeerSlab fallback cleanup failed freeing {ptr:#x}: {cleanup_error!r}")
                    raise
            self._fallback_ptrs.add(ptr)
            return ptr
        raise MemoryError(
            f"PeerSlab exhausted: requested {size} bytes at aligned offset {offset} "
            f"exceeds capacity {self.capacity_bytes}"
        )

    def cudaFree(self, pointer: int) -> None:
        ptr = int(pointer)
        if ptr in self._suballocs:
            self._suballocs[ptr]._allocated = False
            return
        if ptr in self._fallback_ptrs:
            self._fallback_ptrs.remove(ptr)
            self.peer_storage.cudaFree(ptr)
            return
        raise KeyError(f"pointer {ptr:#x} does not belong to this PeerSlab")

    def cudaIpcGetMemHandleBytes(self, pointer: int, *, ranks=None) -> bytes:
        if self._closed:
            raise RuntimeError("cannot export handle from a closed PeerSlab")
        ptr = int(pointer)
        sl = self._suballocs.get(ptr)
        if sl is not None:
            return _PEER_SLAB_HANDLE_STRUCT.pack(
                _PEER_SLAB_HANDLE_MAGIC,
                self._slab_id,
                self.rank,
                sl.byte_offset,
                sl.nbytes,
            )
        return self._export_peer_handle(ptr, ranks=ranks)

    def cudaIpcOpenMemHandleBytes(self, data: bytes) -> int:
        if self._closed:
            raise RuntimeError("cannot open handle on a closed PeerSlab")
        if (
            isinstance(data, (bytes, bytearray, memoryview))
            and len(data) == _PEER_SLAB_HANDLE_STRUCT.size
            and bytes(data[: len(_PEER_SLAB_HANDLE_MAGIC)]) == _PEER_SLAB_HANDLE_MAGIC
        ):
            _, slab_id, src_rank, byte_offset, nbytes = _PEER_SLAB_HANDLE_STRUCT.unpack(data)
            if slab_id != self._slab_id:
                raise ValueError(f"PeerSlab handle mismatch: slab {slab_id} != {self._slab_id}")
            if not (0 <= src_rank < len(self.peers)):
                raise ValueError(f"PeerSlab handle rank {src_rank} out of range for world {len(self.peers)}")
            if nbytes <= 0 or byte_offset + nbytes > self.capacity_bytes:
                raise ValueError(
                    f"PeerSlab handle range [{byte_offset}, {byte_offset + nbytes}) exceeds {self.capacity_bytes}"
                )
            remote_ptr = self.peers[src_rank] + byte_offset
            self._opened_suballocs[remote_ptr] = self._opened_suballocs.get(remote_ptr, 0) + 1
            return remote_ptr
        remote_ptr = int(self.peer_storage.cudaIpcOpenMemHandleBytes(data))
        self._fallback_remote_ptrs[remote_ptr] = self._fallback_remote_ptrs.get(remote_ptr, 0) + 1
        return remote_ptr

    def cudaIpcCloseMemHandle(self, pointer: int) -> None:
        if self._closed:
            raise RuntimeError("cannot close handle on a closed PeerSlab")
        ptr = int(pointer)
        count = self._opened_suballocs.get(ptr)
        if count is not None:
            if count == 1:
                del self._opened_suballocs[ptr]
            else:
                self._opened_suballocs[ptr] = count - 1
            return
        fb_count = self._fallback_remote_ptrs.get(ptr)
        if fb_count is not None:
            if fb_count == 1:
                del self._fallback_remote_ptrs[ptr]
            else:
                self._fallback_remote_ptrs[ptr] = fb_count - 1
            self.peer_storage.cudaIpcCloseMemHandle(ptr)
            return
        if any(base <= ptr < base + self.capacity_bytes for base in self._remote_ptrs):
            raise KeyError(f"pointer {ptr:#x} is not an open PeerSlab slice handle")
        raise KeyError(f"pointer {ptr:#x} is not an open PeerSlab handle")

    def for_group(self, group):
        if group is self.group:
            return self
        raise ValueError("PeerSlab is scoped to its construction process group")

    def reset(self):
        self.peer_storage.reset()

    def close(self) -> None:
        """Unmap remote slab peers and free the backing and fallback VMM allocations."""
        if self._closed:
            return
        self._closed = True
        first_error = None
        for ptr in reversed(self._remote_ptrs):
            try:
                self.peer_storage.cudaIpcCloseMemHandle(ptr)
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        self._remote_ptrs = ()
        self.peers = ()
        self._suballocs.clear()
        self._opened_suballocs.clear()
        fallback_remote_ptrs = list(self._fallback_remote_ptrs.items())
        self._fallback_remote_ptrs.clear()
        for ptr, count in reversed(fallback_remote_ptrs):
            for _ in range(count):
                try:
                    self.peer_storage.cudaIpcCloseMemHandle(ptr)
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc
        fallback_ptrs = list(self._fallback_ptrs)
        self._fallback_ptrs.clear()
        for ptr in fallback_ptrs:
            try:
                self.peer_storage.cudaFree(ptr)
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        try:
            self.peer_storage.cudaFree(self.device_ptr)
        except BaseException as exc:
            if first_error is None:
                first_error = exc
        if first_error is not None:
            raise first_error

    def __enter__(self) -> "PeerSlab":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc is None:
            self.close()
            return
        try:
            self.close()
        except BaseException as cleanup_error:
            exc.add_note(f"PeerSlab cleanup also failed: {cleanup_error!r}")
