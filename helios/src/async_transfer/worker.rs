/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Runtime worker thread, pinned host byte pool, Copy Engine stream, and bounded shutdown drain
//! for `AsyncTransfer`.

use std::{
    collections::VecDeque,
    ptr::null_mut,
    sync::{
        Arc, Mutex, OnceLock, RwLock,
        atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use crate::{
    Error, ExecutionError, Result,
    runtime_core::driver::{
        CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS, CU_MEMHOSTREGISTER_PORTABLE,
        CU_STREAM_NON_BLOCKING, CU_STREAM_WRITE_VALUE_DEFAULT, CUDA_ERROR_NOT_READY, Driver,
        Handle,
    },
};

use super::{
    io_backend::{IoBackend, IoCompletion},
    ring::{
        ABI_VERSION, ChannelState, ControlHeader, ErrorCode, ExtentEntry,
        FLAG_DEVICE_COMPLETIONS, FLAG_STREAM_WRITE_VALUE64, HEADER_BYTES, Priority,
        TransferCommand, ValidatedCommand, completion_error_sentinel, host_completions_offset,
        validate_command,
    },
    scheduler::{CompletionNotice, OpId, TransferScheduler},
};

const DRAIN_TIMEOUT: Duration = Duration::from_secs(5);
const ACTIVE_SPIN_WINDOW: Duration = Duration::from_millis(50);
const BUSY_SPIN_LIMIT: u32 = 512;
const IDLE_SPIN_LIMIT: u32 = 4096;
const BUSY_PARK_INTERVAL: Duration = Duration::from_micros(50);
const IDLE_PARK_INTERVAL: Duration = Duration::from_micros(200);
const DEFAULT_MAX_TOTAL_IO: usize = 16;
const DEFAULT_MAX_BG_IO: usize = 4;
const DEFAULT_MAX_TOTAL_DMA: usize = 16;
const DEFAULT_MAX_BG_DMA: usize = 4;
const DEFAULT_MAX_D2H: usize = 2;
const DEFAULT_BOUNCE_SLOTS: usize = 16;
const MAX_BOUNCE_SLOTS: usize = 32;
pub(crate) const MAX_BOUNCE_SLOT_BYTES: u64 = 32 << 20;
/// Maximum pinned host bounce buffer registered by one channel (`DEFAULT_BOUNCE_SLOTS * MAX_BOUNCE_SLOT_BYTES`).
pub(crate) const MAX_BOUNCE_POOL_BYTES: u64 = (DEFAULT_BOUNCE_SLOTS as u64) * MAX_BOUNCE_SLOT_BYTES;
/// Total host RAM threshold below which one channel's pinned bounce pool is capped to
/// [`LOW_RAM_MAX_BOUNCE_POOL_BYTES`] instead of [`MAX_BOUNCE_POOL_BYTES`].
pub(crate) const LOW_RAM_THRESHOLD_BYTES: u64 = 16 << 30;
/// Maximum pinned host bounce buffer registered by one channel on hosts with less than
/// [`LOW_RAM_THRESHOLD_BYTES`] total RAM.
pub(crate) const LOW_RAM_MAX_BOUNCE_POOL_BYTES: u64 = 64 << 20;

static NEXT_WORKER_ORDINAL: AtomicUsize = AtomicUsize::new(0);

/// Effective total host RAM in bytes for bounce-pool and host-pool sizing, clamped to active
/// Linux cgroup v1 and v2 memory limits when present and cached for the lifetime of the process.
///
/// Both cache-sizing reservation (`runtime_core::memory`) and channel allocation
/// (`AsyncTransferRuntime::new`) call this helper so the reserved bounce ceiling and allocated
/// bounce geometry agree on the 16 GiB threshold.
pub(crate) fn total_host_ram_bytes() -> u64 {
    static TOTAL_HOST_RAM: OnceLock<u64> = OnceLock::new();
    *TOTAL_HOST_RAM.get_or_init(|| crate::os::total_host_memory().unwrap_or(0))
}

/// Effective bounce-pool byte cap for a host with `total_host_ram` bytes of RAM.
/// Hosts with fewer than 16 GiB of RAM cap the bounce pool to
/// [`LOW_RAM_MAX_BOUNCE_POOL_BYTES`] (64 MiB); hosts at or above the threshold (or with unknown
/// `0` total RAM) use [`MAX_BOUNCE_POOL_BYTES`] (512 MiB).
pub(crate) fn effective_max_bounce_pool_bytes(total_host_ram: u64) -> u64 {
    if total_host_ram > 0 && total_host_ram < LOW_RAM_THRESHOLD_BYTES {
        LOW_RAM_MAX_BOUNCE_POOL_BYTES
    } else {
        MAX_BOUNCE_POOL_BYTES
    }
}

/// Upper bound on pinned bounce bytes registered by one channel with the given direct-I/O
/// alignment on a host with `total_host_ram` bytes of RAM. Returns `0` when `alignment` is not a
/// positive power of two or exceeds the effective slot ceiling, because bounce staging is disabled.
pub(crate) fn max_bounce_pool_bytes_for_host(alignment: u32, total_host_ram: u64) -> u64 {
    let align = u64::from(alignment);
    let pool_cap = effective_max_bounce_pool_bytes(total_host_ram);
    let slot_cap = MAX_BOUNCE_SLOT_BYTES.min(pool_cap);
    if align == 0 || !align.is_power_of_two() || align > slot_cap {
        return 0;
    }
    pool_cap
}

/// Compute `(bounce_slots, bounce_slot_bytes)` for a channel's maximum extent size, direct-I/O
/// alignment, and total host RAM.
///
/// Rounds `max_extent_bytes` up to `alignment` before applying the slot ceiling; if the aligned
/// slot exceeds [`MAX_BOUNCE_SLOT_BYTES`] or the host's effective bounce-pool cap, bounce staging
/// is disabled (`(0, 0)`) so `slots * slot_bytes <= max_bounce_pool_bytes_for_host(...)` holds.
pub(crate) fn bounce_pool_geometry_for_host(
    max_extent_bytes: u64,
    alignment: u32,
    total_host_ram: u64,
) -> (usize, u64) {
    let align = u64::from(alignment);
    let pool_cap = effective_max_bounce_pool_bytes(total_host_ram);
    let slot_cap = MAX_BOUNCE_SLOT_BYTES.min(pool_cap);
    if max_extent_bytes == 0 || align == 0 || !align.is_power_of_two() || align > slot_cap {
        return (0, 0);
    }
    let Some(slot_bytes) = max_extent_bytes.checked_next_multiple_of(align) else {
        return (0, 0);
    };
    if slot_bytes > slot_cap {
        return (0, 0);
    }
    let min_slots = if pool_cap < MAX_BOUNCE_POOL_BYTES {
        1u64
    } else {
        DEFAULT_BOUNCE_SLOTS as u64
    };
    let slots = (pool_cap / slot_bytes).clamp(min_slots, MAX_BOUNCE_SLOTS as u64) as usize;
    (slots, slot_bytes)
}

/// Immutable configuration passed to [`AsyncTransferRuntime::new`].
#[derive(Clone, Debug)]
pub struct ChannelConfig {
    pub name: String,
    pub rank: usize,
    pub device_pool_base: u64,
    pub device_pool_bytes: u64,
    pub host_pool_bytes: u64,
    pub control_address: usize,
    pub control_bytes: usize,
    pub device_completions_base: u64,
    pub completion_slots: u32,
    pub ring_capacity: u32,
    pub alignment: u32,
    pub extents: Vec<ExtentEntry>,
}

/// Lock-free telemetry snapshot from one `AsyncTransfer` channel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsyncTransferSnapshot {
    pub name: String,
    pub rank: usize,
    pub state: ChannelState,
    pub device_pool_bytes: u64,
    pub host_pool_bytes: u64,
    pub extent_count: u32,
    pub submitted_cmds: u64,
    pub completed_cmds: u64,
    pub canceled_cmds: u64,
    pub rejected_cmds: u64,
    pub bytes_disk_to_host: u64,
    pub bytes_host_to_dev: u64,
    pub bytes_disk_to_dev: u64,
    pub last_error: u32,
}

/// Page-aligned, CUDA-pinned host memory region owned by [`AsyncTransferRuntime`].
struct PinnedHostRegion {
    ptr: *mut u8,
    nbytes: usize,
    cuda_registered: bool,
}

// SAFETY: Ownership transfers only to the channel owner / worker and is released after drain.
unsafe impl Send for PinnedHostRegion {}
unsafe impl Sync for PinnedHostRegion {}

impl PinnedHostRegion {
    unsafe fn allocate(driver: &Driver, context: Handle, nbytes: usize) -> Result<Self> {
        if nbytes == 0 {
            return Ok(Self {
                ptr: null_mut(),
                nbytes: 0,
                cuda_registered: false,
            });
        }
        let address = crate::os::map_host(nbytes).map_err(|err| {
            format!("map {nbytes} bytes for async transfer host pool failed: {err}")
        })?;
        let ptr = address as *mut u8;
        let mut region = Self {
            ptr,
            nbytes,
            cuda_registered: false,
        };
        // Register with CUDA for full-speed Copy Engine DMA over PCIe.
        unsafe {
            let mut prev = null_mut();
            let had_prev = (driver.context_get)(&mut prev) == 0;
            if let Err(err) = driver.check("cuCtxSetCurrent", (driver.context_set)(context)) {
                region.release_unregistered();
                return Err(err);
            }
            let status = (driver.host_register)(ptr.cast(), nbytes, CU_MEMHOSTREGISTER_PORTABLE);
            if had_prev && prev != context {
                let _ = (driver.context_set)(prev);
            }
            if let Err(err) = driver.check("cuMemHostRegister_v2(host_pool)", status) {
                region.release_unregistered();
                return Err(err);
            }
        }
        region.cuda_registered = true;
        Ok(region)
    }

    unsafe fn release_unregistered(&mut self) {
        if self.ptr.is_null() || self.nbytes == 0 {
            return;
        }
        unsafe {
            crate::os::unmap_host(self.ptr as usize, self.nbytes);
        }
        self.ptr = null_mut();
        self.nbytes = 0;
    }

    unsafe fn release(&mut self, driver: &Driver, context: Handle) {
        if self.ptr.is_null() || self.nbytes == 0 {
            return;
        }
        if self.cuda_registered {
            unsafe {
                let mut prev = null_mut();
                let had_prev = (driver.context_get)(&mut prev) == 0;
                if (driver.context_set)(context) == 0 {
                    let _ = (driver.host_unregister)(self.ptr.cast());
                }
                if had_prev && prev != context {
                    let _ = (driver.context_set)(prev);
                }
            }
            self.cuda_registered = false;
        }
        unsafe { self.release_unregistered() };
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ControlCounters {
    submitted_cmds: u64,
    completed_cmds: u64,
    canceled_cmds: u64,
    rejected_cmds: u64,
    bytes_disk_to_host: u64,
    bytes_host_to_dev: u64,
    bytes_disk_to_dev: u64,
    last_error: u32,
}

#[derive(Clone, Copy, Debug)]
enum ControlAccess {
    Live,
    Invalidated(ControlCounters),
}

unsafe fn read_control_counters(control_address: usize) -> ControlCounters {
    // SAFETY: Caller holds a shared read or exclusive write lock proving `control_address` is live.
    let header = unsafe { &*(control_address as *const ControlHeader) };
    ControlCounters {
        submitted_cmds: header.submitted_cmds.load(Ordering::Relaxed),
        completed_cmds: header.completed_cmds.load(Ordering::Relaxed),
        canceled_cmds: header.canceled_cmds.load(Ordering::Relaxed),
        rejected_cmds: header.rejected_cmds.load(Ordering::Relaxed),
        bytes_disk_to_host: header.bytes_disk_to_host.load(Ordering::Relaxed),
        bytes_host_to_dev: header.bytes_host_to_dev.load(Ordering::Relaxed),
        bytes_disk_to_dev: header.bytes_disk_to_dev.load(Ordering::Relaxed),
        last_error: header.last_error.load(Ordering::Relaxed),
    }
}

/// Lifetime guard around the mapped-host `ControlHeader` so teardown drains active telemetry
/// readers and captures final counters before `MappedHost` allocations unmap.
struct ControlRegionGuard {
    address: usize,
    access: RwLock<ControlAccess>,
}

impl ControlRegionGuard {
    fn new(address: usize) -> Self {
        Self {
            address,
            access: RwLock::new(ControlAccess::Live),
        }
    }

    fn is_live(&self) -> bool {
        let guard = self
            .access
            .read()
            .unwrap_or_else(|poison| poison.into_inner());
        matches!(*guard, ControlAccess::Live)
    }

    fn read_counters(&self) -> ControlCounters {
        let guard = self
            .access
            .read()
            .unwrap_or_else(|poison| poison.into_inner());
        match *guard {
            ControlAccess::Live => unsafe { read_control_counters(self.address) },
            ControlAccess::Invalidated(cached) => cached,
        }
    }

    fn store_worker_state(&self, state: ChannelState) {
        let guard = self
            .access
            .read()
            .unwrap_or_else(|poison| poison.into_inner());
        if matches!(*guard, ControlAccess::Live) {
            // SAFETY: Holding the shared read guard prevents teardown from unmapping `address`.
            unsafe {
                let header = &*(self.address as *const ControlHeader);
                header.worker_state.store(state as u32, Ordering::Release);
            }
        }
    }

    fn invalidate(&self) {
        let mut guard = self
            .access
            .write()
            .unwrap_or_else(|poison| poison.into_inner());
        if matches!(*guard, ControlAccess::Live) {
            // SAFETY: Called before `MappedHost` unmap while holding the exclusive write guard.
            let cached = unsafe { read_control_counters(self.address) };
            *guard = ControlAccess::Invalidated(cached);
        }
    }
}

/// Monotonically advance one mapped-host 64-bit completion word so a deferred DMA host mirror
/// cannot regress a reused slot backwards and a fault sentinel (`COMPLETION_ERROR_BIT`) stays sticky.
#[inline]
fn update_host_completion(slot: &AtomicU64, value: u64) {
    slot.fetch_max(value, Ordering::AcqRel);
}

enum EventCompletionAction {
    None,
    HostOnly(u32, u64),
    HostAndDevice(u32, u64),
}

impl EventCompletionAction {
    fn host_mirror_on_drain(self, hardware_signaled: bool) -> Option<(u32, u64)> {
        match self {
            Self::HostOnly(slot, val) if hardware_signaled => Some((slot, val)),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FaultedStreamKind {
    H2d,
    D2h,
}

struct PendingEventDma {
    op_id: OpId,
    event: Handle,
    completion_slot: Option<u32>,
    failed: bool,
    hardware_signaled: bool,
    completion_action: EventCompletionAction,
}

struct UntrackedFaultedDma {
    op_id: OpId,
    kind: FaultedStreamKind,
    pending_notice: Option<CompletionNotice>,
    hardware_signaled: bool,
    host_mirror_on_drain: Option<(u32, u64)>,
}

enum WorkerExit {
    StartupFailed(Box<dyn IoBackend>),
    Drained(bool),
}

struct WorkerStateInner {
    state: ChannelState,
    stop_requested: Arc<AtomicBool>,
    join_handle: Option<JoinHandle<WorkerExit>>,
    io_backend: Option<Box<dyn IoBackend>>,
    copy_stream: Handle,
    d2h_stream: Handle,
    host_pool: PinnedHostRegion,
    bounce_pool: PinnedHostRegion,
    bounce_slot_bytes: u64,
    bounce_slots: usize,
    use_write_value64: bool,
    released: bool,
}

// SAFETY: Access to CUDA handles and worker thread handle is serialized by `AsyncTransferRuntime`'s mutex.
unsafe impl Send for WorkerStateInner {}

/// Thread-safe runtime owner for one stateless `AsyncTransfer` channel.
pub struct AsyncTransferRuntime {
    config: ChannelConfig,
    driver: Arc<Driver>,
    context: Handle,
    atomic_state: Arc<AtomicU32>,
    control: ControlRegionGuard,
    inner: Mutex<WorkerStateInner>,
}

// SAFETY: State transitions are serialized by `self.inner`; telemetry reads use atomics.
unsafe impl Send for AsyncTransferRuntime {}
unsafe impl Sync for AsyncTransferRuntime {}

impl AsyncTransferRuntime {
    /// Allocate pinned host and bounce pools, create the non-blocking Copy Engine stream,
    /// populate the mapped-host startup geometry header, and prepare the channel in `Idle`.
    ///
    /// # Safety
    /// `config.control_address..control_address + control_bytes` must be live mapped-host
    /// storage and `config.device_pool_base..+device_pool_bytes` must be mapped in `context`.
    pub unsafe fn new(
        config: ChannelConfig,
        driver: Arc<Driver>,
        context: Handle,
        device: i32,
        io_backend: Box<dyn IoBackend>,
    ) -> Result<Arc<Self>> {
        // Query v2 64-bit stream memory op capability (attribute 122, NOT deprecated _V1).
        let use_write_value64 = unsafe {
            let mut cap = 0i32;
            let ok = (driver.device_attribute)(
                &mut cap,
                CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS,
                device,
            ) == 0;
            ok && cap != 0 && driver.stream_write_value64.is_some()
        };

        let host_pool_usize = usize::try_from(config.host_pool_bytes)
            .map_err(|_| Error::execution(ExecutionError::Manifest, "host pool exceeds usize"))?;
        let host_pool = unsafe { PinnedHostRegion::allocate(&driver, context, host_pool_usize)? };

        let total_host_ram = total_host_ram_bytes();
        let max_extent = config.extents.iter().map(|e| e.nbytes).max().unwrap_or(0);
        let (bounce_slots, bounce_slot_bytes) =
            bounce_pool_geometry_for_host(max_extent, config.alignment, total_host_ram);
        let bounce_total = usize::try_from(bounce_slot_bytes.saturating_mul(bounce_slots as u64))
            .map_err(|_| Error::execution(ExecutionError::Manifest, "bounce pool exceeds usize"))?;
        let bounce_pool = match unsafe { PinnedHostRegion::allocate(&driver, context, bounce_total) }
        {
            Ok(pool) => pool,
            Err(err) => {
                let mut hp = host_pool;
                unsafe { hp.release(&driver, context) };
                return Err(err);
            }
        };

        let mut copy_stream = null_mut();
        let mut d2h_stream = null_mut();
        let stream_result = unsafe {
            let mut prev = null_mut();
            let had_prev = (driver.context_get)(&mut prev) == 0;
            let res = driver
                .check("cuCtxSetCurrent", (driver.context_set)(context))
                .and_then(|()| {
                    let mut least_prio: std::ffi::c_int = 0;
                    let mut greatest_prio: std::ffi::c_int = 0;
                    let has_prio = (driver.ctx_get_stream_priority_range)(
                        &mut least_prio,
                        &mut greatest_prio,
                    ) == 0
                        && greatest_prio < least_prio;
                    let make_stream = |out: &mut Handle, high: bool| -> Result<()> {
                        let status = if has_prio {
                            let prio = if high { greatest_prio } else { least_prio };
                            (driver.stream_create_with_priority)(out, CU_STREAM_NON_BLOCKING, prio)
                        } else {
                            (driver.stream_create)(out, CU_STREAM_NON_BLOCKING)
                        };
                        driver.check("cuStreamCreate(async_transfer)", status)
                    };
                    // Use a single H2D stream (`copy_stream`) for both Demand and background H2D
                    // transfers alongside a dedicated `d2h_stream` for full-duplex D2H: on SM120
                    // (Blackwell) with concurrent green-context compute graphs polling
                    // `device_completions`, overlapping `cuMemcpyHtoDAsync_v2` +
                    // `cuStreamWriteValue64_v2` across two H2D streams deterministically deadlocks
                    // `copy_stream` at `CUDA_ERROR_NOT_READY`, while `TransferScheduler` already
                    // yields background H2D whenever `dem_dma_inflight() > 0`.
                    make_stream(&mut copy_stream, true)?;
                    make_stream(&mut d2h_stream, false)
                });
            if res.is_err() {
                for s in [&mut copy_stream, &mut d2h_stream] {
                    if !s.is_null() {
                        let _ = (driver.stream_destroy)(*s);
                        *s = null_mut();
                    }
                }
            }
            if had_prev && prev != context {
                let _ = (driver.context_set)(prev);
            }
            res
        };
        if let Err(err) = stream_result {
            let mut hp = host_pool;
            let mut bp = bounce_pool;
            unsafe {
                bp.release(&driver, context);
                hp.release(&driver, context);
            }
            return Err(err);
        }

        // Zero control region and publish immutable startup geometry BEFORE tuning graphs launch.
        unsafe {
            std::ptr::write_bytes(config.control_address as *mut u8, 0, config.control_bytes);
            let header = &mut *(config.control_address as *mut ControlHeader);
            let mut flags = 0u32;
            if config.device_completions_base != 0 {
                flags |= FLAG_DEVICE_COMPLETIONS;
            }
            if use_write_value64 {
                flags |= FLAG_STREAM_WRITE_VALUE64;
            }
            header.abi_version = ABI_VERSION;
            header.flags = flags;
            header.ring_capacity = config.ring_capacity;
            header.completion_slots = config.completion_slots;
            header.extent_count = config.extents.len() as u32;
            header.alignment = config.alignment;
            header.device_pool_base = config.device_pool_base;
            header.device_pool_bytes = config.device_pool_bytes;
            header.host_pool_bytes = config.host_pool_bytes;
            header.device_completions_base = config.device_completions_base;
            header
                .worker_state
                .store(ChannelState::Idle as u32, Ordering::Release);
        }

        let control = ControlRegionGuard::new(config.control_address);
        Ok(Arc::new(Self {
            config,
            driver,
            context,
            atomic_state: Arc::new(AtomicU32::new(ChannelState::Idle as u32)),
            control,
            inner: Mutex::new(WorkerStateInner {
                state: ChannelState::Idle,
                stop_requested: Arc::new(AtomicBool::new(false)),
                join_handle: None,
                io_backend: Some(io_backend),
                copy_stream,
                d2h_stream,
                host_pool,
                bounce_pool,
                bounce_slot_bytes,
                bounce_slots,
                use_write_value64,
                released: false,
            }),
        }))
    }

    pub fn name(&self) -> &str {
        &self.config.name
    }

    pub fn state(&self) -> ChannelState {
        ChannelState::from_u32(self.atomic_state.load(Ordering::Acquire))
    }

    pub fn host_pool_bytes(&self) -> u64 {
        self.config.host_pool_bytes
    }

    pub fn device_pool_bytes(&self) -> u64 {
        self.config.device_pool_bytes
    }

    /// Drain active control-header readers, capture final telemetry counters, and prevent
    /// future dereferences of `control_address` before mapped-host allocations unmap.
    pub fn invalidate_control(&self) {
        self.control.invalidate();
    }

    /// Start the background host polling & transfer thread (`Idle -> Running`).
    ///
    /// Blocks until the worker thread has bound its CUDA context, created its completion events,
    /// and published `ChannelState::Running` into `ControlHeader::worker_state`, propagating any
    /// worker initialization error without transitioning out of `Idle`. Idempotent when `Running`.
    pub fn start(&self) -> Result<()> {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        match inner.state {
            ChannelState::Running => return Ok(()),
            ChannelState::Idle => {}
            ChannelState::Draining => {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    "async transfer channel is draining",
                ));
            }
            ChannelState::Stopped => {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    "async transfer channel has already been stopped",
                ));
            }
            ChannelState::FailedDrain => {
                return Err(Error::execution(
                    ExecutionError::Drain,
                    "async transfer channel failed to drain",
                ));
            }
        }
        if !self.control.is_live() {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "async transfer control region has been invalidated",
            ));
        }

        let io_backend = inner.io_backend.take().ok_or_else(|| {
            Error::execution(
                ExecutionError::Manifest,
                "async transfer I/O backend missing",
            )
        })?;
        inner.stop_requested.store(false, Ordering::Release);
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<()>>(1);

        let args = WorkerThreadArgs {
            config: self.config.clone(),
            driver: self.driver.clone(),
            context: self.context as usize,
            copy_stream: inner.copy_stream as usize,
            d2h_stream: inner.d2h_stream as usize,
            host_pool_ptr: inner.host_pool.ptr as usize,
            host_pool_len: inner.host_pool.nbytes,
            bounce_pool_ptr: inner.bounce_pool.ptr as usize,
            bounce_pool_len: inner.bounce_pool.nbytes,
            bounce_slot_bytes: inner.bounce_slot_bytes,
            bounce_slots: inner.bounce_slots,
            use_write_value64: inner.use_write_value64,
            stop_requested: inner.stop_requested.clone(),
            atomic_state: self.atomic_state.clone(),
            io_backend,
            ready_tx,
        };

        let thread_name = format!("flare-xfer-{}", self.config.name);
        let handle = thread::Builder::new()
            .name(thread_name)
            .spawn(move || worker_main(args))
            .map_err(|e| {
                Error::execution(
                    ExecutionError::Manifest,
                    format!("spawn async transfer worker: {e}"),
                )
            })?;

        match ready_rx.recv() {
            Ok(Ok(())) => {
                inner.state = ChannelState::Running;
                self.atomic_state
                    .store(ChannelState::Running as u32, Ordering::Release);
                inner.join_handle = Some(handle);
                Ok(())
            }
            Ok(Err(err)) => {
                if let Ok(WorkerExit::StartupFailed(backend)) = handle.join() {
                    inner.io_backend = Some(backend);
                }
                Err(err)
            }
            Err(_) => {
                let _ = handle.join();
                Err(Error::execution(
                    ExecutionError::Manifest,
                    format!(
                        "async transfer worker {:?} exited before becoming ready",
                        self.config.name
                    ),
                ))
            }
        }
    }

    /// Signal the worker to stop, drain all in-flight storage I/O and Copy Engine work within a
    /// bounded deadline, join the thread, and destroy the copy stream and pinned host pools.
    ///
    /// If drain fails or times out, transitions to `FailedDrain` and retains pinned host memory
    /// and CUDA handles until process exit so in-flight DMA/IO cannot hit unmapped pages.
    pub fn stop(&self) -> Result<()> {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        match inner.state {
            ChannelState::Idle => {
                inner.state = ChannelState::Stopped;
                self.atomic_state
                    .store(ChannelState::Stopped as u32, Ordering::Release);
                self.control.store_worker_state(ChannelState::Stopped);
                self.release_owned_resources_locked(&mut inner);
                return Ok(());
            }
            ChannelState::Stopped => {
                self.release_owned_resources_locked(&mut inner);
                return Ok(());
            }
            ChannelState::FailedDrain => {
                return Err(Error::execution(
                    ExecutionError::Drain,
                    "async transfer channel failed to drain",
                ));
            }
            ChannelState::Running | ChannelState::Draining => {}
        }

        inner.state = ChannelState::Draining;
        self.atomic_state
            .store(ChannelState::Draining as u32, Ordering::Release);
        inner.stop_requested.store(true, Ordering::Release);

        let drained = match inner.join_handle.take() {
            Some(handle) => match handle.join() {
                Ok(WorkerExit::Drained(ok)) => ok,
                Ok(WorkerExit::StartupFailed(_)) => true,
                Err(_) => false,
            },
            None => true,
        };

        if drained {
            inner.state = ChannelState::Stopped;
            self.atomic_state
                .store(ChannelState::Stopped as u32, Ordering::Release);
            self.control.store_worker_state(ChannelState::Stopped);
            self.release_owned_resources_locked(&mut inner);
            Ok(())
        } else {
            inner.state = ChannelState::FailedDrain;
            self.atomic_state
                .store(ChannelState::FailedDrain as u32, Ordering::Release);
            self.control.store_worker_state(ChannelState::FailedDrain);
            // Retain driver and pinned memory until process termination so in-flight hardware
            // operations never access unmapped addresses.
            std::mem::forget(self.driver.clone());
            Err(Error::execution(
                ExecutionError::Drain,
                format!(
                    "async transfer channel {:?} did not confirm hardware drain within {} ms",
                    self.config.name,
                    DRAIN_TIMEOUT.as_millis()
                ),
            ))
        }
    }

    fn release_owned_resources_locked(&self, inner: &mut WorkerStateInner) {
        if inner.released {
            return;
        }
        inner.released = true;
        inner.io_backend = None;
        unsafe {
            let mut prev = null_mut();
            let had_prev = (self.driver.context_get)(&mut prev) == 0;
            if (self.driver.context_set)(self.context) == 0 {
                for s in [&mut inner.copy_stream, &mut inner.d2h_stream] {
                    if !s.is_null() {
                        let _ = (self.driver.stream_destroy)(*s);
                        *s = null_mut();
                    }
                }
            }
            if had_prev && prev != self.context {
                let _ = (self.driver.context_set)(prev);
            }
            inner.bounce_pool.release(&self.driver, self.context);
            inner.host_pool.release(&self.driver, self.context);
        }
    }

    /// Telemetry read from the mapped-host control header, returning the captured final
    /// counters after [`Self::invalidate_control`] prevents post-unmap dereferences.
    pub fn snapshot(&self) -> AsyncTransferSnapshot {
        let counters = self.control.read_counters();
        AsyncTransferSnapshot {
            name: self.config.name.clone(),
            rank: self.config.rank,
            state: self.state(),
            device_pool_bytes: self.config.device_pool_bytes,
            host_pool_bytes: self.config.host_pool_bytes,
            extent_count: self.config.extents.len() as u32,
            submitted_cmds: counters.submitted_cmds,
            completed_cmds: counters.completed_cmds,
            canceled_cmds: counters.canceled_cmds,
            rejected_cmds: counters.rejected_cmds,
            bytes_disk_to_host: counters.bytes_disk_to_host,
            bytes_host_to_dev: counters.bytes_host_to_dev,
            bytes_disk_to_dev: counters.bytes_disk_to_dev,
            last_error: counters.last_error,
        }
    }
}

impl Drop for AsyncTransferRuntime {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

struct WorkerThreadArgs {
    config: ChannelConfig,
    driver: Arc<Driver>,
    context: usize,
    copy_stream: usize,
    d2h_stream: usize,
    host_pool_ptr: usize,
    host_pool_len: usize,
    bounce_pool_ptr: usize,
    bounce_pool_len: usize,
    bounce_slot_bytes: u64,
    bounce_slots: usize,
    use_write_value64: bool,
    stop_requested: Arc<AtomicBool>,
    atomic_state: Arc<AtomicU32>,
    io_backend: Box<dyn IoBackend>,
    ready_tx: mpsc::SyncSender<Result<()>>,
}

#[inline]
fn storage_io_priority(cmd: &ValidatedCommand) -> Option<Priority> {
    match *cmd {
        ValidatedCommand::DiskToHost { priority, .. }
        | ValidatedCommand::DiskToDev { priority, .. } => Some(priority),
        ValidatedCommand::HostToDev { .. }
        | ValidatedCommand::DevToHost { .. }
        | ValidatedCommand::CancelEpoch { .. } => None,
    }
}

/// Stagger contiguous same-priority storage reads by `worker_ordinal` before scheduler admission
/// so concurrent rank workers spread access across striped drives while keeping scheduler FIFO
/// order strictly aligned with the kernel `io_uring` SQ ring.
fn rotate_storage_runs(cmds: &mut [ValidatedCommand], worker_ordinal: usize) {
    let mut start = 0usize;
    while start < cmds.len() {
        let Some(prio) = storage_io_priority(&cmds[start]) else {
            start += 1;
            continue;
        };
        let mut end = start + 1;
        while end < cmds.len() && storage_io_priority(&cmds[end]) == Some(prio) {
            end += 1;
        }
        let len = end - start;
        if len > 1 {
            cmds[start..end].rotate_left(worker_ordinal % len);
        }
        start = end;
    }
}

fn worker_main(mut args: WorkerThreadArgs) -> WorkerExit {
    let context = args.context as Handle;
    let copy_stream = args.copy_stream as Handle;
    let d2h_stream = args.d2h_stream as Handle;
    let driver = &args.driver;
    // SAFETY: The worker binds the channel's CUDA context once for its entire lifetime.
    if let Err(err) = driver.check(
        "cuCtxSetCurrent(async_transfer_worker)",
        unsafe { (driver.context_set)(context) },
    ) {
        let _ = args.ready_tx.send(Err(err));
        return WorkerExit::StartupFailed(args.io_backend);
    }

    let Some(host_comp_offset) = host_completions_offset(args.config.ring_capacity) else {
        let _ = args.ready_tx.send(Err(Error::execution(
            ExecutionError::Manifest,
            "async transfer host completion table offset overflow",
        )));
        return WorkerExit::StartupFailed(args.io_backend);
    };

    // Pre-create a bounded pool of CUDA events (CU_EVENT_DISABLE_TIMING = 0x2) before signaling
    // readiness so DMA dispatch cannot silently stall with an empty event pool.
    let event_pool_cap = DEFAULT_MAX_TOTAL_DMA + DEFAULT_MAX_D2H;
    let mut free_events: Vec<Handle> = Vec::with_capacity(event_pool_cap);
    for _ in 0..event_pool_cap {
        let mut ev = null_mut();
        let status = unsafe { (driver.event_create)(&mut ev, 0x2) };
        if let Err(err) = driver.check("cuEventCreate(async_transfer)", status) {
            for created in free_events.drain(..) {
                unsafe {
                    let _ = (driver.event_destroy)(created);
                }
            }
            let _ = args.ready_tx.send(Err(err));
            return WorkerExit::StartupFailed(args.io_backend);
        }
        free_events.push(ev);
    }

    // Bind the I/O backend to this dedicated worker thread (enabling single-issuer deferred
    // taskrun on Linux) and register pinned pools as fixed io_uring buffers before signaling ready.
    let _ = args.io_backend.bind_worker_thread();
    let mut reg_regions: Vec<(*mut u8, usize)> = Vec::with_capacity(2);
    if args.bounce_pool_ptr != 0 && args.bounce_pool_len > 0 {
        reg_regions.push((args.bounce_pool_ptr as *mut u8, args.bounce_pool_len));
    }
    if args.host_pool_ptr != 0 && args.host_pool_len > 0 {
        reg_regions.push((args.host_pool_ptr as *mut u8, args.host_pool_len));
    }
    if !reg_regions.is_empty() {
        let _ = unsafe { args.io_backend.register_buffers(&reg_regions) };
    }

    let header = unsafe { &*(args.config.control_address as *const ControlHeader) };
    let ring_base = (args.config.control_address + HEADER_BYTES) as *const TransferCommand;
    let ring_mask = (args.config.ring_capacity as u64) - 1;
    let host_comp_base = (args.config.control_address + host_comp_offset as usize) as *const AtomicU64;
    let host_comp_gpu_base = if args.config.device_completions_base == 0 && args.use_write_value64 {
        let mut gpu_ptr = 0u64;
        if unsafe { (driver.host_device)(&mut gpu_ptr, host_comp_base as Handle, 0) } == 0 {
            gpu_ptr
        } else {
            0
        }
    } else {
        0
    };

    let mut scheduler = TransferScheduler::new(
        DEFAULT_MAX_TOTAL_IO,
        DEFAULT_MAX_BG_IO,
        DEFAULT_MAX_TOTAL_DMA,
        DEFAULT_MAX_BG_DMA,
        args.bounce_slots,
    )
    .with_max_d2h(DEFAULT_MAX_D2H);
    let _ = scheduler.start();
    header
        .worker_state
        .store(ChannelState::Running as u32, Ordering::Release);
    args.atomic_state
        .store(ChannelState::Running as u32, Ordering::Release);
    let _ = args.ready_tx.send(Ok(()));

    let mut pending_dma_events: VecDeque<PendingEventDma> =
        VecDeque::with_capacity(DEFAULT_MAX_TOTAL_DMA);
    let mut pending_d2h_events: VecDeque<PendingEventDma> =
        VecDeque::with_capacity(DEFAULT_MAX_D2H);
    let mut untracked_faulted_dmas: Vec<UntrackedFaultedDma> = Vec::new();
    let mut leaked_events: Vec<Handle> = Vec::new();
    let mut io_completions: Vec<IoCompletion> = Vec::with_capacity(32);
    let mut drained_cmds: Vec<ValidatedCommand> = Vec::with_capacity(64);
    let worker_ordinal = NEXT_WORKER_ORDINAL.fetch_add(1, Ordering::Relaxed);

    let mut head = header.cmd_head.load(Ordering::Relaxed);
    let mut idle_spins: u32 = 0;
    let mut last_active = Instant::now();

    let update_host_comp = |slot: u32, value: u64| {
        // SAFETY: `slot < completion_slots` was validated before enqueue; `host_comp_base` stays
        // mapped until `stop()` joins this thread and teardown runs `invalidate_control()`.
        unsafe {
            update_host_completion(&*host_comp_base.add(slot as usize), value);
        }
    };

    // Enforce cross-stream causal ordering whenever a newly submitted command reuses a completion
    // slot that still has an in-flight write on the other CUDA stream (`copy_stream` vs
    // `d2h_stream`, zero overhead on distinct slots).
    let wait_other_stream_on_slot =
        |target_stream: Handle, slot: u32, other: &VecDeque<PendingEventDma>| {
            for pending in other {
                if pending.completion_slot == Some(slot) {
                    let _ = unsafe { (driver.stream_wait_event)(target_stream, pending.event, 0) };
                }
            }
        };

    // Track the highest completion value already queued per slot across all CUDA streams so
    // priority preemption (for example, a Demand transfer jumping ahead of a queued Prefetch
    // transfer reusing the same slot) cannot regress `device_completions[slot]` backwards.
    let stream_comp_max: Vec<std::cell::Cell<u64>> =
        vec![std::cell::Cell::new(0); args.config.completion_slots as usize];
    let should_write_stream_comp = |slot: u32, value: u64| -> bool {
        value >= stream_comp_max[slot as usize].get()
    };
    let record_stream_comp = |slot: u32, value: u64| {
        let cell = &stream_comp_max[slot as usize];
        if value > cell.get() {
            cell.set(value);
        }
    };

    let signal_completion_slot = |slot: u32, value: u64, d2h_q: &VecDeque<PendingEventDma>| {
        // Serialize host-initiated completions (`DiskToHost`, `CancelEpoch`, errors) on
        // `copy_stream`, waiting on any in-flight `d2h_stream` op using `slot`.
        if args.config.device_completions_base != 0 {
            update_host_comp(slot, value);
            if !should_write_stream_comp(slot, value) {
                return;
            }
            wait_other_stream_on_slot(copy_stream, slot, d2h_q);
            let dev_addr = args.config.device_completions_base + u64::from(slot) * 8;
            let status = if args.use_write_value64 {
                let write_fn = driver.stream_write_value64.unwrap();
                unsafe { write_fn(copy_stream, dev_addr, value, CU_STREAM_WRITE_VALUE_DEFAULT) }
            } else {
                let host_ptr = unsafe { host_comp_base.add(slot as usize) } as *const std::ffi::c_void;
                unsafe { (driver.upload_async)(dev_addr, host_ptr, 8, copy_stream) }
            };
            if status == 0 {
                record_stream_comp(slot, value);
            } else {
                header
                    .last_error
                    .store(ErrorCode::CudaFailure as u32, Ordering::Release);
                update_host_comp(slot, completion_error_sentinel(ErrorCode::CudaFailure));
            }
        } else if host_comp_gpu_base != 0 {
            // When `device_completions_base == 0` with `cuStreamWriteValue64_v2`, route all
            // writes to `host_comp` through `copy_stream` so DMA writes and host-side completions
            // execute in strict FIFO order without CPU/Copy-Engine races.
            if !should_write_stream_comp(slot, value) {
                return;
            }
            wait_other_stream_on_slot(copy_stream, slot, d2h_q);
            let write_fn = driver.stream_write_value64.unwrap();
            let target_addr = host_comp_gpu_base + u64::from(slot) * 8;
            let status =
                unsafe { write_fn(copy_stream, target_addr, value, CU_STREAM_WRITE_VALUE_DEFAULT) };
            if status == 0 {
                record_stream_comp(slot, value);
            } else {
                header
                    .last_error
                    .store(ErrorCode::CudaFailure as u32, Ordering::Release);
                update_host_comp(slot, completion_error_sentinel(ErrorCode::CudaFailure));
            }
        } else {
            update_host_comp(slot, value);
        }
    };

    let publish_notice = |notice: CompletionNotice,
                          write_slot: bool,
                          d2h_q: &VecDeque<PendingEventDma>| {
        if notice.error != ErrorCode::Ok {
            header
                .last_error
                .store(notice.error as u32, Ordering::Release);
        }
        if notice.bytes_disk_to_host != 0 {
            header
                .bytes_disk_to_host
                .fetch_add(notice.bytes_disk_to_host, Ordering::Relaxed);
        }
        if notice.bytes_host_to_dev != 0 {
            header
                .bytes_host_to_dev
                .fetch_add(notice.bytes_host_to_dev, Ordering::Relaxed);
        }
        if notice.bytes_disk_to_dev != 0 {
            header
                .bytes_disk_to_dev
                .fetch_add(notice.bytes_disk_to_dev, Ordering::Relaxed);
        }
        if write_slot {
            if let Some(slot) = notice.completion_slot {
                let value = if notice.error == ErrorCode::Ok {
                    notice.signal_value
                } else {
                    completion_error_sentinel(notice.error)
                };
                signal_completion_slot(slot, value, d2h_q);
            }
        }
    };

    let sync_telemetry = |sched: &TransferScheduler| {
        header
            .submitted_cmds
            .store(sched.submitted_cmds, Ordering::Relaxed);
        header
            .completed_cmds
            .store(sched.completed_cmds, Ordering::Relaxed);
        header
            .canceled_cmds
            .store(sched.canceled_cmds, Ordering::Relaxed);
        header
            .rejected_cmds
            .store(sched.rejected_cmds, Ordering::Relaxed);
        header.active_inflight.store(
            (sched.inflight_io_count()
                + sched.inflight_dma_count()
                + sched.inflight_d2h_count()
                + sched.queued_io_count()
                + sched.queued_dma_count()
                + sched.queued_d2h_count()) as u64,
            Ordering::Relaxed,
        );
    };

    while !args.stop_requested.load(Ordering::Acquire) {
        let mut did_work = false;

        // 1. Observe out-of-band GPU epoch advancement before dispatching queued work.
        let gpu_epoch = header.active_epoch.load(Ordering::Acquire);
        if gpu_epoch > scheduler.active_epoch() {
            scheduler.advance_epoch(gpu_epoch);
            did_work = true;
        }

        // 2. Drain all newly published ring commands into the preemptible priority queues.
        let tail = header.cmd_tail.load(Ordering::Acquire);
        let pending = tail.wrapping_sub(head);
        if pending > u64::from(args.config.ring_capacity) {
            // Producer overran the command ring before the worker consumed older slots;
            // skip the overwritten span explicitly instead of executing corrupted entries.
            for _ in 0..pending.min(u64::from(args.config.ring_capacity)) {
                scheduler.record_rejected();
            }
            header
                .last_error
                .store(ErrorCode::RingOverrun as u32, Ordering::Release);
            head = tail;
            did_work = true;
        } else {
            drained_cmds.clear();
            while head < tail {
                let slot_idx = (head & ring_mask) as usize;
                // SAFETY: Producer wrote command before Release-storing `cmd_tail > head`.
                let cmd = unsafe { std::ptr::read_volatile(ring_base.add(slot_idx)) };
                head = head.wrapping_add(1);
                did_work = true;
                match validate_command(
                    &cmd,
                    &args.config.extents,
                    args.config.host_pool_bytes,
                    args.config.device_pool_bytes,
                    args.config.completion_slots,
                    args.config.alignment,
                    args.bounce_slot_bytes,
                ) {
                    Ok(validated) => drained_cmds.push(validated),
                    Err(code) => {
                        scheduler.record_rejected();
                        header.last_error.store(code as u32, Ordering::Release);
                    }
                }
            }
            if !drained_cmds.is_empty() {
                rotate_storage_runs(&mut drained_cmds, worker_ordinal);
                for validated in drained_cmds.drain(..) {
                    if let Some(immediate) = scheduler.enqueue(validated) {
                        publish_notice(immediate, true, &pending_d2h_events);
                    }
                }
            }
        }
        if did_work {
            header.cmd_head.store(head, Ordering::Release);
        }

        // 3. Harvest completed storage reads and advance fused DiskToDev ops to DMA queue.
        io_completions.clear();
        if args.io_backend.poll_completions(&mut io_completions).is_ok() && !io_completions.is_empty()
        {
            did_work = true;
            for c in io_completions.drain(..) {
                if let Some(notice) = scheduler.complete_io(c.op_id, c.ok) {
                    publish_notice(notice, true, &pending_d2h_events);
                }
            }
        }

        // 4. Harvest completed Copy Engine DMA events separately for H2D (`copy_stream`) and
        //    D2H (`d2h_stream`) so slow D2H demotions never head-of-line block H2D completions.
        loop {
            let status = {
                let Some(front) = pending_dma_events.front() else {
                    break;
                };
                unsafe { (driver.event_query)(front.event) }
            };
            if status == CUDA_ERROR_NOT_READY {
                break;
            }
            let done = pending_dma_events.pop_front().unwrap();
            did_work = true;
            if status == 0 {
                free_events.push(done.event);
                if !done.failed {
                    match done.completion_action {
                        EventCompletionAction::None => {}
                        EventCompletionAction::HostOnly(slot, val) => {
                            update_host_comp(slot, val);
                        }
                        EventCompletionAction::HostAndDevice(slot, val) => {
                            signal_completion_slot(slot, val, &pending_d2h_events);
                        }
                    }
                    if let Some(notice) = scheduler.complete_dma(done.op_id, true) {
                        publish_notice(notice, false, &pending_d2h_events);
                    }
                } else if let Some(notice) = scheduler.complete_dma(done.op_id, false) {
                    publish_notice(notice, true, &pending_d2h_events);
                }
            } else {
                leaked_events.push(done.event);
                if let Some(notice) =
                    scheduler.mark_dma_faulted(done.op_id, done.hardware_signaled)
                {
                    publish_notice(notice, !done.hardware_signaled, &pending_d2h_events);
                }
                untracked_faulted_dmas.push(UntrackedFaultedDma {
                    op_id: done.op_id,
                    kind: FaultedStreamKind::H2d,
                    pending_notice: None,
                    hardware_signaled: done.hardware_signaled,
                    host_mirror_on_drain: done
                        .completion_action
                        .host_mirror_on_drain(done.hardware_signaled),
                });
            }
        }
        loop {
            let status = {
                let Some(front) = pending_d2h_events.front() else {
                    break;
                };
                unsafe { (driver.event_query)(front.event) }
            };
            if status == CUDA_ERROR_NOT_READY {
                break;
            }
            let done = pending_d2h_events.pop_front().unwrap();
            did_work = true;
            if status == 0 {
                free_events.push(done.event);
                if !done.failed {
                    match done.completion_action {
                        EventCompletionAction::None => {}
                        EventCompletionAction::HostOnly(slot, val) => {
                            update_host_comp(slot, val);
                        }
                        EventCompletionAction::HostAndDevice(slot, val) => {
                            signal_completion_slot(slot, val, &pending_d2h_events);
                        }
                    }
                    if let Some(notice) = scheduler.complete_d2h(done.op_id, true) {
                        publish_notice(notice, false, &pending_d2h_events);
                    }
                } else if let Some(notice) = scheduler.complete_d2h(done.op_id, false) {
                    publish_notice(notice, true, &pending_d2h_events);
                }
            } else {
                leaked_events.push(done.event);
                if let Some(notice) = scheduler.mark_d2h_faulted(done.op_id, done.hardware_signaled)
                {
                    publish_notice(notice, !done.hardware_signaled, &pending_d2h_events);
                }
                untracked_faulted_dmas.push(UntrackedFaultedDma {
                    op_id: done.op_id,
                    kind: FaultedStreamKind::D2h,
                    pending_notice: None,
                    hardware_signaled: done.hardware_signaled,
                    host_mirror_on_drain: done
                        .completion_action
                        .host_mirror_on_drain(done.hardware_signaled),
                });
            }
        }
        if !untracked_faulted_dmas.is_empty() {
            let mut still_pending: Vec<UntrackedFaultedDma> = Vec::new();
            for mut item in untracked_faulted_dmas.drain(..) {
                let target_stream = match item.kind {
                    FaultedStreamKind::H2d => copy_stream,
                    FaultedStreamKind::D2h => d2h_stream,
                };
                let stream_status = unsafe { (driver.stream_query)(target_stream) };
                if stream_status == 0 {
                    did_work = true;
                    match item.kind {
                        FaultedStreamKind::H2d => {
                            let _ = scheduler.complete_dma(item.op_id, item.hardware_signaled);
                        }
                        FaultedStreamKind::D2h => {
                            let _ = scheduler.complete_d2h(item.op_id, item.hardware_signaled);
                        }
                    }
                    if item.hardware_signaled {
                        if let Some((slot, val)) = item.host_mirror_on_drain {
                            update_host_comp(slot, val);
                        }
                        if let Some(notice) = item.pending_notice.take() {
                            publish_notice(notice, false, &pending_d2h_events);
                        }
                    } else if let Some(notice) = item.pending_notice.take() {
                        publish_notice(notice, true, &pending_d2h_events);
                    }
                } else {
                    if stream_status != CUDA_ERROR_NOT_READY {
                        header
                            .last_error
                            .store(ErrorCode::CudaFailure as u32, Ordering::Release);
                        if let Some(notice) = item.pending_notice.take() {
                            did_work = true;
                            publish_notice(notice, !item.hardware_signaled, &pending_d2h_events);
                        }
                    }
                    still_pending.push(item);
                }
            }
            untracked_faulted_dmas = still_pending;
        }

        // 5. Submit highest-priority eligible H2D DMAs onto `copy_stream`.
        let has_faulted_h2d = untracked_faulted_dmas
            .iter()
            .any(|f| f.kind == FaultedStreamKind::H2d);
        while !has_faulted_h2d && !free_events.is_empty() {
            let Some(dma) = scheduler.pop_next_dma() else {
                break;
            };
            did_work = true;
            let ev = free_events.pop().unwrap();
            let src_ptr = match (dma.host_offset, dma.bounce_slot) {
                (Some(off), _) => (args.host_pool_ptr + off as usize) as *const std::ffi::c_void,
                (None, Some(slot)) => {
                    (args.bounce_pool_ptr + slot * args.bounce_slot_bytes as usize)
                        as *const std::ffi::c_void
                }
                (None, None) => {
                    free_events.push(ev);
                    if let Some(notice) = scheduler.complete_dma(dma.op_id, false) {
                        publish_notice(notice, true, &pending_d2h_events);
                    }
                    continue;
                }
            };
            let dst_addr = args.config.device_pool_base + dma.device_offset;
            let copy_status = unsafe {
                (driver.upload_async)(dst_addr, src_ptr, dma.nbytes as usize, copy_stream)
            };
            if copy_status != 0 {
                free_events.push(ev);
                if let Some(notice) = scheduler.complete_dma(dma.op_id, false) {
                    publish_notice(notice, true, &pending_d2h_events);
                }
                continue;
            }

            let mut completion_action = EventCompletionAction::None;
            let mut signal_status = 0;
            let mut hardware_signaled = false;
            if let Some(slot) = dma.completion_slot {
                if should_write_stream_comp(slot, dma.signal_value) {
                    wait_other_stream_on_slot(copy_stream, slot, &pending_d2h_events);
                    if args.use_write_value64 {
                        let writes_device_word = args.config.device_completions_base != 0;
                        let target_addr = if writes_device_word {
                            args.config.device_completions_base + u64::from(slot) * 8
                        } else {
                            host_comp_gpu_base
                                .checked_add(u64::from(slot) * 8)
                                .filter(|_| host_comp_gpu_base != 0)
                                .unwrap_or(0)
                        };
                        if target_addr != 0 {
                            let write_fn = driver.stream_write_value64.unwrap();
                            signal_status = unsafe {
                                write_fn(
                                    copy_stream,
                                    target_addr,
                                    dma.signal_value,
                                    CU_STREAM_WRITE_VALUE_DEFAULT,
                                )
                            };
                            if signal_status == 0 {
                                record_stream_comp(slot, dma.signal_value);
                                hardware_signaled = true;
                                if writes_device_word {
                                    completion_action =
                                        EventCompletionAction::HostOnly(slot, dma.signal_value);
                                }
                            }
                        } else {
                            completion_action =
                                EventCompletionAction::HostAndDevice(slot, dma.signal_value);
                        }
                    } else {
                        completion_action =
                            EventCompletionAction::HostAndDevice(slot, dma.signal_value);
                    }
                }
            }

            let rec_status = unsafe { (driver.event_record)(ev, copy_stream) };
            if rec_status == 0 {
                pending_dma_events.push_back(PendingEventDma {
                    op_id: dma.op_id,
                    event: ev,
                    completion_slot: dma.completion_slot,
                    failed: signal_status != 0,
                    hardware_signaled,
                    completion_action: if signal_status == 0 {
                        completion_action
                    } else {
                        EventCompletionAction::None
                    },
                });
            } else {
                free_events.push(ev);
                let host_mirror_on_drain =
                    completion_action.host_mirror_on_drain(hardware_signaled);
                let pending_notice = scheduler.mark_dma_faulted(dma.op_id, hardware_signaled);
                untracked_faulted_dmas.push(UntrackedFaultedDma {
                    op_id: dma.op_id,
                    kind: FaultedStreamKind::H2d,
                    pending_notice,
                    hardware_signaled,
                    host_mirror_on_drain,
                });
                break;
            }
        }

        // 5b. Submit full-duplex D2H transfers onto dedicated `d2h_stream`.
        let has_faulted_d2h = untracked_faulted_dmas
            .iter()
            .any(|f| f.kind == FaultedStreamKind::D2h);
        while !has_faulted_d2h && !free_events.is_empty() {
            let Some(d2h) = scheduler.pop_next_d2h() else {
                break;
            };
            did_work = true;
            let ev = free_events.pop().unwrap();
            let dst_ptr = (args.host_pool_ptr + d2h.host_offset as usize) as *mut std::ffi::c_void;
            let src_addr = args.config.device_pool_base + d2h.device_offset;
            let copy_status = unsafe {
                (driver.download_async)(dst_ptr, src_addr, d2h.nbytes as usize, d2h_stream)
            };
            if copy_status != 0 {
                free_events.push(ev);
                if let Some(notice) = scheduler.complete_d2h(d2h.op_id, false) {
                    publish_notice(notice, true, &pending_d2h_events);
                }
                continue;
            }

            let mut completion_action = EventCompletionAction::None;
            let mut signal_status = 0;
            let mut hardware_signaled = false;
            if let Some(slot) = d2h.completion_slot {
                if should_write_stream_comp(slot, d2h.signal_value) {
                    wait_other_stream_on_slot(d2h_stream, slot, &pending_dma_events);
                    if args.use_write_value64 {
                        let writes_device_word = args.config.device_completions_base != 0;
                        let target_addr = if writes_device_word {
                            args.config.device_completions_base + u64::from(slot) * 8
                        } else {
                            host_comp_gpu_base
                                .checked_add(u64::from(slot) * 8)
                                .filter(|_| host_comp_gpu_base != 0)
                                .unwrap_or(0)
                        };
                        if target_addr != 0 {
                            let write_fn = driver.stream_write_value64.unwrap();
                            signal_status = unsafe {
                                write_fn(
                                    d2h_stream,
                                    target_addr,
                                    d2h.signal_value,
                                    CU_STREAM_WRITE_VALUE_DEFAULT,
                                )
                            };
                            if signal_status == 0 {
                                record_stream_comp(slot, d2h.signal_value);
                                hardware_signaled = true;
                                if writes_device_word {
                                    completion_action =
                                        EventCompletionAction::HostOnly(slot, d2h.signal_value);
                                }
                            }
                        } else {
                            completion_action =
                                EventCompletionAction::HostAndDevice(slot, d2h.signal_value);
                        }
                    } else {
                        completion_action =
                            EventCompletionAction::HostAndDevice(slot, d2h.signal_value);
                    }
                }
            }

            let rec_status = unsafe { (driver.event_record)(ev, d2h_stream) };
            if rec_status == 0 {
                pending_d2h_events.push_back(PendingEventDma {
                    op_id: d2h.op_id,
                    event: ev,
                    completion_slot: d2h.completion_slot,
                    failed: signal_status != 0,
                    hardware_signaled,
                    completion_action: if signal_status == 0 {
                        completion_action
                    } else {
                        EventCompletionAction::None
                    },
                });
            } else {
                free_events.push(ev);
                let host_mirror_on_drain =
                    completion_action.host_mirror_on_drain(hardware_signaled);
                let pending_notice = scheduler.mark_d2h_faulted(d2h.op_id, hardware_signaled);
                untracked_faulted_dmas.push(UntrackedFaultedDma {
                    op_id: d2h.op_id,
                    kind: FaultedStreamKind::D2h,
                    pending_notice,
                    hardware_signaled,
                    host_mirror_on_drain,
                });
                break;
            }
        }

        // 6. Submit highest-priority eligible storage reads (DEMAND jumps ahead of background).
        let mut submitted_io = false;
        while let Some(io_op) = scheduler.pop_next_io() {
            did_work = true;
            let dst_ptr = match (io_op.host_offset, io_op.bounce_slot) {
                (Some(off), _) => (args.host_pool_ptr + off as usize) as *mut u8,
                (None, Some(slot)) => {
                    (args.bounce_pool_ptr + slot * args.bounce_slot_bytes as usize) as *mut u8
                }
                (None, None) => {
                    if let Some(notice) = scheduler.complete_io(io_op.op_id, false) {
                        publish_notice(notice, true, &pending_d2h_events);
                    }
                    continue;
                }
            };
            let res = unsafe {
                args.io_backend.submit_read(
                    io_op.op_id,
                    io_op.extent.file_index,
                    io_op.extent.offset,
                    dst_ptr,
                    io_op.extent.nbytes,
                )
            };
            if res.is_ok() {
                submitted_io = true;
                let flushed_now = scheduler
                    .unflushed_io_count()
                    .saturating_sub(args.io_backend.pending_submissions());
                if flushed_now > 0 {
                    scheduler.mark_io_flushed(flushed_now);
                }
            } else if let Some(notice) = scheduler.complete_io(io_op.op_id, false) {
                publish_notice(notice, true, &pending_d2h_events);
            }
        }
        // Flush unconditionally whenever new reads were staged or earlier SQEs remain queued
        // after an EINTR/partial submit so DEMAND loads can never strand in the SQ ring.
        if submitted_io || args.io_backend.pending_submissions() > 0 {
            let flush_result = args.io_backend.flush();
            let flushed_now = scheduler
                .unflushed_io_count()
                .saturating_sub(args.io_backend.pending_submissions());
            if flushed_now > 0 {
                scheduler.mark_io_flushed(flushed_now);
                did_work = true;
            }
            if flush_result.is_err() {
                header
                    .last_error
                    .store(ErrorCode::IoFailure as u32, Ordering::Release);
            }
        }

        if did_work {
            sync_telemetry(&scheduler);
            idle_spins = 0;
            last_active = Instant::now();
        } else {
            idle_spins = idle_spins.saturating_add(1);
            let has_inflight = scheduler.inflight_io_count() > 0
                || scheduler.inflight_dma_count() > 0
                || scheduler.inflight_d2h_count() > 0;
            // Active-spin during serving bursts so per-layer demand doorbells avoid OS sleep
            // latency, then back off cleanly when idle between requests.
            if has_inflight || last_active.elapsed() < ACTIVE_SPIN_WINDOW {
                if idle_spins < BUSY_SPIN_LIMIT || last_active.elapsed() < ACTIVE_SPIN_WINDOW {
                    std::hint::spin_loop();
                } else if idle_spins < IDLE_SPIN_LIMIT {
                    thread::yield_now();
                } else {
                    thread::sleep(BUSY_PARK_INTERVAL);
                }
            } else if idle_spins < IDLE_SPIN_LIMIT {
                std::hint::spin_loop();
            } else {
                thread::sleep(IDLE_PARK_INTERVAL);
            }
        }
    }

    // Shutdown drain sequence: drop queued work, cancel/drain storage I/O, drain all Copy Engine streams.
    let _ = scheduler.begin_drain();
    header
        .worker_state
        .store(ChannelState::Draining as u32, Ordering::Release);
    args.atomic_state
        .store(ChannelState::Draining as u32, Ordering::Release);

    io_completions.clear();
    let io_drained = args
        .io_backend
        .cancel_and_drain(DRAIN_TIMEOUT, &mut io_completions);
    let flushed_now = scheduler
        .unflushed_io_count()
        .saturating_sub(args.io_backend.pending_submissions());
    if flushed_now > 0 {
        scheduler.mark_io_flushed(flushed_now);
    }
    let _ = args.io_backend.poll_completions(&mut io_completions);
    for c in io_completions.drain(..) {
        let _ = scheduler.complete_io(c.op_id, c.ok);
    }

    let deadline = Instant::now() + DRAIN_TIMEOUT;
    let mut stream_drained = false;
    loop {
        let copy_status = unsafe { (driver.stream_query)(copy_stream) };
        let d2h_status = unsafe { (driver.stream_query)(d2h_stream) };
        if copy_status == 0 && d2h_status == 0 {
            stream_drained = true;
            break;
        }
        let all_ok = [copy_status, d2h_status]
            .into_iter()
            .all(|s| s == 0 || s == CUDA_ERROR_NOT_READY);
        if !all_ok || Instant::now() >= deadline {
            break;
        }
        thread::sleep(Duration::from_millis(1));
    }
    if stream_drained {
        while let Some(done) = pending_dma_events.pop_front() {
            let _ = scheduler.complete_dma(done.op_id, !done.failed);
            free_events.push(done.event);
        }
        while let Some(done) = pending_d2h_events.pop_front() {
            let _ = scheduler.complete_d2h(done.op_id, !done.failed);
            free_events.push(done.event);
        }
        for item in untracked_faulted_dmas.drain(..) {
            match item.kind {
                FaultedStreamKind::H2d => {
                    let _ = scheduler.complete_dma(item.op_id, item.hardware_signaled);
                }
                FaultedStreamKind::D2h => {
                    let _ = scheduler.complete_d2h(item.op_id, item.hardware_signaled);
                }
            }
        }
        for ev in free_events.drain(..).chain(leaked_events.drain(..)) {
            unsafe {
                let _ = (driver.event_destroy)(ev);
            }
        }
    }
    if !io_drained {
        // Retain the storage backend handle until process exit so dropping `IoUring` cannot block
        // thread join on uninterruptible kernel I/O after `DRAIN_TIMEOUT` already expired.
        std::mem::forget(args.io_backend);
    }

    let ok = scheduler.finish_drain(io_drained && stream_drained).is_ok();
    sync_telemetry(&scheduler);
    WorkerExit::Drained(ok)
}

#[cfg(all(test, unix))]
mod cuda_tests {
    use super::*;
    use crate::{
        async_transfer::ring::{
            BOUNCE_HOST_OFFSET, NO_COMPLETION_SLOT, Opcode, Priority, required_control_bytes,
        },
        runtime_core::driver::CU_MEMHOSTREGISTER_DEVICEMAP,
    };
    use std::io::Write;

    #[test]
    fn live_cuda_async_transfer_end_to_end() {
        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        let driver = Arc::new(Driver::load().expect("load CUDA driver"));
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
        }
        let mut device = 0;
        let mut context = null_mut();
        unsafe {
            driver.check("cuDeviceGet", (driver.device)(&mut device, 0)).unwrap();
            driver
                .check("cuCtxCreate_v2", (driver.context_create)(&mut context, 0, device))
                .unwrap();
        }

        // Create a real O_DIRECT-compatible file with 4 distinct 64 KiB extents.
        let dir = std::env::temp_dir().join(format!(
            "flare-async-xfer-cuda-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file_path = dir.join("extents.bin");
        let extent_bytes: usize = 64 * 1024;
        let mut patterns: Vec<Vec<u8>> = Vec::new();
        {
            let mut f = std::fs::File::create(&file_path).unwrap();
            for ext in 0..4u8 {
                let buf: Vec<u8> = (0..extent_bytes)
                    .map(|i| ext.wrapping_mul(53).wrapping_add((i & 0xff) as u8))
                    .collect();
                f.write_all(&buf).unwrap();
                patterns.push(buf);
            }
            f.sync_all().unwrap();
        }

        let open_direct_file = || -> std::fs::File {
            #[cfg(target_os = "linux")]
            {
                use std::os::unix::fs::OpenOptionsExt;
                std::fs::OpenOptions::new()
                    .read(true)
                    .custom_flags(libc::O_DIRECT)
                    .open(&file_path)
                    .unwrap()
            }
            #[cfg(not(target_os = "linux"))]
            {
                std::fs::File::open(&file_path).unwrap()
            }
        };

        let make_backend = |f: std::fs::File| -> Box<dyn IoBackend> {
            #[cfg(target_os = "linux")]
            {
                Box::new(
                    crate::async_transfer::io_backend::linux_uring::IoUringBackend::new(vec![f])
                        .unwrap(),
                )
            }
            #[cfg(not(target_os = "linux"))]
            {
                Box::new(crate::async_transfer::io_backend::PreadBackend::new(vec![f]))
            }
        };

        let extents: Vec<ExtentEntry> = (0..4u64)
            .map(|i| ExtentEntry {
                file_index: 0,
                offset: i * extent_bytes as u64,
                nbytes: extent_bytes as u64,
            })
            .collect();

        // Allocate device pool, device completion array, and mapped-host control region.
        let dev_pool_bytes = 2usize << 20;
        let completion_slots = 32u32;
        let ring_capacity = 64u32;
        let ctrl_bytes = required_control_bytes(ring_capacity, completion_slots).unwrap() as usize;
        let ctrl_alloc_bytes = ctrl_bytes.div_ceil(4096) * 4096;

        let mut dev_pool = 0u64;
        let mut dev_comp = 0u64;
        let ctrl_ptr = unsafe {
            driver
                .check("cuMemAlloc_v2(pool)", (driver.allocate)(&mut dev_pool, dev_pool_bytes))
                .unwrap();
            driver
                .check(
                    "cuMemAlloc_v2(comp)",
                    (driver.allocate)(&mut dev_comp, completion_slots as usize * 8),
                )
                .unwrap();
            driver
                .check("cuMemsetD8_v2(pool)", (driver.zero)(dev_pool, 0, dev_pool_bytes))
                .unwrap();
            driver
                .check(
                    "cuMemsetD8_v2(comp)",
                    (driver.zero)(dev_comp, 0, completion_slots as usize * 8),
                )
                .unwrap();
            let p = libc::mmap(
                null_mut(),
                ctrl_alloc_bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            assert_ne!(p, libc::MAP_FAILED);
            driver
                .check(
                    "cuMemHostRegister_v2(ctrl)",
                    (driver.host_register)(
                        p,
                        ctrl_alloc_bytes,
                        CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP,
                    ),
                )
                .unwrap();
            p
        };

        let push_cmd = |ctrl_addr: usize, cmd: TransferCommand| {
            let header = unsafe { &*(ctrl_addr as *const ControlHeader) };
            let ring_base = (ctrl_addr + HEADER_BYTES) as *mut TransferCommand;
            let tail = header.cmd_tail.load(Ordering::Relaxed);
            let idx = (tail & (ring_capacity as u64 - 1)) as usize;
            unsafe {
                std::ptr::write_volatile(ring_base.add(idx), cmd);
            }
            header.cmd_tail.store(tail + 1, Ordering::Release);
        };

        let wait_host_comp = |ctrl_addr: usize, slot: u32, expected: u64| {
            let off = host_completions_offset(ring_capacity).unwrap() as usize;
            let ptr = (ctrl_addr + off) as *const AtomicU64;
            let start = Instant::now();
            while start.elapsed() < Duration::from_secs(5) {
                if unsafe { (&*ptr.add(slot as usize)).load(Ordering::Acquire) } == expected {
                    return;
                }
                thread::sleep(Duration::from_micros(50));
            }
            panic!("timed out waiting for host completion slot {slot} == {expected}");
        };

        let wait_dev_comp = |slot: u32, expected: u64| {
            let start = Instant::now();
            let mut val = 0u64;
            while start.elapsed() < Duration::from_secs(5) {
                unsafe {
                    driver
                        .check(
                            "cuMemcpyDtoH_v2(comp)",
                            (driver.download)(
                                (&mut val as *mut u64).cast(),
                                dev_comp + u64::from(slot) * 8,
                                8,
                            ),
                        )
                        .unwrap();
                }
                if val == expected {
                    return;
                }
                thread::sleep(Duration::from_micros(50));
            }
            panic!("timed out waiting for device completion slot {slot} == {expected} (got {val})");
        };

        // 1. Test 3-tier path: DISK_TO_HOST -> HOST_TO_DEV -> cuStreamWriteValue64_v2 + invalid cmd rejection.
        {
            let cfg = ChannelConfig {
                name: "cuda-3tier".into(),
                rank: 0,
                device_pool_base: dev_pool,
                device_pool_bytes: dev_pool_bytes as u64,
                host_pool_bytes: 2 << 20,
                control_address: ctrl_ptr as usize,
                control_bytes: ctrl_alloc_bytes,
                device_completions_base: dev_comp,
                completion_slots,
                ring_capacity,
                alignment: 4096,
                extents: extents.clone(),
            };
            let rt = unsafe {
                AsyncTransferRuntime::new(
                    cfg,
                    driver.clone(),
                    context,
                    device,
                    make_backend(open_direct_file()),
                )
                .unwrap()
            };
            let header = unsafe { &*(ctrl_ptr as *const ControlHeader) };
            assert_eq!(header.abi_version, ABI_VERSION);
            assert_eq!(header.device_pool_bytes, dev_pool_bytes as u64);
            assert_eq!(header.host_pool_bytes, 2 << 20);
            assert_eq!(header.extent_count, 4);
            assert_ne!(header.flags & FLAG_DEVICE_COMPLETIONS, 0);
            assert_ne!(header.flags & FLAG_STREAM_WRITE_VALUE64, 0);

            rt.start().unwrap();
            // Startup readiness barrier guarantees worker_state == Running immediately on return.
            assert_eq!(
                header.worker_state.load(Ordering::Acquire),
                ChannelState::Running as u32
            );

            // DISK_TO_HOST extent 1 -> host_offset 0.
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::DiskToHost as u32,
                    priority: Priority::Warm as u32,
                    extent_id: 1,
                    completion_slot: 0,
                    host_offset: 0,
                    device_offset: 0,
                    nbytes: extent_bytes as u64,
                    epoch: 1,
                    signal_value: 1001,
                    _reserved: 0,
                },
            );
            wait_host_comp(ctrl_ptr as usize, 0, 1001);
            wait_dev_comp(0, 1001);

            // HOST_TO_DEV host_offset 0 -> device_offset 64 KiB, signaled via cuStreamWriteValue64_v2.
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::HostToDev as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 0,
                    completion_slot: 1,
                    host_offset: 0,
                    device_offset: extent_bytes as u64,
                    nbytes: extent_bytes as u64,
                    epoch: 1,
                    signal_value: 2002,
                    _reserved: 0,
                },
            );
            wait_dev_comp(1, 2002);
            wait_host_comp(ctrl_ptr as usize, 1, 2002);

            let mut readback = vec![0u8; extent_bytes];
            unsafe {
                driver
                    .check(
                        "cuMemcpyDtoH_v2(ext1)",
                        (driver.download)(
                            readback.as_mut_ptr().cast(),
                            dev_pool + extent_bytes as u64,
                            extent_bytes,
                        ),
                    )
                    .unwrap();
            }
            assert_eq!(readback, patterns[1]);

            // Fused DISK_TO_DEV with caller host_offset (extent 2 -> host 64 KiB -> dev 128 KiB).
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::DiskToDev as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 2,
                    completion_slot: 2,
                    host_offset: extent_bytes as u64,
                    device_offset: 2 * extent_bytes as u64,
                    nbytes: extent_bytes as u64,
                    epoch: 2,
                    signal_value: 3003,
                    _reserved: 0,
                },
            );
            wait_dev_comp(2, 3003);
            wait_host_comp(ctrl_ptr as usize, 2, 3003);
            unsafe {
                driver
                    .check(
                        "cuMemcpyDtoH_v2(ext2)",
                        (driver.download)(
                            readback.as_mut_ptr().cast(),
                            dev_pool + 2 * extent_bytes as u64,
                            extent_bytes,
                        ),
                    )
                    .unwrap();
            }
            assert_eq!(readback, patterns[2]);

            // Exercise Opcode::DevToHost round-trip on `d2h_stream` (dev slot 1 -> host slot 3)
            // followed by Prefetch and Demand H2D on `copy_stream` reusing slot 6 (7007 -> 7008),
            // and simultaneous Prefetch+Demand priority preemption on slot 7 (7009 + 7010)
            // verifying monotonic non-regression of `device_completions`.
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::DevToHost as u32,
                    priority: Priority::Warm as u32,
                    extent_id: 1,
                    completion_slot: 5,
                    host_offset: 3 * extent_bytes as u64,
                    device_offset: extent_bytes as u64,
                    nbytes: extent_bytes as u64,
                    epoch: 2,
                    signal_value: 6006,
                    _reserved: 0,
                },
            );
            wait_dev_comp(5, 6006);
            wait_host_comp(ctrl_ptr as usize, 5, 6006);

            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::HostToDev as u32,
                    priority: Priority::Prefetch as u32,
                    extent_id: 1,
                    completion_slot: 6,
                    host_offset: 3 * extent_bytes as u64,
                    device_offset: 4 * extent_bytes as u64,
                    nbytes: extent_bytes as u64,
                    epoch: 2,
                    signal_value: 7007,
                    _reserved: 0,
                },
            );
            wait_dev_comp(6, 7007);
            wait_host_comp(ctrl_ptr as usize, 6, 7007);
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::HostToDev as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 2,
                    completion_slot: 6,
                    host_offset: extent_bytes as u64,
                    device_offset: 5 * extent_bytes as u64,
                    nbytes: extent_bytes as u64,
                    epoch: 2,
                    signal_value: 7008,
                    _reserved: 0,
                },
            );
            wait_dev_comp(6, 7008);
            wait_host_comp(ctrl_ptr as usize, 6, 7008);
            unsafe {
                driver
                    .check(
                        "cuMemcpyDtoH_v2(d2h_roundtrip)",
                        (driver.download)(
                            readback.as_mut_ptr().cast(),
                            dev_pool + 4 * extent_bytes as u64,
                            extent_bytes,
                        ),
                    )
                    .unwrap();
            }
            assert_eq!(readback, patterns[1]);
            unsafe {
                driver
                    .check(
                        "cuMemcpyDtoH_v2(h2d_dem)",
                        (driver.download)(
                            readback.as_mut_ptr().cast(),
                            dev_pool + 5 * extent_bytes as u64,
                            extent_bytes,
                        ),
                    )
                    .unwrap();
            }
            assert_eq!(readback, patterns[2]);

            // Enqueue Prefetch (7009) and Demand (7010) simultaneously on slot 7 followed by a
            // trailing Prefetch barrier on slot 8 (7011). Even when Demand preempts Prefetch in
            // the priority queue, slot 7 must remain at 7010 and never regress to 7009.
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::HostToDev as u32,
                    priority: Priority::Prefetch as u32,
                    extent_id: 1,
                    completion_slot: 7,
                    host_offset: 3 * extent_bytes as u64,
                    device_offset: 4 * extent_bytes as u64,
                    nbytes: extent_bytes as u64,
                    epoch: 2,
                    signal_value: 7009,
                    _reserved: 0,
                },
            );
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::HostToDev as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 2,
                    completion_slot: 7,
                    host_offset: extent_bytes as u64,
                    device_offset: 5 * extent_bytes as u64,
                    nbytes: extent_bytes as u64,
                    epoch: 2,
                    signal_value: 7010,
                    _reserved: 0,
                },
            );
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::HostToDev as u32,
                    priority: Priority::Prefetch as u32,
                    extent_id: 1,
                    completion_slot: 8,
                    host_offset: 3 * extent_bytes as u64,
                    device_offset: 4 * extent_bytes as u64,
                    nbytes: extent_bytes as u64,
                    epoch: 2,
                    signal_value: 7011,
                    _reserved: 0,
                },
            );
            wait_dev_comp(7, 7010);
            wait_dev_comp(8, 7011);
            wait_host_comp(ctrl_ptr as usize, 7, 7010);
            wait_host_comp(ctrl_ptr as usize, 8, 7011);
            // Confirm slot 7 did not regress after 7009 and 7011 completed on `copy_stream`.
            wait_dev_comp(7, 7010);

            // Out-of-range extent is rejected cleanly without harming the channel.
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::DiskToHost as u32,
                    priority: Priority::Warm as u32,
                    extent_id: 99,
                    completion_slot: NO_COMPLETION_SLOT,
                    host_offset: 0,
                    device_offset: 0,
                    nbytes: extent_bytes as u64,
                    epoch: 2,
                    signal_value: 0,
                    _reserved: 0,
                },
            );
            // Follow with CancelEpoch so we have a deterministic barrier after the invalid command.
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::CancelEpoch as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 0,
                    completion_slot: 3,
                    host_offset: 0,
                    device_offset: 0,
                    nbytes: 0,
                    epoch: 5,
                    signal_value: 5005,
                    _reserved: 0,
                },
            );
            wait_host_comp(ctrl_ptr as usize, 3, 5005);
            wait_dev_comp(3, 5005);

            // Reuse completion slot 1 immediately across HostToDev (2002) -> DiskToHost (2010)
            // so single-stream ordering and monotonic host_comp fetch_max are exercised live.
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::DiskToHost as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 0,
                    completion_slot: 1,
                    host_offset: 2 * extent_bytes as u64,
                    device_offset: 0,
                    nbytes: extent_bytes as u64,
                    epoch: 2,
                    signal_value: 2010,
                    _reserved: 0,
                },
            );
            wait_host_comp(ctrl_ptr as usize, 1, 2010);
            wait_dev_comp(1, 2010);

            let snap = rt.snapshot();
            assert_eq!(snap.rejected_cmds, 1);
            assert_eq!(snap.last_error, ErrorCode::ExtentOutOfRange as u32);
            assert_eq!(snap.bytes_disk_to_host, 2 * extent_bytes as u64);
            assert_eq!(snap.bytes_host_to_dev, 6 * extent_bytes as u64);
            assert_eq!(snap.bytes_disk_to_dev, extent_bytes as u64);

            rt.stop().unwrap();
            assert_eq!(rt.state(), ChannelState::Stopped);
            assert_eq!(header.active_inflight.load(Ordering::Acquire), 0);
        }

        // 2. Test RAM=0 fused DISK_TO_DEV using internal pinned bounce pool (BOUNCE_HOST_OFFSET),
        // verify explicit IoFailure completion sentinel instead of success cookie, and verify
        // `invalidate_control()` prevents UAF when `snapshot()` is called after munmap.
        let retained_rt = {
            unsafe {
                driver
                    .check("cuMemsetD8_v2(comp)", (driver.zero)(dev_comp, 0, completion_slots as usize * 8))
                    .unwrap();
            }
            let mut extents_with_eof = extents.clone();
            // Extent 4 points past end-of-file so io_uring / pread reports short read (IoFailure).
            extents_with_eof.push(ExtentEntry {
                file_index: 0,
                offset: 8 * extent_bytes as u64,
                nbytes: extent_bytes as u64,
            });
            let cfg = ChannelConfig {
                name: "cuda-ram0-bounce".into(),
                rank: 0,
                device_pool_base: dev_pool,
                device_pool_bytes: dev_pool_bytes as u64,
                host_pool_bytes: 0,
                control_address: ctrl_ptr as usize,
                control_bytes: ctrl_alloc_bytes,
                device_completions_base: dev_comp,
                completion_slots,
                ring_capacity,
                alignment: 4096,
                extents: extents_with_eof,
            };
            let rt = unsafe {
                AsyncTransferRuntime::new(
                    cfg,
                    driver.clone(),
                    context,
                    device,
                    make_backend(open_direct_file()),
                )
                .unwrap()
            };
            assert_eq!(rt.host_pool_bytes(), 0);
            rt.start().unwrap();
            let header = unsafe { &*(ctrl_ptr as *const ControlHeader) };
            assert_eq!(
                header.worker_state.load(Ordering::Acquire),
                ChannelState::Running as u32
            );

            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::DiskToDev as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 3,
                    completion_slot: 4,
                    host_offset: BOUNCE_HOST_OFFSET,
                    device_offset: 3 * extent_bytes as u64,
                    nbytes: extent_bytes as u64,
                    epoch: 1,
                    signal_value: 4004,
                    _reserved: 0,
                },
            );
            wait_dev_comp(4, 4004);
            wait_host_comp(ctrl_ptr as usize, 4, 4004);

            let mut readback = vec![0u8; extent_bytes];
            unsafe {
                driver
                    .check(
                        "cuMemcpyDtoH_v2(ext3)",
                        (driver.download)(
                            readback.as_mut_ptr().cast(),
                            dev_pool + 3 * extent_bytes as u64,
                            extent_bytes,
                        ),
                    )
                    .unwrap();
            }
            assert_eq!(readback, patterns[3]);

            // Trigger a real IoFailure on extent 4: both host and device completion slots must
            // observe `completion_error_sentinel(IoFailure)`, never the requested cookie `7777`.
            push_cmd(
                ctrl_ptr as usize,
                TransferCommand {
                    opcode: Opcode::DiskToDev as u32,
                    priority: Priority::Demand as u32,
                    extent_id: 4,
                    completion_slot: 5,
                    host_offset: BOUNCE_HOST_OFFSET,
                    device_offset: 0,
                    nbytes: extent_bytes as u64,
                    epoch: 1,
                    signal_value: 7777,
                    _reserved: 0,
                },
            );
            let io_err_sentinel = completion_error_sentinel(ErrorCode::IoFailure);
            wait_host_comp(ctrl_ptr as usize, 5, io_err_sentinel);
            wait_dev_comp(5, io_err_sentinel);

            rt.stop().unwrap();
            assert_eq!(rt.state(), ChannelState::Stopped);
            assert_eq!(header.active_inflight.load(Ordering::Acquire), 0);
            rt.invalidate_control();
            rt
        };

        unsafe {
            let _ = (driver.host_unregister)(ctrl_ptr);
            libc::munmap(ctrl_ptr, ctrl_alloc_bytes);
            let _ = (driver.free)(dev_comp);
            let _ = (driver.free)(dev_pool);
            let _ = (driver.context_destroy)(context);
        }
        // Calling `snapshot()` after `munmap` must return captured final counters without UAF.
        let post_unmap = retained_rt.snapshot();
        assert_eq!(post_unmap.state, ChannelState::Stopped);
        assert_eq!(post_unmap.bytes_disk_to_dev, extent_bytes as u64);
        assert_eq!(post_unmap.completed_cmds, 2);
        assert_eq!(post_unmap.last_error, ErrorCode::IoFailure as u32);
        drop(retained_rt);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn bounce_pool_geometry_rounds_before_capping_and_never_exceeds_reserve() {
        // Normal 4 KiB alignment with 16 MiB extent fits 32 bounce slots within 512 MiB.
        assert_eq!(
            bounce_pool_geometry_for_host(16 << 20, 4096, u64::MAX),
            (MAX_BOUNCE_SLOTS, 16 << 20)
        );
        assert_eq!(
            bounce_pool_geometry_for_host(32 << 20, 4096, u64::MAX),
            (DEFAULT_BOUNCE_SLOTS, 32 << 20)
        );
        assert_eq!(
            max_bounce_pool_bytes_for_host(4096, u64::MAX),
            MAX_BOUNCE_POOL_BYTES
        );

        // Extent larger than MAX_BOUNCE_SLOT_BYTES disables bounce staging instead of truncating.
        assert_eq!(
            bounce_pool_geometry_for_host((32 << 20) + 4096, 4096, u64::MAX),
            (0, 0)
        );

        // Large alignment (> 32 MiB) disables bounce staging in both allocator and VRAM reserve.
        assert_eq!(
            bounce_pool_geometry_for_host(4096, 64 << 20, u64::MAX),
            (0, 0)
        );
        assert_eq!(max_bounce_pool_bytes_for_host(64 << 20, u64::MAX), 0);
        assert_eq!(
            bounce_pool_geometry_for_host(4096, 1 << 30, u64::MAX),
            (0, 0)
        );
        assert_eq!(max_bounce_pool_bytes_for_host(1 << 30, u64::MAX), 0);

        // Zero extent or invalid alignment disables bounce staging.
        assert_eq!(bounce_pool_geometry_for_host(0, 4096, u64::MAX), (0, 0));
        assert_eq!(bounce_pool_geometry_for_host(4096, 0, u64::MAX), (0, 0));
        assert_eq!(bounce_pool_geometry_for_host(4096, 6000, u64::MAX), (0, 0));
    }

    #[test]
    fn bounce_pool_geometry_for_host_caps_low_ram_hosts_to_64_mib() {
        let gib = 1u64 << 30;
        let mib = 1u64 << 20;

        // 8 GiB host caps bounce staging to 64 MiB.
        assert_eq!(
            effective_max_bounce_pool_bytes(8 * gib),
            LOW_RAM_MAX_BOUNCE_POOL_BYTES
        );
        assert_eq!(
            max_bounce_pool_bytes_for_host(4096, 8 * gib),
            LOW_RAM_MAX_BOUNCE_POOL_BYTES
        );
        assert_eq!(bounce_pool_geometry_for_host(32 * mib, 4096, 8 * gib), (2, 32 * mib));
        assert_eq!(bounce_pool_geometry_for_host(16 * mib, 4096, 8 * gib), (4, 16 * mib));
        assert_eq!(
            bounce_pool_geometry_for_host(2 * mib, 4096, 8 * gib),
            (MAX_BOUNCE_SLOTS, 2 * mib)
        );
        assert_eq!(
            bounce_pool_geometry_for_host(1 * mib, 4096, 8 * gib),
            (MAX_BOUNCE_SLOTS, 1 * mib)
        );
        assert_eq!(
            bounce_pool_geometry_for_host(32 * mib + 4096, 4096, 8 * gib),
            (0, 0)
        );
        assert_eq!(max_bounce_pool_bytes_for_host(64 << 20, 8 * gib), 0);

        // 64 GiB host, 16 GiB threshold boundary, and unknown (0) RAM use the 512 MiB cap.
        for host_ram in [64 * gib, LOW_RAM_THRESHOLD_BYTES, 0] {
            assert_eq!(
                effective_max_bounce_pool_bytes(host_ram),
                MAX_BOUNCE_POOL_BYTES
            );
            assert_eq!(
                max_bounce_pool_bytes_for_host(4096, host_ram),
                MAX_BOUNCE_POOL_BYTES
            );
            assert_eq!(
                bounce_pool_geometry_for_host(32 * mib, 4096, host_ram),
                (DEFAULT_BOUNCE_SLOTS, 32 * mib)
            );
            assert_eq!(
                bounce_pool_geometry_for_host(16 * mib, 4096, host_ram),
                (MAX_BOUNCE_SLOTS, 16 * mib)
            );
        }
    }

    #[test]
    fn update_host_completion_is_monotonic_and_preserves_error_sentinels() {
        let slot = AtomicU64::new(0);
        update_host_completion(&slot, 20);
        assert_eq!(slot.load(Ordering::Acquire), 20);
        // Deferred older DMA host mirror must not regress slot backwards on reuse.
        update_host_completion(&slot, 10);
        assert_eq!(slot.load(Ordering::Acquire), 20);
        // Error sentinel (bit 63 set) dominates all valid caller cookies and stays sticky.
        let sentinel = completion_error_sentinel(ErrorCode::CudaFailure);
        update_host_completion(&slot, sentinel);
        assert_eq!(slot.load(Ordering::Acquire), sentinel);
        update_host_completion(&slot, 999_999);
        assert_eq!(slot.load(Ordering::Acquire), sentinel);
    }

    #[cfg(unix)]
    #[test]
    fn control_region_guard_preserves_counters_and_avoids_uaf_after_munmap() {
        let len = 4096usize;
        let ptr = unsafe {
            libc::mmap(
                null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(ptr, libc::MAP_FAILED);
        unsafe {
            let header = &*(ptr as *const ControlHeader);
            header.submitted_cmds.store(12, Ordering::Relaxed);
            header.completed_cmds.store(11, Ordering::Relaxed);
            header.canceled_cmds.store(1, Ordering::Relaxed);
            header.rejected_cmds.store(2, Ordering::Relaxed);
            header.bytes_disk_to_host.store(4096, Ordering::Relaxed);
            header.bytes_host_to_dev.store(8192, Ordering::Relaxed);
            header.bytes_disk_to_dev.store(16384, Ordering::Relaxed);
            header
                .last_error
                .store(ErrorCode::IoFailure as u32, Ordering::Relaxed);
        }
        let guard = ControlRegionGuard::new(ptr as usize);
        assert!(guard.is_live());
        let live_counters = guard.read_counters();
        assert_eq!(live_counters.submitted_cmds, 12);
        assert_eq!(live_counters.bytes_disk_to_dev, 16384);
        assert_eq!(live_counters.last_error, ErrorCode::IoFailure as u32);

        guard.invalidate();
        assert!(!guard.is_live());
        assert_eq!(unsafe { libc::munmap(ptr, len) }, 0);

        // Post-munmap reads and worker_state stores must not touch unmapped memory.
        assert_eq!(guard.read_counters(), live_counters);
        guard.store_worker_state(ChannelState::Stopped);
        guard.invalidate();
        assert_eq!(guard.read_counters(), live_counters);
    }

    #[test]
    fn host_mirror_on_drain_preserves_hardware_signaled_host_only_completions() {
        assert_eq!(
            EventCompletionAction::HostOnly(4, 999).host_mirror_on_drain(true),
            Some((4, 999))
        );
        assert_eq!(
            EventCompletionAction::HostOnly(4, 999).host_mirror_on_drain(false),
            None
        );
        assert_eq!(
            EventCompletionAction::HostAndDevice(4, 999).host_mirror_on_drain(true),
            None
        );
        assert_eq!(EventCompletionAction::None.host_mirror_on_drain(true), None);
    }
}
