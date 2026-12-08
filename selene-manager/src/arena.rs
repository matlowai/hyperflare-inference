/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use crate::{Result, invalid};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::OpenOptions,
    os::unix::fs::OpenOptionsExt,
    path::Path,
    ptr::NonNull,
    sync::{Arc, Mutex},
};

struct Mapping {
    pointer: NonNull<u8>,
    length: usize,
    free: Mutex<BTreeMap<usize, BTreeSet<usize>>>,
}

// Allocations never overlap; a mutable slice requires exclusive ownership of its allocation.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.pointer.as_ptr().cast(), self.length);
        }
    }
}

#[derive(Clone)]
pub struct Arena(Arc<Mapping>);

pub struct Extent {
    mapping: Arc<Mapping>,
    offset: usize,
    capacity: usize,
    length: usize,
}

impl Arena {
    pub fn new(length: usize) -> Result<Self> {
        let length = length / 4096 * 4096;
        if length == 0 {
            return Err(invalid("arena must hold at least 4096 bytes"));
        }
        let pointer = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                length,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if pointer == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        Self::from_pointer(pointer, length, false)
    }

    /// Maps a manager region file shared with clients (`MAP_SHARED`).
    ///
    /// The file must already exist and be exactly `length` bytes, rounded down to a page.
    pub fn open(path: &Path, length: usize) -> Result<Self> {
        let length = length / 4096 * 4096;
        if length == 0 {
            return Err(invalid("arena must hold at least 4096 bytes"));
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(path)?;
        let size = file.metadata()?.len();
        if size != length as u64 {
            return Err(invalid(format!(
                "region file {} has size {size}, expected {length}",
                path.display()
            )));
        }
        let pointer = flare_selene::shared::region::map_file(&file, length)?;
        Self::from_pointer(pointer, length, true)
    }

    fn from_pointer(pointer: *mut libc::c_void, length: usize, shared: bool) -> Result<Self> {
        // Only advise MADV_HUGEPAGE when Linux THP defrag is non-blocking (defer/never)
        // and THP is not disabled for this mapping kind; unconditional MADV_HUGEPAGE
        // escalates faults to synchronous compaction (defrag=madvise|defer+madvise) or
        // removes __GFP_NORETRY (defrag=always).
        // SAFETY: `pointer` and `length` come from a freshly mapped page-aligned region
        // that remains live for this call.
        unsafe {
            flare_eos::advise_hugepage_if_nonblocking(pointer as usize, length, shared);
        }
        let mut free: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        let mut offset = 0;
        let mut remaining = length;
        while remaining > 0 {
            let size = 1usize << (usize::BITS - 1 - remaining.leading_zeros());
            free.entry(size).or_default().insert(offset);
            offset += size;
            remaining -= size;
        }
        Ok(Self(Arc::new(Mapping {
            pointer: NonNull::new(pointer.cast()).unwrap(),
            length,
            free: Mutex::new(free),
        })))
    }

    pub fn allocate(&self, length: usize) -> Option<Extent> {
        let capacity = length.max(4096).checked_next_power_of_two()?;
        let mut free = self.0.free.lock().unwrap();
        let (&size, _) = free
            .range(capacity..)
            .find(|(_, offsets)| !offsets.is_empty())?;
        let offset = free.get_mut(&size).unwrap().pop_first().unwrap();
        let mut split = size;
        while split > capacity {
            split /= 2;
            free.entry(split).or_default().insert(offset + split);
        }
        Some(Extent {
            mapping: self.0.clone(),
            offset,
            capacity,
            length,
        })
    }

    /// Takes everything that is free, so nothing can be allocated until the extents drop.
    pub fn reserve_all(&self) -> Vec<Extent> {
        let mut held = Vec::new();
        let mut size = 1usize << (usize::BITS - 1 - self.0.length.leading_zeros());
        while size >= 4096 {
            while let Some(extent) = self.allocate(size) {
                held.push(extent);
            }
            size /= 2;
        }
        held
    }

    /// Whether an allocation of `length` bytes could be served without freeing anything.
    pub fn can_allocate(&self, length: usize) -> bool {
        let Some(capacity) = length.max(4096).checked_next_power_of_two() else {
            return false;
        };
        let free = self.0.free.lock().unwrap();
        free.range(capacity..)
            .any(|(_, offsets)| !offsets.is_empty())
    }

    /// Whether releasing a subset of `candidates` (each `(offset, capacity)` of an
    /// unshared allocated extent in LRU order) can coalesce a contiguous buddy
    /// block of at least `length.max(4096).next_power_of_two()` bytes.
    ///
    /// Returns `Some((0, 0))` when `length` already fits without evicting any
    /// candidate, `Some((block_offset, block_size))` for the first coalesced
    /// buddy block satisfying `length` (so callers need to evict only candidates
    /// inside `[block_offset, block_offset + block_size)`), or `None` when even
    /// releasing every candidate cannot form the required buddy block.
    pub fn coalescing_block(
        &self,
        length: usize,
        candidates: &[(usize, usize)],
    ) -> Option<(usize, usize)> {
        let capacity = length.max(4096).checked_next_power_of_two()?;
        let mut free = self.0.free.lock().unwrap().clone();
        if free
            .range(capacity..)
            .any(|(_, offsets)| !offsets.is_empty())
        {
            return Some((0, 0));
        }
        for &(mut offset, mut size) in candidates {
            if size == 0 {
                continue;
            }
            if size >= capacity {
                return Some((offset, size));
            }
            loop {
                let buddy = offset ^ size;
                if !free
                    .get_mut(&size)
                    .is_some_and(|offsets| offsets.remove(&buddy))
                {
                    break;
                }
                offset = offset.min(buddy);
                size *= 2;
                if size >= capacity {
                    return Some((offset, size));
                }
            }
            free.entry(size).or_default().insert(offset);
        }
        None
    }

    pub fn used(&self) -> usize {
        let free = self.0.free.lock().unwrap();
        self.0.length
            - free
                .iter()
                .map(|(size, offsets)| size * offsets.len())
                .sum::<usize>()
    }

    pub fn capacity(&self) -> usize {
        self.0.length
    }
    /// Base pointer and full mapped length of the region. Valid for the life of the
    /// mapping and stable across allocations.
    pub fn mapping(&self) -> (*mut u8, usize) {
        (self.0.pointer.as_ptr(), self.0.length)
    }
}

/// A window-sized view into a shared extent. Holding it keeps the extent
/// allocation alive, so a queued write can read a staging hold slice after the
/// window itself has been acknowledged.
#[derive(Clone)]
pub struct ExtentSlice {
    extent: std::sync::Arc<Extent>,
    within: usize,
    length: usize,
}

impl ExtentSlice {
    pub fn new(extent: std::sync::Arc<Extent>, within: usize, length: usize) -> Self {
        Self {
            extent,
            within,
            length,
        }
    }

    pub fn bytes(&self) -> &[u8] {
        &self.extent.bytes()[self.within..self.within + self.length]
    }
}

impl Extent {
    pub fn bytes(&self) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(self.mapping.pointer.as_ptr().add(self.offset), self.length)
        }
    }
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        unsafe {
            std::slice::from_raw_parts_mut(
                self.mapping.pointer.as_ptr().add(self.offset),
                self.length,
            )
        }
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    /// Absolute offset of this extent inside its region.
    pub fn offset(&self) -> usize {
        self.offset
    }
    pub fn truncate(&mut self, length: usize) {
        assert!(length <= self.length);
        let needed = length.max(4096).next_power_of_two();
        let mut free = self.mapping.free.lock().unwrap();
        while self.capacity > needed {
            self.capacity /= 2;
            free.entry(self.capacity)
                .or_default()
                .insert(self.offset + self.capacity);
        }
        self.length = length;
    }

    fn free(&self) {
        let mut free = self.mapping.free.lock().unwrap();
        let mut offset = self.offset;
        let mut size = self.capacity;
        loop {
            let buddy = offset ^ size;
            if !free
                .get_mut(&size)
                .is_some_and(|offsets| offsets.remove(&buddy))
            {
                break;
            }
            offset = offset.min(buddy);
            size *= 2;
        }
        free.entry(size).or_default().insert(offset);
    }
}

impl Drop for Extent {
    fn drop(&mut self) {
        self.free();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buddy_allocation_and_reuse() {
        let arena = Arena::new(8192).unwrap();
        let first = arena.allocate(4096).unwrap();
        let second = arena.allocate(4096).unwrap();
        assert_eq!(first.capacity(), 4096);
        assert!(!arena.can_allocate(4096));
        drop(first);
        assert!(arena.can_allocate(4096));
        drop(second);
        assert_eq!(arena.used(), 0);
        assert!(arena.allocate(8192).is_some());
    }

    #[test]
    fn offsets_are_page_aligned_and_bounded() {
        let arena = Arena::new(16384).unwrap();
        let extent = arena.allocate(9000).unwrap();
        assert_eq!(extent.offset() % 4096, 0);
        assert_eq!(extent.capacity(), 16384);
        assert!(extent.offset() + extent.capacity() <= arena.capacity());
    }

    #[test]
    fn independent_anonymous_arenas_do_not_alias() {
        let left = Arena::new(4096).unwrap();
        let right = Arena::new(4096).unwrap();
        let mut a = left.allocate(4096).unwrap();
        let mut b = right.allocate(4096).unwrap();
        assert_eq!(a.offset(), b.offset());
        a.bytes_mut()[0] = 0xaa;
        assert_eq!(b.bytes()[0], 0);
        b.bytes_mut()[0] = 0xbb;
        assert_eq!(a.bytes()[0], 0xaa);
        assert_eq!(b.bytes()[0], 0xbb);
    }

    #[test]
    fn arc_holds_the_allocation() {
        let arena = Arena::new(8192).unwrap();
        let extent = Arc::new(arena.allocate(4096).unwrap());
        let held = extent.clone();
        assert_eq!(Arc::strong_count(&extent), 2);
        drop(extent);
        // The holder still keeps the allocation alive even though the store dropped its handle.
        assert_eq!(arena.used(), 4096);
        assert!(!arena.can_allocate(8192));
        drop(held);
        assert_eq!(arena.used(), 0);
    }

    #[test]
    fn coalescing_block_detects_contiguous_buddy_feasibility() {
        let arena = Arena::new(16384).unwrap();
        // Four 4 KiB blocks: [0..4K], [4K..8K], [8K..12K], [12K..16K].
        let a = arena.allocate(4096).unwrap();
        let b = arena.allocate(4096).unwrap();
        let c = arena.allocate(4096).unwrap();
        let d = arena.allocate(4096).unwrap();
        // Two non-buddy 4 KiB candidates (0 and 8K) cannot coalesce into an 8 KiB block.
        assert_eq!(
            arena.coalescing_block(
                8192,
                &[(a.offset(), a.capacity()), (c.offset(), c.capacity())]
            ),
            None
        );
        // Adding d (buddy of c) yields the [8K..16K) block without touching a.
        assert_eq!(
            arena.coalescing_block(
                8192,
                &[
                    (a.offset(), a.capacity()),
                    (c.offset(), c.capacity()),
                    (d.offset(), d.capacity()),
                ]
            ),
            Some((c.offset().min(d.offset()), 8192))
        );
        drop((c, d));
        // Already allocatable without freeing any candidate.
        assert_eq!(
            arena.coalescing_block(8192, &[(a.offset(), a.capacity())]),
            Some((0, 0))
        );
        drop((a, b));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn arena_new_and_open_avoid_unconditional_madv_hugepage_under_sync_defrag() {
        fn smaps_vmas(addr: usize, len: usize) -> Option<Vec<(usize, usize, Vec<String>)>> {
            let smaps = std::fs::read_to_string("/proc/self/smaps").ok()?;
            let end = addr + len;
            let mut found = Vec::new();
            let mut current = None;
            for line in smaps.lines() {
                if let Some((range, _)) = line.split_once(" ")
                    && let Some((s, e)) = range.split_once("-")
                    && let (Ok(vma_start), Ok(vma_end)) =
                        (usize::from_str_radix(s, 16), usize::from_str_radix(e, 16))
                {
                    current = (vma_start < end && vma_end > addr).then_some((vma_start, vma_end));
                    continue;
                }
                if let Some((vma_start, vma_end)) = current
                    && let Some(rest) = line.strip_prefix("VmFlags:")
                {
                    found.push((
                        vma_start,
                        vma_end,
                        rest.split_whitespace().map(str::to_owned).collect(),
                    ));
                }
            }
            Some(found)
        }

        fn active_token(path: &str) -> Option<String> {
            let text = std::fs::read_to_string(path).ok()?;
            text.split_whitespace()
                .find_map(|tok| tok.strip_prefix("[")?.strip_suffix("]"))
                .map(str::to_owned)
        }

        let defrag = active_token("/sys/kernel/mm/transparent_hugepage/defrag");
        let anon_enabled = active_token("/sys/kernel/mm/transparent_hugepage/enabled");
        let shmem_enabled = active_token("/sys/kernel/mm/transparent_hugepage/shmem_enabled");
        let nonblocking_defrag = matches!(defrag.as_deref(), Some("defer" | "never"));
        let expect_anon_hg =
            nonblocking_defrag && matches!(anon_enabled.as_deref(), Some("always" | "madvise"));
        let expect_shared_hg = nonblocking_defrag && shmem_enabled.as_deref() != Some("deny");

        let bytes = 2 << 20;
        let anon = Arena::new(bytes).unwrap();
        let (ptr, len) = anon.mapping();
        let addr = ptr as usize;
        if let Some(vmas) = smaps_vmas(addr, len) {
            assert_eq!(vmas.len(), 1, "expected one contiguous VMA for Arena::new");
            let (vma_start, vma_end, ref flags) = vmas[0];
            assert!(vma_start <= addr && vma_end >= addr + len);
            let has_hg = flags.iter().any(|f| f == "hg");
            assert_eq!(
                has_hg, expect_anon_hg,
                "Arena::new hg flag mismatch (defrag={defrag:?}, enabled={anon_enabled:?}, flags={flags:?})"
            );
        }

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let filename = format!("selene-arena-thp-test-{}-{stamp}.bin", std::process::id());
        let open_temp = |dir: std::path::PathBuf| {
            let path = dir.join(&filename);
            OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
                .open(&path)
                .map(|file| (path, file))
        };
        let (path, file) = open_temp(std::path::PathBuf::from("/dev/shm"))
            .or_else(|_| open_temp(std::env::temp_dir()))
            .unwrap();
        struct Unlink(std::path::PathBuf);
        impl Drop for Unlink {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let _cleanup = Unlink(path.clone());
        use std::os::fd::AsRawFd;
        if unsafe { libc::fallocate(file.as_raw_fd(), 0, 0, bytes as libc::off_t) } != 0 {
            file.set_len(bytes as u64).unwrap();
        }
        drop(file);

        let shared = Arena::open(&path, bytes).unwrap();
        let (sptr, slen) = shared.mapping();
        let saddr = sptr as usize;
        if let Some(vmas) = smaps_vmas(saddr, slen) {
            assert_eq!(vmas.len(), 1, "expected one contiguous VMA for Arena::open");
            let (vma_start, vma_end, ref flags) = vmas[0];
            assert!(vma_start <= saddr && vma_end >= saddr + slen);
            let has_hg = flags.iter().any(|f| f == "hg");
            if !expect_shared_hg {
                assert!(
                    !has_hg,
                    "Arena::open must not set hg under synchronous or denied THP (defrag={defrag:?}, shmem_enabled={shmem_enabled:?}, flags={flags:?})"
                );
            } else {
                assert!(
                    has_hg,
                    "Arena::open should set hg under non-blocking THP (defrag={defrag:?}, shmem_enabled={shmem_enabled:?}, flags={flags:?})"
                );
            }
        }
    }
}
