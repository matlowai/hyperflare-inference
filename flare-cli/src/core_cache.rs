/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Local transfer staging and executable cache helpers for Orbit and peer rank transfers.
//!
//! Executables live in `bin/` under their SHA-256 names and run only from there. Temporary Orbit
//! core transfers stage under `<cache>/staging/orbit/cores/<directory>/<filename>` before
//! publication into `helios::core::cache::Root` (`models/` and `blobs/`), which owns persistent
//! core storage and peer serving reuse. Entries are pinned by active transfers and running groups;
//! eviction preserves managed Helios cache directories and reaps orphaned `.partial` files.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, OnceLock};

static PARTIAL_SEQUENCE: AtomicU64 = AtomicU64::new(0);
static PROCESS_NONCE: OnceLock<u64> = OnceLock::new();

fn process_nonce() -> u64 {
    *PROCESS_NONCE.get_or_init(|| {
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher, Hasher};
        use std::time::{SystemTime, UNIX_EPOCH};

        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u32(std::process::id());
        hasher.write_u128(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos(),
        );
        hasher.finish()
    })
}

fn partial_target_name(name: &str) -> Option<&str> {
    let body = name.strip_prefix('.')?.strip_suffix(".partial")?;
    if body.is_empty() {
        return None;
    }
    // New format: `.{target}.{pid}.{16-hex-nonce}.{seq}.partial`
    if let Some((prefix_seq, seq)) = body.rsplit_once('.')
        && !seq.is_empty()
        && seq.bytes().all(|b| b.is_ascii_digit())
        && let Some((prefix_nonce, nonce)) = prefix_seq.rsplit_once('.')
        && nonce.len() == 16
        && nonce.bytes().all(|b| b.is_ascii_hexdigit())
        && let Some((target, pid)) = prefix_nonce.rsplit_once('.')
        && !pid.is_empty()
        && pid.bytes().all(|b| b.is_ascii_digit())
        && component_valid(target)
    {
        return Some(target);
    }
    // Previous format: `.{target}.{pid}.{seq}.partial`
    if let Some((prefix_seq, seq)) = body.rsplit_once('.')
        && !seq.is_empty()
        && seq.bytes().all(|b| b.is_ascii_digit())
        && let Some((target, pid)) = prefix_seq.rsplit_once('.')
        && !pid.is_empty()
        && pid.bytes().all(|b| b.is_ascii_digit())
        && component_valid(target)
    {
        return Some(target);
    }
    // Legacy format: `.{target}.partial`
    component_valid(body).then_some(body)
}

fn reap_stale_binary_partials(directory: &Path, target_name: &str) {
    let current_prefix = format!(
        ".{target_name}.{}.{:016x}.",
        std::process::id(),
        process_nonce()
    );
    let target_prefix = format!(".{target_name}.");
    let Ok(entries) = fs::read_dir(directory) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.starts_with(&target_prefix) || !name.ends_with(".partial") {
            continue;
        }
        if name.starts_with(&current_prefix) {
            continue;
        }
        if partial_target_name(name) == Some(target_name)
            && fs::symlink_metadata(&path).is_ok_and(|meta| meta.file_type().is_file())
        {
            let _ = fs::remove_file(&path);
        }
    }
}

use sha2::{Digest, Sha256};

use crate::fabric::Failure;

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub use crate::cache_support::model_root;
#[cfg(test)]
pub(crate) use crate::cache_support::{
    model_root_from, requested_tensor_parallel, select_deployments,
};

/// Install the selected deployment's ready closure into the configured model cache.
///
/// Verification, payload hashing, primary rewriting, publication, and the
/// eviction-safety lease all live in `flare_helios::core::cache`.
#[cfg(test)]
pub fn install_selected(
    verified: flare_helios::core::protection::VerifiedCore,
    metadata: flare_helios::core::reader::Metadata,
    root: &Path,
    model_key: &str,
    entry: &str,
) -> Result<flare_helios::core::cache::Entry, Failure> {
    let store = flare_helios::core::cache::Root::open(root)?;
    let source = flare_helios::core::cache::CoreSource::new(metadata, verified)?;
    Ok(store.install_core(source, model_key, entry)?)
}

pub fn default_root() -> PathBuf {
    crate::environment::home_directory()
        .expect("home directory")
        .join(".cache/flare")
}

/// File locks protect rank files from concurrent writes and agent eviction.
/// Lock files live outside the removable core directory, so their inodes stay stable.
pub struct Lease(File);

impl Drop for Lease {
    fn drop(&mut self) {
        // A concurrent process launch can briefly inherit this open file description before
        // exec closes it. Release the lock when its owning rank finishes, independently of that.
        let _ = self.lock(libc::LOCK_UN);
    }
}

impl Lease {
    pub fn shared(directory: &Path) -> Result<Self, Failure> {
        let file = Self::open(directory)?;
        let lease = Self(file);
        lease.lock(libc::LOCK_SH)?;
        Ok(lease)
    }

    /// Take the write lease directly. Upgrading a shared lease can deadlock against another
    /// holder of the same directory, so writers open an exclusive lock instead.
    pub fn write(directory: &Path) -> Result<Self, Failure> {
        let lease = Self(Self::open(directory)?);
        lease.lock(libc::LOCK_EX)?;
        Ok(lease)
    }

    /// Atomically convert an exclusive lease into a shared lease on the same open file description.
    pub fn downgrade(self) -> Result<Self, Failure> {
        self.lock(libc::LOCK_SH)?;
        Ok(self)
    }

    fn open(directory: &Path) -> Result<File, Failure> {
        let locks = directory
            .parent()
            .ok_or("cache directory lacks a parent")?
            .join(".locks");
        fs::create_dir_all(&locks)?;
        let name = directory
            .file_name()
            .ok_or("cache directory lacks a name")?;
        Ok(fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(locks.join(name))?)
    }

    fn lock(&self, mode: i32) -> Result<(), Failure> {
        use std::os::fd::AsRawFd;
        if unsafe { libc::flock(self.0.as_raw_fd(), mode) } != 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok(())
    }

    fn evict(directory: &Path) -> Result<Option<Self>, Failure> {
        use std::os::fd::AsRawFd;
        let lease = Self(Self::open(directory)?);
        if unsafe { libc::flock(lease.0.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            let error = std::io::Error::last_os_error();
            if error.kind() == std::io::ErrorKind::WouldBlock {
                return Ok(None);
            }
            return Err(error.into());
        }
        Ok(Some(lease))
    }
}

/// The SHA-256 name under which an executable is cached and verified.
pub fn binary_name(bytes: &[u8]) -> String {
    binary_name_from_digest(&Sha256::digest(bytes))
}

fn binary_name_from_digest(digest: &[u8]) -> String {
    format!("flare-{}", hex(&digest[..12]))
}

pub fn kind_directory(kind: &str) -> Result<&'static str, Failure> {
    match kind {
        "binary" => Ok("bin"),
        "core" | "package" => Ok("cores"),
        _ => Err(format!("unknown cache kind {kind:?}").into()),
    }
}

/// Reuse a legacy cache tree without moving its contents when canonical storage is absent.
pub fn cores_directory(cache: &Path) -> PathBuf {
    let canonical = cache.join("cores");
    let legacy = cache.join("packages");
    if !canonical.exists() && legacy.is_dir() {
        legacy
    } else {
        canonical
    }
}

fn component_valid(part: &str) -> bool {
    !part.is_empty()
        && !part.starts_with('.')
        && !part.contains("..")
        && part
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b'+'))
}

/// A cache entry path: `bin/NAME` or `cores/DIRECTORY/FILENAME`, with no traversal.
pub fn entry(cache: &Path, directory: &str, name: &str) -> Result<PathBuf, Failure> {
    let is_core = matches!(directory, "cores" | "packages");
    let components: Vec<_> = name.split('/').collect();
    // Core companions may nest canonical paths; binaries stay a single validated component.
    if (is_core && components.len() < 2)
        || (!is_core && components.len() != 1)
        || !components.iter().all(|part| component_valid(part))
    {
        return Err(format!("invalid cache entry name {name:?}").into());
    }
    let directory = if is_core {
        cores_directory(cache)
    } else {
        cache.join(directory)
    };
    Ok(directory.join(name))
}

/// The unit eviction removes: a core directory, or an executable file.
pub fn unit(cache: &Path, path: &Path) -> PathBuf {
    for cores in [cache.join("cores"), cache.join("packages")] {
        if let Ok(stripped) = path.strip_prefix(&cores) {
            let components: Vec<_> = stripped.components().collect();
            if components.len() >= 2 {
                return cores.join(components[0]);
            }
        }
    }
    path.to_owned()
}

/// Pinned units with their pin counts.
pub type Pins = Arc<Mutex<HashMap<PathBuf, usize>>>;

/// One holder's pins, released when dropped.
pub struct Pinned {
    pins: Pins,
    paths: Vec<PathBuf>,
}

impl Pinned {
    pub fn new(pins: &Pins) -> Self {
        Self {
            pins: pins.clone(),
            paths: Vec::new(),
        }
    }

    pub fn pin(&mut self, unit: PathBuf) {
        *self.pins.lock().unwrap().entry(unit.clone()).or_default() += 1;
        self.paths.push(unit);
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        let mut pins = self.pins.lock().unwrap();
        for path in &self.paths {
            if let Some(count) = pins.get_mut(path) {
                *count -= 1;
                if *count == 0 {
                    pins.remove(path);
                }
            }
        }
    }
}

/// Remove a kind directory's units that nothing pins, leaving transfers in progress.
pub fn evict(directory: &Path, pins: &Pins) -> Result<Vec<PathBuf>, Failure> {
    let pins = pins.lock().unwrap();
    let mut removed = Vec::new();
    for entry in fs::read_dir(directory)? {
        let path = entry?.path();
        let name = path.file_name().and_then(|name| name.to_str());
        let hidden = name.is_none_or(|name| name.starts_with('.'));
        let managed = name
            .is_some_and(|name| flare_helios::core::cache::ROOT_DIRECTORIES.contains(&name));
        if hidden {
            if let Some(target) = name.and_then(partial_target_name) {
                let target_path = directory.join(target);
                if !pins.contains_key(&target_path)
                    && fs::symlink_metadata(&path).is_ok_and(|meta| meta.file_type().is_file())
                    && let Some(_lease) = Lease::evict(&target_path)?
                {
                    fs::remove_file(&path)?;
                    removed.push(path);
                }
            }
            continue;
        }
        if !managed && !pins.contains_key(&path) {
            let Some(_lease) = Lease::evict(&path)? else {
                continue;
            };
            if path.is_dir() {
                fs::remove_dir_all(&path)?;
            } else {
                fs::remove_file(&path)?;
            }
            removed.push(path);
        }
    }
    Ok(removed)
}

/// The entry's path when the cache holds it at `size` bytes.
pub fn have(cache: &Path, kind: &str, name: &str, size: u64) -> Result<Option<PathBuf>, Failure> {
    let kind = if kind == "package" { "core" } else { kind };
    let path = entry(cache, kind_directory(kind)?, name)?;
    if kind == "core" && !path.exists() {
        if let Some(blob) = blob_name(name) {
            let stored = cache.join("blobs").join(blob);
            if fs::symlink_metadata(&stored).is_ok_and(|m| m.is_file() && m.len() == size) {
                fs::create_dir_all(path.parent().unwrap())?;
                match fs::hard_link(stored, &path) {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                    Err(e) => return Err(e.into()),
                }
            }
        }
    }
    Ok(fs::symlink_metadata(&path)
        .is_ok_and(|m| m.is_file() && m.len() == size)
        .then_some(path))
}

/// True when `name` is a content-addressed (digest-named) core payload whose partial transfers
/// require a protocol-7 agent advertising `Hello.sparse_transfer`.
pub(crate) fn is_content_addressed_name(name: &str) -> bool {
    blob_name(name).is_some()
}

/// True when the ranges cover every byte in `0..size`, including adjacent full-coverage ranges.
pub(crate) fn is_whole_file(size: u64, ranges: &[(u64, u64)]) -> bool {
    let mut end = 0;
    for &(offset, count) in ranges {
        if offset != end {
            return false;
        }
        let Some(next) = offset.checked_add(count) else { return false };
        end = next;
    }
    end == size
}

fn blob_name(name: &str) -> Option<&str> {
    let file = name.rsplit('/').next()?;
    let hash = file.strip_suffix(".safetensors")?;
    (hash.len() == 64
        && hash
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)))
    .then_some(file)
}

/// Validate byte ranges: increasing, disjoint, non-empty, within `size`.
pub fn validate_ranges(size: u64, ranges: &[(u64, u64)]) -> Result<(), Failure> {
    let mut end = 0;
    for &(offset, nbytes) in ranges {
        if offset < end || nbytes == 0 || offset.checked_add(nbytes).is_none_or(|e| e > size) {
            return Err("ranges must increase, stay disjoint and fit the file".into());
        }
        end = offset + nbytes;
    }
    Ok(())
}

pub fn ranges_from_json(
    size: u64,
    listed: Option<&serde_json::Value>,
) -> Result<Vec<(u64, u64)>, Failure> {
    let Some(listed) = listed.filter(|r| !r.is_null()) else {
        return Ok(vec![(0, size)]);
    };
    let mut ranges = Vec::new();
    for range in listed.as_array().ok_or("ranges must be a list")? {
        let (Some(offset), Some(nbytes)) = (range[0].as_u64(), range[1].as_u64()) else {
            return Err("each range is [offset, bytes]".into());
        };
        ranges.push((offset, nbytes));
    }
    validate_ranges(size, &ranges)?;
    Ok(ranges)
}

/// Total bytes the ranges cover.
pub fn range_bytes(ranges: &[(u64, u64)]) -> u64 {
    ranges.iter().map(|&(_, n)| n).sum()
}

/// Store `ranges` of an entry of `size` bytes, read in order from `source`, as `kind`/`name`.
/// Bytes outside the ranges stay holes. An executable must hash to its name. Callers storing
/// `"binary"` entries must hold [`Lease::write`] on the target unit because publication reaps
/// stale other-process `.partial` files for that target.
pub fn store(
    cache: &Path,
    kind: &str,
    name: &str,
    size: u64,
    ranges: &[(u64, u64)],
    source: &mut dyn Read,
) -> Result<PathBuf, Failure> {
    store_entry(cache, kind, name, size, ranges, false, |partial| {
        store_partial(partial, kind, name, size, ranges, false, source)
    })
}

/// Store `ranges` of a core file. When `allow_sparse` is `true` (packed primary or sliced
/// multi-tensor external container) and `ranges` is partial, skip whole-file content-blob digest
/// enforcement and do not link the sparse file into `blobs/`; whole transfers and non-sparse
/// companion blobs still enforce whole-transfer and SHA-256 digest validation.
pub fn store_core(
    cache: &Path,
    name: &str,
    size: u64,
    ranges: &[(u64, u64)],
    allow_sparse: bool,
    source: &mut dyn Read,
) -> Result<PathBuf, Failure> {
    store_entry(cache, "core", name, size, ranges, allow_sparse, |partial| {
        store_partial(partial, "core", name, size, ranges, allow_sparse, source)
    })
}

/// Divide the requested bytes evenly without filling sparse holes or overlapping writes.
fn split_ranges(ranges: &[(u64, u64)], streams: usize) -> Vec<Vec<(u64, u64)>> {
    let total = range_bytes(ranges);
    let width = total.div_ceil(streams as u64).max(1);
    let mut parts = Vec::new();
    let mut part = Vec::new();
    let mut remaining = width;
    for &(mut offset, mut count) in ranges {
        while count > 0 {
            let take = count.min(remaining);
            part.push((offset, take));
            offset += take;
            count -= take;
            remaining -= take;
            if remaining == 0 {
                parts.push(std::mem::take(&mut part));
                remaining = width;
            }
        }
    }
    if !part.is_empty() {
        parts.push(part);
    }
    parts
}

/// Write disjoint `ranges` of a file of `size` bytes directly to `output_path` across
/// `streams` concurrent workers, syncing and releasing page cache on completion.
///
/// Each worker buffers at most 1 MiB and all workers drain before returning on error. When
/// `expected_file_blob` is `Some("<64-hex>.safetensors")`, hashes the complete assembled file
/// against the digest and seals it read-only (`0o444`) before returning.
pub(crate) fn write_ranges_parallel<R: Read>(
    output_path: &Path,
    name: &str,
    size: u64,
    ranges: &[(u64, u64)],
    expected_file_blob: Option<&str>,
    streams: usize,
    source: impl Fn(usize, &[(u64, u64)]) -> Result<R, Failure> + Sync,
) -> Result<(), Failure> {
    use std::os::unix::fs::FileExt;
    use std::sync::atomic::{AtomicBool, Ordering};

    if !(1..=64).contains(&streams) {
        return Err("transfer streams must be in 1..=64".into());
    }
    validate_ranges(size, ranges)?;
    let output = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(output_path)?;
    output.set_len(size)?;
    let parts = split_ranges(ranges, streams);
    let failed = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let workers = parts
            .iter()
            .enumerate()
            .map(|(index, part)| {
                let source = &source;
                let output = &output;
                let failed = &failed;
                scope.spawn(move || {
                    let result = (|| -> Result<(), Failure> {
                        let mut reader = source(index, part)?;
                        let mut buffer = vec![0; 1 << 20];
                        for &(mut offset, mut count) in part {
                            while count > 0 {
                                if failed.load(Ordering::Relaxed) {
                                    return Ok(()); // Another worker's error prevents publication.
                                }
                                let take = count.min(buffer.len() as u64) as usize;
                                reader.read_exact(&mut buffer[..take])?;
                                output.write_all_at(&buffer[..take], offset)?;
                                offset += take as u64;
                                count -= take as u64;
                            }
                        }
                        Ok(())
                    })();
                    if result.is_err() {
                        failed.store(true, Ordering::Relaxed);
                    }
                    result
                })
            })
            .collect::<Vec<_>>();
        let mut result = Ok(());
        for worker in workers {
            let joined = worker
                .join()
                .unwrap_or_else(|_| Err("transfer worker panicked".into()));
            if joined.is_err() {
                failed.store(true, Ordering::Relaxed);
                result = joined;
            }
        }
        result
    })?;
    output.sync_all()?;
    if let Some(blob) = expected_file_blob {
        // Parallel writes cannot update one ordered digest. Hash the assembled file before
        // it can enter the shared immutable blob store, including on a cache collision.
        let mut digest = Sha256::new();
        std::io::copy(&mut &output, &mut digest)?;
        if format!("{}.safetensors", hex(&digest.finalize())) != blob {
            flare_helios::release_page_cache(&output);
            return Err(format!("{name}: payload digest mismatch").into());
        }
        output.set_permissions(fs::Permissions::from_mode(0o444))?;
    }
    flare_helios::release_page_cache(&output);
    Ok(())
}

/// Fetch disjoint ranges on independent connections, then publish the cache entry.
/// Each worker holds at most 1 MiB of file data; all workers drain before cleanup or publication.
/// Parallel variant of [`store_core`] that distinguishes sparse containers (`allow_sparse = true`)
/// from whole content-addressed companion blobs.
pub fn store_core_parallel<R: Read>(
    cache: &Path,
    name: &str,
    size: u64,
    ranges: &[(u64, u64)],
    allow_sparse: bool,
    streams: usize,
    source: impl Fn(usize, &[(u64, u64)]) -> Result<R, Failure> + Sync,
) -> Result<PathBuf, Failure> {
    if !(1..=64).contains(&streams) {
        return Err("transfer streams must be in 1..=64".into());
    }
    let content_blob = (!allow_sparse || is_whole_file(size, ranges))
        .then(|| blob_name(name))
        .flatten();
    store_entry(cache, "core", name, size, ranges, allow_sparse, |partial| {
        write_ranges_parallel(partial, name, size, ranges, content_blob, streams, source)
    })
}

fn unique_partial_path(path: &Path) -> PathBuf {
    let seq = PARTIAL_SEQUENCE.fetch_add(1, AtomicOrdering::Relaxed);
    path.with_file_name(format!(
        ".{}.{}.{:016x}.{seq}.partial",
        path.file_name().unwrap().to_string_lossy(),
        std::process::id(),
        process_nonce()
    ))
}

fn store_entry(
    cache: &Path,
    kind: &str,
    name: &str,
    size: u64,
    ranges: &[(u64, u64)],
    allow_sparse: bool,
    write: impl FnOnce(&Path) -> Result<(), Failure>,
) -> Result<PathBuf, Failure> {
    let kind = if kind == "package" { "core" } else { kind };
    let path = entry(cache, kind_directory(kind)?, name)?;
    validate_ranges(size, ranges)?;
    let mut content_blob = (kind == "core").then(|| blob_name(name)).flatten();
    if content_blob.is_some() && !is_whole_file(size, ranges) {
        if !allow_sparse {
            return Err("content-addressed payloads must be transferred whole".into());
        }
        content_blob = None;
    }
    if kind == "binary" && ranges != [(0, size)] {
        return Err("only cores arrive as byte ranges".into());
    }
    fs::create_dir_all(path.parent().unwrap())?;
    let partial = unique_partial_path(&path);
    let publish = (|| -> Result<(), Failure> {
        write(&partial)?;
        if let Some(blob) = content_blob {
            let directory = cache.join("blobs");
            fs::create_dir_all(&directory)?;
            let stored = directory.join(blob);
            match fs::hard_link(&partial, &stored) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    use std::os::unix::fs::OpenOptionsExt;
                    let mut source = fs::OpenOptions::new()
                        .read(true)
                        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                        .open(&stored)?;
                    let metadata = source.metadata()?;
                    if !metadata.is_file() || metadata.len() != size {
                        return Err("invalid cached payload blob".into());
                    }
                    let mut digest = Sha256::new();
                    let copied = std::io::copy(&mut source, &mut digest);
                    flare_helios::release_page_cache(&source);
                    copied?;
                    if format!("{}.safetensors", hex(&digest.finalize())) != blob {
                        return Err("cached payload digest mismatch".into());
                    }
                }
                Err(e) => return Err(e.into()),
            }
            fs::remove_file(&partial)?;
            fs::hard_link(stored, &partial)?;
        }
        fs::rename(&partial, &path)?;
        // POSIX `rename` is a no-op when both paths hardlink the same inode (for example when
        // concurrent writers publish the same deduplicated blob). Remove any leftover temp link.
        if partial != path && fs::symlink_metadata(&partial).is_ok() {
            let _ = fs::remove_file(&partial);
        }
        if kind == "binary"
            && let (Some(parent), Some(target_name)) =
                (path.parent(), path.file_name().and_then(|n| n.to_str()))
        {
            reap_stale_binary_partials(parent, target_name);
        }
        Ok(())
    })();
    if publish.is_err() {
        let _ = fs::remove_file(&partial);
    }
    publish.map(|()| path)
}

fn store_partial(
    partial: &Path,
    kind: &str,
    name: &str,
    size: u64,
    ranges: &[(u64, u64)],
    allow_sparse: bool,
    source: &mut dyn Read,
) -> Result<(), Failure> {
    let content_blob = (matches!(kind, "core" | "package")
        && (!allow_sparse || is_whole_file(size, ranges)))
    .then(|| blob_name(name))
    .flatten();
    let mut output = File::create(partial)?;
    output.set_len(size)?;
    let mut digest = Sha256::new();
    let mut block = vec![0u8; 16 << 20];
    for &(offset, nbytes) in ranges {
        output.seek(SeekFrom::Start(offset))?;
        let mut remaining = nbytes;
        while remaining > 0 {
            let want = remaining.min(block.len() as u64) as usize;
            let count = source.read(&mut block[..want])?;
            if count == 0 {
                return Err(format!("{name}: transfer ended {remaining} bytes early").into());
            }
            if kind == "binary" || content_blob.is_some() {
                digest.update(&block[..count]);
            }
            output.write_all(&block[..count])?;
            remaining -= count as u64;
        }
    }
    output.sync_all()?;
    if kind == "binary" {
        let found = binary_name_from_digest(&digest.finalize());
        if found != name {
            return Err(format!("{name}: received bytes hash to {found}").into());
        }
        fs::set_permissions(partial, fs::Permissions::from_mode(0o700))?;
    } else if let Some(blob) = content_blob {
        let found = format!("{}.safetensors", hex(&digest.finalize()));
        if found != blob {
            return Err(format!("{name}: payload digest mismatch").into());
        }
        fs::set_permissions(partial, fs::Permissions::from_mode(0o444))?;
    }
    flare_helios::release_page_cache(&output);
    Ok(())
}

/// Read `ranges` of `file` in order, as a transfer sends them.
pub struct RangeReader<'a> {
    file: &'a File,
    ranges: std::slice::Iter<'a, (u64, u64)>,
    position: u64,
    remaining: u64,
}

impl<'a> RangeReader<'a> {
    pub fn new(file: &'a File, ranges: &'a [(u64, u64)]) -> Self {
        Self {
            file,
            ranges: ranges.iter(),
            position: 0,
            remaining: 0,
        }
    }
}

impl Read for RangeReader<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        use std::os::unix::fs::FileExt;
        while self.remaining == 0 {
            match self.ranges.next() {
                Some(&(offset, nbytes)) => {
                    self.position = offset;
                    self.remaining = nbytes;
                }
                None => return Ok(0),
            }
        }
        let want = buffer.len().min(self.remaining as usize);
        let count = self.file.read_at(&mut buffer[..want], self.position)?;
        if count == 0 {
            return Err(std::io::Error::other("file ended inside a requested range"));
        }
        self.position += count as u64;
        self.remaining -= count as u64;
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_native_reader_lease_prevents_agent_eviction() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = temporary.path().join("cores");
        let core = directory.join("export-rank1");
        fs::create_dir_all(&core).unwrap();
        fs::write(core.join("model.safetensors"), b"held").unwrap();
        let lease = Lease::shared(&core).unwrap();
        let pins = Pins::default();
        assert!(evict(&directory, &pins).unwrap().is_empty());
        assert!(core.is_dir());
        drop(lease);
        assert_eq!(evict(&directory, &pins).unwrap(), vec![core.clone()]);
        assert!(!core.exists());
    }

    #[test]
    fn entries_are_bounded_components() {
        let cache = Path::new("/c");
        assert!(entry(cache, "bin", "flare-00").is_ok());
        assert!(entry(cache, "cores", "export-1-rank1/model.safetensors").is_ok());
        for name in ["", "../x", "a/b", ".hidden"] {
            assert!(entry(cache, "bin", name).is_err(), "{name}");
        }
        for name in [
            "export-1/weights/layer-000.safetensors",
            "export-1/deployments/sm120-tp1/rank-0/graphs.safetensors",
        ] {
            assert!(entry(cache, "cores", name).is_ok(), "{name}");
        }
        for name in ["a", "a/../escape", "a/", "a/hidden\\name", "a/.hidden"] {
            assert!(entry(cache, "cores", name).is_err(), "{name}");
        }
        assert_eq!(
            unit(cache, Path::new("/c/cores/d/f")),
            PathBuf::from("/c/cores/d")
        );
        assert_eq!(
            unit(cache, Path::new("/c/bin/f")),
            PathBuf::from("/c/bin/f")
        );
    }

    #[test]
    fn ranges_store_sparsely_and_executables_must_hash_to_their_names() {
        use std::os::unix::fs::MetadataExt;
        let temp = tempfile::tempdir().unwrap();
        let cache = temp.path();
        let bytes: Vec<u8> = (0..(8u32 << 20)).map(|i| (i % 251) as u8).collect();
        let ranges = [(0, 4096), (5 << 20, 1 << 20)];
        validate_ranges(bytes.len() as u64, &ranges).unwrap();
        assert!(validate_ranges(100, &[(0, 50), (40, 10)]).is_err());
        assert!(validate_ranges(100, &[(0, 0)]).is_err());
        let source = temp.path().join("source");
        fs::write(&source, &bytes).unwrap();
        let file = File::open(&source).unwrap();
        let mut reader = RangeReader::new(&file, &ranges);
        let path = store(
            cache,
            "core",
            "e-8-rank1/m.safetensors",
            bytes.len() as u64,
            &ranges,
            &mut reader,
        )
        .unwrap();
        let copy = fs::read(&path).unwrap();
        assert_eq!(copy.len(), bytes.len());
        for &(offset, nbytes) in &ranges {
            let span = offset as usize..(offset + nbytes) as usize;
            assert_eq!(copy[span.clone()], bytes[span]);
        }
        assert!(copy[8192..1 << 20].iter().all(|&b| b == 0));
        assert!(fs::metadata(&path).unwrap().blocks() * 512 <= 4 << 20);
        assert_eq!(
            have(cache, "core", "e-8-rank1/m.safetensors", bytes.len() as u64).unwrap(),
            Some(path.clone())
        );
        assert_eq!(
            have(cache, "core", "e-8-rank1/m.safetensors", 1).unwrap(),
            None
        );

        let script = b"#!/bin/sh\necho hi\n";
        let name = binary_name(script);
        let stored = store(
            cache,
            "binary",
            &name,
            script.len() as u64,
            &[(0, script.len() as u64)],
            &mut &script[..],
        )
        .unwrap();
        assert_eq!(
            fs::metadata(&stored).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert!(
            store(
                cache,
                "binary",
                "flare-000000000000000000000000",
                script.len() as u64,
                &[(0, script.len() as u64)],
                &mut &script[..]
            )
            .is_err()
        );
        assert!(
            !cache
                .join("bin/.flare-000000000000000000000000.partial")
                .exists()
        );

        // Eviction removes unpinned units of a kind and keeps pinned ones.
        let pins = Pins::default();
        let mut pinned = Pinned::new(&pins);
        pinned.pin(unit(cache, &path));
        let removed = evict(&cache.join("cores"), &pins).unwrap();
        assert!(removed.is_empty() && path.exists());
        drop(pinned);
        let removed = evict(&cache.join("cores"), &pins).unwrap();
        assert_eq!(removed, vec![cache.join("cores/e-8-rank1")]);
    }

    #[test]
    fn parallel_ranges_preserve_sparse_bytes_and_small_tails() {
        use std::os::unix::fs::MetadataExt;
        use std::sync::Barrier;
        let temp = tempfile::tempdir().unwrap();
        let bytes = (0..9_000_019).map(|i| (i % 251) as u8).collect::<Vec<_>>();
        let ranges = [(7, 101), (3_000_000, 5_999_999)];
        for streams in [1, 4, 8, 16, 32, 64] {
            let ready = Barrier::new(streams);
            let path = store_core_parallel(
                temp.path(),
                &format!("rank{streams}/m.safetensors"),
                bytes.len() as u64,
                &ranges,
                false,
                streams,
                |_, part| {
                    ready.wait(); // Every requested stream must be live concurrently.
                    let data = part
                        .iter()
                        .flat_map(|&(offset, count)| {
                            bytes[offset as usize..(offset + count) as usize]
                                .iter()
                                .copied()
                        })
                        .collect::<Vec<_>>();
                    Ok(std::io::Cursor::new(data))
                },
            )
            .unwrap();
            let copied = fs::read(&path).unwrap();
            for &(offset, count) in &ranges {
                let span = offset as usize..(offset + count) as usize;
                assert_eq!(copied[span.clone()], bytes[span]);
            }
            assert!(copied[108..3_000_000].iter().all(|&b| b == 0));
        }
        // Physical sparseness is checked on a separate workload with a large
        // untouched interior hole. The original transfer above covers the full
        // parallel/range workload but tmpfs can allocate its large written span
        // at huge-page granularity, making that path an invalid st_blocks probe.
        let sparse_size = 1u64 << 30;
        let sparse_ranges = [(0u64, 4096u64), (sparse_size - 4096, 4096)];
        let sparse_path = store_core_parallel(
            temp.path(),
            "sparse/m.safetensors",
            sparse_size,
            &sparse_ranges,
            false,
            1,
            |_, part| {
                Ok(std::io::Cursor::new(vec![
                    0u8;
                    part.iter()
                        .map(|(_, n)| *n as usize)
                        .sum()
                ]))
            },
        )
        .unwrap();
        let sparse_blocks = fs::metadata(&sparse_path).unwrap().blocks() * 512;
        assert!(
            sparse_blocks < sparse_size,
            "sparse allocation {sparse_blocks} must be less than {sparse_size}"
        );
        let sparse_bytes = fs::read(&sparse_path).unwrap();
        assert_eq!(&sparse_bytes[..4096], &vec![0; 4096]);
        assert_eq!(&sparse_bytes[sparse_size as usize - 4096..], &vec![0; 4096]);
        let parts = split_ranges(&[(10, 3), (100, 2)], 8);
        assert_eq!(
            parts,
            vec![
                vec![(10, 1)],
                vec![(11, 1)],
                vec![(12, 1)],
                vec![(100, 1)],
                vec![(101, 1)]
            ]
        );
        assert!(split_ranges(&[], 8).is_empty());
        for streams in [0, 65] {
            assert!(
                store_core_parallel(
                    temp.path(),
                    "bad/m.safetensors",
                    1,
                    &[(0, 1)],
                    false,
                    streams,
                    |_, _| Ok(std::io::empty())
                )
                .is_err()
            );
        }
    }

    #[test]
    fn parallel_failure_drains_readers_and_removes_partial_files() {
        use std::sync::{
            Barrier,
            atomic::{AtomicUsize, Ordering},
        };
        struct Reader<'a> {
            active: &'a AtomicUsize,
            fail: bool,
        }
        impl Read for Reader<'_> {
            fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
                if self.fail {
                    return Err(std::io::Error::other("injected stream failure"));
                }
                out.fill(1);
                Ok(out.len())
            }
        }
        impl Drop for Reader<'_> {
            fn drop(&mut self) {
                self.active.fetch_sub(1, Ordering::SeqCst);
            }
        }
        let temp = tempfile::tempdir().unwrap();
        let active = AtomicUsize::new(0);
        let ready = Barrier::new(8);
        let error = store_core_parallel(
            temp.path(),
            "rank/m.safetensors",
            8 << 20,
            &[(0, 8 << 20)],
            false,
            8,
            |index, _| {
                active.fetch_add(1, Ordering::SeqCst);
                ready.wait();
                Ok(Reader {
                    active: &active,
                    fail: index == 3,
                })
            },
        )
        .unwrap_err();
        assert!(error.to_string().contains("injected stream failure"));
        assert_eq!(active.load(Ordering::SeqCst), 0);
        assert!(!temp.path().join("cores/rank/m.safetensors").exists());
        assert!(
            !temp
                .path()
                .join("cores/rank/.m.safetensors.partial")
                .exists()
        );
    }

    #[test]
    fn parallel_blobs_verify_the_assembled_bytes_before_publication() {
        let temp = tempfile::tempdir().unwrap();
        let bytes = b"a payload split over eight streams with a tail";
        let blob = format!("{}.safetensors", super::hex(&Sha256::digest(bytes)));
        let name = format!("rank/{blob}");
        let size = bytes.len() as u64;
        for corrupt in [true, false] {
            let result = store_core_parallel(
                temp.path(),
                &name,
                size,
                &[(0, size)],
                false,
                8,
                |index, part| {
                    let mut data = part
                        .iter()
                        .flat_map(|&(offset, count)| {
                            bytes[offset as usize..(offset + count) as usize]
                                .iter()
                                .copied()
                        })
                        .collect::<Vec<_>>();
                    if corrupt && index == 3 {
                        data[0] ^= 1;
                    }
                    Ok(std::io::Cursor::new(data))
                },
            );
            if corrupt {
                assert!(
                    result
                        .unwrap_err()
                        .to_string()
                        .contains("payload digest mismatch")
                );
                assert!(!temp.path().join("blobs").join(&blob).exists());
                assert!(!temp.path().join("cores").join(&name).exists());
            } else {
                let path = result.unwrap();
                assert_eq!(fs::read(&path).unwrap(), bytes);
                assert_eq!(fs::metadata(path).unwrap().permissions().mode() & 0o222, 0);
            }
        }
        assert!(
            store_core_parallel(temp.path(), &name, size, &[(0, 2)], false, 8, |_, _| Ok(
                std::io::empty()
            ))
            .is_err()
        );
        // Legacy "package" alias through `store()` must also enforce blob digest validation.
        let pkg_temp = tempfile::tempdir().unwrap();
        let mut corrupt = bytes.to_vec();
        corrupt[0] ^= 1;
        let pkg_err = store(
            pkg_temp.path(),
            "package",
            &name,
            size,
            &[(0, size)],
            &mut std::io::Cursor::new(corrupt),
        )
        .unwrap_err();
        assert!(
            pkg_err.to_string().contains("payload digest mismatch"),
            "expected digest mismatch for corrupt package blob, got: {pkg_err}"
        );
        assert!(!pkg_temp.path().join("blobs").join(&blob).exists());
    }

    #[test]
    fn digest_named_ranges_distinguish_full_coverage_from_sparse_transfer() {
        use std::os::unix::fs::MetadataExt;

        let bytes = b"0123456789abcdef";
        let size = bytes.len() as u64;
        let blob = format!("{}.safetensors", super::hex(&Sha256::digest(bytes)));
        let name = format!("rank/{blob}");
        let full = [(0, size / 2), (size / 2, size - size / 2)];

        // Adjacent ranges covering 0..size are whole transfers on both storage paths, even when
        // the caller also permits sparse containers.
        for parallel in [false, true] {
            let temp = tempfile::tempdir().unwrap();
            let path = if parallel {
                store_core_parallel(temp.path(), &name, size, &full, true, 2, |_, part| {
                    let data = part
                        .iter()
                        .flat_map(|&(offset, count)| {
                            bytes[offset as usize..(offset + count) as usize]
                                .iter()
                                .copied()
                        })
                        .collect::<Vec<_>>();
                    Ok(std::io::Cursor::new(data))
                })
                .unwrap()
            } else {
                store_core(temp.path(), &name, size, &full, true, &mut &bytes[..]).unwrap()
            };
            let stored_blob = temp.path().join("blobs").join(&blob);
            assert_eq!(fs::read(&path).unwrap(), bytes);
            assert!(stored_blob.is_file());
            assert_eq!(
                fs::metadata(&path).unwrap().ino(),
                fs::metadata(stored_blob).unwrap().ino()
            );
        }

        // Full coverage still authenticates the assembled bytes rather than bypassing the digest.
        let corrupt_temp = tempfile::tempdir().unwrap();
        let mut corrupt = bytes.to_vec();
        corrupt[0] ^= 1;
        let err = store_core(
            corrupt_temp.path(),
            &name,
            size,
            &full,
            true,
            &mut &corrupt[..],
        )
        .unwrap_err();
        assert!(err.to_string().contains("payload digest mismatch"));
        assert!(!corrupt_temp.path().join("blobs").join(&blob).exists());

        // A genuine hole remains sparse only when explicitly supported; otherwise it is rejected
        // before a content-addressed partial file can be published.
        let sparse_temp = tempfile::tempdir().unwrap();
        let sparse_path = store_core(
            sparse_temp.path(),
            &name,
            size,
            &[(0, 4)],
            true,
            &mut &bytes[..4],
        )
        .unwrap();
        assert_eq!(&fs::read(&sparse_path).unwrap()[..4], &bytes[..4]);
        assert!(fs::read(&sparse_path).unwrap()[4..].iter().all(|&b| b == 0));
        assert!(!sparse_temp.path().join("blobs").join(&blob).exists());

        let unsupported_temp = tempfile::tempdir().unwrap();
        let err = store_core(
            unsupported_temp.path(),
            &name,
            size,
            &[(0, 4)],
            false,
            &mut &bytes[..4],
        )
        .unwrap_err();
        assert!(err.to_string().contains("must be transferred whole"));
        assert!(!unsupported_temp.path().join("cores").join(&name).exists());
    }

    #[test]
    fn snapshots_share_verified_blobs_and_eviction_preserves_them() {
        use std::os::unix::fs::MetadataExt;
        let temp = tempfile::tempdir().unwrap();
        let cache = temp.path();
        let bytes = b"immutable model payload";
        let blob = format!("{}.safetensors", super::hex(&Sha256::digest(bytes)));
        let first_name = format!("first/{blob}");
        let second_name = format!("second/{blob}");
        let size = bytes.len() as u64;
        let first = store(
            cache,
            "core",
            &first_name,
            size,
            &[(0, size)],
            &mut &bytes[..],
        )
        .unwrap();
        let second = have(cache, "core", &second_name, size).unwrap().unwrap();
        assert_eq!(
            fs::metadata(&first).unwrap().ino(),
            fs::metadata(&second).unwrap().ino()
        );
        assert_eq!(fs::metadata(&first).unwrap().mode() & 0o222, 0);
        evict(&cache.join("cores"), &Pins::default()).unwrap();
        assert!(!first.exists() && !second.exists());
        assert!(cache.join("blobs").join(&blob).exists());
        assert!(have(cache, "core", &first_name, size).unwrap().is_some());
        assert!(
            store(
                cache,
                "core",
                &second_name,
                size,
                &[(0, 4)],
                &mut &bytes[..4]
            )
            .is_err()
        );
        let bad = vec![b'x'; bytes.len()];
        assert!(
            store(
                cache,
                "core",
                &second_name,
                size,
                &[(0, size)],
                &mut &bad[..]
            )
            .is_err()
        );
        assert!(!second.exists());
    }

    #[test]
    fn installs_selected_deployment_payloads_into_core_cache() {
        use flare_helios::core::{
            PayloadId, cache as core_cache, export, protection, reader, schema::wire,
        };
        use flare_helios::runtime_core::Publisher;
        use ring::signature::{Ed25519KeyPair, KeyPair};

        let scratch = std::env::temp_dir().join(format!("flare-install-{}", std::process::id()));
        let _ = fs::remove_dir_all(&scratch);
        let source = scratch.join("source");
        let root = scratch.join("cache");
        fs::create_dir_all(&source).unwrap();

        let bytes = b"layer zero weights".repeat(10);
        let id = PayloadId::of(&bytes);
        let raw = scratch.join("layer-000.bin");
        fs::write(&raw, &bytes).unwrap();

        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new()).unwrap();
        let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Test".into(),
            namespace: "test".into(),
            public_key,
            development: false,
        };
        let core_id = [7u8; 32];

        let rank = wire::RankBody {
            rank: 0,
            deployment_id: "sm120-tp1".into(),
            context: Some(Default::default()),
            allocations: vec![wire::Allocation {
                name: "device-0".into(),
                nbytes: bytes.len() as u64,
                alignment: 4096,
                ..Default::default()
            }],
            graphs: vec![wire::Graph {
                name: "decode".into(),
                resource: 0,
                node_count: 1,
                edge_count: 0,
                ..Default::default()
            }],
            initializers: vec![wire::Initializer {
                allocation: "device-0".into(),
                destination_offset: 0,
                source: Some(wire::PayloadUse {
                    slice: Some(wire::PayloadSlice {
                        payload_id: id.as_bytes().to_vec(),
                        offset: 0,
                        nbytes: bytes.len() as u64,
                    }),
                    role: wire::PayloadRole::Weights as i32,
                }),
            }],
            ..Default::default()
        };
        let graph_bytes = scratch.join("graph.bin");
        fs::write(&graph_bytes, b"graph-bytes").unwrap();
        let graph_nbytes = 11u64;
        let runtime = flare_helios::runtime_core::wire::ServingContract {
            model_id: "test-model".into(),
            identity: "test-model-sm120".into(),
            max_sequence_tokens: 8,
            prefill_chunk_size: 1,
            pages: 1,
            state_rows: 1,
            page_tokens: 1,
            model_contract: Some(flare_helios::runtime_core::wire::ModelContract {
                vocabulary: 8,
                graphs: vec![flare_helios::runtime_core::wire::GraphContract {
                    graph: "decode".into(),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let deployment = wire::DeploymentBody {
            deployment_id: "sm120-tp1".into(),
            architecture: vec![12, 0],
            tensor_parallel: 1,
            contract: Some(runtime),
            ..Default::default()
        };
        let request = export::PublishRequest {
            core: wire::CoreBody {
                model_identity: "test-model".into(),
                hardware_identity: "sm120".into(),
                frontend: Some(flare_helios::runtime_core::wire::FrontendSettings::default()),
                sampling_defaults: Some(
                    flare_helios::runtime_core::wire::DefaultSamplingParameters::default(),
                ),
                publisher: Some(wire::PublisherMetadata {
                    namespace: "test".into(),
                    official_source: "https://huggingface.co/test/test-model".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            payloads: vec![],
            deployments: vec![export::PublishDeployment {
                payloads: vec![],
                body: deployment,
                ranks: vec![export::PublishRank {
                    body: rank,
                    payloads: vec![export::PublishPayload {
                        role: wire::PayloadRole::Weights,
                        relative: "weights/layer-000.safetensors".into(),
                        tensor: Some("flare.payload".into()),
                        source: flare_helios::core::container::Slice::new(
                            std::sync::Arc::new(std::fs::File::open(&raw).unwrap()),
                            0,
                            (bytes.len() as u64) as u64,
                        )
                        .unwrap()
                        .into(),
                        id,
                    }],
                    resources: vec![export::PublishResource {
                        kind: wire::ExecutableKind::Graph,
                        path: graph_bytes,
                        nbytes: (graph_nbytes) as u64,
                    }],
                }],
            }],
            core_id,
            public_key,
            accepted: "test".into(),
            no_weights: false,
        };
        let published =
            export::publish(&request, &key, export::Destination::Directory(&source)).unwrap();
        let verified = protection::verify(
            &published.manifest,
            &[publisher],
            protection::Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap();
        let metadata = reader::Metadata::open(&source).unwrap();
        let entry = install_selected(verified, metadata, &root, "test-model", "tp1").unwrap();
        assert!(entry.directory().join("model.safetensors").is_file());
        assert!(
            entry
                .directory()
                .join("weights/layer-000.safetensors")
                .is_file()
        );
        assert!(entry.payload("weights/layer-000.safetensors").is_ok());

        let store = core_cache::Root::open(&root).unwrap();
        let resolved = store.resolve("test-model").unwrap().unwrap();
        assert_eq!(resolved.id(), "tp1");
        assert_eq!(
            resolved
                .payload("weights/layer-000.safetensors")
                .unwrap()
                .len(),
            bytes.len() as u64
        );
        let object = store.payload(id).unwrap().unwrap();
        assert_eq!(
            object.path(),
            store.path().join("blobs").join(id.file_name())
        );
        drop(resolved);
        let _ = fs::remove_dir_all(&scratch);
    }

    #[test]
    fn packed_import_installs_semantic_companions_and_ignores_stray_frontend_tensors() {
        use flare_helios::core::{
            PayloadId, container, conversion, export, protection, reader, schema::wire,
        };
        use flare_helios::runtime_core::Publisher;
        use ring::signature::{Ed25519KeyPair, KeyPair};

        let scratch = std::env::temp_dir().join(format!("flare-packed-{}", std::process::id()));
        let _ = fs::remove_dir_all(&scratch);
        let source = scratch.join("source");
        let root = scratch.join("cache");
        fs::create_dir_all(&source).unwrap();
        let bytes = b"packed layer weights".repeat(9);
        let id = PayloadId::of(&bytes);
        let raw = scratch.join("layer.bin");
        fs::write(&raw, &bytes).unwrap();
        let graph = scratch.join("graph.bin");
        fs::write(&graph, b"graph-bytes").unwrap();

        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new()).unwrap();
        let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Test".into(),
            namespace: "test".into(),
            public_key,
            development: false,
        };
        let runtime = flare_helios::runtime_core::wire::ServingContract {
            model_id: "packed".into(),
            identity: "packed-sm120".into(),
            max_sequence_tokens: 8,
            prefill_chunk_size: 1,
            pages: 1,
            state_rows: 1,
            page_tokens: 1,
            model_contract: Some(flare_helios::runtime_core::wire::ModelContract {
                vocabulary: 8,
                graphs: vec![flare_helios::runtime_core::wire::GraphContract {
                    graph: "decode".into(),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let rank = wire::RankBody {
            rank: 0,
            deployment_id: "sm120-tp1".into(),
            context: Some(Default::default()),
            allocations: vec![wire::Allocation {
                name: "device-0".into(),
                nbytes: bytes.len() as u64,
                alignment: 4096,
                ..Default::default()
            }],
            initializers: vec![wire::Initializer {
                allocation: "device-0".into(),
                destination_offset: 0,
                source: Some(wire::PayloadUse {
                    slice: Some(wire::PayloadSlice {
                        payload_id: id.as_bytes().to_vec(),
                        offset: 0,
                        nbytes: bytes.len() as u64,
                    }),
                    role: wire::PayloadRole::Weights as i32,
                }),
            }],
            graphs: vec![wire::Graph {
                name: "decode".into(),
                resource: 0,
                node_count: 1,
                ..Default::default()
            }],
            ..Default::default()
        };
        let deployment = wire::DeploymentBody {
            deployment_id: "sm120-tp1".into(),
            architecture: vec![12, 0],
            tensor_parallel: 1,
            contract: Some(runtime),
            ..Default::default()
        };
        let request = export::PublishRequest {
            core: wire::CoreBody {
                model_identity: "packed".into(),
                hardware_identity: "sm120".into(),
                frontend: Some(flare_helios::runtime_core::wire::FrontendSettings::default()),
                sampling_defaults: Some(
                    flare_helios::runtime_core::wire::DefaultSamplingParameters::default(),
                ),
                publisher: Some(wire::PublisherMetadata {
                    namespace: "test".into(),
                    official_source: "https://huggingface.co/test/packed".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            payloads: vec![],
            deployments: vec![export::PublishDeployment {
                payloads: vec![],
                body: deployment,
                ranks: vec![export::PublishRank {
                    body: rank,
                    payloads: vec![export::PublishPayload {
                        role: wire::PayloadRole::Weights,
                        relative: "weights/layer-000.safetensors".into(),
                        tensor: Some(container::COMPANION_TENSOR.into()),
                        source: flare_helios::core::container::Slice::new(
                            std::sync::Arc::new(std::fs::File::open(&raw).unwrap()),
                            0,
                            (bytes.len() as u64) as u64,
                        )
                        .unwrap()
                        .into(),
                        id,
                    }],
                    resources: vec![export::PublishResource {
                        kind: wire::ExecutableKind::Graph,
                        path: graph,
                        nbytes: (11) as u64,
                    }],
                }],
            }],
            core_id: [9u8; 32],
            public_key,
            accepted: "test".into(),
            no_weights: false,
        };
        let published =
            export::publish(&request, &key, export::Destination::Directory(&source)).unwrap();

        // An unrelated tensor in the untrusted primary header grants nothing.
        let primary_path = source.join("model.safetensors");
        let primary = container::Container::open(&primary_path).unwrap();
        let mut output = Vec::new();
        let mut writer = container::Writer::new(&mut output, container::PAYLOAD_FORMAT).unwrap();
        for name in primary.tensor_names() {
            if name.starts_with("align.") {
                continue;
            }
            let slice = primary.tensor(name).unwrap();
            writer
                .add(name, slice.len(), container::Source::Slice(slice))
                .unwrap();
        }
        writer
            .add(
                "frontend.fake",
                8,
                container::Source::Bytes(b"not-real".to_vec()),
            )
            .unwrap();
        writer.finish().unwrap();
        drop(primary);
        fs::write(&primary_path, &output).unwrap();

        let packed = scratch.join("packed.safetensors");
        conversion::pack(&source, &packed).unwrap();
        let metadata = reader::Metadata::open(&packed).unwrap();
        let verified = protection::verify(
            &metadata.envelope,
            &[publisher],
            protection::Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap();
        assert!(verified.matches_envelope(&metadata.envelope));
        assert_eq!(published.payloads.len(), 2);

        let entry = install_selected(verified, metadata, &root, "packed", "tp1").unwrap();
        assert!(
            entry
                .directory()
                .join("weights/layer-000.safetensors")
                .is_file()
        );
        let installed =
            container::Container::open(&entry.directory().join("model.safetensors")).unwrap();
        assert!(installed.tensor_names().all(|name| name != "frontend.fake"));
        assert!(
            entry
                .payload("weights/layer-000.safetensors")
                .unwrap()
                .len()
                == bytes.len() as u64
        );
        let _ = fs::remove_dir_all(&scratch);
    }

    #[test]
    fn model_keys_are_injective_and_keep_distinct_repositories_apart() {
        use flare_helios::core::cache::model_key;
        assert_eq!(model_key("org/model").unwrap(), "org_2Fmodel");
        assert_ne!(model_key("a/b").unwrap(), model_key("a--b").unwrap());
        assert_ne!(model_key("a%2Fb").unwrap(), model_key("a/b").unwrap());
        assert!(model_key("").is_err());
    }

    #[test]
    fn tensor_parallel_requests_default_deduplicate_and_reject_zero() {
        assert_eq!(requested_tensor_parallel(&[], 2).unwrap(), vec![2]);
        assert_eq!(requested_tensor_parallel(&[], 0).unwrap(), Vec::<u32>::new());
        assert_eq!(
            requested_tensor_parallel(&[2, 1, 2], 8).unwrap(),
            vec![1, 2]
        );
        assert!(requested_tensor_parallel(&[0], 1).is_err());
    }

    #[test]
    fn model_root_prefers_explicit_then_configured_then_default() {
        let home = std::env::temp_dir().join(format!("flare-model-root-{}", std::process::id()));
        let _ = fs::remove_dir_all(&home);
        fs::create_dir_all(home.join(".config/flare")).unwrap();
        let config = home.join(".config/flare/config.toml");
        fs::write(
            &config,
            "[server]\n# core_cache = \"/commented\"\n[paths] # paths section\nhub_cache = '~/.cache/hf'\ncore_cache = \"/data/flare-blobs #1\"   # trailing comment\n",
        )
        .unwrap();

        assert_eq!(
            model_root_from(&home, Some(&config), None).unwrap(),
            PathBuf::from("/data/flare-blobs #1")
        );
        assert_eq!(
            model_root_from(&home, Some(&config), Some(Path::new("~/custom cache"))).unwrap(),
            home.join("custom cache")
        );
        assert_eq!(
            model_root_from(&home, None, None).unwrap(),
            home.join(".cache/flare/cores")
        );

        fs::write(&config, "[paths]\ncore_cache = \"\"\n").unwrap();
        assert_eq!(
            model_root_from(&home, Some(&config), None).unwrap(),
            home.join(".cache/flare/cores")
        );
        fs::write(&config, "[server]\nmodel = \"x\"\n").unwrap();
        fs::write(&config, "[paths]\ncore_cache = \"~/cached\"\n").unwrap();
        assert_eq!(
            model_root_from(&home, Some(&config), None).unwrap(),
            home.join("cached")
        );
        fs::write(&config, "[paths]\ncore_cache = 5\n").unwrap();
        assert!(model_root_from(&home, Some(&config), None).is_err());
        assert!(model_root_from(&home, Some(&config), Some(Path::new("/override"))).is_ok());
        let _ = fs::remove_dir_all(&home);
    }
}

#[cfg(test)]
mod entry_path_tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn nested_cores_validate_and_evict_at_the_core_directory() {
        let cache = Path::new("/cache");
        let nested = entry(
            cache,
            "cores",
            "export-1/deployments/sm120-tp1/rank-0/graphs.safetensors",
        )
        .unwrap();
        assert_eq!(
            unit(cache, &nested),
            Path::new("/cache/cores/export-1").to_path_buf()
        );
        assert!(entry(cache, "cores", "export-1/model.safetensors").is_ok());
        assert!(entry(cache, "cores", "export-1/gb10-tp1+tp2-202612091708").is_ok());
        assert!(entry(cache, "cores", "underlying-payload/..").is_err());
        assert!(entry(cache, "cores", "../escape/file").is_err());
        assert!(entry(cache, "bin", "nested/tool").is_err());
        assert!(entry(cache, "bin", "tool").is_ok());
    }

    #[test]
    fn evict_never_removes_managed_helios_cache_subdirectories() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("cores");
        fs::create_dir_all(&root).unwrap();
        for managed in flare_helios::core::cache::ROOT_DIRECTORIES {
            let dir = root.join(managed);
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("sentinel"), b"keep").unwrap();
        }
        let stale = root.join("old-export-123");
        fs::create_dir_all(&stale).unwrap();
        fs::write(stale.join("model.safetensors"), b"stale").unwrap();

        let removed = evict(&root, &Pins::default()).unwrap();
        assert_eq!(removed, vec![stale.clone()]);
        assert!(!stale.exists());
        for managed in flare_helios::core::cache::ROOT_DIRECTORIES {
            assert!(
                root.join(managed).join("sentinel").is_file(),
                "managed directory {managed} must survive evict"
            );
        }
    }

    #[test]
    fn concurrent_stores_use_unique_partials_and_clean_up_on_corrupt_blob_collision() {
        let temp = tempfile::tempdir().unwrap();
        let bytes = b"concurrent unique partial payload bytes";
        let blob = format!("{}.safetensors", super::hex(&Sha256::digest(bytes)));
        let name = format!("rank/{blob}");
        let size = bytes.len() as u64;

        // Concurrent writers targeting the exact same path must not clobber each other's partial.
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(4));
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..4 {
                let cache = temp.path();
                let name = &name;
                let barrier = std::sync::Arc::clone(&barrier);
                handles.push(scope.spawn(move || {
                    barrier.wait();
                    store_core(cache, name, size, &[(0, size)], false, &mut &bytes[..]).unwrap()
                }));
            }
            for handle in handles {
                let path = handle.join().unwrap();
                assert_eq!(fs::read(path).unwrap(), bytes);
            }
        });
        let leftovers: Vec<_> = fs::read_dir(temp.path().join("cores/rank"))
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".partial"))
            .collect();
        assert!(leftovers.is_empty(), "leftover partial files: {leftovers:?}");

        // A corrupt existing blob collision must fail closed AND clean up its unique partial file.
        let corrupt_cache = tempfile::tempdir().unwrap();
        fs::create_dir_all(corrupt_cache.path().join("blobs")).unwrap();
        let mut bad = bytes.to_vec();
        bad[0] ^= 0xff;
        fs::write(corrupt_cache.path().join("blobs").join(&blob), &bad).unwrap();
        let err = store_core(
            corrupt_cache.path(),
            &name,
            size,
            &[(0, size)],
            false,
            &mut &bytes[..],
        )
        .unwrap_err();
        assert!(err.to_string().contains("cached payload digest mismatch"), "{err}");
        let leaked: Vec<_> = fs::read_dir(corrupt_cache.path().join("cores/rank"))
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".partial"))
            .collect();
        assert!(
            leaked.is_empty(),
            "corrupt blob collision must not leak partial files: {leaked:?}"
        );
    }

    #[test]
    fn bin_stale_partials_are_reaped_on_evict_and_retry_while_active_leases_survive() {
        let temp = tempfile::tempdir().unwrap();
        let bin = temp.path().join("bin");
        fs::create_dir_all(&bin).unwrap();

        // 1. Unleased stale partial from a crashed transfer must be reaped by evict().
        let stale_old = bin.join(".flare-deadbeef0001.1.0123456789abcdef.0.partial");
        fs::write(&stale_old, b"orphan").unwrap();

        // 2. Partial whose target currently holds an active write lease must survive evict().
        let busy_target = bin.join("flare-active000002");
        let busy_lease = Lease::write(&busy_target).unwrap();
        let busy_partial = bin.join(".flare-active000002.1.fedcba9876543210.0.partial");
        fs::write(&busy_partial, b"in-flight").unwrap();

        let pins: Pins = Arc::new(Mutex::new(HashMap::new()));
        let removed = evict(&bin, &pins).unwrap();
        assert!(removed.contains(&stale_old), "removed={removed:?}");
        assert!(!stale_old.exists());
        assert!(
            busy_partial.exists(),
            "active leased binary partial must not be evicted"
        );
        drop(busy_lease);

        // Once the lease drops, evict() reaps the orphaned partial cleanly.
        let removed_after = evict(&bin, &pins).unwrap();
        assert!(removed_after.contains(&busy_partial));
        assert!(!busy_partial.exists());

        // 3. Re-storing the same binary after a PID-1 container crash reaps stale partials from
        // the prior process nonce immediately upon publication.
        let binary_bytes = b"#!/bin/sh
echo flare-binary
";
        let bin_name = binary_name(binary_bytes);
        let crashed_same_target = bin.join(format!(".{bin_name}.1.aaaaaaaaaaaaaaaa.0.partial"));
        fs::write(&crashed_same_target, b"half-written").unwrap();
        let _retry_lease = Lease::write(&bin.join(&bin_name)).unwrap();
        let stored = store(
            temp.path(),
            "binary",
            &bin_name,
            binary_bytes.len() as u64,
            &[(0, binary_bytes.len() as u64)],
            &mut &binary_bytes[..],
        )
        .unwrap();
        assert_eq!(fs::read(&stored).unwrap(), binary_bytes);
        assert!(
            !crashed_same_target.exists(),
            "stale binary partial from crashed prior process must be reaped on retry"
        );
    }
}
