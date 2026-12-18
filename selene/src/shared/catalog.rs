/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Self-healing per-directory metadata catalog (`.catalog`) for `.ckpt` startup scans.
//!
//! `.ckpt` files remain the authoritative on-disk source of truth. On Unix, the
//! catalog is a compact, CRC32-framed, append-only sidecar inside each
//! `DirectoryLock`-owned namespace directory that caches each record's trimmed
//! header metadata keyed by `(file_name, FileStamp)`.
//!
//! On startup, `record::scan` streams `.catalog` sequentially, sweeps `.ckpt`
//! entries in `d_ino` order via `symlink_metadata`, verifies POSIX
//! identity/size/timestamps/mode/ownership and owner-only DAC readability, and
//! skips opening `.ckpt` files whose stamp matches. Any missing, resized,
//! replaced, chmodded, chowned, foreign-owned, or unreadable file misses the
//! catalog and falls back to opening and reading the `.ckpt` header from disk.
//!
//! Trade-off and assumptions: the catalog assumes exclusive ownership under
//! `DirectoryLock` by the current Unix user (sidecars with foreign ownership
//! or group/world write bits are ignored). Skipping `.ckpt` opens on a matching
//! POSIX `FileStamp` means silent on-disk media errors with unchanged inode
//! metadata are detected on subsequent read rather than at boot, and an
//! external same-tick, same-length in-place edit that alters header parent
//! metadata could affect orphan pruning before a read detects it. All catalog
//! writes are best-effort hints: failures never fail startup or record
//! publication.

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::fs::{self, File, OpenOptions};
use std::hash::{Hash, Hasher};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use super::packed;
use super::record::{HEADER_BYTES, Header, parse_file_name};
use crate::PrefixKey;

pub(crate) const CATALOG_NAME: &str = ".catalog";
pub(crate) const CATALOG_TEMP_NAME: &str = ".catalog.tmp";

const MAGIC: [u8; 8] = *b"FLRCAT01";
const VERSION: u32 = 1;
const FILE_HEADER_BYTES: usize = 12;
const KIND_FULL: u8 = 1;
const KIND_STAT: u8 = 2;
const KIND_CAPPED: u8 = 3;
const STAMP_BYTES: usize = 68;
const MAX_META_BYTES: usize = HEADER_BYTES + packed::MAX_DIRECTORY;
const MAX_NAME_BYTES: usize = 256;
const MAX_PAYLOAD_BYTES: usize = full_frame_payload_len(MAX_NAME_BYTES, MAX_META_BYTES);
pub(crate) const MAX_CATALOG_BYTES: u64 = 512 << 20;
const CAPPED_FRAME_BYTES: u64 = 9;
const LOCK_STRIPES: usize = 64;

const fn full_frame_payload_len(name_len: usize, meta_len: usize) -> usize {
    1 + STAMP_BYTES + 2 + name_len + 2 + 4 + meta_len
}

/// Exact POSIX inode identity, size, timestamps, mode, and ownership stamp.
/// Combined with an owner-only DAC readability check, this invalidates entries
/// across normal local filesystem mutations (`write`, `truncate`, `rename`,
/// `chmod`, `chown`, cross-device copy, and credential changes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FileStamp {
    pub(crate) dev: u64,
    pub(crate) ino: u64,
    pub(crate) size: u64,
    pub(crate) mtime_sec: i64,
    pub(crate) mtime_nsec: i64,
    pub(crate) ctime_sec: i64,
    pub(crate) ctime_nsec: i64,
    pub(crate) mode: u32,
    pub(crate) uid: u32,
    pub(crate) gid: u32,
}

impl FileStamp {
    pub(crate) fn from_metadata(metadata: &fs::Metadata) -> Self {
        Self {
            dev: metadata.dev(),
            ino: metadata.ino(),
            size: metadata.size(),
            mtime_sec: metadata.mtime(),
            mtime_nsec: metadata.mtime_nsec(),
            ctime_sec: metadata.ctime(),
            ctime_nsec: metadata.ctime_nsec(),
            mode: metadata.mode(),
            uid: metadata.uid(),
            gid: metadata.gid(),
        }
    }

    pub(crate) fn from_stat(st: &libc::stat) -> Self {
        Self {
            dev: st.st_dev as u64,
            ino: st.st_ino as u64,
            size: st.st_size as u64,
            mtime_sec: st.st_mtime as i64,
            mtime_nsec: st.st_mtime_nsec as i64,
            ctime_sec: st.st_ctime as i64,
            ctime_nsec: st.st_ctime_nsec as i64,
            mode: st.st_mode as u32,
            uid: st.st_uid,
            gid: st.st_gid,
        }
    }

    fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.dev.to_le_bytes());
        out.extend_from_slice(&self.ino.to_le_bytes());
        out.extend_from_slice(&self.size.to_le_bytes());
        out.extend_from_slice(&self.mtime_sec.to_le_bytes());
        out.extend_from_slice(&self.mtime_nsec.to_le_bytes());
        out.extend_from_slice(&self.ctime_sec.to_le_bytes());
        out.extend_from_slice(&self.ctime_nsec.to_le_bytes());
        out.extend_from_slice(&self.mode.to_le_bytes());
        out.extend_from_slice(&self.uid.to_le_bytes());
        out.extend_from_slice(&self.gid.to_le_bytes());
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < STAMP_BYTES {
            return None;
        }
        Some(Self {
            dev: u64::from_le_bytes(bytes[0..8].try_into().ok()?),
            ino: u64::from_le_bytes(bytes[8..16].try_into().ok()?),
            size: u64::from_le_bytes(bytes[16..24].try_into().ok()?),
            mtime_sec: i64::from_le_bytes(bytes[24..32].try_into().ok()?),
            mtime_nsec: i64::from_le_bytes(bytes[32..40].try_into().ok()?),
            ctime_sec: i64::from_le_bytes(bytes[40..48].try_into().ok()?),
            ctime_nsec: i64::from_le_bytes(bytes[48..56].try_into().ok()?),
            mode: u32::from_le_bytes(bytes[56..60].try_into().ok()?),
            uid: u32::from_le_bytes(bytes[60..64].try_into().ok()?),
            gid: u32::from_le_bytes(bytes[64..68].try_into().ok()?),
        })
    }
}

pub(crate) fn current_euid() -> u32 {
    // SAFETY: `geteuid` is thread-safe, has no preconditions, and cannot fail.
    unsafe { libc::geteuid() }
}

/// Conservative POSIX DAC fast path: accept a catalog hit without opening the
/// checkpoint only when the current effective UID owns the file and the owner
/// read bit (`0o400`) is set. Any non-owner file (including supplementary-group
/// or `0604` edge cases) or `0000` mode forces an authoritative `open()` so the
/// kernel decides readability.
fn stamp_is_readable(stamp: FileStamp, euid: u32) -> bool {
    stamp.uid == euid && (stamp.mode & 0o400) != 0
}

/// Verify that an opened `.catalog` sidecar is a single-linked regular file
/// owned by the current effective user and not group- or world-writable.
fn sidecar_metadata_trusted(meta: &fs::Metadata, euid: u32) -> bool {
    meta.is_file() && meta.nlink() == 1 && meta.uid() == euid && (meta.mode() & 0o022) == 0
}

fn sidecar_stat_trusted(st: &libc::stat, euid: u32) -> bool {
    (st.st_mode & libc::S_IFMT) == libc::S_IFREG
        && st.st_nlink == 1
        && st.st_uid == euid
        && (st.st_mode & 0o022) == 0
}

/// Borrowed view of a compact `.ckpt` header stored in a `CompactMeta` or in
/// `Catalog`'s contiguous metadata arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CompactMetaRef<'a> {
    fixed: &'a [u8],
    dir: &'a [u8],
}

impl<'a> CompactMetaRef<'a> {
    pub(crate) fn fixed(self) -> &'a [u8] {
        self.fixed
    }

    pub(crate) fn dir(self) -> &'a [u8] {
        self.dir
    }

    pub(crate) fn decode_header_into(self, scratch: &mut Vec<u8>) -> crate::Result<Header> {
        if self.dir.is_empty() {
            let mut block = [0u8; HEADER_BYTES];
            block[..self.fixed.len()].copy_from_slice(self.fixed);
            Header::decode(&block)
        } else {
            let total = HEADER_BYTES + self.dir.len();
            scratch.clear();
            scratch.reserve(total);
            scratch.extend_from_slice(self.fixed);
            scratch.resize(HEADER_BYTES, 0);
            scratch.extend_from_slice(self.dir);
            Header::decode(scratch)
        }
    }
}

/// Lossless compact representation of a `.ckpt` record's raw header metadata.
///
/// The fixed 4,096-byte header block is stored only through its last nonzero
/// byte and zero-padded back to `HEADER_BYTES` on decode; any trailing v4
/// packed directory is stored verbatim after it. This preserves exact original
/// bytes (including legacy encoding versions) while avoiding trailing zero
/// padding in the sidecar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CompactMeta {
    fixed_len: u16,
    bytes: Vec<u8>,
}

impl CompactMeta {
    pub(crate) fn from_raw(raw: &[u8]) -> Option<Self> {
        if raw.len() < HEADER_BYTES {
            return None;
        }
        let fixed_block = &raw[..HEADER_BYTES];
        let trimmed_len = fixed_block
            .iter()
            .rposition(|&b| b != 0)
            .map_or(0, |idx| idx + 1);
        Self::from_parts(&fixed_block[..trimmed_len], &raw[HEADER_BYTES..])
    }

    fn from_parts(fixed: &[u8], dir: &[u8]) -> Option<Self> {
        if fixed.len() > HEADER_BYTES || dir.len() > packed::MAX_DIRECTORY {
            return None;
        }
        let mut bytes = Vec::with_capacity(fixed.len() + dir.len());
        bytes.extend_from_slice(fixed);
        bytes.extend_from_slice(dir);
        Some(Self {
            fixed_len: fixed.len() as u16,
            bytes,
        })
    }

    pub(crate) fn as_ref(&self) -> CompactMetaRef<'_> {
        CompactMetaRef {
            fixed: &self.bytes[..self.fixed_len as usize],
            dir: &self.bytes[self.fixed_len as usize..],
        }
    }

    #[cfg(test)]
    fn fixed(&self) -> &[u8] {
        self.as_ref().fixed()
    }

    #[cfg(test)]
    fn dir(&self) -> &[u8] {
        self.as_ref().dir()
    }

    #[cfg(test)]
    fn decode_header(&self) -> crate::Result<Header> {
        let mut scratch = Vec::new();
        self.as_ref().decode_header_into(&mut scratch)
    }

    pub(crate) fn encoded_frame_bytes(&self, name_len: usize) -> u64 {
        (8 + full_frame_payload_len(name_len, self.bytes.len())) as u64
    }
}

struct CatalogEntry {
    stamp: FileStamp,
    offset: usize,
    fixed_len: u16,
    dir_len: u32,
}

pub(crate) struct Catalog {
    entries: HashMap<PrefixKey, CatalogEntry>,
    blob: Vec<u8>,
    euid: u32,
    existed: bool,
    total_frames: usize,
    had_corruption: bool,
    capped: bool,
}

impl Catalog {
    fn empty(
        euid: u32,
        existed: bool,
        had_corruption: bool,
        entry_capacity: usize,
        blob_capacity: usize,
    ) -> Self {
        Self {
            entries: HashMap::with_capacity(entry_capacity),
            blob: Vec::with_capacity(blob_capacity),
            euid,
            existed,
            total_frames: 0,
            had_corruption,
            capped: false,
        }
    }

    /// Sequentially stream `.catalog` from `directory`. Never fails: missing,
    /// symlinked, multiply linked, foreign-owned, group/world-writable,
    /// non-regular, oversized, or partially written catalogs degrade cleanly to
    /// whatever valid prefix was recovered.
    #[cfg(test)]
    pub(crate) fn load(directory: &Path) -> Self {
        Self::load_with_limit(directory, MAX_CATALOG_BYTES)
    }

    pub(crate) fn load_at(dir_fd: &File) -> Self {
        Self::load_at_with_limit(dir_fd, MAX_CATALOG_BYTES)
    }

    #[cfg(test)]
    fn load_with_limit(directory: &Path, max_bytes: u64) -> Self {
        let Ok(dir_fd) = fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC)
            .open(directory)
        else {
            return Self::empty(current_euid(), false, false, 0, 0);
        };
        Self::load_at_with_limit(&dir_fd, max_bytes)
    }

    fn load_at_with_limit(dir_fd: &File, max_bytes: u64) -> Self {
        let open_res = flare_eos::dirfd_open_read_nofollow_nonblock(dir_fd, CATALOG_NAME);
        let euid = current_euid();
        let Ok(file) = open_res else {
            return Self::empty(euid, false, false, 0, 0);
        };
        let Ok(meta) = file.metadata() else {
            return Self::empty(euid, false, false, 0, 0);
        };
        if !sidecar_metadata_trusted(&meta, euid) {
            return Self::empty(euid, false, false, 0, 0);
        }
        if meta.len() > max_bytes {
            return Self::empty(euid, true, true, 0, 0);
        }
        let entry_hint = ((meta.len() / 256) as usize).min(65_536);
        let blob_hint = ((meta.len() * 3 / 4) as usize).min(max_bytes as usize);
        Self::parse_reader(
            BufReader::with_capacity(64 * 1024, file),
            euid,
            max_bytes,
            entry_hint,
            blob_hint,
        )
    }

    fn parse_reader(
        mut reader: impl Read,
        euid: u32,
        max_bytes: u64,
        entry_hint: usize,
        blob_hint: usize,
    ) -> Self {
        let mut header = [0u8; FILE_HEADER_BYTES];
        if reader.read_exact(&mut header).is_err()
            || header[..8] != MAGIC
            || u32::from_le_bytes(header[8..12].try_into().unwrap()) != VERSION
        {
            return Self::empty(euid, true, true, 0, 0);
        }
        let mut catalog = Self::empty(euid, true, false, entry_hint, blob_hint);
        let mut read_bytes = FILE_HEADER_BYTES as u64;
        let mut frame_head = [0u8; 8];
        let mut payload = Vec::new();
        loop {
            match read_frame_header(&mut reader, &mut frame_head) {
                Ok(false) => break, // Clean EOF
                Ok(true) => {}
                Err(()) => {
                    catalog.had_corruption = true;
                    break;
                }
            }
            let payload_len = u32::from_le_bytes(frame_head[0..4].try_into().unwrap()) as usize;
            let expected_crc = u32::from_le_bytes(frame_head[4..8].try_into().unwrap());
            let next_bytes = read_bytes
                .saturating_add(8)
                .saturating_add(payload_len as u64);
            if payload_len == 0 || payload_len > MAX_PAYLOAD_BYTES || next_bytes > max_bytes {
                catalog.had_corruption = true;
                break;
            }
            payload.resize(payload_len, 0);
            if reader.read_exact(&mut payload).is_err() {
                catalog.had_corruption = true;
                break;
            }
            read_bytes = next_bytes;
            if crc32fast::hash(&payload) != expected_crc {
                catalog.had_corruption = true;
                break;
            }
            catalog.total_frames += 1;
            if !catalog.apply_payload(&payload) {
                catalog.had_corruption = true;
                break;
            }
        }
        catalog
    }

    pub(crate) fn is_capped(&self) -> bool {
        self.capped
    }

    fn meta_for(&self, entry: &CatalogEntry) -> CompactMetaRef<'_> {
        let fixed_end = entry.offset + entry.fixed_len as usize;
        let dir_end = fixed_end + entry.dir_len as usize;
        CompactMetaRef {
            fixed: &self.blob[entry.offset..fixed_end],
            dir: &self.blob[fixed_end..dir_end],
        }
    }

    pub(crate) fn lookup(&self, key: PrefixKey, stamp: FileStamp) -> Option<CompactMetaRef<'_>> {
        if !stamp_is_readable(stamp, self.euid) {
            return None;
        }
        let entry = self.entries.get(&key)?;
        (entry.stamp == stamp).then(|| self.meta_for(entry))
    }

    /// Return true when `key` matched `stamp` in `.catalog` and only missed
    /// lookup because the owner-only DAC fast path declined it.
    pub(crate) fn is_dac_only_unchanged(&self, key: PrefixKey, stamp: FileStamp) -> bool {
        !stamp_is_readable(stamp, self.euid)
            && self
                .entries
                .get(&key)
                .is_some_and(|entry| entry.stamp == stamp)
    }

    pub(crate) fn entry(&self, key: PrefixKey) -> Option<(FileStamp, CompactMetaRef<'_>)> {
        self.entries
            .get(&key)
            .map(|entry| (entry.stamp, self.meta_for(entry)))
    }

    fn apply_payload(&mut self, payload: &[u8]) -> bool {
        let Some(&kind) = payload.first() else {
            return false;
        };
        let body = &payload[1..];
        match kind {
            KIND_FULL => {
                let Some(stamp) = FileStamp::decode(body) else {
                    return false;
                };
                let rest = &body[STAMP_BYTES..];
                if rest.len() < 2 {
                    return false;
                }
                let name_len = u16::from_le_bytes(rest[0..2].try_into().unwrap()) as usize;
                let rest = &rest[2..];
                if name_len == 0 || name_len > MAX_NAME_BYTES || rest.len() < name_len + 6 {
                    return false;
                }
                let Ok(name) = std::str::from_utf8(&rest[..name_len]) else {
                    return false;
                };
                let rest = &rest[name_len..];
                let fixed_len = u16::from_le_bytes(rest[0..2].try_into().unwrap()) as usize;
                let dir_len = u32::from_le_bytes(rest[2..6].try_into().unwrap()) as usize;
                let rest = &rest[6..];
                let Some(expected) = fixed_len.checked_add(dir_len) else {
                    return false;
                };
                if fixed_len > HEADER_BYTES
                    || dir_len > packed::MAX_DIRECTORY
                    || rest.len() != expected
                {
                    return false;
                }
                if let Some(key) = parse_file_name(name) {
                    let offset = self.blob.len();
                    self.blob.extend_from_slice(rest);
                    self.entries.insert(
                        key,
                        CatalogEntry {
                            stamp,
                            offset,
                            fixed_len: fixed_len as u16,
                            dir_len: dir_len as u32,
                        },
                    );
                }
                true
            }
            KIND_STAT => {
                if body.len() < STAMP_BYTES * 2 + 2 {
                    return false;
                }
                let Some(old_stamp) = FileStamp::decode(&body[..STAMP_BYTES]) else {
                    return false;
                };
                let Some(new_stamp) = FileStamp::decode(&body[STAMP_BYTES..STAMP_BYTES * 2]) else {
                    return false;
                };
                let rest = &body[STAMP_BYTES * 2..];
                let name_len = u16::from_le_bytes(rest[0..2].try_into().unwrap()) as usize;
                let rest = &rest[2..];
                if name_len == 0 || name_len > MAX_NAME_BYTES || rest.len() != name_len {
                    return false;
                }
                let Ok(name) = std::str::from_utf8(rest) else {
                    return false;
                };
                if new_stamp.dev == old_stamp.dev
                    && new_stamp.ino == old_stamp.ino
                    && new_stamp.size < old_stamp.size
                    && new_stamp.size >= HEADER_BYTES as u64
                    && let Some(key) = parse_file_name(name)
                    && let Some(entry) = self.entries.get_mut(&key)
                    && entry.stamp == old_stamp
                {
                    entry.stamp = new_stamp;
                }
                true
            }
            KIND_CAPPED => {
                if !body.is_empty() {
                    return false;
                }
                self.capped = true;
                true
            }
            _ => false,
        }
    }

    pub(crate) fn needs_rewrite(
        &self,
        live_records: usize,
        hits: usize,
        changed_misses: usize,
    ) -> bool {
        if live_records == 0 {
            return self.existed;
        }
        if !self.existed || self.had_corruption {
            return true;
        }
        if self.capped {
            // A capped catalog intentionally covers a bounded prefix of the
            // directory. Avoid rewriting on every boot unless its live hit
            // coverage has materially degraded or stale frames accumulated.
            let stale_entries = self.entries.len().saturating_sub(hits);
            return stale_entries > self.entries.len() / 4
                || self.total_frames > self.entries.len() + self.entries.len() / 4 + 16;
        }
        changed_misses > 0
            || self.entries.len() > live_records + live_records / 4
            || self.total_frames > live_records + live_records / 4 + 16
    }
}

/// Read an 8-byte frame header; returns `Ok(false)` on clean EOF at offset 0,
/// `Ok(true)` when all 8 bytes were read, or `Err(())` on a truncated header or
/// I/O error.
fn read_frame_header(reader: &mut impl Read, buf: &mut [u8; 8]) -> Result<bool, ()> {
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => return if filled == 0 { Ok(false) } else { Err(()) },
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return Err(()),
        }
    }
    Ok(true)
}

/// Per-directory in-process serialization so concurrent writeback workers
/// (e.g. `selene-manager`) never race on initial `.catalog` header creation
/// or partial-write rollback.
fn directory_lock(directory: &Path) -> &'static Mutex<()> {
    static STRIPES: OnceLock<[Mutex<()>; LOCK_STRIPES]> = OnceLock::new();
    let stripes = STRIPES.get_or_init(|| std::array::from_fn(|_| Mutex::new(())));
    let mut hasher = DefaultHasher::new();
    directory.hash(&mut hasher);
    &stripes[(hasher.finish() as usize) % LOCK_STRIPES]
}

/// Best-effort removal of a leftover `.catalog.tmp` sidecar so failure to
/// remove a catalog temporary file never aborts mandatory startup recovery.
pub(crate) fn cleanup_temp_at(dir_fd: &File) {
    let _ = flare_eos::dirfd_unlink_file(dir_fd, CATALOG_TEMP_NAME);
}

/// Atomically rewrite `.catalog` anchored to a locked directory descriptor
/// (or remove it if empty), enforcing `MAX_CATALOG_BYTES`. Best-effort.
pub(crate) fn rewrite_at(
    dir_fd: &File,
    directory: &Path,
    items: &[(FileStamp, &str, CompactMetaRef<'_>)],
) {
    rewrite_at_with_limit(dir_fd, directory, items, MAX_CATALOG_BYTES);
}

fn rewrite_at_with_limit(
    dir_fd: &File,
    directory: &Path,
    items: &[(FileStamp, &str, CompactMetaRef<'_>)],
    max_bytes: u64,
) {
    // Process-local mutex serializes intra-process catalog rewrites; the caller's
    // `DirectoryLock` flock provides cross-process exclusion on the directory fd.
    let _guard = directory_lock(directory)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    match flare_eos::dirfd_fstatat_nofollow(dir_fd, CATALOG_NAME) {
        Ok(existing) => {
            if !sidecar_stat_trusted(&existing, current_euid()) {
                return;
            }
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(_) => return,
    }
    if items.is_empty() {
        let _ = flare_eos::dirfd_unlink_file(dir_fd, CATALOG_NAME);
        return;
    }
    if max_bytes < FILE_HEADER_BYTES as u64 + CAPPED_FRAME_BYTES {
        return;
    }
    let _ = flare_eos::dirfd_unlink_file(dir_fd, CATALOG_TEMP_NAME);
    let result: io::Result<()> = (|| {
        let file = flare_eos::dirfd_create_new_nofollow(dir_fd, CATALOG_TEMP_NAME, 0o600)?;
        let mut writer = BufWriter::with_capacity(64 * 1024, file);
        write_file_header(&mut writer)?;
        let mut written = FILE_HEADER_BYTES as u64;
        let mut frame = Vec::new();
        let mut capped = false;
        for &(stamp, name, meta) in items {
            if !encode_full_frame(&mut frame, stamp, name, meta) {
                continue;
            }
            let next_written = written.saturating_add(frame.len() as u64);
            // Reserve space for `KIND_CAPPED` whenever more items may follow.
            if next_written.saturating_add(CAPPED_FRAME_BYTES) > max_bytes {
                capped = true;
                break;
            }
            writer.write_all(&frame)?;
            written = next_written;
        }
        if capped {
            encode_capped_frame(&mut frame);
            writer.write_all(&frame)?;
        }
        writer.flush()?;
        drop(writer);
        flare_eos::dirfd_rename(dir_fd, CATALOG_TEMP_NAME, CATALOG_NAME)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = flare_eos::dirfd_unlink_file(dir_fd, CATALOG_TEMP_NAME);
    }
}

#[cfg(test)]
pub(crate) fn rewrite(directory: &Path, items: &[(FileStamp, &str, CompactMetaRef<'_>)]) {
    rewrite_with_limit(directory, items, MAX_CATALOG_BYTES);
}

#[cfg(test)]
fn rewrite_with_limit(
    directory: &Path,
    items: &[(FileStamp, &str, CompactMetaRef<'_>)],
    max_bytes: u64,
) {
    let Ok(dir_fd) = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC)
        .open(directory)
    else {
        return;
    };
    rewrite_at_with_limit(&dir_fd, directory, items, max_bytes);
}

/// Best-effort append of a newly published `.ckpt` record to `.catalog` using
/// the already-open file descriptor (`fstat`) and raw metadata bytes.
pub(crate) fn append_published(path: &Path, file: &File, raw_meta: &[u8]) {
    let Some(directory) = path.parent() else {
        return;
    };
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return;
    };
    let Ok(file_meta) = file.metadata() else {
        return;
    };
    let stamp = FileStamp::from_metadata(&file_meta);
    let Some(compact) = CompactMeta::from_raw(raw_meta) else {
        return;
    };
    let mut frame = Vec::new();
    if !encode_full_frame(&mut frame, stamp, name, compact.as_ref()) {
        return;
    }
    append_frame(directory, &frame, true);
}

/// Best-effort append of a post-truncate stat update so row-truncated `.ckpt`
/// files remain catalog hits without re-reading their headers on next boot.
pub(crate) fn append_stat_update(path: &Path, old_meta: &fs::Metadata, new_meta: &fs::Metadata) {
    let Some(directory) = path.parent() else {
        return;
    };
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return;
    };
    let old_stamp = FileStamp::from_metadata(old_meta);
    let new_stamp = FileStamp::from_metadata(new_meta);
    if old_stamp.dev != new_stamp.dev
        || old_stamp.ino != new_stamp.ino
        || new_stamp.size >= old_stamp.size
        || new_stamp.size < HEADER_BYTES as u64
    {
        return;
    }
    let mut frame = Vec::new();
    if !encode_stat_frame(&mut frame, old_stamp, new_stamp, name) {
        return;
    }
    append_frame(directory, &frame, false);
}

fn write_file_header(writer: &mut impl Write) -> io::Result<()> {
    let mut header = [0u8; FILE_HEADER_BYTES];
    header[..8].copy_from_slice(&MAGIC);
    header[8..12].copy_from_slice(&VERSION.to_le_bytes());
    writer.write_all(&header)
}

fn encode_frame(
    out: &mut Vec<u8>,
    payload_len: usize,
    write_payload: impl FnOnce(&mut Vec<u8>),
) -> bool {
    if payload_len == 0 || payload_len > MAX_PAYLOAD_BYTES {
        return false;
    }
    out.clear();
    out.reserve(8 + payload_len);
    out.extend_from_slice(&(payload_len as u32).to_le_bytes());
    out.extend_from_slice(&[0u8; 4]);
    let payload_start = out.len();
    write_payload(out);
    debug_assert_eq!(out.len() - payload_start, payload_len);
    let crc = crc32fast::hash(&out[payload_start..]);
    out[4..8].copy_from_slice(&crc.to_le_bytes());
    true
}

fn encode_full_frame(
    out: &mut Vec<u8>,
    stamp: FileStamp,
    name: &str,
    meta: CompactMetaRef<'_>,
) -> bool {
    let fixed = meta.fixed();
    let dir = meta.dir();
    if name.is_empty() || name.len() > MAX_NAME_BYTES || fixed.len() > HEADER_BYTES {
        return false;
    }
    let payload_len = full_frame_payload_len(name.len(), fixed.len() + dir.len());
    encode_frame(out, payload_len, |buf| {
        buf.push(KIND_FULL);
        stamp.encode(buf);
        buf.extend_from_slice(&(name.len() as u16).to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        buf.extend_from_slice(&(fixed.len() as u16).to_le_bytes());
        buf.extend_from_slice(&(dir.len() as u32).to_le_bytes());
        buf.extend_from_slice(fixed);
        buf.extend_from_slice(dir);
    })
}

fn encode_stat_frame(
    out: &mut Vec<u8>,
    old_stamp: FileStamp,
    new_stamp: FileStamp,
    name: &str,
) -> bool {
    if name.is_empty() || name.len() > MAX_NAME_BYTES {
        return false;
    }
    let payload_len = 1 + STAMP_BYTES * 2 + 2 + name.len();
    encode_frame(out, payload_len, |buf| {
        buf.push(KIND_STAT);
        old_stamp.encode(buf);
        new_stamp.encode(buf);
        buf.extend_from_slice(&(name.len() as u16).to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
    })
}

fn encode_capped_frame(out: &mut Vec<u8>) {
    let ok = encode_frame(out, 1, |buf| buf.push(KIND_CAPPED));
    debug_assert!(ok);
}

fn append_frame(directory: &Path, frame: &[u8], create: bool) {
    let _guard = directory_lock(directory)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let catalog_path = directory.join(CATALOG_NAME);
    let Ok(mut file) = OpenOptions::new()
        .create(create)
        .append(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
        .open(&catalog_path)
    else {
        return;
    };
    let Ok(meta) = file.metadata() else {
        return;
    };
    if !sidecar_metadata_trusted(&meta, current_euid()) {
        return;
    }
    let prev_len = meta.len();
    let extra = if prev_len == 0 {
        FILE_HEADER_BYTES.saturating_add(frame.len()) as u64
    } else {
        frame.len() as u64
    };
    if prev_len.saturating_add(extra) > MAX_CATALOG_BYTES {
        return;
    }
    let write_result = if prev_len == 0 {
        let mut combined = Vec::with_capacity(FILE_HEADER_BYTES + frame.len());
        let _ = write_file_header(&mut combined);
        combined.extend_from_slice(frame);
        file.write_all(&combined)
    } else {
        file.write_all(frame)
    };
    if write_result.is_err() {
        // Roll back any torn partial frame so subsequent appends stay readable.
        let _ = file.set_len(prev_len);
    }
}

#[cfg(test)]
fn create_new_nofollow(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
        .open(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PrefixKey;
    use crate::shared::disk::{DiskThread, Job, PackedPayload};
    use crate::shared::record::{DirectoryLock, RankSizes, file_name, scan_with_stats};
    use crate::shared::wire::{
        PackedOffer, PackedUnit,
        packed_unit::{Kind, Representation},
    };
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    const IDENTITY: [u8; 32] = [0x44; 32];
    const FINGERPRINT: [u8; 16] = [0x55; 16];
    const BUCKET: [u8; 16] = [0x66; 16];
    const PAGE_TOKENS: u64 = 64;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "flare-catalog-test-{}-{}-{n}",
                std::process::id(),
                label
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn ranks() -> Vec<RankSizes> {
        vec![RankSizes {
            planes: vec![4096],
            row_bytes: 4096,
        }]
    }

    fn make_key(chain: u64, step: u64) -> PrefixKey {
        let mut digest = [0u8; 16];
        digest[..8].copy_from_slice(&chain.to_be_bytes());
        digest[8..16].copy_from_slice(&step.to_be_bytes());
        PrefixKey {
            consumed_tokens: (step + 1) * PAGE_TOKENS,
            digest,
        }
    }

    fn make_header(chain: u64, step: u64, packed: bool) -> Header {
        let ranks = ranks();
        let key = make_key(chain, step);
        let parent = (step > 0).then(|| make_key(chain, step - 1));
        let base = Header::from_sizes(
            PAGE_TOKENS,
            ranks.clone(),
            IDENTITY,
            FINGERPRINT,
            key,
            parent,
            BUCKET,
            1,
            1_750_000_000 + chain * 10 + step,
        )
        .unwrap();
        if !packed {
            return base;
        }
        let first_page = parent.map_or(0, |p| p.consumed_tokens / PAGE_TOKENS);
        let units = vec![
            PackedUnit {
                kind: Kind::Page as i32,
                logical_index: first_page,
                stored_rank: 0,
                representation: Representation::Packet as i32,
                profile: vec![0x42; 32],
                original_length: ranks[0].page_record_bytes(),
                stored_length: 256,
                replicas: Vec::new(),
                stored_crc: 11,
                original_crc: 22,
                raw_xxh3: 0,
            },
            PackedUnit {
                kind: Kind::Row as i32,
                logical_index: 0,
                stored_rank: 0,
                representation: Representation::Packet as i32,
                profile: vec![0x42; 32],
                original_length: ranks[0].row_record_bytes(),
                stored_length: 256,
                replicas: Vec::new(),
                stored_crc: 33,
                original_crc: 44,
                raw_xxh3: 0,
            },
        ];
        base.with_packed(PackedOffer { first_page, units }).unwrap()
    }

    fn write_ckpt(dir: &Path, header: &Header) -> (PathBuf, Vec<u8>) {
        let path = dir.join(file_name(&header.key));
        let meta = if header.packed.is_some() {
            header.packed_metadata().unwrap()
        } else {
            header.encode().unwrap().to_vec()
        };
        let mut bytes = vec![0u8; header.length_with_row() as usize];
        bytes[..meta.len()].copy_from_slice(&meta);
        fs::write(&path, &bytes).unwrap();
        (path, meta)
    }

    #[test]
    fn compact_meta_trims_v3_padding_and_roundtrips_v3_and_v4() {
        let v3 = make_header(1, 0, false);
        let v3_raw = v3.encode().unwrap();
        let v3_compact = CompactMeta::from_raw(&v3_raw).unwrap();
        assert!(
            v3_compact.fixed().len() < 300,
            "expected trimmed v3 fixed header < 300B, got {}",
            v3_compact.fixed().len()
        );
        assert!(v3_compact.dir().is_empty());
        assert_eq!(v3_compact.decode_header().unwrap(), v3);

        let v4 = make_header(2, 0, true);
        let v4_raw = v4.packed_metadata().unwrap();
        let v4_compact = CompactMeta::from_raw(&v4_raw).unwrap();
        assert!(v4_compact.fixed().len() < 300);
        assert_eq!(v4_compact.dir(), &v4_raw[HEADER_BYTES..]);
        assert_eq!(v4_compact.decode_header().unwrap(), v4);
    }

    #[test]
    fn cold_scan_builds_compact_0600_catalog_and_warm_rescan_hits_all() {
        let dir = TempDir::new("cold-warm");
        let ranks = ranks();
        let mut expected = Vec::new();
        for chain in 0..8 {
            for step in 0..3 {
                let h = make_header(chain, step, (chain + step) % 2 == 1);
                write_ckpt(&dir.0, &h);
                expected.push(h.key);
            }
        }
        let lock = DirectoryLock::acquire(&dir.0).unwrap();

        let (first, first_stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(first.len(), expected.len());
        assert_eq!(first_stats.hits, 0);
        assert_eq!(first_stats.misses, expected.len());

        let catalog_meta = fs::symlink_metadata(dir.0.join(CATALOG_NAME)).unwrap();
        assert_eq!(catalog_meta.permissions().mode() & 0o777, 0o600);
        assert!(
            catalog_meta.len() < 16 * 1024,
            "expected compact catalog < 16 KiB for 24 records, got {}",
            catalog_meta.len()
        );

        let (second, second_stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(second.len(), expected.len());
        assert_eq!(second_stats.hits, expected.len());
        assert_eq!(second_stats.misses, 0);
        assert_eq!(
            first.iter().map(|r| (r.header.key, r.row)).collect::<Vec<_>>(),
            second.iter().map(|r| (r.header.key, r.row)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn corrupt_cached_metadata_with_matching_stamp_self_heals_on_scan() {
        let dir = TempDir::new("self-heal-corrupt-meta");
        let ranks = ranks();
        let h0 = make_header(90, 0, false);
        let (p0, _) = write_ckpt(&dir.0, &h0);
        let stamp = FileStamp::from_metadata(&fs::symlink_metadata(&p0).unwrap());
        let name = p0.file_name().unwrap().to_str().unwrap();

        // Seed `.catalog` with a valid CRC frame whose `FileStamp` matches `p0`
        // exactly, but whose cached header bytes are invalid (`BADMAGIC`).
        let mut bogus_raw = vec![0u8; HEADER_BYTES];
        bogus_raw[..8].copy_from_slice(b"BADMAGIC");
        let bogus_meta = CompactMeta::from_raw(&bogus_raw).unwrap();
        rewrite(&dir.0, &[(stamp, name, bogus_meta.as_ref())]);

        // First scan must detect the invalid cached metadata, fall back to
        // reading `p0`, treat it as a changed miss, and rewrite `.catalog` with
        // the real header.
        let lock = DirectoryLock::acquire(&dir.0).unwrap();
        let (first, first_stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(first.len(), 1);
        assert_eq!(first_stats.hits, 0);
        assert_eq!(first_stats.misses, 1);

        // Second scan must now hit `.catalog` cleanly with zero misses.
        let (second, second_stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(second.len(), 1);
        assert_eq!(second_stats.hits, 1);
        assert_eq!(second_stats.misses, 0);
    }

    #[test]
    fn external_mutations_and_credential_drift_force_miss_or_fail_closed() {
        let dir = TempDir::new("mutations");
        let ranks = ranks();
        let h0 = make_header(1, 0, false);
        let h1 = make_header(1, 1, false);
        let h2 = make_header(2, 0, true);
        let (p0, _) = write_ckpt(&dir.0, &h0);
        let (p1, _) = write_ckpt(&dir.0, &h1);
        let (p2, _) = write_ckpt(&dir.0, &h2);
        let lock = DirectoryLock::acquire(&dir.0).unwrap();

        let (_, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(stats.misses, 3);

        // Verify owner-only DAC check rejects different UIDs (including 0604
        // supplementary-group edge cases) even with an identical FileStamp.
        let p0_stamp = FileStamp::from_metadata(&fs::symlink_metadata(&p0).unwrap());
        let mut restricted_stamp = p0_stamp;
        restricted_stamp.mode = 0o100604;
        assert!(stamp_is_readable(restricted_stamp, restricted_stamp.uid));
        assert!(!stamp_is_readable(
            restricted_stamp,
            restricted_stamp.uid.wrapping_add(1),
        ));

        // 1) Truncating h0 externally to page-only misses and recomputes `row = false`.
        let file = File::options().write(true).open(&p0).unwrap();
        file.set_len(h0.row_segment).unwrap();
        drop(file);
        let (scanned, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(stats.hits, 2);
        assert_eq!(stats.misses, 1);
        assert!(!scanned.iter().find(|r| r.header.key == h0.key).unwrap().row);

        // 2) Corrupting h1 externally causes a miss and invalidation/deletion.
        fs::write(&p1, b"corrupt-bytes").unwrap();
        let (scanned, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(stats.hits, 2);
        assert_eq!(stats.misses, 1);
        assert!(!p1.exists());
        assert_eq!(scanned.len(), 1);
        assert_eq!(scanned[0].header.key, h2.key);

        // 3) Unreadable chmod 0000 misses catalog and fails closed (non-root).
        if current_euid() != 0 {
            fs::set_permissions(&p2, fs::Permissions::from_mode(0o000)).unwrap();
            let err = scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks);
            fs::set_permissions(&p2, fs::Permissions::from_mode(0o600)).unwrap();
            assert!(err.is_err(), "unreadable 0000 file must fail scan closed");
            assert!(p2.exists(), "unreadable file must not be deleted");
        }
    }

    #[test]
    fn stat_update_rejects_stale_header_before_truncate() {
        let dir = TempDir::new("stat-stale");
        let ranks = ranks();
        let h0 = make_header(10, 0, false);
        let h1 = make_header(10, 1, false);
        let (p0, _) = write_ckpt(&dir.0, &h0);
        write_ckpt(&dir.0, &h1);
        let lock = DirectoryLock::acquire(&dir.0).unwrap();

        let (_, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(stats.misses, 2);

        let mut corrupt = fs::read(&p0).unwrap();
        corrupt[0..8].copy_from_slice(b"BADMAGIC");
        // Ensure the in-place overwrite changes size/timestamp deterministically
        // regardless of coarse filesystem timer granularity.
        corrupt.push(0);
        fs::write(&p0, &corrupt).unwrap();
        let f = File::options().write(true).open(&p0).unwrap();
        let old_meta = f.metadata().unwrap();
        f.set_len(h0.row_segment).unwrap();
        let new_meta = f.metadata().unwrap();
        append_stat_update(&p0, &old_meta, &new_meta);
        drop(f);

        let (scanned, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 1);
        assert!(scanned.is_empty());
        assert!(!p0.exists());
    }

    #[test]
    fn corrupt_tail_and_symlink_and_fifo_and_hardlink_sidecars_are_safe() {
        let dir = TempDir::new("corrupt-safe");
        let ranks = ranks();
        let h0 = make_header(3, 0, false);
        let h1 = make_header(4, 0, true);
        write_ckpt(&dir.0, &h0);
        write_ckpt(&dir.0, &h1);
        let lock = DirectoryLock::acquire(&dir.0).unwrap();

        scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        let catalog_path = dir.0.join(CATALOG_NAME);

        // 1) Truncate catalog mid-second-frame: valid prefix survives, tail repaired.
        let raw = fs::read(&catalog_path).unwrap();
        fs::write(&catalog_path, &raw[..raw.len() - 17]).unwrap();
        let (scanned, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(scanned.len(), 2);
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 1);

        let (_, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(stats.hits, 2);
        assert_eq!(stats.misses, 0);

        // 2) Symlink at `.catalog` is ignored and never overwritten.
        let outside = dir.0.join("outside.txt");
        fs::write(&outside, b"do-not-touch").unwrap();
        fs::remove_file(&catalog_path).unwrap();
        std::os::unix::fs::symlink(&outside, &catalog_path).unwrap();
        let (scanned, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(scanned.len(), 2);
        assert_eq!(stats.hits, 0);
        assert_eq!(stats.misses, 2);
        assert_eq!(fs::read(&outside).unwrap(), b"do-not-touch");
        fs::remove_file(&catalog_path).unwrap();

        // 3) Hard-linked `.catalog` (`nlink == 2`) is never read or written.
        fs::hard_link(&outside, &catalog_path).unwrap();
        let (p0, meta0) = write_ckpt(&dir.0, &h0);
        let f0 = File::open(&p0).unwrap();
        append_published(&p0, &f0, &meta0);
        let (scanned, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(scanned.len(), 2);
        assert_eq!(stats.hits, 0);
        assert_eq!(fs::read(&outside).unwrap(), b"do-not-touch");
        fs::remove_file(&catalog_path).unwrap();

        // 4) FIFO at `.catalog` never blocks `Catalog::load` or `append_published`.
        let c_path = std::ffi::CString::new(catalog_path.to_str().unwrap()).unwrap();
        // SAFETY: valid NUL-terminated path with 0600 mode.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        append_published(&p0, &f0, &meta0);
        let loaded = Catalog::load(&dir.0);
        assert!(loaded.entries.is_empty());
        fs::remove_file(&catalog_path).unwrap();

        // 5) Group- or world-writable `.catalog` is rejected on load and append.
        append_published(&p0, &f0, &meta0);
        fs::set_permissions(&catalog_path, fs::Permissions::from_mode(0o660)).unwrap();
        let before_len = fs::symlink_metadata(&catalog_path).unwrap().len();
        append_published(&p0, &f0, &meta0);
        assert_eq!(
            fs::symlink_metadata(&catalog_path).unwrap().len(),
            before_len,
            "append must refuse group-writable sidecar"
        );
        assert!(Catalog::load(&dir.0).entries.is_empty());
        fs::remove_file(&catalog_path).unwrap();
    }

    #[test]
    fn concurrent_first_publishes_write_one_valid_header_and_all_frames() {
        let dir = TempDir::new("concurrent-init");
        let ranks = ranks();
        let mut files = Vec::new();
        for chain in 0..24 {
            let h = make_header(chain, 0, chain % 2 == 1);
            let (path, meta) = write_ckpt(&dir.0, &h);
            files.push((path, meta));
        }

        let barrier = std::sync::Barrier::new(8);
        std::thread::scope(|scope| {
            for chunk in files.chunks(3) {
                let b = &barrier;
                scope.spawn(move || {
                    b.wait();
                    for (path, meta) in chunk {
                        let f = File::open(path).unwrap();
                        append_published(path, &f, meta);
                    }
                });
            }
        });

        let lock = DirectoryLock::acquire(&dir.0).unwrap();
        let (scanned, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(scanned.len(), files.len());
        assert_eq!(stats.hits, files.len());
        assert_eq!(stats.misses, 0);
    }

    #[test]
    fn byte_cap_bounds_rewrite_and_avoids_infinite_rewrite_loop() {
        let dir = TempDir::new("byte-cap");
        let mut items = Vec::new();
        for chain in 0..20 {
            let h = make_header(chain, 0, false);
            let (path, meta) = write_ckpt(&dir.0, &h);
            let stamp = FileStamp::from_metadata(&fs::symlink_metadata(&path).unwrap());
            let name = path.file_name().unwrap().to_str().unwrap().to_owned();
            items.push((stamp, name, CompactMeta::from_raw(&meta).unwrap()));
        }
        let borrowed: Vec<(FileStamp, &str, CompactMetaRef<'_>)> = items
            .iter()
            .map(|(s, n, m)| (*s, n.as_str(), m.as_ref()))
            .collect();

        let limit = 2_000u64;
        rewrite_with_limit(&dir.0, &borrowed, limit);
        let len = fs::symlink_metadata(dir.0.join(CATALOG_NAME)).unwrap().len();
        assert!(len <= limit, "catalog size {len} exceeded cap {limit}");

        let loaded = Catalog::load_with_limit(&dir.0, limit);
        assert!(loaded.existed);
        assert!(!loaded.had_corruption);
        assert!(loaded.capped);
        assert!(!loaded.entries.is_empty());
        assert!(loaded.entries.len() < items.len());
        assert!(!loaded.needs_rewrite(
            items.len(),
            loaded.entries.len(),
            items.len() - loaded.entries.len()
        ));
        assert!(loaded.needs_rewrite(items.len(), 0, items.len()));
    }

    #[test]
    fn capped_catalog_rewrite_drops_stale_and_corrupt_entries_whose_meta_was_unbudgeted() {
        let dir = TempDir::new("capped-stale-drop");
        let ranks = ranks();
        let mut files = Vec::new();
        for chain in 0..8 {
            let h = make_header(100 + chain, 0, chain % 2 == 1);
            let (path, raw_meta) = write_ckpt(&dir.0, &h);
            let stamp = FileStamp::from_metadata(&fs::symlink_metadata(&path).unwrap());
            let name = path.file_name().unwrap().to_str().unwrap().to_owned();
            let compact = CompactMeta::from_raw(&raw_meta).unwrap();
            files.push((h, path, name, stamp, compact));
        }
        // Give records 2 and 3 step-1 children so they remain live parents after
        // in-place page-only truncation instead of being pruned as page-only leaves.
        for chain in 2..4 {
            let child = make_header(100 + chain, 1, false);
            write_ckpt(&dir.0, &child);
        }

        // Seed a `KIND_CAPPED` catalog covering records 0..8 (children omitted) where:
        // - 0, 1 have matching stamps but corrupt cached headers (`BADMAGIC`),
        // - 2, 3 have stale stamps because the `.ckpt` files are truncated in-place,
        // - 4..8 are valid matching entries.
        let mut bogus_raw = vec![0u8; HEADER_BYTES];
        bogus_raw[..8].copy_from_slice(b"BADMAGIC");
        let bogus_meta = CompactMeta::from_raw(&bogus_raw).unwrap();

        let catalog_path = dir.0.join(CATALOG_NAME);
        let mut cat_file = create_new_nofollow(&catalog_path).unwrap();
        write_file_header(&mut cat_file).unwrap();
        let mut frame = Vec::new();
        for (i, (_, _, name, stamp, compact)) in files.iter().enumerate() {
            let meta = if i < 2 { &bogus_meta } else { compact };
            assert!(encode_full_frame(&mut frame, *stamp, name, meta.as_ref()));
            cat_file.write_all(&frame).unwrap();
        }
        encode_capped_frame(&mut frame);
        cat_file.write_all(&frame).unwrap();
        drop(cat_file);

        // Truncate records 2 and 3 to page-only so their on-disk stamps differ
        // from the cached stamps in `.catalog`.
        for (h, path, _, _, _) in &files[2..4] {
            let f = File::options().write(true).open(path).unwrap();
            f.set_len(h.row_segment).unwrap();
        }

        // First scan: `catalog.is_capped()` is true, so `miss_meta_budget` is
        // `None` and every changed miss returns `meta = None`. Because 4 of 8
        // cached entries missed (>25%), `needs_rewrite` triggers. The rewrite
        // must drop the stale/corrupt entries 0..4 instead of copying them back
        // from `catalog.entries`.
        let lock = DirectoryLock::acquire(&dir.0).unwrap();
        let (first, first_stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(first.len(), 10);
        assert_eq!(first_stats.hits, 4);
        assert_eq!(first_stats.misses, 6);
        for (i, (h, _, _, _, _)) in files.iter().enumerate() {
            let scanned = first.iter().find(|r| r.header.key == h.key).unwrap();
            assert_eq!(scanned.row, !(2..4).contains(&i));
        }

        let after_first = Catalog::load(&dir.0);
        assert!(after_first.existed);
        assert!(!after_first.had_corruption);
        assert_eq!(after_first.entries.len(), 4);
        for (h, _, name, _, _) in &files[0..4] {
            assert!(
                after_first.entry(h.key).is_none(),
                "stale or corrupt changed miss {name} must not be re-emitted into .catalog"
            );
        }
        for (h, _, _, _, _) in &files[4..8] {
            assert!(after_first.entry(h.key).is_some());
        }

        // Second scan heals the uncapped catalog with fresh metadata for the
        // remaining 6 records; third scan hits all 10 with zero misses.
        let (_, second_stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(second_stats.hits, 4);
        assert_eq!(second_stats.misses, 6);

        let (third, third_stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(third.len(), 10);
        assert_eq!(third_stats.hits, 10);
        assert_eq!(third_stats.misses, 0);
    }

    #[test]
    fn disk_thread_write_record_write_packed_and_truncate_populate_catalog() {
        let dir = TempDir::new("disk-thread-e2e");
        let ranks = ranks();
        let mut disk = DiskThread::start("catalog-e2e").unwrap();
        let wait_one = |disk: &DiskThread| {
            let mut replies = Vec::new();
            while replies.is_empty() {
                disk.poll(&mut replies);
                if replies.is_empty() {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            replies.pop().unwrap()
        };

        let h0 = make_header(50, 0, false);
        let h0_len = h0.length_with_row();
        let mut h0_buf = vec![0u8; h0_len as usize];
        h0_buf[..HEADER_BYTES].copy_from_slice(&h0.encode().unwrap());
        let p0 = dir.0.join(file_name(&h0.key));
        let tmp0 = dir.0.join(".tmp-h0.tmp");
        disk.submit(Job::write_record(
            crate::store::JobId(1),
            tmp0,
            0,
            &h0_buf,
            Some((p0.clone(), h0_len)),
        ))
        .unwrap();
        assert!(wait_one(&disk).result.is_ok());

        let h1 = make_header(50, 1, true);
        let p1 = dir.0.join(file_name(&h1.key));
        let tmp1 = dir.0.join(".tmp-h1.tmp");
        let meta1 = h1.packed_metadata().unwrap();
        let payload1 = vec![0xABu8; (h1.length_with_row() as usize) - meta1.len()];
        disk.submit(Job::WritePacked {
            id: crate::store::JobId(2),
            temporary: tmp1,
            path: p1.clone(),
            header: h1.clone(),
            metadata: meta1,
            payloads: PackedPayload::Owned(vec![payload1]),
            sync: false,
        })
        .unwrap();
        assert!(wait_one(&disk).result.is_ok());

        disk.submit(Job::Truncate {
            id: crate::store::JobId(3),
            path: p0.clone(),
            length: h0.row_segment,
        })
        .unwrap();
        assert!(wait_one(&disk).result.is_ok());
        disk.close().unwrap();

        let lock = DirectoryLock::acquire(&dir.0).unwrap();
        let (scanned, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(scanned.len(), 2);
        assert_eq!(stats.hits, 2);
        assert_eq!(stats.misses, 0);
        assert!(!scanned[0].row);
        assert!(scanned[1].row);
    }

    #[test]
    fn catalog_tmp_leftover_does_not_fail_scan_and_gets_cleaned() {
        let dir = TempDir::new("catalog-tmp");
        let ranks = ranks();
        let h0 = make_header(70, 0, false);
        write_ckpt(&dir.0, &h0);
        let tmp = dir.0.join(CATALOG_TEMP_NAME);
        let mut f = File::create(&tmp).unwrap();
        f.write_all(b"partial").unwrap();
        drop(f);

        let lock = DirectoryLock::acquire(&dir.0).unwrap();
        let (scanned, _) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(scanned.len(), 1);
        assert!(!tmp.exists());
    }
}
