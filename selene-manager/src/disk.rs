/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use crate::{
    Result, invalid,
    record::{self, Descriptor},
};
use flare_eos::direct_update_file as open;
use flare_selene::shared::record::Header;
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

pub use flare_selene::shared::record::DirectoryLock as RootLock;

pub struct DiskExtent {
    pub path: PathBuf,
    retired: AtomicBool,
}
impl DiskExtent {
    pub fn new(path: PathBuf) -> Self {
        Self {
            path,
            retired: AtomicBool::new(false),
        }
    }
    pub fn reader(&self) -> Result<Arc<File>> {
        open(&self.path, false).map(Arc::new)
    }
    pub fn keep(&self) {
        self.retired.store(false, Ordering::Release);
    }
    pub fn retire(&self) {
        self.retired.store(true, Ordering::Release);
    }
}
impl Drop for DiskExtent {
    fn drop(&mut self) {
        if self.retired.load(Ordering::Acquire) {
            let _ = fs::remove_file(&self.path);
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
pub use flare_selene::shared::disk::{Faults, IoGate};
pub struct RecoveredRecord {
    pub header: Header,
    pub row: bool,
    pub modified: std::time::SystemTime,
    pub extent: Arc<DiskExtent>,
}

pub struct Recovered {
    pub descriptor: Descriptor,
    pub records: Vec<RecoveredRecord>,
}

pub fn recover(root: &Path, pool_name: &str) -> Result<Vec<Recovered>> {
    use flare_selene::shared::record::{DirectoryLock, directory_name, scan};
    let mut namespaces = Vec::new();
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let directory = entry.path();
        let lock = DirectoryLock::acquire(&directory).map_err(|e| invalid(e.to_string()))?;
        let mut header = None;
        for entry in fs::read_dir(&directory)? {
            let entry = entry?;
            if !entry.file_type()?.is_file()
                || entry.path().extension().is_none_or(|e| e != "ckpt")
            {
                continue;
            }
            let file = match flare_selene::shared::record::open_read_nofollow_nonblock(&entry.path())
            {
                Ok(f) => f,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                #[cfg(unix)]
                Err(e) if e.raw_os_error() == Some(libc::ELOOP) => continue,
                Err(e) => return Err(e),
            };
            if !file.metadata()?.is_file() {
                continue;
            }
            let block = match Header::read_metadata(file) {
                Ok(block) => block,
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::UnexpectedEof | io::ErrorKind::InvalidData
                    ) =>
                {
                    continue;
                }
                Err(e) => return Err(e),
            };
            if let Ok(value) = Header::decode(&block) {
                if entry.file_name().to_str().and_then(record::parse_file_name) == Some(value.key)
                    && entry.path().parent().unwrap().file_name().unwrap()
                        == directory_name(&value.identity, &value.fingerprint).as_str()
                {
                    header = Some(value);
                    break;
                }
            }
        }
        let identity = header.as_ref().map_or([0; 32], |h| h.identity);
        let fingerprint = header.as_ref().map_or([0; 16], |h| h.fingerprint);
        let records = scan(
            &lock,
            &identity,
            &fingerprint,
            header.as_ref().map_or(0, |h| h.page_tokens),
            header.as_ref().map_or(&[], |h| h.ranks.as_slice()),
        )
        .map_err(|e| invalid(e.to_string()))?;
        if let Some(header) = header {
            namespaces.push(Recovered {
                descriptor: Descriptor {
                    identity,
                    fingerprint,
                    page_tokens: header.page_tokens,
                    ranks: header.ranks,
                    pool_name: pool_name.to_owned(),
                },
                records: records
                    .into_iter()
                    .map(|r| RecoveredRecord {
                        header: r.header,
                        row: r.row,
                        modified: r.modified,
                        extent: Arc::new(DiskExtent::new(r.path)),
                    })
                    .collect(),
            });
        }
    }
    Ok(namespaces)
}

static PROBE_SEQ: AtomicU64 = AtomicU64::new(0);
const MAX_PROBE_ATTEMPTS: usize = 16;

#[repr(C, align(4096))]
struct DirectBlock([u8; 4096]);

struct ProbeGuard(Option<PathBuf>);

impl Drop for ProbeGuard {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = fs::remove_file(path);
        }
    }
}

fn is_direct_unsupported(error: &io::Error) -> bool {
    matches!(error.raw_os_error(), Some(libc::EINVAL | libc::EOPNOTSUPP))
}

fn classify_direct_error(error: io::Error) -> io::Error {
    if is_direct_unsupported(&error) {
        invalid("the filesystem refuses direct I/O (O_DIRECT)")
    } else {
        error
    }
}

fn create_probe_file(probe: &Path) -> io::Result<()> {
    use std::os::unix::fs::OpenOptionsExt;
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(probe)?;
    Ok(())
}

/// Verify that `root` supports 4096-byte `O_DIRECT` writes and reads before serving.
pub fn probe_direct_io(root: &Path) -> Result<()> {
    probe_direct_io_with(root, open)
}

pub(crate) fn probe_direct_io_with(
    root: &Path,
    open_direct: impl Fn(&Path, bool) -> io::Result<File>,
) -> Result<()> {
    for attempt in 0..MAX_PROBE_ATTEMPTS {
        let seq = PROBE_SEQ.fetch_add(1, Ordering::Relaxed);
        let probe = root.join(format!(
            ".selene-odirect-probe-{}-{seq}",
            std::process::id()
        ));
        match create_probe_file(&probe) {
            Ok(()) => return probe_created_file(&probe, &open_direct),
            Err(error)
                if error.kind() == io::ErrorKind::AlreadyExists
                    && attempt + 1 < MAX_PROBE_ATTEMPTS =>
            {
                continue;
            }
            Err(error) => return Err(error),
        }
    }
    unreachable!("MAX_PROBE_ATTEMPTS is nonzero")
}

#[cfg(test)]
pub(crate) fn probe_direct_io_at(
    probe: &Path,
    open_direct: impl Fn(&Path, bool) -> io::Result<File>,
) -> Result<()> {
    create_probe_file(probe)?;
    probe_created_file(probe, &open_direct)
}

fn probe_created_file(
    probe: &Path,
    open_direct: &impl Fn(&Path, bool) -> io::Result<File>,
) -> Result<()> {
    // Arm cleanup immediately after exclusive creation so an EINVAL/EOPNOTSUPP
    // from open(O_DIRECT) or any mid-probe I/O failure always unlinks the file.
    let mut guard = ProbeGuard(Some(probe.to_path_buf()));

    let mut writer = open_direct(probe, true).map_err(classify_direct_error)?;
    let write_block = Box::new(DirectBlock([0x5a; 4096]));
    writer
        .write_all(&write_block.0)
        .map_err(classify_direct_error)?;
    drop(writer);

    let mut reader = open_direct(probe, false).map_err(classify_direct_error)?;
    let mut read_block = Box::new(DirectBlock([0; 4096]));
    reader
        .read_exact(&mut read_block.0)
        .map_err(classify_direct_error)?;
    drop(reader);

    if read_block.0 != write_block.0 {
        return Err(invalid("direct I/O probe read mismatch"));
    }

    match fs::remove_file(probe) {
        Ok(()) => {
            guard.0 = None;
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            guard.0 = None;
        }
        Err(error) => return Err(error),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::symlink;

    struct TempDir(PathBuf);

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn temp_probe_dir(label: &str) -> TempDir {
        let base = std::env::var_os("FLARE_OFFLOAD_TEST_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let dir = base.join(format!(
            "selene-odirect-test-{}-{label}-{}",
            std::process::id(),
            PROBE_SEQ.fetch_add(1, Ordering::Relaxed),
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }

    #[test]
    fn probe_direct_io_round_trips_with_odirect_flag_and_cleans_up() {
        let dir = temp_probe_dir("roundtrip");
        let checked = std::cell::Cell::new(0u32);
        let result = probe_direct_io_with(&dir.0, |path, write| {
            let file = open(path, write)?;
            // SAFETY: `file` is an open descriptor owned by this scope.
            let flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFL) };
            assert!(flags >= 0, "fcntl(F_GETFL) failed");
            assert_ne!(flags & libc::O_DIRECT, 0, "expected O_DIRECT flag");
            checked.set(checked.get() + 1);
            Ok(file)
        });
        match result {
            Ok(()) => {
                assert_eq!(
                    checked.get(),
                    2,
                    "expected both write and read O_DIRECT opens"
                );
            }
            Err(err) if err.to_string().contains("refuses direct I/O (O_DIRECT)") => {
                eprintln!(
                    "skipping round-trip assertion: {} refuses O_DIRECT",
                    dir.0.display()
                );
            }
            Err(err) => panic!("unexpected probe error: {err}"),
        }
        let remaining: Vec<_> = fs::read_dir(&dir.0).unwrap().collect();
        assert!(remaining.is_empty(), "leftover files: {remaining:?}");
    }

    #[test]
    fn probe_direct_io_classifies_unsupported_and_cleans_up_created_file() {
        let dir = temp_probe_dir("unsupported");
        for code in [libc::EINVAL, libc::EOPNOTSUPP] {
            let probe = dir.0.join(format!(".probe-open-{code}"));
            let err = probe_direct_io_at(&probe, |path, write| {
                assert!(write);
                assert!(
                    path.exists(),
                    "probe file must exist before open_direct runs"
                );
                Err(io::Error::from_raw_os_error(code))
            })
            .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
            assert!(err.to_string().contains("O_DIRECT"), "{err}");
            assert!(
                !probe.exists(),
                "probe file must be unlinked even when open(O_DIRECT) fails"
            );
        }

        // Write failure (read-only fd passed for writer -> EBADF) must still clean up.
        let probe = dir.0.join(".probe-write-fail");
        let err = probe_direct_io_at(&probe, |path, write| {
            assert!(write);
            File::open(path)
        })
        .unwrap_err();
        assert_eq!(err.raw_os_error(), Some(libc::EBADF));
        assert!(!err.to_string().contains("O_DIRECT"), "{err}");
        assert!(
            !probe.exists(),
            "probe file must be removed on write failure"
        );

        // Read-open failure after successful write must classify and clean up.
        let probe = dir.0.join(".probe-read-fail");
        let err = probe_direct_io_at(&probe, |path, write| {
            if write {
                fs::OpenOptions::new().read(true).write(true).open(path)
            } else {
                Err(io::Error::from_raw_os_error(libc::EINVAL))
            }
        })
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("O_DIRECT"), "{err}");
        assert!(
            !probe.exists(),
            "probe file must be removed on read failure"
        );

        // Read content mismatch must fail with InvalidData and clean up.
        let probe = dir.0.join(".probe-mismatch");
        let err = probe_direct_io_at(&probe, |path, write| {
            if write {
                fs::OpenOptions::new().read(true).write(true).open(path)
            } else {
                fs::write(path, [0xa5; 4096])?;
                File::open(path)
            }
        })
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("mismatch"), "{err}");
        assert!(
            !probe.exists(),
            "probe file must be removed on read mismatch"
        );
    }

    #[test]
    fn probe_direct_io_preserves_other_errors() {
        let dir = temp_probe_dir("other-err");
        let probe = dir.0.join(".probe-eacces");
        let err = probe_direct_io_at(&probe, |_, _| {
            Err(io::Error::from_raw_os_error(libc::EACCES))
        })
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        assert!(!err.to_string().contains("O_DIRECT"), "{err}");
        assert!(!probe.exists());

        // Synthetic InvalidInput without EINVAL/EOPNOTSUPP errno is not misclassified.
        let probe = dir.0.join(".probe-synthetic-invalid");
        let err = probe_direct_io_at(&probe, |_, _| {
            Err(io::Error::new(io::ErrorKind::InvalidInput, "synthetic"))
        })
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(!err.to_string().contains("O_DIRECT"), "{err}");
        assert!(!probe.exists());
    }

    #[test]
    fn probe_direct_io_refuses_preexisting_symlink_and_retries_past_collision() {
        let dir = temp_probe_dir("symlink");
        let target = dir.0.join("target");
        fs::write(&target, b"keep").unwrap();
        let link = dir.0.join(".probe-link");
        symlink(&target, &link).unwrap();

        let err = probe_direct_io_at(&link, open).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
        assert!(!err.to_string().contains("O_DIRECT"), "{err}");
        assert!(
            fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(fs::read(&target).unwrap(), b"keep");

        // Pre-occupying the next sequence filename with a symlink must not break
        // probe_direct_io_with; it retries the next sequence number and leaves the link intact.
        let occupied = dir.0.join(format!(
            ".selene-odirect-probe-{}-{}",
            std::process::id(),
            PROBE_SEQ.load(Ordering::Relaxed)
        ));
        symlink(&target, &occupied).unwrap();
        probe_direct_io_with(&dir.0, |path, write| {
            fs::OpenOptions::new().read(true).write(write).open(path)
        })
        .unwrap();
        assert!(
            fs::symlink_metadata(&occupied)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(fs::read(&target).unwrap(), b"keep");
    }
}
