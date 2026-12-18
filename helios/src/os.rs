/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Host operating-system operations for native serving.

pub(crate) use flare_eos::*;

/// Process-wide once-cell whose initialization stays retryable on transient errors.
/// Each static owns its own cold-path mutex so nested caches (driver wrappers calling
/// `cuda_library()`) form a strict lock hierarchy without re-entering the same lock.
pub(crate) struct RetryableOnce<T> {
    value: std::sync::OnceLock<T>,
    init: std::sync::Mutex<()>,
}

impl<T> RetryableOnce<T> {
    pub(crate) const fn new() -> Self {
        Self {
            value: std::sync::OnceLock::new(),
            init: std::sync::Mutex::new(()),
        }
    }

    pub(crate) fn get_or_try_init<E>(
        &self,
        init: impl FnOnce() -> Result<T, E>,
    ) -> Result<&T, E> {
        if let Some(value) = self.value.get() {
            return Ok(value);
        }
        let _guard = self
            .init
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(value) = self.value.get() {
            return Ok(value);
        }
        let value = init()?;
        assert!(
            self.value.set(value).is_ok(),
            "RetryableOnce initialized while holding its init mutex"
        );
        Ok(self.value.get().expect("RetryableOnce was just initialized"))
    }
}

static CUDA_LIBRARY: RetryableOnce<libloading::Library> = RetryableOnce::new();

#[cfg(target_os = "linux")]
fn open_pinned_linux_library(name: &str) -> Result<libloading::Library, libloading::Error> {
    // SAFETY: Caller supplies a valid shared library name or path. Passing `RTLD_NODELETE`
    // prevents `dlclose` from unloading the DSO mid-process even if another in-process
    // component opens and closes a separate handle (NVIDIA's `libcuda.so.1` exports
    // `INIT`/`FINI` entries without `DF_1_NODELETE`).
    unsafe {
        libloading::os::unix::Library::open(
            Some(name),
            libc::RTLD_LAZY | libc::RTLD_LOCAL | libc::RTLD_NODELETE,
        )
        .map(Into::into)
    }
}

#[cfg(target_os = "linux")]
fn open_cuda_library() -> Result<libloading::Library, libloading::Error> {
    open_pinned_linux_library("libcuda.so.1")
}

#[cfg(all(unix, not(target_os = "linux")))]
fn open_cuda_library() -> Result<libloading::Library, libloading::Error> {
    // SAFETY: Retaining the returned `Library` inside `CUDA_LIBRARY` ensures `helios`
    // never drops the handle or calls `dlclose` on it.
    unsafe { libloading::Library::new("libcuda.so.1") }
}

#[cfg(windows)]
fn open_cuda_library() -> Result<libloading::Library, libloading::Error> {
    // SAFETY: Restricting lookup to System32 prevents DLL search-order hijacking, and
    // retaining the returned `Library` inside `CUDA_LIBRARY` prevents `helios` from
    // calling `FreeLibrary` on `nvcuda.dll`.
    unsafe {
        libloading::os::windows::Library::load_with_flags(
            "nvcuda.dll",
            windows_sys::Win32::System::LibraryLoader::LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
        .map(Into::into)
    }
}

/// Load the NVIDIA CUDA driver shared library at most once and keep it pinned for the
/// lifetime of the process so production `helios` paths never drop the handle or invoke
/// `dlclose("libcuda.so.1")` / `FreeLibrary("nvcuda.dll")`.
pub(crate) fn cuda_library() -> Result<&'static libloading::Library, libloading::Error> {
    CUDA_LIBRARY.get_or_try_init(open_cuda_library)
}

#[cfg(unix)]
pub(crate) fn terminal_size() -> (usize, usize) {
    let mut size: libc::winsize = unsafe { std::mem::zeroed() };
    unsafe {
        libc::ioctl(libc::STDERR_FILENO, libc::TIOCGWINSZ, &mut size);
    }
    (
        if size.ws_col == 0 {
            80
        } else {
            size.ws_col as usize
        },
        if size.ws_row == 0 {
            24
        } else {
            size.ws_row as usize
        },
    )
}

#[cfg(windows)]
pub(crate) fn terminal_size() -> (usize, usize) {
    use windows_sys::Win32::System::Console::{
        CONSOLE_SCREEN_BUFFER_INFO, GetConsoleScreenBufferInfo, GetStdHandle, STD_ERROR_HANDLE,
    };
    let mut info: CONSOLE_SCREEN_BUFFER_INFO = unsafe { std::mem::zeroed() };
    if unsafe { GetConsoleScreenBufferInfo(GetStdHandle(STD_ERROR_HANDLE), &mut info) } == 0 {
        return (80, 24);
    }
    (
        (info.srWindow.Right - info.srWindow.Left + 1) as usize,
        (info.srWindow.Bottom - info.srWindow.Top + 1) as usize,
    )
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::ffi::CString;

    fn is_loaded(name: &str) -> bool {
        let c_name = CString::new(name).unwrap();
        // SAFETY: `RTLD_NOLOAD` queries residency without loading the DSO.
        let handle = unsafe { libc::dlopen(c_name.as_ptr(), libc::RTLD_LAZY | libc::RTLD_NOLOAD) };
        if handle.is_null() {
            false
        } else {
            // Balance the reference count increment from `RTLD_NOLOAD`.
            unsafe { libc::dlclose(handle) };
            true
        }
    }

    #[cfg(target_env = "gnu")]
    struct ProbeDirGuard(std::path::PathBuf);

    #[cfg(target_env = "gnu")]
    impl Drop for ProbeDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(self.0.join("library.so"));
            let _ = std::fs::remove_dir(&self.0);
        }
    }

    /// A fresh DSO has no pre-existing loader references, unlike a system library.
    #[cfg(target_env = "gnu")]
    fn compile_probe_library() -> ProbeDirGuard {
        use std::os::unix::fs::DirBuilderExt;
        use std::time::{SystemTime, UNIX_EPOCH};

        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let directory = std::env::temp_dir().join(format!("flare-pin-{}-{nonce}", std::process::id()));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&directory)
            .expect("create private probe directory");
        let guard = ProbeDirGuard(directory);
        let status = std::process::Command::new("cc")
            .args(["-shared", "-fPIC", "-nostdlib", "-x", "c", "/dev/null", "-o"])
            .arg(guard.0.join("library.so"))
            .status()
            .expect("`cc` is required to compile the library this test loads");
        assert!(status.success(), "compiling the probe library failed");
        guard
    }

    #[test]
    #[cfg(target_env = "gnu")]
    fn linux_pinned_library_stays_resident_after_handle_drop() {
        // glibc unmaps a shared object once its last handle closes. musl keeps every object
        // mapped because its `dlclose` does nothing, so pinning cannot be observed there.
        let directory = compile_probe_library();
        let library = directory.0.join("library.so");
        let name = library
            .to_str()
            .expect("temporary directory path must be UTF-8");

        // Negative control: the loader unloads the probe when its only handle closes, so the
        // residency check fails if `open_pinned_linux_library` stops passing `RTLD_NODELETE`.
        // SAFETY: The probe was compiled by this test and has no constructors.
        let unpinned = unsafe {
            libloading::os::unix::Library::open(Some(name), libc::RTLD_LAZY | libc::RTLD_LOCAL)
        }
        .expect("open probe library without RTLD_NODELETE");
        assert!(is_loaded(name), "probe must be visible while its handle is open");
        drop(unpinned);
        assert!(
            !is_loaded(name),
            "probe library must unload when opened without RTLD_NODELETE"
        );

        let pinned = open_pinned_linux_library(name).expect("open pinned probe library");
        drop(pinned);
        assert!(
            is_loaded(name),
            "library opened by open_pinned_linux_library must stay mapped after its handle is dropped"
        );
    }

    #[test]
    fn cuda_library_returns_same_static_handle() {
        let Ok(first) = cuda_library() else {
            // Driverless CPU host: `libcuda.so.1` is absent.
            return;
        };
        let second = cuda_library().expect("cached CUDA library must succeed");
        assert!(std::ptr::eq(first, second));
        assert!(
            is_loaded("libcuda.so.1"),
            "libcuda.so.1 must remain mapped while cached in CUDA_LIBRARY"
        );
    }
}

#[cfg(test)]
mod retryable_once_tests {
    use super::RetryableOnce;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn retryable_once_retries_after_error_and_panic_then_caches_value() {
        let cell = RetryableOnce::new();
        let attempts = AtomicUsize::new(0);

        let err = cell.get_or_try_init(|| {
            attempts.fetch_add(1, Ordering::Relaxed);
            Err::<u64, _>("transient failure")
        });
        assert_eq!(err, Err("transient failure"));

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = cell.get_or_try_init(|| -> Result<u64, &'static str> {
                attempts.fetch_add(1, Ordering::Relaxed);
                panic!("poison init mutex");
            });
        }));
        assert!(panicked.is_err());

        let first = cell
            .get_or_try_init(|| {
                attempts.fetch_add(1, Ordering::Relaxed);
                Ok::<u64, &'static str>(42)
            })
            .expect("retry after transient failure and poison must succeed");
        let second = cell
            .get_or_try_init(|| {
                attempts.fetch_add(1, Ordering::Relaxed);
                Ok::<u64, &'static str>(99)
            })
            .expect("cached lookup must return stored value");
        assert_eq!(*first, 42);
        assert!(std::ptr::eq(first, second));
        assert_eq!(attempts.load(Ordering::Relaxed), 3);
    }
}
