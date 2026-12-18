/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use std::collections::HashSet;

#[cfg(unix)]
const MAX_PASSWD_BUFFER: usize = 1024 * 1024;

#[cfg(unix)]
fn validate_unix_home_path(raw: &std::ffi::OsStr) -> Option<std::path::PathBuf> {
    if raw.is_empty() {
        return None;
    }
    let path = std::path::Path::new(raw);
    if !path.is_absolute()
        || path
            .components()
            .any(|component| matches!(component, std::path::Component::ParentDir))
    {
        return None;
    }
    Some(path.to_path_buf())
}

#[cfg(unix)]
fn validate_passwd_dir(uid: libc::uid_t, raw_bytes: Option<&[u8]>) -> std::io::Result<std::path::PathBuf> {
    use std::os::unix::ffi::OsStrExt;

    if let Some(bytes) = raw_bytes
        && let Some(path) = validate_unix_home_path(std::ffi::OsStr::from_bytes(bytes))
    {
        return Ok(path);
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        format!(
            "cannot resolve home directory for UID {uid}: user database entry is not an absolute path without '..' components"
        ),
    ))
}

#[cfg(unix)]
fn lookup_passwd_home(uid: libc::uid_t) -> std::io::Result<Option<std::path::PathBuf>> {
    let mut capacity = 65536usize;
    loop {
        let mut storage = vec![0u8; capacity];
        let mut record = std::mem::MaybeUninit::<libc::passwd>::uninit();
        let mut result = std::ptr::null_mut();
        // SAFETY: getpwuid_r writes into the supplied record and backing storage.
        let status = unsafe {
            libc::getpwuid_r(
                uid,
                record.as_mut_ptr(),
                storage.as_mut_ptr().cast(),
                storage.len(),
                &mut result,
            )
        };
        if status == libc::ERANGE && capacity < MAX_PASSWD_BUFFER {
            capacity = (capacity * 2).min(MAX_PASSWD_BUFFER);
            continue;
        }
        if status != 0 {
            return Err(std::io::Error::from_raw_os_error(status));
        }
        if result.is_null() {
            return Ok(None);
        }
        // SAFETY: The passwd field points into storage, which remains live until copied.
        let dir_ptr = unsafe { (*result).pw_dir };
        let dir_bytes =
            (!dir_ptr.is_null()).then(|| unsafe { std::ffi::CStr::from_ptr(dir_ptr).to_bytes() });
        return validate_passwd_dir(uid, dir_bytes).map(Some);
    }
}

#[cfg(unix)]
fn resolve_unix_home<F, H>(
    uid: libc::uid_t,
    passwd_lookup: F,
    home_env: H,
) -> std::io::Result<std::path::PathBuf>
where
    F: FnOnce() -> std::io::Result<Option<std::path::PathBuf>>,
    H: FnOnce() -> Option<std::ffi::OsString>,
{
    if let Some(dir) = passwd_lookup()? {
        return Ok(dir);
    }
    if let Some(home) = home_env()
        && let Some(path) = validate_unix_home_path(home.as_os_str())
    {
        return Ok(path);
    }
    Err(std::io::Error::other(format!(
        "cannot resolve home directory for UID {uid}: user database has no entry and HOME is not set to an absolute path without '..' components"
    )))
}

#[cfg(unix)]
pub fn home_directory() -> std::io::Result<std::path::PathBuf> {
    // SAFETY: getuid is always safe and cannot fail.
    let uid = unsafe { libc::getuid() };
    resolve_unix_home(uid, || lookup_passwd_home(uid), || std::env::var_os("HOME"))
}

#[cfg(windows)]
pub use crate::windows::home_directory;

pub fn visibility(devices: &[i32], inherited: Option<&str>) -> Result<String, String> {
    if devices.is_empty()
        || devices.iter().any(|&device| device < 0)
        || devices.iter().collect::<HashSet<_>>().len() != devices.len()
    {
        return Err("--gpus requires distinct nonnegative device indices".into());
    }
    let Some(inherited) = inherited else {
        return Ok(devices
            .iter()
            .map(i32::to_string)
            .collect::<Vec<_>>()
            .join(","));
    };
    let visible: Vec<_> = inherited.split(',').map(str::trim).collect();
    for device in &visible {
        let index = device.parse::<u32>().is_ok();
        let uuid = device.strip_prefix("GPU-").is_some_and(|suffix| {
            !suffix.is_empty() && suffix.bytes().all(|c| c.is_ascii_hexdigit() || c == b'-')
        });
        if !index && !uuid {
            return Err("CUDA_VISIBLE_DEVICES must list device indices or GPU UUIDs".into());
        }
    }
    if visible.iter().collect::<HashSet<_>>().len() != visible.len() {
        return Err("CUDA_VISIBLE_DEVICES contains duplicate devices".into());
    }
    devices
        .iter()
        .map(|&device| {
            visible.get(device as usize).copied().ok_or_else(|| {
                format!("--gpus {device} is outside CUDA_VISIBLE_DEVICES={inherited}")
            })
        })
        .collect::<Result<Vec<_>, _>>()
        .map(|selected| selected.join(","))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_preserves_rank_order_and_inherited_visibility() {
        assert_eq!(visibility(&[4, 7], None).unwrap(), "4,7");
        assert_eq!(visibility(&[2, 0], Some("3,4,7")).unwrap(), "7,3");
        assert_eq!(visibility(&[1], Some("4,7")).unwrap(), "7");
        assert_eq!(
            visibility(&[1, 0], Some("GPU-abcdef01,GPU-12345678")).unwrap(),
            "GPU-12345678,GPU-abcdef01"
        );
    }

    #[test]
    fn invalid_selections_do_not_expand_visibility() {
        for devices in [vec![], vec![-1], vec![4, 4]] {
            assert!(visibility(&devices, None).is_err());
        }
        for mask in ["", "-1", "4,-1,7", "4,", "4,4", "GPU-", "invalid"] {
            assert!(visibility(&[0], Some(mask)).is_err(), "{mask}");
        }
        assert!(visibility(&[2], Some("4,7")).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn passwd_entry_takes_precedence_over_home_env() {
        let resolved = resolve_unix_home(
            10001,
            || validate_passwd_dir(10001, Some(b"/home/flare")).map(Some),
            || panic!("HOME must not be consulted when a passwd entry exists"),
        )
        .unwrap();
        assert_eq!(resolved, std::path::Path::new("/home/flare"));
    }

    #[cfg(unix)]
    #[test]
    fn passwd_os_error_fails_closed_without_home_fallback() {
        let err = resolve_unix_home(
            10001,
            || Err(std::io::Error::from_raw_os_error(libc::EMFILE)),
            || panic!("HOME must not be consulted on passwd OS errors"),
        )
        .unwrap_err();
        assert_eq!(err.raw_os_error(), Some(libc::EMFILE));
    }

    #[cfg(unix)]
    #[test]
    fn passwd_present_with_invalid_dir_fails_closed_without_home_fallback() {
        let cases: &[Option<&[u8]>] = &[
            None,
            Some(b""),
            Some(b"relative/home"),
            Some(b"."),
            Some(b"../home"),
            Some(b"/home/../etc"),
        ];
        for bad in cases {
            let err = resolve_unix_home(
                10001,
                || validate_passwd_dir(10001, *bad).map(Some),
                || panic!("HOME must not be consulted when passwd entry is invalid"),
            )
            .unwrap_err();
            assert_eq!(
                err.kind(),
                std::io::ErrorKind::InvalidData,
                "expected InvalidData for passwd dir {bad:?}, got {err}"
            );
            assert!(
                err.to_string()
                    .contains("cannot resolve home directory for UID 10001"),
                "unexpected error for {bad:?}: {err}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn absent_uid_falls_back_to_validated_absolute_home_env() {
        for candidate in ["/tmp/container-home", "/home/flare", "/"] {
            let resolved = resolve_unix_home(
                65432,
                || Ok(None),
                || Some(std::ffi::OsString::from(candidate)),
            )
            .unwrap();
            assert_eq!(resolved, std::path::Path::new(candidate));
        }
    }

    #[cfg(unix)]
    #[test]
    fn absent_uid_rejects_missing_empty_relative_or_parent_dir_home() {
        let err = resolve_unix_home(65432, || Ok(None), || None).unwrap_err();
        assert!(
            err.to_string().contains("without '..' components"),
            "unexpected error: {err}"
        );
        for bad in ["", "relative/home", ".", "..", "../home", "/tmp/../etc"] {
            let err = resolve_unix_home(
                65432,
                || Ok(None),
                || Some(std::ffi::OsString::from(bad)),
            )
            .unwrap_err();
            assert!(
                err.to_string()
                    .contains("cannot resolve home directory for UID 65432"),
                "expected rejection for {bad:?}, got {err}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn non_utf8_unix_home_bytes_are_preserved() {
        use std::os::unix::ffi::OsStrExt;

        let raw = b"/tmp/flare-\xff-home";
        let from_passwd = resolve_unix_home(
            10001,
            || validate_passwd_dir(10001, Some(raw)).map(Some),
            || None,
        )
        .unwrap();
        assert_eq!(from_passwd.as_os_str().as_bytes(), raw);

        let from_env = resolve_unix_home(
            65432,
            || Ok(None),
            || Some(std::ffi::OsStr::from_bytes(raw).to_os_string()),
        )
        .unwrap();
        assert_eq!(from_env.as_os_str().as_bytes(), raw);
    }

    #[cfg(unix)]
    #[test]
    fn home_directory_resolves_current_unix_uid() {
        let resolved = home_directory().expect("current Unix UID should resolve a home directory");
        assert!(
            resolved.is_absolute(),
            "expected absolute path, got {resolved:?}"
        );
        assert!(
            !resolved
                .components()
                .any(|component| matches!(component, std::path::Component::ParentDir)),
            "resolved home path must not contain '..': {resolved:?}"
        );
    }
}
