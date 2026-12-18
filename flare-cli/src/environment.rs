//! Terminal launcher process policy.
use std::ffi::OsStr;

pub use flare::environment::{home_directory, visibility};

const MULTI_GPU_DEFAULT_MAX_CONNECTIONS: &str = "32";

/// Returns the default `CUDA_DEVICE_MAX_CONNECTIONS` value for `devices`, or
/// `None` when a single GPU is selected or the caller already set a non-empty
/// value.
///
/// Multi-GPU launches that instantiate priority-scheduled captured graphs
/// alongside concurrent PCIe DMA copy-engine channels can alias hardware queues
/// under CUDA's default 8 connections; defaulting to 32 prevents queue aliasing
/// while preserving explicit non-empty caller values.
fn default_max_connections(devices: &[i32], inherited: Option<&OsStr>) -> Option<&'static str> {
    let has_explicit = inherited.is_some_and(|value| !value.to_string_lossy().trim().is_empty());
    if devices.len() > 1 && !has_explicit {
        Some(MULTI_GPU_DEFAULT_MAX_CONNECTIONS)
    } else {
        None
    }
}

pub fn configure(devices: &[i32]) -> Result<(), Box<dyn std::error::Error>> {
    let inherited = match std::env::var("CUDA_VISIBLE_DEVICES") {
        Ok(value) => Some(value),
        Err(std::env::VarError::NotPresent) => None,
        Err(error) => return Err(error.into()),
    };
    let selected = visibility(devices, inherited.as_deref())?;
    let inherited_max_connections = std::env::var_os("CUDA_DEVICE_MAX_CONNECTIONS");
    let max_connections = default_max_connections(devices, inherited_max_connections.as_deref());
    // SAFETY: Called once from main before driver initialization or worker startup.
    unsafe {
        std::env::set_var("CUDA_VISIBLE_DEVICES", selected);
        std::env::set_var("CUDA_FORCE_PRELOAD_LIBRARIES", "0");
        std::env::set_var("CUDA_DISABLE_JIT", "1");
        if let Some(connections) = max_connections {
            std::env::set_var("CUDA_DEVICE_MAX_CONNECTIONS", connections);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_or_empty_device_selection_leaves_max_connections_unset() {
        assert_eq!(default_max_connections(&[], None), None);
        assert_eq!(default_max_connections(&[0], None), None);
        assert_eq!(default_max_connections(&[0], Some(OsStr::new(""))), None);
        assert_eq!(default_max_connections(&[0], Some(OsStr::new("8"))), None);
    }

    #[test]
    fn multi_gpu_selection_defaults_max_connections_to_32_when_unset_or_blank() {
        assert_eq!(default_max_connections(&[0, 1], None), Some("32"));
        assert_eq!(default_max_connections(&[0, 1, 2], None), Some("32"));
        assert_eq!(
            default_max_connections(&[0, 1], Some(OsStr::new(""))),
            Some("32")
        );
        assert_eq!(
            default_max_connections(&[0, 1, 2], Some(OsStr::new("   \t "))),
            Some("32")
        );
    }

    #[test]
    fn multi_gpu_selection_preserves_explicit_max_connections() {
        assert_eq!(
            default_max_connections(&[0, 1, 2], Some(OsStr::new("8"))),
            None
        );
        assert_eq!(
            default_max_connections(&[0, 1, 2], Some(OsStr::new("16"))),
            None
        );
        assert_eq!(
            default_max_connections(&[0, 1], Some(OsStr::new("32"))),
            None
        );
    }
}
