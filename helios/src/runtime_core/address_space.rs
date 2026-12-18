/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The GPU virtual address space that fixed-address reservations must fit.
//!
//! Under WDDM, `cuMemAddressReserve` with a fixed address outside the adapter's
//! GPU virtual address space does not return. WDDM reports the address width
//! through `D3DKMTQueryAdapterInfo` (`KMTQAITYPE_QUERY_GPUMMU_CAPS`) for the
//! adapter whose LUID CUDA reports for the device, so fixed reservations are
//! checked against it before they are requested. Where the width is unknown
//! (Linux, or a failed query), no check applies.

use std::ffi::c_int;

/// GPU virtual address width of a CUDA device's WDDM adapter, in bits.
///
/// Returns `None` when the width is unavailable. The CUDA driver must be
/// initialized.
#[cfg(windows)]
pub fn virtual_address_bits(device: c_int) -> Option<u32> {
    super::wddm::Adapter::open(device)?.virtual_address_bits()
}

/// GPU virtual address width of a CUDA device; unknown outside WDDM.
#[cfg(not(windows))]
pub fn virtual_address_bits(_device: c_int) -> Option<u32> {
    None
}

/// Rejects a fixed reservation of `[address, address + nbytes)` that does not
/// fit a GPU virtual address space of `bits` bits. `what` names the
/// reservation in the error.
pub fn check_fits(what: &str, address: u64, nbytes: u64, bits: Option<u32>) -> Result<(), String> {
    let Some(bits) = bits else {
        return Ok(());
    };
    let limit = 1u64 << bits;
    match address.checked_add(nbytes) {
        Some(end) if end <= limit => Ok(()),
        _ => Err(format!(
            "{what} {address:#x}+{nbytes:#x} exceeds the GPU's {bits}-bit virtual address space \
             (ends at {limit:#x}); CUDA would not return from reserving it"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reservations_fit_or_name_the_limit() {
        assert_eq!(
            check_fits("window", 0x40_0000_0000, 1 << 36, Some(40)),
            Ok(())
        );
        assert_eq!(
            check_fits("window", (1 << 40) - 4096, 4096, Some(40)),
            Ok(())
        );
        let error = check_fits("device window", 0x400_0000_0000, 1 << 40, Some(40)).unwrap_err();
        assert!(
            error.contains("device window 0x40000000000+0x10000000000"),
            "{error}"
        );
        assert!(error.contains("40-bit"), "{error}");
        assert!(check_fits("window", u64::MAX, 2, Some(48)).is_err());
        assert_eq!(check_fits("window", u64::MAX - 1, 1, None), Ok(()));
    }
}
