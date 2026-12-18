/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Process memory budgets and GPU address widths for the adapter selected by CUDA.

use std::ffi::{c_char, c_int};
use windows_sys::{
    Wdk::Graphics::Direct3D::{
        D3DKMT_CLOSEADAPTER, D3DKMT_MEMORY_SEGMENT_GROUP_NON_LOCAL, D3DKMT_OPENADAPTERFROMLUID,
        D3DKMT_QUERY_GPUMMU_CAPS, D3DKMT_QUERYADAPTERINFO, D3DKMT_QUERYVIDEOMEMORYINFO,
        D3DKMTCloseAdapter, D3DKMTOpenAdapterFromLuid, D3DKMTQueryAdapterInfo,
        D3DKMTQueryVideoMemoryInfo, KMTQAITYPE_QUERY_GPUMMU_CAPS,
    },
    Win32::{Foundation::LUID, System::Threading::GetCurrentProcess},
};

pub(super) struct Adapter {
    handle: u32,
    node_mask: u32,
}

impl Adapter {
    pub(super) fn open(device: c_int) -> Option<Self> {
        type GetLuid = unsafe extern "system" fn(*mut c_char, *mut u32, c_int) -> c_int;
        let mut luid = LUID::default();
        let mut mask = 0;
        // CUDA writes the eight-byte Windows LUID and the device's linked-adapter node mask.
        unsafe {
            let cuda = crate::os::cuda_library().ok()?;
            let get_luid = cuda.get::<GetLuid>(b"cuDeviceGetLuid\0").ok()?;
            if get_luid((&raw mut luid).cast(), &mut mask, device) != 0 {
                return None;
            }
            let mut open = D3DKMT_OPENADAPTERFROMLUID {
                AdapterLuid: luid,
                hAdapter: 0,
            };
            if D3DKMTOpenAdapterFromLuid(&mut open) != 0 {
                return None;
            }
            Some(Self {
                handle: open.hAdapter,
                node_mask: mask,
            })
        }
    }

    pub(super) fn virtual_address_bits(&self) -> Option<u32> {
        let mut caps = D3DKMT_QUERY_GPUMMU_CAPS::default();
        let mut info = D3DKMT_QUERYADAPTERINFO {
            hAdapter: self.handle,
            Type: KMTQAITYPE_QUERY_GPUMMU_CAPS,
            pPrivateDriverData: (&raw mut caps).cast(),
            PrivateDriverDataSize: std::mem::size_of_val(&caps) as u32,
        };
        let status = unsafe { D3DKMTQueryAdapterInfo(&mut info) };
        let bits = caps.Caps.VirtualAddressBitCount;
        (status == 0 && (1..64).contains(&bits)).then_some(bits)
    }

    /// Non-local budget and current usage for this process on the CUDA device's physical node.
    pub(super) fn non_local_memory(&self) -> Option<(u64, u64)> {
        if !self.node_mask.is_power_of_two() {
            return None;
        }
        let mut info = D3DKMT_QUERYVIDEOMEMORYINFO {
            hProcess: unsafe { GetCurrentProcess() },
            hAdapter: self.handle,
            PhysicalAdapterIndex: self.node_mask.trailing_zeros(),
            MemorySegmentGroup: D3DKMT_MEMORY_SEGMENT_GROUP_NON_LOCAL,
            ..Default::default()
        };
        let status = unsafe { D3DKMTQueryVideoMemoryInfo(&mut info) };
        (status == 0).then_some((info.Budget, info.CurrentUsage))
    }
}

impl Drop for Adapter {
    fn drop(&mut self) {
        unsafe {
            D3DKMTCloseAdapter(&D3DKMT_CLOSEADAPTER {
                hAdapter: self.handle,
            })
        };
    }
}
