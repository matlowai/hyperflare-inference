/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Sequential Kani verification harnesses for `AsyncTransfer` layout, extent, pool-sizing,
//! and command bounds/alignment validators.

use super::ring::{
    BOUNCE_HOST_OFFSET, COMMAND_BYTES, COMPLETION_ERROR_BIT, ErrorCode, ExtentEntry, HEADER_BYTES,
    MAX_RING_CAPACITY, MIN_ALIGNMENT, MIN_RING_CAPACITY, NO_COMPLETION_SLOT, Opcode, Priority,
    TransferCommand, ValidatedCommand, completion_error_sentinel, resolve_pool_bytes,
    validate_command, validate_control_layout, validate_extent_entry,
};

#[kani::proof]
fn control_layout_matches_u128_oracle() {
    let control_bytes: u64 = kani::any();
    let ring_capacity: u32 = kani::any();
    let completion_slots: u32 = kani::any();
    let alignment: u32 = kani::any();

    let got = validate_control_layout(control_bytes, ring_capacity, completion_slots, alignment);

    let ring_ok = ring_capacity >= MIN_RING_CAPACITY
        && ring_capacity <= MAX_RING_CAPACITY
        && ring_capacity.is_power_of_two();
    let slots_ok = completion_slots > 0 && completion_slots != NO_COMPLETION_SLOT;
    let align_ok = alignment >= MIN_ALIGNMENT && alignment.is_power_of_two();
    let needed: u128 = (HEADER_BYTES as u128)
        + (ring_capacity as u128) * (COMMAND_BYTES as u128)
        + (completion_slots as u128) * 8u128;
    let expected = ring_ok && slots_ok && align_ok && (control_bytes as u128) >= needed;

    assert_eq!(got, expected);
}

#[kani::proof]
fn extent_entry_matches_u128_oracle() {
    let seg_idx: u32 = kani::any();
    let seg_count: u32 = kani::any();
    let offset: u64 = kani::any();
    let nbytes: u64 = kani::any();
    let seg_nbytes: u64 = kani::any();
    let alignment: u32 = kani::any();

    let got = validate_extent_entry(seg_idx, seg_count, offset, nbytes, seg_nbytes, alignment);

    let align_ok = alignment >= MIN_ALIGNMENT && alignment.is_power_of_two();
    let expected = align_ok
        && seg_idx < seg_count
        && nbytes > 0
        && (offset % (alignment as u64)) == 0
        && (nbytes % (alignment as u64)) == 0
        && (offset as u128) + (nbytes as u128) <= (seg_nbytes as u128);

    assert_eq!(got, expected);
}

#[kani::proof]
fn resolve_pool_bytes_is_aligned_and_bounded() {
    let available: u64 = kani::any();
    let has_cap: bool = kani::any();
    let cap: u64 = kani::any();
    let max_pool: u64 = kani::any();
    let alignment: u64 = kani::any();
    let requested = if has_cap { Some(cap) } else { None };

    let got = resolve_pool_bytes(available, requested, max_pool, alignment);

    if alignment == 0 || !alignment.is_power_of_two() || max_pool == 0 {
        assert_eq!(got, 0);
    } else {
        assert_eq!(got % alignment, 0);
        assert!(got <= available);
        assert!(got <= max_pool);
        if let Some(c) = requested {
            assert!(got <= c);
        }
        // Maximality: adding one alignment granule must exceed at least one bound (or overflow).
        let next = (got as u128) + (alignment as u128);
        let limit = match requested {
            Some(c) => (available.min(max_pool).min(c)) as u128,
            None => (available.min(max_pool)) as u128,
        };
        assert!(next > limit);
    }
}

#[kani::proof]
fn validate_command_guarantees_bounds_and_alignment_for_all_inputs() {
    let ext0 = ExtentEntry {
        file_index: kani::any(),
        offset: kani::any(),
        nbytes: kani::any(),
    };
    let ext1 = ExtentEntry {
        file_index: kani::any(),
        offset: kani::any(),
        nbytes: kani::any(),
    };
    let use_two: bool = kani::any();
    let extents_arr = [ext0, ext1];
    let extents: &[ExtentEntry] = if use_two {
        &extents_arr
    } else {
        &extents_arr[..1]
    };

    let cmd = TransferCommand {
        opcode: kani::any(),
        priority: kani::any(),
        extent_id: kani::any(),
        completion_slot: kani::any(),
        host_offset: kani::any(),
        device_offset: kani::any(),
        nbytes: kani::any(),
        epoch: kani::any(),
        signal_value: kani::any(),
        _reserved: kani::any(),
    };
    let host_pool_bytes: u64 = kani::any();
    let device_pool_bytes: u64 = kani::any();
    let completion_slots: u32 = kani::any();
    let alignment: u32 = kani::any();
    let bounce_slot_bytes: u64 = kani::any();

    match validate_command(
        &cmd,
        extents,
        host_pool_bytes,
        device_pool_bytes,
        completion_slots,
        alignment,
        bounce_slot_bytes,
    ) {
        Ok(ValidatedCommand::CancelEpoch {
            completion_slot,
            signal_value,
            ..
        }) => {
            assert_eq!(cmd.opcode, Opcode::CancelEpoch as u32);
            if let Some(slot) = completion_slot {
                assert!(slot < completion_slots);
                assert_eq!(signal_value & COMPLETION_ERROR_BIT, 0);
                assert_ne!(
                    signal_value,
                    completion_error_sentinel(ErrorCode::IoFailure)
                );
                assert_ne!(
                    signal_value,
                    completion_error_sentinel(ErrorCode::CudaFailure)
                );
            } else {
                assert_eq!(cmd.completion_slot, NO_COMPLETION_SLOT);
            }
        }
        Ok(ValidatedCommand::DiskToHost {
            priority,
            extent,
            host_offset,
            completion_slot,
            signal_value,
            ..
        }) => {
            assert_eq!(cmd.opcode, Opcode::DiskToHost as u32);
            assert!(Priority::from_u32(cmd.priority) == Some(priority));
            assert!(alignment >= MIN_ALIGNMENT && alignment.is_power_of_two());
            assert!((cmd.extent_id as usize) < extents.len());
            assert!(extent.nbytes > 0);
            assert_eq!(host_offset % (alignment as u64), 0);
            assert_eq!(extent.nbytes % (alignment as u64), 0);
            assert!((host_offset as u128) + (extent.nbytes as u128) <= (host_pool_bytes as u128));
            if let Some(slot) = completion_slot {
                assert!(slot < completion_slots);
                assert_eq!(signal_value & COMPLETION_ERROR_BIT, 0);
            }
        }
        Ok(ValidatedCommand::HostToDev {
            priority,
            host_offset,
            device_offset,
            nbytes,
            completion_slot,
            signal_value,
            ..
        }) => {
            assert_eq!(cmd.opcode, Opcode::HostToDev as u32);
            assert!(Priority::from_u32(cmd.priority) == Some(priority));
            assert!(nbytes > 0);
            assert!((host_offset as u128) + (nbytes as u128) <= (host_pool_bytes as u128));
            assert!((device_offset as u128) + (nbytes as u128) <= (device_pool_bytes as u128));
            if let Some(slot) = completion_slot {
                assert!(slot < completion_slots);
                assert_eq!(signal_value & COMPLETION_ERROR_BIT, 0);
            }
        }
        Ok(ValidatedCommand::DevToHost {
            priority,
            host_offset,
            device_offset,
            nbytes,
            completion_slot,
            signal_value,
            ..
        }) => {
            assert_eq!(cmd.opcode, Opcode::DevToHost as u32);
            assert!(Priority::from_u32(cmd.priority) == Some(priority));
            assert!(alignment >= MIN_ALIGNMENT && alignment.is_power_of_two());
            assert!(nbytes > 0);
            assert!((host_offset as u128) + (nbytes as u128) <= (host_pool_bytes as u128));
            assert!((device_offset as u128) + (nbytes as u128) <= (device_pool_bytes as u128));
            if let Some(slot) = completion_slot {
                assert!(slot < completion_slots);
                assert_eq!(signal_value & COMPLETION_ERROR_BIT, 0);
            }
        }
        Ok(ValidatedCommand::DiskToDev {
            priority,
            extent,
            host_offset,
            device_offset,
            completion_slot,
            signal_value,
            ..
        }) => {
            assert_eq!(cmd.opcode, Opcode::DiskToDev as u32);
            assert!(Priority::from_u32(cmd.priority) == Some(priority));
            assert!(alignment >= MIN_ALIGNMENT && alignment.is_power_of_two());
            assert!((cmd.extent_id as usize) < extents.len());
            assert!(extent.nbytes > 0);
            assert_eq!(extent.nbytes % (alignment as u64), 0);
            match host_offset {
                None => {
                    assert_eq!(cmd.host_offset, BOUNCE_HOST_OFFSET);
                    assert!(extent.nbytes <= bounce_slot_bytes);
                }
                Some(off) => {
                    assert_eq!(off % (alignment as u64), 0);
                    assert!((off as u128) + (extent.nbytes as u128) <= (host_pool_bytes as u128));
                }
            }
            assert!((device_offset as u128) + (extent.nbytes as u128) <= (device_pool_bytes as u128));
            if let Some(slot) = completion_slot {
                assert!(slot < completion_slots);
                assert_eq!(signal_value & COMPLETION_ERROR_BIT, 0);
            }
        }
        Err(code) => {
            assert_ne!(code, ErrorCode::Ok);
        }
    }
}

#[kani::proof]
fn bounce_pool_geometry_never_exceeds_reserved_bound() {
    let max_extent: u64 = kani::any();
    let alignment: u32 = kani::any();

    let (slots, slot_bytes) =
        super::worker::bounce_pool_geometry_for_host(max_extent, alignment, u64::MAX);
    let max_pool = super::worker::max_bounce_pool_bytes_for_host(alignment, u64::MAX);
    let total = (slots as u128) * (slot_bytes as u128);

    assert!(total <= max_pool as u128);
    if slots > 0 {
        let align = u64::from(alignment);
        assert!(align > 0 && align.is_power_of_two());
        assert!(slot_bytes >= max_extent);
        assert!(slot_bytes % align == 0);
        assert!(slot_bytes <= super::worker::MAX_BOUNCE_SLOT_BYTES);
    } else {
        assert_eq!(slot_bytes, 0);
    }
}

#[kani::proof]
fn bounce_pool_geometry_for_host_never_exceeds_reserved_bound() {
    let max_extent: u64 = kani::any();
    let alignment: u32 = kani::any();
    let total_host_ram: u64 = kani::any();

    let (slots, slot_bytes) =
        super::worker::bounce_pool_geometry_for_host(max_extent, alignment, total_host_ram);
    let max_pool = super::worker::max_bounce_pool_bytes_for_host(alignment, total_host_ram);
    let total = (slots as u128) * (slot_bytes as u128);

    assert!(total <= max_pool as u128);
    if total_host_ram > 0 && total_host_ram < super::worker::LOW_RAM_THRESHOLD_BYTES {
        assert!(max_pool <= super::worker::LOW_RAM_MAX_BOUNCE_POOL_BYTES);
    } else {
        assert!(max_pool <= super::worker::MAX_BOUNCE_POOL_BYTES);
    }
    if slots > 0 {
        let align = u64::from(alignment);
        assert!(align > 0 && align.is_power_of_two());
        assert!(slot_bytes >= max_extent);
        assert!(slot_bytes % align == 0);
        assert!(slot_bytes <= super::worker::MAX_BOUNCE_SLOT_BYTES);
        assert!(slot_bytes <= max_pool);
    } else {
        assert_eq!(slot_bytes, 0);
    }
}
