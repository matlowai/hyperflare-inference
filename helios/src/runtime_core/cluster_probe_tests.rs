/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use persistent_worker::{GreenContextPartition, PartitionRequest};

const fn scalar_attr(id: i32, scalar: u32) -> ClusterAttrSpec {
    let mut value = [0; 8];
    value[0] = scalar as u64;
    ClusterAttrSpec { id, value }
}

const PROBE_ATTRS: [ClusterAttrSpec; 3] = [
    scalar_attr(CU_LAUNCH_ATTRIBUTE_COOPERATIVE, 1),
    scalar_attr(CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE, 0),
    scalar_attr(CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 50),
];

fn probe_shape(stream: Handle, width: u32) -> ClusterLaunchShape<'static> {
    let mut cluster = scalar_attr(CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION, width);
    cluster.value[0] |= 1 << 32;
    cluster.value[1] = 1;
    ClusterLaunchShape {
        // Query a grid larger than either resident capacity. A single cluster can
        // return the same grid-limited active count for both resource sets.
        grid: [65536, 1, 1],
        block: [1024, 1, 1],
        shared: 0,
        stream,
        cluster_attr: Some(cluster),
        extra_attrs: &PROBE_ATTRS,
        query_potential: true,
    }
}

/// The module and function belong to `primary`; the current context determines
/// which resource set a null-stream occupancy query (including a retry) uses.
/// No kernel work is submitted, and this returns with the primary context current.
pub(super) unsafe fn check_partition_occupancy(
    driver: &Driver,
    primary: Handle,
    partition: &GreenContextPartition,
    width: u32,
) {
    unsafe {
        let set_current = |context| {
            driver.check("cuCtxSetCurrent", (driver.context_set)(context)).unwrap();
        };
        set_current(primary);
        let ptx = c".version 8.0\n.target sm_90\n.address_size 64\n.visible .entry noop() { ret; }\n";
        let mut module = null_mut();
        driver
            .check("cuModuleLoadData", (driver.module_load)(&mut module, ptx.as_ptr().cast()))
            .unwrap();
        let mut function = null_mut();
        driver
            .check("cuModuleGetFunction", (driver.function)(&mut function, module, c"noop".as_ptr()))
            .unwrap();
        let query = |stream| {
            query_cluster_support_with(
                driver.occupancy_max_potential_cluster_size,
                driver.occupancy_max_active_clusters,
                function,
                probe_shape(stream, width),
            )
        };
        let full = query(null_mut());
        set_current(partition.compute_context);
        let compute = query(partition.compute_stream);
        set_current(primary);
        driver.check("cuModuleUnload", (driver.module_unload)(module)).unwrap();
        let active = |probe: ClusterSupportProbe| match probe {
            ClusterSupportProbe {
                max_potential_cluster: ClusterQueryResult::Ok(potential),
                max_active_clusters: ClusterQueryResult::Ok(n),
            } if potential >= width as i32 && n > 0 => n,
            _ => panic!("cluster width {width} not confirmed: {probe:?}"),
        };
        assert!(
            active(compute) < active(full),
            "expected fewer resident clusters on {} compute SMs (alignment {}): compute={compute:?}, full={full:?}",
            partition.compute_sm_count, partition.compute_coscheduled_alignment
        );
        println!(
            "cluster width {width}, compute SMs {}, co-scheduled alignment {}, full={full:?}, compute={compute:?}",
            partition.compute_sm_count, partition.compute_coscheduled_alignment,
        );
    }
}

#[test]
#[ignore = "requires a cluster-capable SM90+ GPU with CUDA Green Context driver APIs"]
fn cuda_count_split_cluster4_occupancy_probe() {
    let driver = Driver::load().unwrap();
    unsafe {
        driver.check("cuInit", (driver.init)(0)).unwrap();
        let mut device = 0;
        driver.check("cuDeviceGet", (driver.device)(&mut device, 0)).unwrap();
        let mut primary = null_mut();
        driver
            .check("cuDevicePrimaryCtxRetain", (driver.primary_ctx_retain)(&mut primary, device))
            .unwrap();
        driver.check("cuCtxSetCurrent", (driver.context_set)(primary)).unwrap();
        let mut partition = GreenContextPartition::create_with_strategy(
            &driver, device, PartitionRequest::Codec, 0, 4, false,
        ).unwrap();
        assert!(!partition.structured_split);
        assert!(partition.compute_sm_count >= 4 && partition.compute_coscheduled_alignment > 0);
        check_partition_occupancy(&driver, primary, &partition, 4);
        partition.destroy_streams(&driver);
        partition.destroy_green_contexts(&driver);
        driver.check("cuDevicePrimaryCtxRelease", (driver.primary_ctx_release)(device)).unwrap();
    }
}

#[test]
fn alignment_two_cluster4_residency_after_stream_fallback() {
    // Both retryable statuses must preserve the function and launch attributes.
    // Potential-width queries omit the explicit cluster dimension.
    unsafe extern "C" fn occupancy(
        out: *mut i32, func: Handle, cfg: *const driver::LaunchConfig,
    ) -> i32 {
        let cfg = unsafe { &*cfg };
        if func as usize != 1 || cfg.attrs.is_null() || !matches!(cfg.num_attrs, 3 | 4) {
            return driver::CUDA_ERROR_INVALID_VALUE;
        }
        let attrs = unsafe { std::slice::from_raw_parts(cfg.attrs, cfg.num_attrs as usize) };
        if !attrs.iter().take(3).map(|a| (a.id, a.value[0])).eq([(2, 1), (5, 0), (14, 50)]) {
            return driver::CUDA_ERROR_INVALID_VALUE;
        }
        let capacity = if let Some(cluster) = attrs.get(3) {
            if cluster.id != 4 || cluster.value[..2] != [4 | (1 << 32), 1] {
                return driver::CUDA_ERROR_INVALID_CLUSTER_SIZE;
            }
            if !cfg.stream.is_null() {
                return driver::CUDA_ERROR_INVALID_HANDLE;
            }
            3
        } else {
            if !cfg.stream.is_null() {
                return driver::CUDA_ERROR_INVALID_CONTEXT;
            }
            4
        };
        unsafe { *out = capacity };
        0
    }
    unsafe extern "C" fn reject_cluster(
        out: *mut i32, _: Handle, cfg: *const driver::LaunchConfig,
    ) -> i32 {
        if unsafe { (*cfg).stream.is_null() } {
            unsafe { *out = 3 };
            return 0;
        }
        driver::CUDA_ERROR_INVALID_CLUSTER_SIZE
    }
    let partition = PartitionClusterContext {
        avail_sms: 40,
        compute_coscheduled: Some(2),
        structured_split: false,
        codec_hint: persistent_worker::CPU_CODEC_HINT,
    };
    let validate = |partition, required, active| {
        validate_node_cluster_size_with_residency(
            "decode", 4, required, true, partition, |query_potential| unsafe {
                query_cluster_support_with(
                    Some(occupancy), Some(active), 1usize as Handle,
                    ClusterLaunchShape {
                        grid: [required * 4, 1, 1],
                        query_potential,
                        ..probe_shape(2usize as Handle, 4)
                    },
                )
            },
        )
    };
    validate(partition, 3, occupancy).unwrap();
    let short = validate(partition, 4, occupancy).unwrap_err().to_string();
    assert!(short.contains("active cluster capacity 3"), "{short}");
    let rejected = validate(partition, 3, reject_cluster).unwrap_err().to_string();
    assert!(rejected.contains("cuOccupancyMaxActiveClusters failed with status 912"), "{rejected}");
    let strict = validate(PartitionClusterContext { structured_split: true, ..partition }, 3, occupancy)
        .unwrap_err().to_string();
    assert!(strict.contains("exceeds compute partition co-scheduled alignment 2"), "{strict}");
}
