/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! RoCEnante's RDMA proxy for cores whose ranks run on separate hosts.
//!
//! A rank's graphs launch b12x's RoCE kernels against a pinned region restored at its recorded
//! address. This side opens the devices of the fabric this host discovered (`roce_fabric`),
//! registers that region, exchanges queue-pair records with every peer, connects each peer's
//! rails, and runs the posting thread (`native/roce_proxy.c`, the proxy the kernels' ABI was
//! compiled against).

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::sync::atomic::{AtomicU32, Ordering};

use super::roce_fabric::Shape;
use super::roce_fabric::Topology;
use crate::runtime_core::RoceSpec;
use crate::{ExecutionError, Failure, Result};

/// The proxy ABI compiled into this runtime; cores record the one their kernels use.
pub const PROXY_ABI: u32 = 14;
/// Reliable queue pairs per rail: FlashInfer's default (`DEFAULT_LANES`), which its Python transport
/// uses unless `B12X_ROCE_LANES` is set. Cores record no lane count; every rank must use the same.
const PROXY_LANES: c_int = 4;
/// Control word 7 after a variable-length all-gather met a byte count it cannot send.
const INVALID_VARLEN_COUNT: u32 = 1;

#[repr(C)]
struct Context {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn roce_ensure_libibverbs(err: *mut c_char, err_len: u64) -> c_int;
    fn roce_abi_version() -> c_int;
    fn roce_layout(
        world: c_int,
        slot_bytes: u64,
        pipe_bytes: u64,
        varlen_bytes: u64,
        out: *mut u64,
    ) -> c_int;
    fn roce_blob_bytes() -> u64;
    fn roce_create_with_gids(
        world: c_int,
        rank: c_int,
        hca_names: *const *const c_char,
        n_hca: c_int,
        gid_indices: *const c_int,
        traffic_class: c_int,
        n_lane: c_int,
        region: *mut c_void,
        region_bytes: u64,
        slot_bytes: u64,
        pipe_bytes: u64,
        varlen_bytes: u64,
        err: *mut c_char,
        err_len: u64,
    ) -> *mut Context;
    fn roce_enable_ring(c: *mut Context) -> c_int;
    fn roce_enable_ring_open(c: *mut Context) -> c_int;
    fn roce_set_hairpin_peers(c: *mut Context, peers: *const u8, n: c_int) -> c_int;
    fn roce_local_blob(c: *mut Context, out: *mut c_void, out_len: u64) -> c_int;
    fn roce_connect(
        c: *mut Context,
        blobs: *const c_void,
        blobs_len: u64,
        routes: *const i32,
        n_rail: c_int,
    ) -> c_int;
    fn roce_start(c: *mut Context) -> c_int;
    fn roce_failed(c: *mut Context) -> c_int;
    fn roce_error(c: *mut Context) -> *const c_char;
    fn roce_destroy(c: *mut Context);
}

fn failure(message: impl Into<String>) -> crate::Error {
    ExecutionError::Poisoned(Failure::new(message.into())).into()
}

fn peer_blobs(records: &[Vec<u8>], world: usize) -> Result<Vec<u8>> {
    // Records carry this runtime's proxy ABI; all live peers must use its wire layout, which
    // includes the queue-pair lane count.
    let size = unsafe { roce_blob_bytes() } as usize;
    if records.len() != world
        || records
            .iter()
            .any(|record| record.len() != size + 4 || record[..4] != PROXY_ABI.to_le_bytes())
    {
        return Err(failure(
            "RoCE queue-pair records must cover every rank with the same native proxy ABI",
        ));
    }
    Ok(records
        .iter()
        .flat_map(|record| record[4..].iter().copied())
        .collect())
}

/// One rank's connected transport. Dropping it stops the proxy and releases the HCAs; the region
/// itself belongs to the core.
pub struct RoceTransport {
    context: *mut Context,
    spec: RoceSpec,
    topology: Topology,
    // The control record: words 2, 3 and 6 name a failed wait's sequence, peer and rail; word 7
    // why a kernel stopped without a timeout.
    control: *const AtomicU32,
}

// SAFETY: The proxy context is driven only through its thread-safe C entry points, and the error
// words are read atomically.
unsafe impl Send for RoceTransport {}
unsafe impl Sync for RoceTransport {}

impl RoceTransport {
    /// Open the topology's devices and register the restored region.
    ///
    /// # Safety
    /// `spec.region_address` must name `spec.region_bytes` of mapped, locked host memory that the
    /// core restored for this rank and that outlives the transport; no graph may run on it
    /// before `connect` returns.
    pub unsafe fn open(spec: &RoceSpec, topology: &Topology) -> Result<Self> {
        let abi = unsafe { roce_abi_version() } as u32;
        // ABI 9, 10, 11 and 14 have identical kernel-visible layouts: the same `roce_layout` and
        // control words. ABI 10's wider CPU ring window is allocated by this runtime at startup.
        // ABI 11 adds the reduce-scatter and shard-gather op kinds, which cores recording ABI 9 or
        // 10 never post. ABI 14's queue-pair lanes and start-of-op credits live between the
        // proxies. ABI 12 and 13 cores are not accepted.
        if !matches!(spec.proxy_abi, 9 | 10 | 11 | 14) || abi != PROXY_ABI {
            return Err(failure(format!(
                "core RoCE kernels use proxy ABI {}, this runtime provides {abi}",
                spec.proxy_abi
            )));
        }
        let mut layout = [0u64; 17];
        let status = unsafe {
            roce_layout(
                spec.world as c_int,
                spec.slot_bytes,
                spec.pipe_bytes,
                spec.varlen_bytes,
                layout.as_mut_ptr(),
            )
        };
        if status != 0 || layout[3] != spec.ctrl_offset || layout[4] != spec.region_bytes {
            return Err(failure(
                "core RoCE region differs from the proxy's layout for its geometry",
            ));
        }
        topology.shape.validate_serving_world(spec.world)?;
        topology
            .shape
            .validate_serving_collectives(spec.requires_closed_ring_proxy)?;
        if topology.routes.len() != spec.world
            || !(1..=super::roce_fabric::MAX_RAILS).contains(&topology.rails)
        {
            return Err(failure(format!(
                "RoCE topology does not match the core's ranks: {} routes and {} rails for {} ranks",
                topology.routes.len(),
                topology.rails,
                spec.world
            )));
        }
        for (peer, links) in topology.routes.iter().enumerate() {
            let absent = !topology.shape.linked(spec.rank, peer, spec.world);
            if absent != links.is_empty()
                || (!absent && links.len() != topology.rails)
                || links
                    .iter()
                    .any(|(local, _)| *local as usize >= topology.hcas.len())
            {
                return Err(failure(format!(
                    "RoCE topology does not match the core's ranks: rank {} has {} links to rank {peer},                      expected {} ({} rails, {} HCAs)",
                    spec.rank,
                    links.len(),
                    if absent { 0 } else { topology.rails },
                    topology.rails,
                    topology.hcas.len()
                )));
            }
        }
        if topology.direct.len() != spec.world {
            return Err(failure(format!(
                "RoCE topology has {} direct-link flags for {} ranks",
                topology.direct.len(),
                spec.world
            )));
        }
        if topology.hairpin_transit.len() != spec.world {
            return Err(failure(format!(
                "RoCE topology has {} hairpin-transit flags for {} ranks",
                topology.hairpin_transit.len(),
                spec.world
            )));
        }
        if topology.gid_indices.len() != topology.hcas.len() {
            return Err(failure(format!(
                "RoCE topology has {} GID indices for {} HCAs",
                topology.gid_indices.len(),
                topology.hcas.len()
            )));
        }
        let names = topology
            .hcas
            .iter()
            .map(|name| CString::new(name.as_str()))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| failure("RoCE HCA name contains a NUL byte"))?;
        let pointers: Vec<*const c_char> = names.iter().map(|name| name.as_ptr()).collect();
        if spec.region_address == 0 {
            return Err(failure("RoCE transport region address is null"));
        }
        let mut message = [0 as c_char; 512];
        if unsafe { roce_ensure_libibverbs(message.as_mut_ptr(), message.len() as u64) } != 0 {
            let text = unsafe { CStr::from_ptr(message.as_ptr()) }.to_string_lossy();
            return Err(failure(format!("RoCE transport setup failed: {text}")));
        }
        let region = spec.region_address as *mut c_void;
        // Flags and the control record must start at zero: every rank begins again at sequence 1.
        unsafe { std::ptr::write_bytes(region.cast::<u8>(), 0, spec.region_bytes as usize) };
        let gid_indices: Vec<c_int> = topology.gid_indices.iter().map(|&g| g as c_int).collect();
        let context = unsafe {
            roce_create_with_gids(
                spec.world as c_int,
                spec.rank as c_int,
                pointers.as_ptr(),
                pointers.len() as c_int,
                gid_indices.as_ptr(),
                topology.traffic_class as c_int,
                PROXY_LANES,
                region,
                spec.region_bytes,
                spec.slot_bytes,
                spec.pipe_bytes,
                spec.varlen_bytes,
                message.as_mut_ptr(),
                message.len() as u64,
            )
        };
        if context.is_null() {
            let text = unsafe { CStr::from_ptr(message.as_ptr()) }.to_string_lossy();
            return Err(failure(format!("RoCE transport setup failed: {text}")));
        }
        let enabled = match topology.shape {
            Shape::Mesh => 0,
            Shape::HairpinRing | Shape::HairpinChain => {
                let transit = hairpin_transit_mask(topology, spec.rank);
                unsafe { roce_set_hairpin_peers(context, transit.as_ptr(), transit.len() as c_int) }
            }
            Shape::Ring => unsafe { roce_enable_ring(context) },
            Shape::Chain => unsafe { roce_enable_ring_open(context) },
        };
        if enabled != 0 {
            let message = unsafe { CStr::from_ptr(roce_error(context)) }
                .to_string_lossy()
                .into_owned();
            unsafe { roce_destroy(context) };
            return Err(failure(format!("RoCE ring setup failed: {message}")));
        }
        Ok(Self {
            context,
            spec: spec.clone(),
            topology: topology.clone(),
            control: (spec.region_address + spec.ctrl_offset) as *const AtomicU32,
        })
    }

    pub fn spec(&self) -> &RoceSpec {
        &self.spec
    }

    pub fn topology(&self) -> &Topology {
        &self.topology
    }

    /// This rank's queue-pair record, sent to every peer.
    pub fn local_record(&self) -> Result<Vec<u8>> {
        let mut record = vec![0u8; unsafe { roce_blob_bytes() } as usize];
        let status = unsafe {
            roce_local_blob(
                self.context,
                record.as_mut_ptr().cast(),
                record.len() as u64,
            )
        };
        if status != 0 {
            return Err(failure("RoCE queue-pair record does not fit its buffer"));
        }
        let mut versioned = Vec::with_capacity(record.len() + 4);
        versioned.extend_from_slice(&PROXY_ABI.to_le_bytes());
        versioned.extend_from_slice(&record);
        Ok(versioned)
    }

    /// Connect every peer's rails from all ranks' records, in rank order, and start posting.
    pub fn connect(&mut self, records: &[Vec<u8>]) -> Result<()> {
        let joined = peer_blobs(records, self.spec.world)?;
        let rails = self.topology.rails;
        let mut routes = Vec::with_capacity(self.spec.world * rails * 2);
        for (peer, links) in self.topology.routes.iter().enumerate() {
            for rail in 0..rails {
                let (local, remote) =
                    if peer == self.spec.rank || self.topology.shape.relays() && links.is_empty() {
                        (0, 0)
                    } else {
                        links[rail]
                    };
                routes.push(local as i32);
                routes.push(remote as i32);
            }
        }
        let status = unsafe {
            roce_connect(
                self.context,
                joined.as_ptr().cast(),
                joined.len() as u64,
                routes.as_ptr(),
                rails as c_int,
            )
        };
        if status != 0 {
            return Err(failure(format!(
                "RoCE queue-pair connect failed: {}",
                self.proxy_error()
            )));
        }
        if unsafe { roce_start(self.context) } != 0 {
            return Err(failure(format!(
                "RoCE proxy thread failed to start: {}",
                self.proxy_error()
            )));
        }
        Ok(())
    }

    fn proxy_error(&self) -> String {
        let text = unsafe { roce_error(self.context) };
        if text.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(text) }
                .to_string_lossy()
                .into_owned()
        }
    }

    /// Fail when the proxy stopped or a kernel's peer wait timed out; a frame that completed after
    /// either carries no trustworthy collective result.
    pub fn health(&self) -> Result<()> {
        if unsafe { roce_failed(self.context) } != 0 {
            return Err(failure(format!(
                "RoCE proxy failed: {}",
                self.proxy_error()
            )));
        }
        // SAFETY: The control record lies inside the region the transport was opened over.
        let words = unsafe { std::slice::from_raw_parts(self.control, 8) };
        check_control(self.spec.rank, words)
    }
}

fn check_control(rank: usize, words: &[AtomicU32]) -> Result<()> {
    let sequence = words[2].load(Ordering::Acquire);
    if sequence != 0 && words[7].load(Ordering::Relaxed) == INVALID_VARLEN_COUNT {
        return Err(failure(format!(
            "RoCE variable-length all-gather at sequence {sequence} received an unusable \
             byte count for rank {}; every rank stopped before sending, and the transport \
             is poisoned",
            words[3].load(Ordering::Relaxed),
        )));
    }
    if sequence != 0 {
        return Err(failure(format!(
            "RoCE collective on rank {} timed out waiting for rank {}, HCA {}, at sequence \
             {sequence}; the transport is poisoned",
            rank,
            words[3].load(Ordering::Relaxed),
            words[6].load(Ordering::Relaxed),
        )));
    }
    Ok(())
}

fn hairpin_transit_mask(topology: &Topology, rank: usize) -> Vec<u8> {
    if !topology.shape.is_hairpin() {
        return vec![0; topology.hairpin_transit.len()];
    }
    topology
        .hairpin_transit
        .iter()
        .enumerate()
        .map(|(peer, &transit)| u8::from(peer != rank && transit))
        .collect()
}

impl Drop for RoceTransport {
    fn drop(&mut self) {
        // Stops the posting thread before releasing queue pairs and memory registrations.
        unsafe { roce_destroy(self.context) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn specification() -> (Vec<u8>, RoceSpec, Topology) {
        let mut layout = [0; 17];
        // SAFETY: The C layout function writes exactly seventeen words and opens no devices.
        assert_eq!(
            unsafe { roce_layout(4, 4096, 4096, 4096, layout.as_mut_ptr()) },
            0
        );
        let mut region = vec![0x5a; layout[4] as usize];
        let spec = RoceSpec {
            proxy_abi: PROXY_ABI,
            world: 4,
            rank: 0,
            region_address: region.as_mut_ptr() as u64,
            region_bytes: layout[4],
            counters_address: 0,
            counters_bytes: 0,
            slot_bytes: 4096,
            pipe_bytes: 4096,
            varlen_bytes: 4096,
            ctrl_offset: layout[3],
            requires_closed_ring_proxy: false,
        };
        let topology = Topology {
            hcas: vec!["rail0".into(), "rail1".into()],
            gid_indices: vec![3, 3],
            traffic_class: 0,
            rails: 2,
            routes: vec![vec![], vec![(0, 0), (1, 1)], vec![], vec![(0, 0), (1, 1)]],
            direct: vec![false; 4],
            hairpin_transit: vec![false; 4],
            shape: Shape::Ring,
            links: super::super::roce_fabric::Links::All,
        };
        (region, spec, topology)
    }

    #[test]
    fn native_proxy_abi_matches_core_contract() {
        // SAFETY: This query has no arguments, device access, or allocation.
        assert_eq!(unsafe { roce_abi_version() } as u32, PROXY_ABI);
    }

    #[test]
    fn compatible_core_abis_still_validate_the_captured_region() {
        let (region, spec, topology) = specification();
        for abi in [9, 10, 11, 12, 13, 14, 15] {
            let mut spec = spec.clone();
            spec.proxy_abi = abi;
            spec.ctrl_offset += 128;
            // SAFETY: ABI or layout validation rejects this before touching the live region.
            let error = unsafe { RoceTransport::open(&spec, &topology) }
                .err()
                .expect("invalid layout must fail")
                .to_string();
            assert!(
                error.contains(if matches!(abi, 9 | 10 | 11 | 14) {
                    "region differs"
                } else {
                    "proxy ABI"
                }),
                "ABI {abi}: {error}"
            );
            assert!(region.iter().all(|byte| *byte == 0x5a));
        }
    }

    #[test]
    fn closed_ring_collective_core_rejected_for_hairpin_and_allowed_for_ring_proxy_at_same_abi() {
        let (region, mut spec, mut topology) = specification();
        // Same PROXY_ABI (14) for both a core emitting closed-ring 1-hop collectives
        // (KIND_RING2_STEP1/2, KIND_RING_RS/AG/RSAG) and a mesh-compatible core.
        assert_eq!(spec.proxy_abi, PROXY_ABI);
        spec.requires_closed_ring_proxy = true;

        // Every non-Ring shape must be rejected before modifying the live region, directing
        // operators to `--roce-ring --roce-proxy`.
        for (shape, routes) in [
            (
                Shape::HairpinRing,
                vec![
                    vec![],
                    vec![(0, 0), (1, 1)],
                    vec![(0, 0), (1, 1)],
                    vec![(0, 0), (1, 1)],
                ],
            ),
            (
                Shape::HairpinChain,
                vec![
                    vec![],
                    vec![(0, 0), (1, 1)],
                    vec![(0, 0), (1, 1)],
                    vec![(0, 0), (1, 1)],
                ],
            ),
            (
                Shape::Mesh,
                vec![
                    vec![],
                    vec![(0, 0), (1, 1)],
                    vec![(0, 0), (1, 1)],
                    vec![(0, 0), (1, 1)],
                ],
            ),
            (
                Shape::Chain,
                vec![vec![], vec![(0, 0), (1, 1)], vec![], vec![]],
            ),
        ] {
            let mut topo = topology.clone();
            topo.shape = shape;
            topo.routes = routes;
            // SAFETY: Collective validation fails before touching the live region.
            let err = unsafe { RoceTransport::open(&spec, &topo) }
                .err()
                .expect("closed-ring core must not open without CPU ring proxy")
                .to_string();
            assert!(
                err.contains("--roce-ring --roce-proxy"),
                "{shape:?}: {err}"
            );
            assert!(region.iter().all(|byte| *byte == 0x5a));
        }

        // Under Shape::Ring (`--roce-ring --roce-proxy`), collective validation passes and
        // subsequent null-address preflight runs instead.
        let mut ring_spec = spec.clone();
        ring_spec.region_address = 0;
        let err = unsafe { RoceTransport::open(&ring_spec, &topology) }
            .err()
            .expect("null address must fail after collective check")
            .to_string();
        assert!(err.contains("region address is null"), "{err}");

        // A mesh-compatible core at the SAME ABI (14) passes collective validation under
        // Shape::HairpinRing and reaches null-address preflight instead.
        let mut mesh_spec = spec;
        mesh_spec.requires_closed_ring_proxy = false;
        mesh_spec.region_address = 0;
        topology.shape = Shape::HairpinRing;
        topology.routes = vec![
            vec![],
            vec![(0, 0), (1, 1)],
            vec![(0, 0), (1, 1)],
            vec![(0, 0), (1, 1)],
        ];
        let err = unsafe { RoceTransport::open(&mesh_spec, &topology) }
            .err()
            .expect("null address must fail after collective check")
            .to_string();
        assert!(err.contains("region address is null"), "{err}");
    }

    #[test]
    fn peer_records_require_one_native_ring_protocol() {
        // SAFETY: This query has no arguments, device access, or allocation.
        let size = unsafe { roce_blob_bytes() } as usize;
        assert_eq!(size, 1176);
        let record = |abi: u32, value: u8| {
            let mut bytes = abi.to_le_bytes().to_vec();
            bytes.extend(vec![value; size]);
            bytes
        };
        let records = vec![record(PROXY_ABI, 0x12), record(PROXY_ABI, 0x34)];
        let expected = [vec![0x12; size], vec![0x34; size]].concat();
        assert_eq!(peer_blobs(&records, 2).unwrap(), expected);
        assert!(peer_blobs(&records, 3).is_err());
        let mut legacy = records.clone();
        legacy[1].truncate(4 + 1168);
        assert!(peer_blobs(&legacy, 2).is_err());
        let mut foreign = records.clone();
        foreign[1] = record(9, 0x34);
        assert!(peer_blobs(&foreign, 2).is_err());
        let mut unversioned = records.clone();
        unversioned[1] = vec![0; size];
        assert!(peer_blobs(&unversioned, 2).is_err());
        let mut truncated = records;
        truncated[1].truncate(3);
        assert!(peer_blobs(&truncated, 2).is_err());
    }

    #[test]
    fn rejects_incompatible_core_and_routes_before_modifying_region() {
        let (region, spec, topology) = specification();
        for case in 0..13 {
            let mut spec = spec.clone();
            let mut topology = topology.clone();
            match case {
                0 => spec.proxy_abi += 1,
                1 => spec.ctrl_offset += 128,
                2 => spec.region_bytes -= 128,
                3 => {
                    topology.routes.pop();
                }
                4 => topology.rails = 0,
                5 => topology.rails = 3,
                6 => topology.routes[0] = vec![(0, 0), (1, 1)],
                7 => topology.routes[1].clear(),
                8 => topology.routes[2] = vec![(0, 0), (1, 1)],
                9 => topology.routes[3][1].0 = 2,
                10 => {
                    topology.gid_indices.pop();
                }
                11 => {
                    topology.direct.pop();
                }
                12 => {
                    topology.hairpin_transit.pop();
                }
                _ => unreachable!(),
            }
            // SAFETY: Every case fails preflight before accessing or registering the region.
            // The backing allocation nevertheless remains live throughout the call.
            let result = unsafe { RoceTransport::open(&spec, &topology) };
            assert!(
                result.is_err(),
                "invalid transport case {case} passed preflight"
            );
            assert!(region.iter().all(|byte| *byte == 0x5a));
        }
    }

    #[test]
    fn hairpin_open_rejects_more_than_four_ranks_before_modifying_region() {
        let mut layout = [0; 17];
        // SAFETY: The C layout function writes exactly seventeen words and opens no devices.
        assert_eq!(
            unsafe { roce_layout(6, 4096, 4096, 4096, layout.as_mut_ptr()) },
            0
        );
        let mut region = vec![0x5a; layout[4] as usize];
        let spec = RoceSpec {
            proxy_abi: PROXY_ABI,
            world: 6,
            rank: 0,
            region_address: region.as_mut_ptr() as u64,
            region_bytes: layout[4],
            counters_address: 0,
            counters_bytes: 0,
            slot_bytes: 4096,
            pipe_bytes: 4096,
            varlen_bytes: 4096,
            ctrl_offset: layout[3],
            requires_closed_ring_proxy: false,
        };
        let full_routes = vec![
            vec![],
            vec![(0, 0), (1, 1)],
            vec![(0, 0), (1, 1)],
            vec![(0, 0), (1, 1)],
            vec![(0, 0), (1, 1)],
            vec![(0, 0), (1, 1)],
        ];
        for shape in [Shape::HairpinRing, Shape::HairpinChain] {
            let topology = Topology {
                hcas: vec!["rail0".into(), "rail1".into()],
                gid_indices: vec![3, 3],
                traffic_class: 0,
                rails: 2,
                routes: full_routes.clone(),
                direct: vec![false; 6],
                hairpin_transit: vec![false, false, true, true, true, false],
                shape,
                links: super::super::roce_fabric::Links::All,
            };
            // SAFETY: World-size validation fails before touching the live region.
            let err = unsafe { RoceTransport::open(&spec, &topology) }
                .err()
                .expect("6-rank hairpin transport must be rejected")
                .to_string();
            assert!(err.contains("at most 4 ranks"), "{shape:?}: {err}");
            assert!(err.contains("--roce-proxy"), "{shape:?}: {err}");
            assert!(region.iter().all(|byte| *byte == 0x5a));
        }

        // CPU-proxy ring with 6 ranks passes world validation and reaches the null-address check.
        let mut ring_spec = spec;
        ring_spec.region_address = 0;
        let ring_topology = Topology {
            hcas: vec!["rail0".into(), "rail1".into()],
            gid_indices: vec![3, 3],
            traffic_class: 0,
            rails: 2,
            routes: vec![
                vec![],
                vec![(0, 0), (1, 1)],
                vec![],
                vec![],
                vec![],
                vec![(0, 0), (1, 1)],
            ],
            direct: vec![false; 6],
            hairpin_transit: vec![false; 6],
            shape: Shape::Ring,
            links: super::super::roce_fabric::Links::All,
        };
        let err = unsafe { RoceTransport::open(&ring_spec, &ring_topology) }
            .err()
            .expect("null address must fail after world validation")
            .to_string();
        assert!(err.contains("region address is null"), "{err}");
    }

    #[test]
    fn control_errors_stay_poisoned_across_health_checks() {
        let words: [AtomicU32; 8] = std::array::from_fn(|_| AtomicU32::new(0));
        check_control(2, &words).unwrap();
        // Diagnostic words without an error sequence do not poison the transport.
        words[3].store(1, Ordering::Relaxed);
        words[6].store(1, Ordering::Relaxed);
        words[7].store(INVALID_VARLEN_COUNT, Ordering::Relaxed);
        check_control(2, &words).unwrap();
        words[2].store(37, Ordering::Release);
        let error = check_control(2, &words).unwrap_err().to_string();
        assert!(error.contains("variable-length all-gather at sequence 37"));
        assert!(error.contains("rank 1"));
        assert!(error.contains("transport is poisoned"));
        words[7].store(0, Ordering::Relaxed);
        let error = check_control(2, &words).unwrap_err().to_string();
        assert!(error.contains("rank 2 timed out waiting for rank 1, HCA 1"));
        assert!(error.contains("sequence 37"));
        assert!(error.contains("transport is poisoned"));
        // A subsequent health poll cannot turn the failed sequence into success.
        assert!(check_control(2, &words).is_err());
    }

    #[test]
    fn lazy_libibverbs_loader_resolves_symbols_or_reports_install_hint() {
        let mut message = [0 as c_char; 512];
        // SAFETY: `message` is a valid writable buffer of length 512.
        let status = unsafe { roce_ensure_libibverbs(message.as_mut_ptr(), message.len() as u64) };
        if status != 0 {
            let text = unsafe { CStr::from_ptr(message.as_ptr()) }.to_string_lossy();
            assert!(
                text.contains("libibverbs.so.1") && text.contains("libibverbs1"),
                "unexpected dlopen error: {text}"
            );
        }
    }

    #[test]
    fn roce_create_with_gids_rejects_null_and_out_of_range_gid_indices() {
        let (mut region, spec, _) = specification();
        let names = [
            CString::new("rail0").unwrap(),
            CString::new("rail1").unwrap(),
        ];
        let pointers: Vec<*const c_char> = names.iter().map(|name| name.as_ptr()).collect();
        let mut message = [0 as c_char; 512];

        // SAFETY: NULL `gid_indices` is rejected in geometry validation before touching `region`
        // or calling into libibverbs.
        let ctx = unsafe {
            roce_create_with_gids(
                spec.world as c_int,
                spec.rank as c_int,
                pointers.as_ptr(),
                pointers.len() as c_int,
                std::ptr::null(),
                0,
                PROXY_LANES,
                region.as_mut_ptr().cast(),
                spec.region_bytes,
                spec.slot_bytes,
                spec.pipe_bytes,
                spec.varlen_bytes,
                message.as_mut_ptr(),
                message.len() as u64,
            )
        };
        assert!(ctx.is_null());
        let text = unsafe { CStr::from_ptr(message.as_ptr()) }.to_string_lossy();
        assert!(text.contains("invalid roce runtime geometry"), "{text}");

        for bad in [-1 as c_int, 256 as c_int] {
            let gids = [3 as c_int, bad];
            message.fill(0);
            // SAFETY: Out-of-range GID indices fail before allocation or RDMA device access.
            let ctx = unsafe {
                roce_create_with_gids(
                    spec.world as c_int,
                    spec.rank as c_int,
                    pointers.as_ptr(),
                    pointers.len() as c_int,
                    gids.as_ptr(),
                    0,
                    PROXY_LANES,
                    region.as_mut_ptr().cast(),
                    spec.region_bytes,
                    spec.slot_bytes,
                    spec.pipe_bytes,
                    spec.varlen_bytes,
                    message.as_mut_ptr(),
                    message.len() as u64,
                )
            };
            assert!(ctx.is_null());
            let text = unsafe { CStr::from_ptr(message.as_ptr()) }.to_string_lossy();
            assert!(
                text.contains(&format!("invalid roce gid index {bad} for HCA 1")),
                "{text}"
            );
        }
    }

    #[test]
    fn hairpin_transit_mask_paces_only_multihop_peers_and_rejects_null_context() {
        use super::super::roce_fabric::{Endpoint, Fabric, Links};

        let endpoint = |name: &str, address: &str| {
            let (ip, prefix) = address.split_once('/').unwrap();
            Endpoint {
                name: name.into(),
                ipv4: Some((ip.parse().unwrap(), prefix.parse().unwrap())),
                ..Default::default()
            }
        };
        let topology_for =
            |endpoints: &[Vec<Endpoint>], rank: usize, shape: Shape, links: Links| {
                let fabric = Fabric {
                    gid_indices: vec![3; endpoints[rank].len()],
                    traffic_class: 0,
                    endpoints: endpoints[rank].clone(),
                };
                fabric.topology(endpoints, rank, shape, links).unwrap()
            };

        // 4-rank cabled physical ring from rank 1: ranks 0 and 2 are 1-hop direct, rank 3 is 2-hop.
        let ring4: Vec<Vec<Endpoint>> = (0..4)
            .map(|rank| {
                let prev = (rank + 3) % 4;
                vec![
                    endpoint("cw0", &format!("10.{}.0.1/30", rank + 1)),
                    endpoint("cw1", &format!("10.{}.1.1/30", rank + 1)),
                    endpoint("ccw0", &format!("10.{}.0.2/30", prev + 1)),
                    endpoint("ccw1", &format!("10.{}.1.2/30", prev + 1)),
                ]
            })
            .collect();
        let topo = topology_for(&ring4, 1, Shape::HairpinRing, Links::All);
        assert_eq!(hairpin_transit_mask(&topo, 1), vec![0, 0, 0, 1]);

        // 2-rank cabled ring has only a 1-hop neighbor and needs no multi-hop pacing.
        let ring2 = vec![
            vec![
                endpoint("d0", "10.1.0.1/30"),
                endpoint("d1", "10.1.1.1/30"),
            ],
            vec![
                endpoint("d0", "10.1.0.2/30"),
                endpoint("d1", "10.1.1.2/30"),
            ],
        ];
        let topo = topology_for(&ring2, 0, Shape::HairpinRing, Links::All);
        assert_eq!(hairpin_transit_mask(&topo, 0), vec![0, 0]);

        // 4-rank cabled open chain: rank 0 paces peers 2 and 3; rank 1 paces peer 3 only.
        let chain4 = vec![
            vec![
                endpoint("r0", "10.1.0.1/30"),
                endpoint("r1", "10.1.1.1/30"),
            ],
            vec![
                endpoint("l0", "10.1.0.2/30"),
                endpoint("l1", "10.1.1.2/30"),
                endpoint("r0", "10.2.0.1/30"),
                endpoint("r1", "10.2.1.1/30"),
            ],
            vec![
                endpoint("l0", "10.2.0.2/30"),
                endpoint("l1", "10.2.1.2/30"),
                endpoint("r0", "10.3.0.1/30"),
                endpoint("r1", "10.3.1.1/30"),
            ],
            vec![
                endpoint("l0", "10.3.0.2/30"),
                endpoint("l1", "10.3.1.2/30"),
            ],
        ];
        let topo = topology_for(&chain4, 0, Shape::HairpinChain, Links::All);
        assert_eq!(hairpin_transit_mask(&topo, 0), vec![0, 0, 1, 1]);
        let topo = topology_for(&chain4, 1, Shape::HairpinChain, Links::All);
        assert_eq!(hairpin_transit_mask(&topo, 1), vec![0, 0, 0, 1]);

        // Ordinary 4-rank switch-only layout: every peer routes end to end on shared subnets, so
        // no peer is marked as hairpin transit and no 2-segment pacing window is imposed.
        let switched4: Vec<Vec<Endpoint>> = (0..4)
            .map(|rank| {
                vec![
                    endpoint("f0", &format!("10.1.0.{}/24", rank + 1)),
                    endpoint("f1", &format!("10.2.0.{}/24", rank + 1)),
                ]
            })
            .collect();
        for shape in [Shape::HairpinRing, Shape::HairpinChain] {
            for links in [Links::All, Links::Shared] {
                let topo = topology_for(&switched4, 0, shape, links);
                assert_eq!(
                    hairpin_transit_mask(&topo, 0),
                    vec![0, 0, 0, 0],
                    "{shape:?} {links:?}"
                );
            }
        }

        let mask = [0u8, 0, 0, 1];
        // SAFETY: NULL context is rejected immediately before dereferencing either pointer.
        assert_eq!(
            unsafe { roce_set_hairpin_peers(std::ptr::null_mut(), mask.as_ptr(), 4) },
            -1
        );
    }
}
