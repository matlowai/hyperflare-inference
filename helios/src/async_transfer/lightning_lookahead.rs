/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Phase 2 `Lightning-5M` 3-GDN-layer asynchronous lookahead DMA scheduler (`A11` / `Table 41`).
//!
//! Hides `FlatCake` CPU-coalesced pinned H2D gathers (`2.00 MiB/layer`, `66.56 us` on PCIe Gen5)
//! behind `k in {1, 2, 3}` preceding GDN+MoE layers (~`148 us/layer`) on Helios's dedicated
//! `copy_stream`, using `FLAG_STREAM_WRITE_VALUE64` hardware completion slots for zero-CPU-sync
//! `cuStreamWaitValue64` handoff before each QSA attention layer.

use std::collections::BTreeMap;

use crate::Result;

use super::ring::{Priority, ValidatedCommand};
use super::scheduler::TransferScheduler;

/// Maximum supported GDN lookahead depth (`k in {1, 2, 3}`).
pub const MAX_GDN_LOOKAHEAD_K: usize = 3;
/// Default `RetroAttention` stale-hit rescue budget (step `t-1` tokens kept in HBM, zero DMA).
pub const RETRO_ATTENTION_DEFAULT_TOKENS: usize = 512;
/// The 10 QSA sparse attention layer indices in Qwen4-35B-A3B (`40` total layers: `30` GDN + `10` QSA).
pub const QWEN4_QSA_LAYER_INDICES: [usize; 10] = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39];

/// Per-QSA-layer lookahead DMA configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LookaheadLayerPolicy {
    /// Target QSA layer index (e.g. `3, 7, ..., 39`).
    pub qsa_layer: usize,
    /// Number of preceding GDN layers of lookahead (`k in {1, 2, 3}`).
    pub lookahead_k: usize,
    /// Decoder layer index at which the Lightning scan + `FlatCake` H2D DMA is launched (`qsa_layer - k`).
    pub trigger_layer: usize,
    /// Zero-DMA HBM `RetroAttention` step-`t-1` token rescue count (`0` or `512` for `L15`/`L19`).
    pub retro_attention_tokens: usize,
    /// Dedicated `FLAG_STREAM_WRITE_VALUE64` completion slot index for hardware stream sync.
    pub completion_slot: u32,
    /// Byte offset of this layer's `FlatCake` contiguous staging slot in the pinned host pool.
    pub staging_host_offset: u64,
    /// Byte offset of this layer's resident top-`K` destination buffer in the VRAM device pool.
    pub vram_device_offset: u64,
    /// Maximum byte size of one `FlatCake` staging slot (`2.00 MiB` default).
    pub slot_bytes: u64,
}

/// Hardware completion ticket emitted when a lookahead H2D transfer is submitted.
///
/// The compute stream executes a single `cuStreamWaitValue64(completion_slot, signal_value)`
/// node right before `qsa_layer` without any CPU synchronization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LookaheadPrefetchTicket {
    pub qsa_layer: usize,
    pub trigger_layer: usize,
    pub completion_slot: u32,
    pub signal_value: u64,
    pub payload_bytes: u64,
    pub host_offset: u64,
    pub device_offset: u64,
}

/// Deterministic `k in {1, 2, 3}` GDN-layer lookahead DMA prefetcher built directly over
/// Helios's [`TransferScheduler`].
#[derive(Clone, Debug)]
pub struct GdnLookaheadScheduler {
    policies: BTreeMap<usize, LookaheadLayerPolicy>,
    next_signal_value: u64,
    inflight_tickets: BTreeMap<usize, LookaheadPrefetchTicket>,
    total_submitted_prefetches: u64,
    total_submitted_bytes: u64,
}

impl GdnLookaheadScheduler {
    /// Builds the live-calibrated `A11` (`Table 41`) `Qwen4-35B-A3B` schedule (`+0.64%..+0.72%` ITL,
    /// `10/10` QSA layers `<= 3.0 pp` recall drop):
    /// - `L3, L23`: `k = 2`
    /// - `L7, L11, L27, L31`: `k = 1`
    /// - `L15, L19`: `k = 1` + `RetroAttention` (`512` step-`t-1` tokens in HBM, zero DMA)
    /// - `L35, L39`: `k = 3`
    pub fn qwen4_calibrated(
        staging_base_host: u64,
        vram_base_device: u64,
        slot_bytes: u64,
        first_completion_slot: u32,
    ) -> Result<Self> {
        let spec: [(usize, usize, usize); 10] = [
            (3, 2, 0),
            (7, 1, 0),
            (11, 1, 0),
            (15, 1, RETRO_ATTENTION_DEFAULT_TOKENS),
            (19, 1, RETRO_ATTENTION_DEFAULT_TOKENS),
            (23, 2, 0),
            (27, 1, 0),
            (31, 1, 0),
            (35, 3, 0),
            (39, 3, 0),
        ];
        Self::from_spec(
            &spec,
            staging_base_host,
            vram_base_device,
            slot_bytes,
            first_completion_slot,
        )
    }

    /// Builds a uniform `k in {1, 2, 3}` lookahead schedule over arbitrary `qsa_layers`.
    pub fn uniform(
        qsa_layers: &[usize],
        lookahead_k: usize,
        staging_base_host: u64,
        vram_base_device: u64,
        slot_bytes: u64,
        first_completion_slot: u32,
    ) -> Result<Self> {
        let spec: Vec<(usize, usize, usize)> = qsa_layers
            .iter()
            .map(|&layer| (layer, lookahead_k, 0))
            .collect();
        Self::from_spec(
            &spec,
            staging_base_host,
            vram_base_device,
            slot_bytes,
            first_completion_slot,
        )
    }

    /// Builds a schedule from explicit `(qsa_layer, lookahead_k, retro_attention_tokens)` tuples.
    pub fn from_spec(
        spec: &[(usize, usize, usize)],
        staging_base_host: u64,
        vram_base_device: u64,
        slot_bytes: u64,
        first_completion_slot: u32,
    ) -> Result<Self> {
        if spec.is_empty() {
            return Err("GdnLookaheadScheduler requires at least one QSA layer".into());
        }
        if slot_bytes == 0 || !slot_bytes.is_multiple_of(4096) {
            return Err(format!(
                "GdnLookaheadScheduler slot_bytes={slot_bytes} must be a positive multiple of 4096"
            )
            .into());
        }
        let mut policies = BTreeMap::new();
        for (idx, &(qsa_layer, lookahead_k, retro_tokens)) in spec.iter().enumerate() {
            if lookahead_k == 0 || lookahead_k > MAX_GDN_LOOKAHEAD_K {
                return Err(format!(
                    "lookahead_k={lookahead_k} for QSA layer {qsa_layer} must be in 1..={MAX_GDN_LOOKAHEAD_K}"
                )
                .into());
            }
            if qsa_layer < lookahead_k {
                return Err(format!(
                    "QSA layer {qsa_layer} cannot look ahead by k={lookahead_k} GDN layers"
                )
                .into());
            }
            let offset_delta = (idx as u64)
                .checked_mul(slot_bytes)
                .ok_or("GdnLookaheadScheduler staging offset overflow")?;
            let completion_slot = first_completion_slot
                .checked_add(idx as u32)
                .ok_or("GdnLookaheadScheduler completion_slot overflow")?;
            let policy = LookaheadLayerPolicy {
                qsa_layer,
                lookahead_k,
                trigger_layer: qsa_layer - lookahead_k,
                retro_attention_tokens: retro_tokens,
                completion_slot,
                staging_host_offset: staging_base_host
                    .checked_add(offset_delta)
                    .ok_or("staging_host_offset overflow")?,
                vram_device_offset: vram_base_device
                    .checked_add(offset_delta)
                    .ok_or("vram_device_offset overflow")?,
                slot_bytes,
            };
            if policies.insert(qsa_layer, policy).is_some() {
                return Err(format!("duplicate QSA layer {qsa_layer} in lookahead spec").into());
            }
        }
        Ok(Self {
            policies,
            next_signal_value: 1,
            inflight_tickets: BTreeMap::new(),
            total_submitted_prefetches: 0,
            total_submitted_bytes: 0,
        })
    }

    pub fn policy(&self, qsa_layer: usize) -> Option<&LookaheadLayerPolicy> {
        self.policies.get(&qsa_layer)
    }

    pub fn layer_count(&self) -> usize {
        self.policies.len()
    }

    pub fn total_submitted_prefetches(&self) -> u64 {
        self.total_submitted_prefetches
    }

    pub fn total_submitted_bytes(&self) -> u64 {
        self.total_submitted_bytes
    }

    /// Returns all QSA layer policies whose lookahead prefetch should trigger at `current_layer`.
    pub fn triggers_at_layer(&self, current_layer: usize) -> Vec<LookaheadLayerPolicy> {
        self.policies
            .values()
            .filter(|p| p.trigger_layer == current_layer)
            .copied()
            .collect()
    }

    /// Enqueues a single contiguous `FlatCake` H2D DMA (`Priority::Demand`) into `scheduler`
    /// for `qsa_layer`, returning its hardware `cuStreamWaitValue64` ticket.
    pub fn submit_layer_prefetch(
        &mut self,
        scheduler: &mut TransferScheduler,
        qsa_layer: usize,
        payload_bytes: u64,
        epoch: u64,
    ) -> Result<LookaheadPrefetchTicket> {
        let policy = *self
            .policies
            .get(&qsa_layer)
            .ok_or_else(|| format!("unknown QSA layer {qsa_layer} in GdnLookaheadScheduler"))?;
        if payload_bytes == 0 || payload_bytes > policy.slot_bytes {
            return Err(format!(
                "prefetch payload_bytes={payload_bytes} out of bounds 1..={}",
                policy.slot_bytes
            )
            .into());
        }
        let signal_value = self.next_signal_value;
        self.next_signal_value = self.next_signal_value.wrapping_add(1).max(1);

        let cmd = ValidatedCommand::HostToDev {
            priority: Priority::Demand,
            host_offset: policy.staging_host_offset,
            device_offset: policy.vram_device_offset,
            nbytes: payload_bytes,
            epoch,
            completion_slot: Some(policy.completion_slot),
            signal_value,
        };
        let _ = scheduler.enqueue(cmd);

        let ticket = LookaheadPrefetchTicket {
            qsa_layer,
            trigger_layer: policy.trigger_layer,
            completion_slot: policy.completion_slot,
            signal_value,
            payload_bytes,
            host_offset: policy.staging_host_offset,
            device_offset: policy.vram_device_offset,
        };
        self.inflight_tickets.insert(qsa_layer, ticket);
        self.total_submitted_prefetches += 1;
        self.total_submitted_bytes += payload_bytes;
        Ok(ticket)
    }

    /// Returns and consumes the active hardware wait ticket right before `qsa_layer` executes.
    pub fn take_wait_ticket(&mut self, qsa_layer: usize) -> Option<LookaheadPrefetchTicket> {
        self.inflight_tickets.remove(&qsa_layer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::offload::lightning_5m::FLATCAKE_STAGING_SLOT_BYTES;

    #[test]
    fn qwen4_calibrated_3_gdn_lookahead_schedule_and_dma_overlap() {
        let slot_bytes = FLATCAKE_STAGING_SLOT_BYTES as u64;
        let mut lookahead =
            GdnLookaheadScheduler::qwen4_calibrated(0, 0, slot_bytes, 16).unwrap();
        assert_eq!(lookahead.layer_count(), 10);

        // Verify Table 41 per-layer lookahead k and RetroAttention rescue budget.
        assert_eq!(lookahead.policy(3).unwrap().lookahead_k, 2);
        assert_eq!(lookahead.policy(3).unwrap().trigger_layer, 1);
        assert_eq!(lookahead.policy(15).unwrap().lookahead_k, 1);
        assert_eq!(lookahead.policy(15).unwrap().retro_attention_tokens, 512);
        assert_eq!(lookahead.policy(19).unwrap().retro_attention_tokens, 512);
        assert_eq!(lookahead.policy(23).unwrap().lookahead_k, 2);
        assert_eq!(lookahead.policy(35).unwrap().lookahead_k, 3);
        assert_eq!(lookahead.policy(39).unwrap().lookahead_k, 3);
        assert_eq!(lookahead.policy(39).unwrap().trigger_layer, 36);

        // Drive a full 40-layer Qwen4 forward pass against Helios's real `TransferScheduler`.
        let mut xfer = TransferScheduler::new(16, 4, 16, 4, 16);
        xfer.start().unwrap();
        let mut qsa_waits_satisfied = 0usize;

        for layer in 0..40usize {
            // 1. Before QSA layer executes, verify prefetch was already queued earlier & ready!
            if QWEN4_QSA_LAYER_INDICES.contains(&layer) {
                let ticket = lookahead
                    .take_wait_ticket(layer)
                    .expect("QSA layer must have an active lookahead prefetch ticket");
                assert!(
                    ticket.trigger_layer < layer,
                    "prefetch for L{layer} must trigger strictly before L{layer}"
                );
                assert!(
                    layer - ticket.trigger_layer <= MAX_GDN_LOOKAHEAD_K,
                    "lookahead depth must be <= 3 GDN layers"
                );
                qsa_waits_satisfied += 1;
            }
            // 2. Launch any lookahead prefetches triggered during this GDN layer.
            for trig in lookahead.triggers_at_layer(layer) {
                let t = lookahead
                    .submit_layer_prefetch(&mut xfer, trig.qsa_layer, slot_bytes, 1)
                    .unwrap();
                assert_eq!(t.completion_slot, trig.completion_slot);
                assert_eq!(t.payload_bytes, slot_bytes);
            }
        }
        assert_eq!(qsa_waits_satisfied, 10);
        assert_eq!(lookahead.total_submitted_prefetches(), 10);
        assert_eq!(lookahead.total_submitted_bytes(), 10 * slot_bytes);
        assert_eq!(xfer.submitted_cmds, 10);
    }

    #[test]
    fn lookahead_validation_rejects_out_of_range_k() {
        assert!(GdnLookaheadScheduler::uniform(&[3], 0, 0, 0, 4096, 0).is_err());
        assert!(GdnLookaheadScheduler::uniform(&[3], 4, 0, 0, 4096, 0).is_err());
        assert!(GdnLookaheadScheduler::uniform(&[1], 2, 0, 0, 4096, 0).is_err());
        assert!(GdnLookaheadScheduler::uniform(&[3], 2, 0, 0, 1000, 0).is_err());
    }
}
