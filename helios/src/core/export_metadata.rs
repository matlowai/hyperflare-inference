/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Size bounds on the bodies publication will sign, before reading payload sources.

use super::{PublishRequest, initializer_merge_length};
use crate::core::{invalid, prepared_weights, protection, schema::{self, wire}};
use prost::encoding::message::{encoded_len, encoded_len_repeated};
use prost::Message;

#[derive(Default)]
pub(super) struct RankBudget {
    signed: u64,
    reconstructed: u64,
}

impl RankBudget {
    pub(super) fn include(
        &mut self,
        deployment: &str,
        rank: &wire::RankBody,
        size: usize,
        before_compaction: bool,
    ) -> crate::Result<()> {
        let reconstructed = prepared_weights::reconstructed_rank_nbytes(rank, size)
            .map_err(|e| invalid(format!("deployment {deployment} rank {}: {e}", rank.rank)))?;
        // An inline catalog can shrink on the wire but not in the reconstructed body.
        let signed = if before_compaction {
            size - rank.prepared_weights.as_ref().map_or(0, |w| encoded_len(16, w))
        } else {
            size
        };
        if signed > schema::MAX_BODY {
            return Err(invalid(format!(
                "deployment {deployment} rank {} signed metadata: {signed} bytes exceeds {}",
                rank.rank, schema::MAX_BODY,
            )));
        }
        self.signed += signed as u64;
        self.reconstructed += reconstructed;
        for (kind, bytes) in [("signed", self.signed), ("reconstructed", self.reconstructed)] {
            if bytes > schema::MAX_SELECTED_RANK_METADATA {
                return Err(invalid(format!(
                    "deployment {deployment} {kind} rank metadata through rank {}: {bytes} bytes exceeds {}",
                    rank.rank, schema::MAX_SELECTED_RANK_METADATA,
                )));
            }
        }
        Ok(())
    }
}

pub(super) fn preflight(request: &PublishRequest, core: &wire::CoreBody) -> crate::Result<()> {
    let mut descriptor = wire::PayloadDescriptor { id: vec![0; 32], nbytes: 0 };
    let mut descriptor_len = |tag, nbytes| {
        descriptor.nbytes = nbytes;
        encoded_len(tag, &descriptor)
    };
    let mut core_size = core.encoded_len();
    for payload in &request.payloads {
        core_size += descriptor_len(8, payload.nbytes());
    }
    // Compression cannot produce an empty frame; each frame has at least one chunk digest.
    let mut frame = wire::ExecutableResource {
        resource_id: 0,
        kind: 0,
        stored: Some(wire::PayloadSlice {
            payload_id: vec![0; 32], offset: 0, nbytes: 1,
        }),
        decoded_nbytes: 0,
        chunk_nbytes: schema::MAX_CHUNK as u32,
        chunk_sha256: vec![vec![0; 32]],
    };
    let mut commitment = wire::RankCommitment { rank: 0, body_digest: vec![0; 32] };
    for deployment in &request.deployments {
        let body = &deployment.body;
        core_size += encoded_len(10, &wire::DeploymentCommitment {
            deployment_id: body.deployment_id.clone(), body_digest: vec![0; 32],
        });
        let mut dep_size = body.encoded_len() - encoded_len_repeated(8, &body.payloads)
            - encoded_len_repeated(9, &body.ranks);
        for payload in &deployment.payloads {
            dep_size += descriptor_len(8, payload.nbytes());
        }
        let mut budget = RankBudget::default();
        for rank in &deployment.ranks {
            let r = &rank.body;
            commitment.rank = r.rank;
            dep_size += encoded_len(9, &commitment);
            let mut size = r.encoded_len() - encoded_len_repeated(7, &r.payloads)
                - encoded_len_repeated(8, &r.resources);
            // After coalescing, each run retains its first initializer, with a nondecreasing
            // length. Ignore its followers without cloning or repacking any initializers.
            for pair in r.initializers.windows(2) {
                if initializer_merge_length(&pair[0], &pair[1])?.is_some() {
                    size -= encoded_len(6, &pair[1]);
                }
            }
            let mut seen_graph = false;
            for group in rank.resources.chunk_by(|a, b| a.kind == b.kind) {
                let kind = group[0].kind;
                match kind {
                    wire::ExecutableKind::Cubin if !seen_graph => (),
                    wire::ExecutableKind::Graph => seen_graph = true,
                    _ => return Err(invalid(format!(
                        "deployment {} rank {} resources must list cubins before graphs and contain only these kinds",
                        body.deployment_id, r.rank,
                    ))),
                }
                size += descriptor_len(7, group.len() as u64);
                dep_size += descriptor_len(8, group.len() as u64);
                for (position, resource) in group.iter().enumerate() {
                    protection::validate_decoded(resource.nbytes).map_err(|e| invalid(format!(
                        "deployment {} rank {} resource {} ({} bytes): {e}",
                        body.deployment_id, r.rank, resource.path.display(), resource.nbytes,
                    )))?;
                    frame.resource_id += 1;
                    frame.kind = kind as i32;
                    frame.decoded_nbytes = resource.nbytes;
                    frame.stored.as_mut().unwrap().offset = position as u64;
                    size += encoded_len(8, &frame);
                }
            }
            for payload in &rank.payloads {
                size += descriptor_len(7, payload.nbytes());
                dep_size += descriptor_len(8, payload.nbytes());
            }
            budget.include(&body.deployment_id, r, size, true)?;
        }
        if dep_size > schema::MAX_BODY {
            return Err(invalid(format!(
                "deployment {} metadata: at least {dep_size} bytes exceeds {}",
                body.deployment_id, schema::MAX_BODY,
            )));
        }
    }
    if core_size > schema::MAX_BODY {
        return Err(invalid(format!(
            "core metadata: at least {core_size} bytes exceeds {}", schema::MAX_BODY,
        )));
    }
    Ok(())
}
