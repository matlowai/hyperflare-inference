/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Local slice-level synthesis of missing weight payloads from installed cores.
//!
//! When a model core updates (for example removing or reordering a weight tensor
//! inside a layer payload), its signed `PreparedWeightCatalog` and rank
//! `Initializer` maps describe where every tensor sits in the target payload.
//! If an earlier core for the same model is installed in the local cache, this
//! module matches target views against installed donor views, coalesces
//! contiguous byte ranges into minimal copy/zero segments, streams them into a
//! deterministic payload wrapper, and publishes the blob only when its SHA-256
//! matches the target's signed `PayloadId`. Any mismatch or partial coverage
//! falls back cleanly to normal remote download.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs::{self, File, OpenOptions},
    io::Write,
    path::PathBuf,
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use prost::Message;
use ring::digest::{Context as DigestContext, SHA256};

use crate::{Result, os::FileReadAt};

use super::{
    PayloadId,
    cache::{CoreSource, Entry, PayloadObject, Root, Transaction, model_key},
    container::{self, COMPANION_TENSOR, Container},
    prepared_weights,
    progress::AcquisitionProgress,
    protection,
    reader::Metadata,
    schema::{self, wire},
};

/// Maximum inter-view alignment padding inside one initializer that may be
/// filled with zeros during synthesis (matches capture's zero-elision block).
const MAX_ALIGNMENT_GAP: u64 = 64 * 1024;
/// Streaming copy buffer size per worker thread.
const SYNTHESIS_CHUNK: usize = 8 << 20;
/// Maximum parallel synthesis workers.
const MAX_WORKERS: usize = 16;
/// Minimum candidate count before running a 3-blob mismatch probe first.
const PROBE_THRESHOLD: usize = 8;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CanonicalPacking {
    format: String,
    block_size: u64,
    group_size: u64,
    scale_atom_rows: u64,
    tile_order: u64,
    row_rotation: u64,
    locality_tile: u64,
}

impl CanonicalPacking {
    fn from_wire(packing: Option<&wire::PackingParameters>) -> Option<Self> {
        let p = packing?;
        if p.format.is_empty()
            && p.block_size == 0
            && p.group_size == 0
            && p.scale_atom_rows == 0
            && p.tile_order == 0
            && p.row_rotation == 0
            && p.locality_tile == 0
        {
            return None;
        }
        Some(Self {
            format: p.format.clone(),
            block_size: p.block_size,
            group_size: p.group_size,
            scale_atom_rows: p.scale_atom_rows,
            tile_order: p.tile_order,
            row_rotation: p.row_rotation,
            locality_tile: p.locality_tile,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CanonicalPiece {
    source_offset: u64,
    destination_offset: u64,
    contiguous_bytes: u64,
    extents: Vec<u64>,
    source_strides: Vec<u64>,
    destination_strides: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CanonicalSource {
    tensor: String,
    ranges: Vec<(u64, u64)>,
    concatenation_axis: u32,
    pieces: Vec<CanonicalPiece>,
    piece_encoding: String,
}

impl CanonicalSource {
    fn from_wire(source: &wire::WeightSource) -> Self {
        Self {
            tensor: source.tensor.clone(),
            ranges: source.ranges.iter().map(|r| (r.begin, r.end)).collect(),
            concatenation_axis: source.concatenation_axis,
            pieces: source
                .pieces
                .iter()
                .map(|p| CanonicalPiece {
                    source_offset: p.source_offset,
                    destination_offset: p.destination_offset,
                    contiguous_bytes: p.contiguous_bytes,
                    extents: p.extents.clone(),
                    source_strides: p.source_strides.clone(),
                    destination_strides: p.destination_strides.clone(),
                })
                .collect(),
            piece_encoding: source.piece_encoding.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CanonicalPadding {
    offset: u64,
    nbytes: u64,
    fill: Vec<u8>,
}

impl CanonicalPadding {
    fn from_wire(padding: &wire::WeightPadding) -> Self {
        Self {
            offset: padding.offset,
            nbytes: padding.nbytes,
            fill: padding.fill.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ViewLayoutKey {
    dtype: String,
    element_bytes: u32,
    shape: Vec<u64>,
    stride: Vec<u64>,
    layout_type: String,
    nbytes: u64,
    packing: Option<CanonicalPacking>,
    statistics_domain: String,
    sources: Vec<CanonicalSource>,
    padding: Vec<CanonicalPadding>,
}

impl ViewLayoutKey {
    fn from_wire(view: &wire::PreparedWeightView) -> Self {
        Self {
            dtype: view.dtype.clone(),
            element_bytes: view.element_bytes,
            shape: view.shape.clone(),
            stride: view.stride.clone(),
            layout_type: view.layout_type.clone(),
            nbytes: view.nbytes,
            packing: CanonicalPacking::from_wire(view.packing.as_ref()),
            statistics_domain: view.statistics_domain.clone(),
            sources: view.sources.iter().map(CanonicalSource::from_wire).collect(),
            padding: view
                .padding
                .iter()
                .map(CanonicalPadding::from_wire)
                .collect(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ExactViewKey {
    name: String,
    layout: ViewLayoutKey,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum DonorSlice {
    Copy {
        source: PayloadId,
        offset: u64,
        len: u64,
    },
    Zero {
        len: u64,
    },
}

#[derive(Clone, Debug)]
struct DonorView {
    priority: u8,
    tensor_parallel: u32,
    rank: u32,
    slices: Vec<DonorSlice>,
}

#[derive(Clone, Debug)]
struct DonorInitSpan {
    dest_start: u64,
    dest_end: u64,
    payload_id: PayloadId,
    payload_offset: u64,
    available: bool,
}

#[derive(Default)]
struct DonorIndex {
    exact: HashMap<ExactViewKey, Vec<DonorView>>,
    by_source: HashMap<ViewLayoutKey, Vec<DonorView>>,
    blobs: HashMap<PayloadId, (PathBuf, u64)>,
}

impl DonorIndex {
    fn is_empty(&self) -> bool {
        self.exact.is_empty() && self.by_source.is_empty()
    }

    fn lookup(
        &self,
        view: &wire::PreparedWeightView,
        target_tp: u32,
        target_rank: u32,
    ) -> Option<&DonorView> {
        let layout = ViewLayoutKey::from_wire(view);
        let exact_key = ExactViewKey {
            name: view.name.clone(),
            layout: layout.clone(),
        };
        if let Some(candidates) = self.exact.get(&exact_key)
            && let Some(best) = select_best_donor(candidates, target_tp, target_rank)
        {
            return Some(best);
        }
        if !layout.sources.is_empty()
            && let Some(candidates) = self.by_source.get(&layout)
            && let Some(best) = select_best_donor(candidates, target_tp, target_rank)
        {
            return Some(best);
        }
        None
    }
}

fn select_best_donor(
    candidates: &[DonorView],
    target_tp: u32,
    target_rank: u32,
) -> Option<&DonorView> {
    candidates.iter().min_by_key(|donor| {
        (
            donor.priority,
            donor.tensor_parallel != target_tp,
            donor.rank != target_rank,
        )
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Segment {
    Copy {
        source: PayloadId,
        source_offset: u64,
        len: u64,
    },
    Zero {
        len: u64,
    },
}

impl Segment {
    fn len(&self) -> u64 {
        match self {
            Self::Copy { len, .. } | Self::Zero { len } => *len,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct SynthesisPlan {
    pub(crate) target: PayloadId,
    pub(crate) length: u64,
    pub(crate) segments: Vec<Segment>,
}

fn coalesce_segments(raw: Vec<Segment>) -> Vec<Segment> {
    let mut out: Vec<Segment> = Vec::with_capacity(raw.len());
    for segment in raw {
        if segment.len() == 0 {
            continue;
        }
        match (out.last_mut(), &segment) {
            (
                Some(Segment::Copy {
                    source: prev_source,
                    source_offset: prev_off,
                    len: prev_len,
                }),
                Segment::Copy {
                    source,
                    source_offset,
                    len,
                },
            ) if prev_source == source && prev_off.checked_add(*prev_len) == Some(*source_offset) =>
            {
                *prev_len += *len;
            }
            (Some(Segment::Zero { len: prev_len }), Segment::Zero { len }) => {
                *prev_len += *len;
            }
            _ => out.push(segment),
        }
    }
    out
}

fn is_weight_role(role: i32) -> bool {
    matches!(
        wire::PayloadRole::try_from(role),
        Ok(wire::PayloadRole::Weights | wire::PayloadRole::TunedWeights)
    )
}

fn checkpoint_revision(deployment: &wire::DeploymentBody) -> Option<&str> {
    if let Some(prep) = deployment.preparation.as_ref()
        && !prep.checkpoint_revision.is_empty()
    {
        return Some(prep.checkpoint_revision.as_str());
    }
    #[allow(deprecated)]
    if let Some(rebuild) = deployment.rebuild.as_ref()
        && !rebuild.checkpoint_revision.is_empty()
    {
        return Some(rebuild.checkpoint_revision.as_str());
    }
    None
}

fn build_donor_view_slices(
    spans: &[DonorInitSpan],
    view_start: u64,
    view_end: u64,
) -> Option<Vec<DonorSlice>> {
    if view_end <= view_start {
        return None;
    }
    let start_idx = spans.partition_point(|span| span.dest_end <= view_start);
    let mut cursor = view_start;
    let mut slices = Vec::new();
    for span in &spans[start_idx..] {
        if span.dest_start >= view_end {
            break;
        }
        if !span.available {
            return None;
        }
        if span.dest_start > cursor {
            slices.push(DonorSlice::Zero {
                len: span.dest_start - cursor,
            });
            cursor = span.dest_start;
        }
        let ov_start = cursor.max(span.dest_start);
        let ov_end = view_end.min(span.dest_end);
        if ov_end > ov_start {
            let rel = ov_start - span.dest_start;
            let offset = span.payload_offset.checked_add(rel)?;
            slices.push(DonorSlice::Copy {
                source: span.payload_id,
                offset,
                len: ov_end - ov_start,
            });
            cursor = ov_end;
        }
    }
    if cursor < view_end {
        slices.push(DonorSlice::Zero {
            len: view_end - cursor,
        });
    }
    Some(slices)
}

fn emit_donor_subrange(
    slices: &[DonorSlice],
    sub_start: u64,
    sub_end: u64,
    out: &mut Vec<Segment>,
) -> bool {
    if sub_end <= sub_start {
        return true;
    }
    let mut pos = 0u64;
    let mut emitted = 0u64;
    for slice in slices {
        let s_len = match slice {
            DonorSlice::Copy { len, .. } | DonorSlice::Zero { len } => *len,
        };
        let Some(next_pos) = pos.checked_add(s_len) else {
            return false;
        };
        if next_pos > sub_start && pos < sub_end {
            let a = pos.max(sub_start);
            let b = next_pos.min(sub_end);
            let count = b - a;
            match slice {
                DonorSlice::Copy { source, offset, .. } => {
                    let Some(src_off) = offset.checked_add(a - pos) else {
                        return false;
                    };
                    out.push(Segment::Copy {
                        source: *source,
                        source_offset: src_off,
                        len: count,
                    });
                }
                DonorSlice::Zero { .. } => {
                    out.push(Segment::Zero { len: count });
                }
            }
            emitted += count;
        }
        pos = next_pos;
        if pos >= sub_end {
            break;
        }
    }
    emitted == sub_end - sub_start
}

fn index_donor_entry(
    root: &Root,
    entry: &Entry,
    target_model_identity: &str,
    require_identity_match: bool,
    target_revision: Option<&str>,
    index: &mut DonorIndex,
) -> bool {
    let Ok(primary) = root.primary(entry) else {
        return false;
    };
    let Ok(metadata) = Metadata::open(&primary) else {
        return false;
    };
    let Ok(envelope) = protection::envelope(&metadata.envelope) else {
        return false;
    };
    let Ok(core) = wire::CoreBody::decode(envelope.core_body.as_slice()) else {
        return false;
    };
    if require_identity_match
        && (target_model_identity.is_empty() || core.model_identity != target_model_identity)
    {
        return false;
    }
    let bodies = metadata.body_store();
    let mut added_any = false;
    let mut deployment_lengths: HashMap<PayloadId, u64> = HashMap::new();
    for desc in &core.payloads {
        if let Ok(bytes) = <[u8; 32]>::try_from(desc.id.as_slice()) {
            deployment_lengths.insert(PayloadId::from_bytes(bytes), desc.nbytes);
        }
    }

    let mut rank_map: HashMap<(u32, u32), &wire::SignedRank> = HashMap::new();
    for signed_rank in &envelope.ranks {
        rank_map
            .entry((signed_rank.deployment, signed_rank.rank))
            .or_insert(signed_rank);
    }

    for signed_dep in &envelope.deployments {
        let Ok(dep_bytes) =
            protection::read_deployment_body(signed_dep, Some(bodies.as_ref()))
        else {
            continue;
        };
        let Ok(deployment) = wire::DeploymentBody::decode(dep_bytes.as_ref()) else {
            continue;
        };
        let donor_rev = checkpoint_revision(&deployment);
        let priority = match (target_revision, donor_rev) {
            (Some(t), Some(d)) if t != d => continue,
            (Some(_), Some(_)) => 0,
            _ => 1,
        };
        let mut dep_lengths = deployment_lengths.clone();
        for desc in &deployment.payloads {
            if let Ok(bytes) = <[u8; 32]>::try_from(desc.id.as_slice()) {
                dep_lengths.insert(PayloadId::from_bytes(bytes), desc.nbytes);
            }
        }
        let mut selected_rank_bytes = 0u64;
        for commitment in &deployment.ranks {
            let Some(signed_rank) = rank_map.get(&(signed_dep.index, commitment.rank)) else {
                continue;
            };
            let rank_decoded_len = match &signed_rank.external_body {
                Some(ext) => ext.decoded_nbytes,
                None => signed_rank.body.len() as u64,
            };
            selected_rank_bytes = selected_rank_bytes.saturating_add(rank_decoded_len);
            if selected_rank_bytes > schema::MAX_SELECTED_RANK_METADATA as u64 {
                break;
            }
            let Ok(rank_bytes) =
                protection::read_rank_body(signed_rank, Some(bodies.as_ref()))
            else {
                continue;
            };
            let Ok(rank) = wire::RankBody::decode(rank_bytes.as_ref()) else {
                continue;
            };
            let Ok(Some(catalog)) = prepared_weights::catalog(&rank) else {
                continue;
            };
            if catalog.views.is_empty() {
                continue;
            }
            let mut rank_lengths = dep_lengths.clone();
            for desc in &rank.payloads {
                if let Ok(bytes) = <[u8; 32]>::try_from(desc.id.as_slice()) {
                    rank_lengths.insert(PayloadId::from_bytes(bytes), desc.nbytes);
                }
            }
            let mut inits_by_alloc: HashMap<&str, Vec<DonorInitSpan>> = HashMap::new();
            for init in &rank.initializers {
                let Some(use_) = init.source.as_ref() else {
                    continue;
                };
                if !is_weight_role(use_.role) {
                    continue;
                }
                let Some(slice) = use_.slice.as_ref() else {
                    continue;
                };
                if slice.nbytes == 0 {
                    continue;
                }
                let Ok(bytes) = <[u8; 32]>::try_from(slice.payload_id.as_slice()) else {
                    continue;
                };
                let pid = PayloadId::from_bytes(bytes);
                let Some(dest_end) = init.destination_offset.checked_add(slice.nbytes) else {
                    continue;
                };
                let available = if index.blobs.contains_key(&pid) {
                    true
                } else if let Some(&expected_len) = rank_lengths.get(&pid)
                    && let Ok(Some(path)) = root.cached_blob_path(pid, expected_len)
                {
                    index.blobs.insert(pid, (path, expected_len));
                    true
                } else {
                    false
                };
                inits_by_alloc
                    .entry(init.allocation.as_str())
                    .or_default()
                    .push(DonorInitSpan {
                        dest_start: init.destination_offset,
                        dest_end,
                        payload_id: pid,
                        payload_offset: slice.offset,
                        available,
                    });
            }
            for spans in inits_by_alloc.values_mut() {
                spans.sort_by_key(|span| span.dest_start);
                // Drop overlapping spans so donor mapping is never ambiguous.
                let mut valid = true;
                for pair in spans.windows(2) {
                    if pair[0].dest_end > pair[1].dest_start {
                        valid = false;
                        break;
                    }
                }
                if !valid {
                    spans.clear();
                }
            }

            for view in &catalog.views {
                if view.nbytes == 0 {
                    continue;
                }
                let Some(alloc) = rank.allocations.get(view.allocation as usize) else {
                    continue;
                };
                let Some(view_end) = view.offset.checked_add(view.nbytes) else {
                    continue;
                };
                let spans = inits_by_alloc
                    .get(alloc.name.as_str())
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let Some(slices) = build_donor_view_slices(spans, view.offset, view_end) else {
                    continue;
                };
                let donor_view = DonorView {
                    priority,
                    tensor_parallel: deployment.tensor_parallel,
                    rank: rank.rank,
                    slices,
                };
                let layout = ViewLayoutKey::from_wire(view);
                if !layout.sources.is_empty() {
                    index
                        .by_source
                        .entry(layout.clone())
                        .or_default()
                        .push(donor_view.clone());
                }
                let exact_key = ExactViewKey {
                    name: view.name.clone(),
                    layout,
                };
                index.exact.entry(exact_key).or_default().push(donor_view);
                added_any = true;
            }
        }
    }
    added_any
}

fn collect_donor_index(
    root: &Root,
    source: &CoreSource<'_>,
    caller_model_key: Option<&str>,
) -> (Vec<Entry>, DonorIndex) {
    let target_model_identity = source
        .verified()
        .first()
        .map(|verified| verified.core().model_identity.as_str())
        .unwrap_or("");
    let target_revision = source
        .verified()
        .iter()
        .filter_map(|verified| verified.deployment().and_then(checkpoint_revision))
        .next();

    let mut preferred_keys: BTreeSet<String> = BTreeSet::new();
    if let Some(key) = caller_model_key
        && !key.is_empty()
    {
        preferred_keys.insert(key.to_owned());
    }
    if !target_model_identity.is_empty()
        && let Ok(key) = model_key(target_model_identity)
    {
        preferred_keys.insert(key);
    }

    let mut leases = Vec::new();
    let mut index = DonorIndex::default();

    let mut scan_model = |model: &str, require_identity_match: bool| {
        let Ok(versions) = root.versions(model) else {
            return;
        };
        for version in versions {
            let Ok(Some(entry)) = root.try_entry(model, &version) else {
                continue;
            };
            if index_donor_entry(
                root,
                &entry,
                target_model_identity,
                require_identity_match,
                target_revision,
                &mut index,
            ) {
                leases.push(entry);
            }
        }
    };

    for key in &preferred_keys {
        scan_model(key, false);
    }
    // Also discover donors installed under a different cache model key when
    // they declare the exact same signed `model_identity`.
    if !target_model_identity.is_empty()
        && let Ok(all_models) = root.models()
    {
        for key in all_models {
            if preferred_keys.contains(&key) {
                continue;
            }
            scan_model(&key, true);
        }
    }

    (leases, index)
}

#[derive(Clone, Copy)]
struct TargetInitRef<'a> {
    payload_offset: u64,
    allocation: &'a str,
    dest_offset: u64,
    nbytes: u64,
}

fn plan_for_rank(
    target: PayloadId,
    target_length: u64,
    target_tp: u32,
    rank: &wire::RankBody,
    inits: &mut [TargetInitRef<'_>],
    views_by_alloc: &HashMap<&str, Vec<&wire::PreparedWeightView>>,
    donors: &DonorIndex,
) -> Option<SynthesisPlan> {
    inits.sort_by_key(|item| item.payload_offset);
    let mut cursor = 0u64;
    let mut segments = Vec::new();
    let mut total_gap = 0u64;
    let max_total_gap = (target_length / 100).max(MAX_ALIGNMENT_GAP);

    for init in inits.iter() {
        if init.payload_offset != cursor {
            return None;
        }
        let dest_end = init.dest_offset.checked_add(init.nbytes)?;
        let views = views_by_alloc.get(init.allocation)?.as_slice();
        let start_idx = views.partition_point(|view| {
            view.offset
                .checked_add(view.nbytes)
                .is_some_and(|end| end <= init.dest_offset)
        });
        let mut pos = init.dest_offset;
        for &view in &views[start_idx..] {
            if view.offset >= dest_end {
                break;
            }
            if view.offset > pos {
                let gap = view.offset - pos;
                if gap > MAX_ALIGNMENT_GAP {
                    return None;
                }
                total_gap = total_gap.checked_add(gap)?;
                if total_gap > max_total_gap {
                    return None;
                }
                segments.push(Segment::Zero { len: gap });
                pos = view.offset;
            }
            let view_end = view.offset.checked_add(view.nbytes)?;
            let ov_start = pos.max(view.offset);
            let ov_end = dest_end.min(view_end);
            if ov_end > ov_start {
                let donor = donors.lookup(view, target_tp, rank.rank)?;
                if !emit_donor_subrange(
                    &donor.slices,
                    ov_start - view.offset,
                    ov_end - view.offset,
                    &mut segments,
                ) {
                    return None;
                }
                pos = ov_end;
            }
        }
        if pos < dest_end {
            let gap = dest_end - pos;
            if gap > MAX_ALIGNMENT_GAP {
                return None;
            }
            total_gap = total_gap.checked_add(gap)?;
            if total_gap > max_total_gap {
                return None;
            }
            segments.push(Segment::Zero { len: gap });
        }
        cursor = cursor.checked_add(init.nbytes)?;
    }

    if cursor != target_length {
        return None;
    }
    let coalesced = coalesce_segments(segments);
    let total_len: u64 = coalesced.iter().map(Segment::len).sum();
    if total_len != target_length
        || !coalesced
            .iter()
            .any(|seg| matches!(seg, Segment::Copy { .. }))
    {
        return None;
    }
    Some(SynthesisPlan {
        target,
        length: target_length,
        segments: coalesced,
    })
}

fn build_synthesis_plans(
    source: &CoreSource<'_>,
    remote: &BTreeMap<Vec<u8>, (String, String)>,
    required: &BTreeMap<Vec<u8>, (PayloadId, u64)>,
    donors: &DonorIndex,
) -> Vec<SynthesisPlan> {
    let mut missing_targets: BTreeMap<PayloadId, u64> = BTreeMap::new();
    for (id_bytes, (file, _)) in remote {
        if file.is_empty() {
            continue;
        }
        if let Some((pid, len)) = required.get(id_bytes) {
            missing_targets.insert(*pid, *len);
        } else if let Ok(bytes) = <[u8; 32]>::try_from(id_bytes.as_slice()) {
            let pid = PayloadId::from_bytes(bytes);
            for verified in source.verified() {
                if let Ok(len) = verified.catalog().length(id_bytes) {
                    missing_targets.insert(pid, len);
                    break;
                }
            }
        }
    }
    if missing_targets.is_empty() {
        return Vec::new();
    }

    let mut planned: BTreeMap<PayloadId, SynthesisPlan> = BTreeMap::new();
    for verified in source.verified() {
        let Some(deployment) = verified.deployment() else {
            continue;
        };
        let target_tp = deployment.tensor_parallel;
        for rank in verified.ranks() {
            let Ok(Some(catalog)) = prepared_weights::catalog(rank) else {
                continue;
            };
            if catalog.views.is_empty() {
                continue;
            }
            let mut by_payload: HashMap<PayloadId, Vec<TargetInitRef<'_>>> = HashMap::new();
            let mut non_weight_payloads: BTreeSet<PayloadId> = BTreeSet::new();
            for init in &rank.initializers {
                let Some(use_) = init.source.as_ref() else {
                    continue;
                };
                let Some(slice) = use_.slice.as_ref() else {
                    continue;
                };
                let Ok(bytes) = <[u8; 32]>::try_from(slice.payload_id.as_slice()) else {
                    continue;
                };
                let pid = PayloadId::from_bytes(bytes);
                if !missing_targets.contains_key(&pid) || planned.contains_key(&pid) {
                    continue;
                }
                if !is_weight_role(use_.role) {
                    non_weight_payloads.insert(pid);
                    continue;
                }
                if slice.nbytes == 0 {
                    continue;
                }
                by_payload.entry(pid).or_default().push(TargetInitRef {
                    payload_offset: slice.offset,
                    allocation: init.allocation.as_str(),
                    dest_offset: init.destination_offset,
                    nbytes: slice.nbytes,
                });
            }
            if by_payload.is_empty() {
                continue;
            }

            let mut views_by_alloc: HashMap<&str, Vec<&wire::PreparedWeightView>> = HashMap::new();
            for view in &catalog.views {
                if view.nbytes == 0 {
                    continue;
                }
                let Some(alloc) = rank.allocations.get(view.allocation as usize) else {
                    continue;
                };
                views_by_alloc
                    .entry(alloc.name.as_str())
                    .or_default()
                    .push(view);
            }
            for views in views_by_alloc.values_mut() {
                views.sort_by_key(|view| view.offset);
                // Verify views within an allocation are non-overlapping so slice
                // ownership is unambiguous.
                let mut valid = true;
                for pair in views.windows(2) {
                    let Some(end) = pair[0].offset.checked_add(pair[0].nbytes) else {
                        valid = false;
                        break;
                    };
                    if end > pair[1].offset {
                        valid = false;
                        break;
                    }
                }
                if !valid {
                    views.clear();
                }
            }

            for (pid, mut inits) in by_payload {
                if non_weight_payloads.contains(&pid) || planned.contains_key(&pid) {
                    continue;
                }
                let Some(&target_length) = missing_targets.get(&pid) else {
                    continue;
                };
                if target_length == 0 {
                    continue;
                }
                if let Some(plan) = plan_for_rank(
                    pid,
                    target_length,
                    target_tp,
                    rank,
                    &mut inits,
                    &views_by_alloc,
                    donors,
                ) {
                    planned.insert(pid, plan);
                }
            }
        }
    }
    planned.into_values().collect()
}

enum ExecuteOutcome {
    Synthesized(PayloadObject),
    AlreadyPresent(PayloadObject),
    Mismatch,
    Cancelled,
}

#[cfg(target_os = "linux")]
fn fadvise_sequential(file: &File) {
    use std::os::fd::AsRawFd;
    unsafe {
        libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_SEQUENTIAL);
    }
}

#[cfg(not(target_os = "linux"))]
fn fadvise_sequential(_file: &File) {}

#[cfg(target_os = "linux")]
fn fadvise_dontneed(file: &File) {
    use std::os::fd::AsRawFd;
    unsafe {
        libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    }
}

#[cfg(not(target_os = "linux"))]
fn fadvise_dontneed(_file: &File) {}

fn execute_plan(
    root: &Root,
    plan: &SynthesisPlan,
    blobs: &HashMap<PayloadId, (PathBuf, u64)>,
    buffer: &mut Vec<u8>,
    progress: Option<&AcquisitionProgress>,
) -> ExecuteOutcome {
    if progress.is_some_and(AcquisitionProgress::is_cancelled) {
        return ExecuteOutcome::Cancelled;
    }
    if let Ok(Some(existing)) = root.verified_payload(plan.target, plan.length) {
        return ExecuteOutcome::AlreadyPresent(existing);
    }

    let Ok(transaction) = Transaction::begin(root) else {
        return ExecuteOutcome::Mismatch;
    };
    let Ok(staged) = transaction.staging_file("wrapped") else {
        return ExecuteOutcome::Mismatch;
    };

    let mut donor_files: HashMap<PayloadId, (File, u64, u64)> = HashMap::new();
    let result = (|| -> std::result::Result<ExecuteOutcome, ()> {
        let mut out = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&staged)
            .map_err(|_| ())?;
        let prefix = container::companion_prefix(plan.length).map_err(|_| ())?;
        out.write_all(&prefix).map_err(|_| ())?;

        let mut digest = DigestContext::new(&SHA256);
        let mut written = 0u64;

        for segment in &plan.segments {
            if progress.is_some_and(AcquisitionProgress::is_cancelled) {
                return Ok(ExecuteOutcome::Cancelled);
            }
            match *segment {
                Segment::Copy {
                    source,
                    source_offset,
                    len,
                } => {
                    if !donor_files.contains_key(&source) {
                        let (path, expected_len) = blobs.get(&source).ok_or(())?;
                        let container = Container::open(path).map_err(|_| ())?;
                        let slice = container.tensor(COMPANION_TENSOR).map_err(|_| ())?;
                        if slice.len() != *expected_len {
                            return Err(());
                        }
                        let file = File::open(path).map_err(|_| ())?;
                        fadvise_sequential(&file);
                        donor_files.insert(source, (file, slice.offset(), slice.len()));
                    }
                    let (src_file, base_offset, src_len) =
                        donor_files.get(&source).ok_or(())?;
                    if source_offset.checked_add(len).is_none_or(|end| end > *src_len) {
                        return Err(());
                    }
                    let mut remaining = len;
                    let mut pos = base_offset.checked_add(source_offset).ok_or(())?;
                    while remaining > 0 {
                        if progress.is_some_and(AcquisitionProgress::is_cancelled) {
                            return Ok(ExecuteOutcome::Cancelled);
                        }
                        let chunk = remaining.min(buffer.len() as u64) as usize;
                        src_file
                            .read_exact_at(&mut buffer[..chunk], pos)
                            .map_err(|_| ())?;
                        if let Some(progress) = progress {
                            progress.record_local_source_bytes(chunk as u64);
                        }
                        digest.update(&buffer[..chunk]);
                        out.write_all(&buffer[..chunk]).map_err(|_| ())?;
                        if let Some(progress) = progress {
                            progress.record_materialized_copy_bytes(chunk as u64);
                            progress.record_verification_bytes(chunk as u64);
                        }
                        pos += chunk as u64;
                        remaining -= chunk as u64;
                        written += chunk as u64;
                    }
                }
                Segment::Zero { len } => {
                    let mut remaining = len;
                    let zero_chunk = remaining.min(buffer.len() as u64) as usize;
                    buffer[..zero_chunk].fill(0);
                    while remaining > 0 {
                        if progress.is_some_and(AcquisitionProgress::is_cancelled) {
                            return Ok(ExecuteOutcome::Cancelled);
                        }
                        let chunk = remaining.min(buffer.len() as u64) as usize;
                        digest.update(&buffer[..chunk]);
                        out.write_all(&buffer[..chunk]).map_err(|_| ())?;
                        if let Some(progress) = progress {
                            progress.record_materialized_fill_bytes(chunk as u64);
                            progress.record_verification_bytes(chunk as u64);
                        }
                        remaining -= chunk as u64;
                        written += chunk as u64;
                    }
                }
            }
        }

        if written != plan.length {
            return Ok(ExecuteOutcome::Mismatch);
        }
        let actual = PayloadId::from_digest(digest.finish());
        if actual != plan.target {
            return Ok(ExecuteOutcome::Mismatch);
        }
        out.sync_all().map_err(|_| ())?;
        fadvise_dontneed(&out);
        for (src_file, _, _) in donor_files.values() {
            fadvise_dontneed(src_file);
        }
        drop(out);
        let object = root
            .publish_verified_payload(&transaction, &staged, plan.target, plan.length)
            .map_err(|_| ())?;
        Ok(ExecuteOutcome::Synthesized(object))
    })();

    match result {
        Ok(ExecuteOutcome::Synthesized(object)) => ExecuteOutcome::Synthesized(object),
        Ok(ExecuteOutcome::AlreadyPresent(object)) => ExecuteOutcome::AlreadyPresent(object),
        Ok(ExecuteOutcome::Cancelled) => {
            let _ = fs::remove_file(&staged);
            ExecuteOutcome::Cancelled
        }
        Ok(ExecuteOutcome::Mismatch) | Err(()) => {
            let _ = fs::remove_file(&staged);
            ExecuteOutcome::Mismatch
        }
    }
}

/// Attempt to synthesize missing remote weight payloads from installed cores in
/// `root`. Returns every verified `PayloadObject` newly synthesized (or found
/// already installed) so the caller can pin them and drop them from `remote`.
///
/// Synthesis failures and SHA-256 mismatches are non-fatal and leave the
/// corresponding payload in `remote` for normal download. Cooperative
/// cancellation via `progress` stops workers and returns an error.
pub(crate) fn synthesize_remote_payloads(
    root: &Root,
    source: &CoreSource<'_>,
    caller_model_key: Option<&str>,
    remote: &BTreeMap<Vec<u8>, (String, String)>,
    required: &BTreeMap<Vec<u8>, (PayloadId, u64)>,
    progress: Option<&AcquisitionProgress>,
) -> Result<Vec<PayloadObject>> {
    if !remote.values().any(|(file, _)| !file.is_empty()) {
        return Ok(Vec::new());
    }
    if progress.is_some_and(AcquisitionProgress::is_cancelled) {
        return Err("model acquisition cancelled; partial transport content is retained".into());
    }

    let (_leases, donors) = collect_donor_index(root, source, caller_model_key);
    if donors.is_empty() {
        return Ok(Vec::new());
    }
    let plans = build_synthesis_plans(source, remote, required, &donors);
    if plans.is_empty() {
        return Ok(Vec::new());
    }

    let mut produced: Vec<PayloadObject> = Vec::new();
    let mut probed: BTreeSet<usize> = BTreeSet::new();

    if plans.len() > PROBE_THRESHOLD {
        let probe_indices = [0, plans.len() / 2, plans.len() - 1];
        let mut buffer = vec![0u8; SYNTHESIS_CHUNK];
        let mut hits = 0usize;
        for index in probe_indices {
            if !probed.insert(index) {
                continue;
            }
            match execute_plan(root, &plans[index], &donors.blobs, &mut buffer, progress) {
                ExecuteOutcome::Synthesized(object) | ExecuteOutcome::AlreadyPresent(object) => {
                    hits += 1;
                    produced.push(object);
                }
                ExecuteOutcome::Mismatch => {}
                ExecuteOutcome::Cancelled => {
                    return Err(
                        "model acquisition cancelled; partial transport content is retained".into(),
                    );
                }
            }
        }
        if hits == 0 {
            // None of the representative payloads matched their signed digests;
            // bail out early and let remote download handle the batch.
            return Ok(Vec::new());
        }
    }

    let remaining: Vec<&SynthesisPlan> = plans
        .iter()
        .enumerate()
        .filter(|(index, _)| !probed.contains(index))
        .map(|(_, plan)| plan)
        .collect();
    if remaining.is_empty() {
        return Ok(produced);
    }

    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(MAX_WORKERS)
        .min(remaining.len())
        .max(1);
    let next = AtomicUsize::new(0);
    let cancelled = AtomicBool::new(false);
    let collected: Mutex<Vec<PayloadObject>> = Mutex::new(Vec::new());

    std::thread::scope(|scope| {
        for _ in 0..workers {
            let remaining = &remaining;
            let blobs = &donors.blobs;
            let next = &next;
            let cancelled = &cancelled;
            let collected = &collected;
            scope.spawn(move || {
                let mut buffer = vec![0u8; SYNTHESIS_CHUNK];
                loop {
                    if cancelled.load(Ordering::Acquire) {
                        return;
                    }
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(plan) = remaining.get(index) else {
                        return;
                    };
                    match execute_plan(root, plan, blobs, &mut buffer, progress) {
                        ExecuteOutcome::Synthesized(object)
                        | ExecuteOutcome::AlreadyPresent(object) => {
                            collected
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .push(object);
                        }
                        ExecuteOutcome::Mismatch => {}
                        ExecuteOutcome::Cancelled => {
                            cancelled.store(true, Ordering::Release);
                            return;
                        }
                    }
                }
            });
        }
    });

    if cancelled.load(Ordering::Acquire) {
        return Err("model acquisition cancelled; partial transport content is retained".into());
    }
    produced.extend(
        collected
            .into_inner()
            .unwrap_or_else(|e| e.into_inner()),
    );
    Ok(produced)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{
        derivation,
        protection::{EnvelopeBuilder, Selection},
        reader::{LOCATIONS, MANIFEST, external_body_tensor},
    };
    use crate::runtime_core::Publisher;
    use ring::signature::{Ed25519KeyPair, KeyPair};
    use std::path::Path;
    use std::sync::atomic::AtomicU64;

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "helios-synthesis-{tag}-{}-{seq}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn test_signer() -> (Ed25519KeyPair, Publisher) {
        let key_pair = Ed25519KeyPair::from_seed_unchecked(&[0x42u8; 32]).unwrap();
        let public_key: [u8; 32] = key_pair.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "test".into(),
            namespace: "local-development".into(),
            public_key,
            development: true,
        };
        (key_pair, publisher)
    }

    fn sha256_bytes(bytes: &[u8]) -> Vec<u8> {
        PayloadId::of(bytes).as_bytes().to_vec()
    }

    #[allow(clippy::too_many_arguments)]
    fn write_test_core(
        dir: &Path,
        key_pair: &Ed25519KeyPair,
        publisher: &Publisher,
        model_identity: &str,
        checkpoint_revision: &str,
        layer_bytes: &[u8],
        views: Vec<wire::PreparedWeightView>,
        initializers: Vec<wire::Initializer>,
        spill_external: bool,
    ) -> (PathBuf, PayloadId) {
        fs::create_dir_all(dir).unwrap();
        let layer_id = PayloadId::of(layer_bytes);
        let core_id = PayloadId::of(format!("{model_identity}:{layer_id}").as_bytes());
        let layer_rel = "weights/layer-000.safetensors";

        let graph_plain = b"graph-bytes";
        let (graph_zstd, graph_compressed) = protection::compress(graph_plain).unwrap();
        let graph_id = PayloadId::of(&graph_zstd);
        let graph_rel = "deployments/gb202-tp1/rank-0/graphs.safetensors";

        let mut rank = wire::RankBody {
            rank: 0,
            deployment_id: "gb202-tp1".into(),
            context: Some(Default::default()),
            allocations: vec![wire::Allocation {
                name: "device-0".into(),
                nbytes: 1 << 20,
                alignment: 256,
                address: Some(0x10000),
                memory: 0,
                sizing: None,
                relocations: vec![],
            }],
            initializers,
            payloads: vec![
                wire::PayloadDescriptor {
                    id: layer_id.as_bytes().to_vec(),
                    nbytes: layer_bytes.len() as u64,
                },
                wire::PayloadDescriptor {
                    id: graph_id.as_bytes().to_vec(),
                    nbytes: graph_zstd.len() as u64,
                },
            ],
            resources: vec![wire::ExecutableResource {
                resource_id: 1,
                kind: wire::ExecutableKind::Graph as i32,
                stored: Some(wire::PayloadSlice {
                    payload_id: graph_id.as_bytes().to_vec(),
                    offset: 0,
                    nbytes: graph_zstd.len() as u64,
                }),
                decoded_nbytes: graph_plain.len() as u64,
                chunk_nbytes: protection::CHUNK as u32,
                chunk_sha256: graph_compressed.chunk_sha256,
            }],
            graphs: vec![wire::Graph {
                name: "decode".into(),
                resource: 0,
                node_count: 1,
                ..Default::default()
            }],
            prepared_weights: Some(wire::PreparedWeightCatalog {
                version: 1,
                views,
                unavailable: vec![],
            }),
            ..Default::default()
        };
        prepared_weights::compact(&mut rank).unwrap();
        let rank_bytes = rank.encode_to_vec();

        let contract = crate::runtime_core::wire::ServingContract {
            model_id: model_identity.into(),
            identity: format!("{model_identity}-sm120"),
            max_sequence_tokens: 8,
            prefill_chunk_size: 1,
            pages: 1,
            state_rows: 1,
            page_tokens: 1,
            model_contract: Some(crate::runtime_core::wire::ModelContract {
                vocabulary: 8,
                graphs: vec![crate::runtime_core::wire::GraphContract {
                    graph: "decode".into(),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let deployment = wire::DeploymentBody {
            deployment_id: "gb202-tp1".into(),
            architecture: vec![12, 0],
            tensor_parallel: 1,
            contract: Some(contract),
            ranks: vec![wire::RankCommitment {
                rank: 0,
                body_digest: sha256_bytes(&rank_bytes),
            }],
            preparation: if checkpoint_revision.is_empty() {
                None
            } else {
                Some(crate::runtime_core::wire::PreparationManifest {
                    checkpoint_revision: checkpoint_revision.into(),
                    ..Default::default()
                })
            },
            ..Default::default()
        };
        let deployment_bytes = deployment.encode_to_vec();

        let core = wire::CoreBody {
            format_version: schema::FORMAT_VERSION,
            core_id: core_id.as_bytes().to_vec(),
            model_identity: model_identity.into(),
            hardware_identity: "gb202".into(),
            frontend: Some(Default::default()),
            sampling_defaults: Some(Default::default()),
            publisher: Some(wire::PublisherMetadata {
                namespace: publisher.namespace.clone(),
                official_source: publisher.namespace.clone(),
                development: true,
                ..Default::default()
            }),
            deployments: vec![wire::DeploymentCommitment {
                deployment_id: "gb202-tp1".into(),
                body_digest: sha256_bytes(&deployment_bytes),
            }],
            ..Default::default()
        };
        let core_bytes = core.encode_to_vec();

        let mut builder =
            EnvelopeBuilder::new(core_bytes, publisher.public_key, *core_id.as_bytes()).unwrap();
        if spill_external {
            builder = builder.with_inline_limit(1);
        }
        builder.deployment(0, deployment_bytes).unwrap();
        builder.rank(0, 0, rank_bytes).unwrap();
        let signed = builder.sign_envelope(key_pair).unwrap();

        let locations = wire::LocationSet {
            version: schema::FORMAT_VERSION,
            locations: vec![
                wire::PayloadLocation {
                    payload_id: layer_id.as_bytes().to_vec(),
                    file: layer_rel.into(),
                    tensor: COMPANION_TENSOR.into(),
                    external_repository_id: 0,
                },
                wire::PayloadLocation {
                    payload_id: graph_id.as_bytes().to_vec(),
                    file: graph_rel.into(),
                    tensor: COMPANION_TENSOR.into(),
                    external_repository_id: 0,
                },
            ],
            available_deployments: vec![],
            external_repositories: vec![],
        };
        let locations_bytes = locations.encode_to_vec();

        let primary = dir.join("model.safetensors");
        let mut writer = container::Writer::new(
            File::create(&primary).unwrap(),
            container::PAYLOAD_FORMAT,
        )
        .unwrap();
        writer
            .add(
                MANIFEST,
                signed.manifest.len() as u64,
                container::Source::Bytes(signed.manifest),
            )
            .unwrap();
        writer
            .add(
                LOCATIONS,
                locations_bytes.len() as u64,
                container::Source::Bytes(locations_bytes),
            )
            .unwrap();
        for (digest, bytes) in signed.external_bodies {
            let name = external_body_tensor(&digest);
            writer
                .add(&name, bytes.len() as u64, container::Source::Bytes(bytes))
                .unwrap();
        }
        writer.finish().unwrap();

        for (rel, bytes) in [(layer_rel, layer_bytes), (graph_rel, graph_zstd.as_slice())] {
            let companion = dir.join(rel);
            fs::create_dir_all(companion.parent().unwrap()).unwrap();
            let mut out = File::create(&companion).unwrap();
            out.write_all(&container::companion_prefix(bytes.len() as u64).unwrap())
                .unwrap();
            out.write_all(bytes).unwrap();
        }
        (primary, layer_id)
    }

    fn make_view(
        name: &str,
        offset: u64,
        nbytes: u64,
        source_tensor: Option<&str>,
    ) -> wire::PreparedWeightView {
        wire::PreparedWeightView {
            name: name.into(),
            group: "layer-000".into(),
            dtype: "bfloat16".into(),
            element_bytes: 2,
            shape: vec![nbytes / 2],
            stride: vec![1],
            layout_type: "dense".into(),
            allocation: 0,
            offset,
            nbytes,
            packing: None,
            sources: source_tensor
                .map(|tensor| {
                    vec![wire::WeightSource {
                        tensor: tensor.into(),
                        ranges: vec![wire::TensorRange {
                            begin: 0,
                            end: nbytes / 2,
                        }],
                        concatenation_axis: 0,
                        pieces: vec![],
                        piece_encoding: String::new(),
                    }]
                })
                .unwrap_or_default(),
            padding: vec![],
            statistics_domain: String::new(),
        }
    }

    fn make_init(
        dest_offset: u64,
        payload_id: PayloadId,
        payload_offset: u64,
        nbytes: u64,
    ) -> wire::Initializer {
        wire::Initializer {
            allocation: "device-0".into(),
            destination_offset: dest_offset,
            source: Some(wire::PayloadUse {
                slice: Some(wire::PayloadSlice {
                    payload_id: payload_id.as_bytes().to_vec(),
                    offset: payload_offset,
                    nbytes,
                }),
                role: wire::PayloadRole::Weights as i32,
            }),
        }
    }

    #[test]
    fn synthesizes_shifted_renamed_and_zero_elided_layer_from_installed_external_body_donor() {
        let dir = TempDir::new("shifted");
        let root = Root::open(dir.path().join("cache")).unwrap();
        let (key_pair, publisher) = test_signer();

        // Donor layer has tensors A (4096 bytes), REMOVED (2048 bytes), B (4096 bytes, renamed in target),
        // and C (4096 bytes, where the second half was zero-elided in donor).
        let a: Vec<u8> = (0..4096).map(|i| ((i * 7 + 1) & 0xff) as u8).collect();
        let removed: Vec<u8> = vec![0xee; 2048];
        let b: Vec<u8> = (0..4096).map(|i| ((i * 13 + 5) & 0xff) as u8).collect();
        let c_nonzero: Vec<u8> = (0..2048).map(|i| ((i * 19 + 3) & 0xff) as u8).collect();

        // Donor payload stores [A | REMOVED | B | C_nonzero]; second half of C has no initializer (zero-elided).
        let mut donor_payload = Vec::new();
        donor_payload.extend_from_slice(&a);
        donor_payload.extend_from_slice(&removed);
        donor_payload.extend_from_slice(&b);
        donor_payload.extend_from_slice(&c_nonzero);
        let donor_id = PayloadId::of(&donor_payload);

        let donor_views = vec![
            make_view("layer.0.a", 0, 4096, Some("model.layers.0.a")),
            make_view("layer.0.removed", 4096, 2048, Some("model.layers.0.removed")),
            make_view("layer.0.b_old", 6144, 4096, Some("model.layers.0.b")),
            make_view("layer.0.c", 10240, 4096, Some("model.layers.0.c")),
        ];
        let donor_inits = vec![
            make_init(0, donor_id, 0, 10240),
            make_init(10240, donor_id, 10240, 2048),
        ];
        let (donor_primary, _) = write_test_core(
            &dir.path().join("donor-src"),
            &key_pair,
            &publisher,
            "org/test-model",
            "rev-1",
            &donor_payload,
            donor_views,
            donor_inits,
            true, // external bodies on donor!
        );
        let sel = Selection::Deployment {
            deployment: 0,
            rank: None,
        };
        let donor_source =
            CoreSource::open(&donor_primary, std::slice::from_ref(&publisher), sel).unwrap();
        let donor_plan = root
            .plan_acquisition(donor_source, &derivation::Limits::default())
            .unwrap();
        let donor_entry = root
            .install_planned(donor_plan, &model_key("org/test-model").unwrap(), "v1")
            .unwrap();
        drop(donor_entry);

        // Target drops `removed`, renames `b_old` -> `b_new` (matching via sources), keeps full `c`
        // including its trailing 2048 zero bytes, and adds a 256-byte zero alignment gap between A and B.
        let mut target_payload = Vec::new();
        target_payload.extend_from_slice(&a);
        target_payload.extend_from_slice(&[0u8; 256]);
        target_payload.extend_from_slice(&b);
        target_payload.extend_from_slice(&c_nonzero);
        target_payload.extend_from_slice(&[0u8; 2048]);
        let target_id = PayloadId::of(&target_payload);

        let target_views = vec![
            make_view("layer.0.a", 0, 4096, Some("model.layers.0.a")),
            make_view("layer.0.b_new", 4352, 4096, Some("model.layers.0.b")),
            make_view("layer.0.c", 8448, 4096, Some("model.layers.0.c")),
        ];
        let target_inits = vec![make_init(0, target_id, 0, target_payload.len() as u64)];
        let (target_primary, _) = write_test_core(
            &dir.path().join("target-src"),
            &key_pair,
            &publisher,
            "org/test-model",
            "rev-1",
            &target_payload,
            target_views,
            target_inits,
            true, // external bodies on target too!
        );
        // Remove target companion on disk to prove installation needs ZERO remote fetch!
        fs::remove_file(dir.path().join("target-src/weights/layer-000.safetensors")).unwrap();

        let progress = AcquisitionProgress::new();
        let target_source =
            CoreSource::open(&target_primary, std::slice::from_ref(&publisher), sel).unwrap();
        let target_plan = root
            .plan_acquisition_with(
                target_source,
                &derivation::Limits::default(),
                Some(&progress),
            )
            .unwrap();
        assert!(
            target_plan.remote_files().is_empty(),
            "synthesized weight payload must not remain in remote_files: {:?}",
            target_plan.remote_files()
        );
        let snap = progress.snapshot();
        assert!(snap.materialized_copy_bytes >= (4096 + 4096 + 2048));
        assert!(snap.materialized_fill_bytes >= (256 + 2048));
        assert!(snap.verification_bytes >= target_payload.len() as u64);

        let installed = root
            .install_planned(target_plan, &model_key("org/test-model").unwrap(), "v2")
            .unwrap();
        let installed_blob = root
            .verified_payload(target_id, target_payload.len() as u64)
            .unwrap()
            .expect("synthesized blob must be installed and verified in cache");
        let mut actual = vec![0u8; target_payload.len()];
        installed_blob.slice().read_at(0, &mut actual).unwrap();
        assert_eq!(actual, target_payload);
        drop(installed);
    }

    #[test]
    fn falls_back_to_remote_when_weight_values_change_or_revision_differs() {
        let dir = TempDir::new("fallback");
        let root = Root::open(dir.path().join("cache")).unwrap();
        let (key_pair, publisher) = test_signer();

        let donor_bytes = vec![0x11u8; 4096];
        let donor_id = PayloadId::of(&donor_bytes);
        let (donor_primary, _) = write_test_core(
            &dir.path().join("donor-src"),
            &key_pair,
            &publisher,
            "org/change-model",
            "rev-1",
            &donor_bytes,
            vec![make_view("layer.0.w", 0, 4096, Some("model.layers.0.w"))],
            vec![make_init(0, donor_id, 0, 4096)],
            false,
        );
        let sel = Selection::Deployment {
            deployment: 0,
            rank: None,
        };
        let donor_source =
            CoreSource::open(&donor_primary, std::slice::from_ref(&publisher), sel).unwrap();
        let donor_plan = root
            .plan_acquisition(donor_source, &derivation::Limits::default())
            .unwrap();
        let _donor = root
            .install_planned(donor_plan, &model_key("org/change-model").unwrap(), "v1")
            .unwrap();

        // Case 1: Same revision string, but weight bytes changed -> SHA-256 mismatch -> falls back to remote!
        let mut changed_bytes = donor_bytes.clone();
        changed_bytes[100] ^= 0x01;
        let changed_id = PayloadId::of(&changed_bytes);
        let (changed_primary, _) = write_test_core(
            &dir.path().join("changed-src"),
            &key_pair,
            &publisher,
            "org/change-model",
            "rev-1",
            &changed_bytes,
            vec![make_view("layer.0.w", 0, 4096, Some("model.layers.0.w"))],
            vec![make_init(0, changed_id, 0, 4096)],
            false,
        );
        let changed_source =
            CoreSource::open(&changed_primary, std::slice::from_ref(&publisher), sel).unwrap();
        let changed_plan = root
            .plan_acquisition(changed_source, &derivation::Limits::default())
            .unwrap();
        assert_eq!(
            changed_plan.remote_files(),
            vec!["weights/layer-000.safetensors".to_string()]
        );
        assert!(root.payload(changed_id).unwrap().is_none());

        // Case 2: Different checkpoint_revision -> donor skipped before reading!
        let (other_rev_primary, _) = write_test_core(
            &dir.path().join("other-rev-src"),
            &key_pair,
            &publisher,
            "org/change-model",
            "rev-2",
            &changed_bytes,
            vec![make_view("layer.0.w", 0, 4096, Some("model.layers.0.w"))],
            vec![make_init(0, changed_id, 0, 4096)],
            false,
        );
        let other_source =
            CoreSource::open(&other_rev_primary, std::slice::from_ref(&publisher), sel).unwrap();
        let other_plan = root
            .plan_acquisition(other_source, &derivation::Limits::default())
            .unwrap();
        assert_eq!(
            other_plan.remote_files(),
            vec!["weights/layer-000.safetensors".to_string()]
        );
    }

    #[test]
    fn coalesces_adjacent_copy_and_zero_segments() {
        let a = PayloadId::of(b"a");
        let b = PayloadId::of(b"b");
        let segments = coalesce_segments(vec![
            Segment::Copy {
                source: a,
                source_offset: 0,
                len: 100,
            },
            Segment::Copy {
                source: a,
                source_offset: 100,
                len: 200,
            },
            Segment::Copy {
                source: a,
                source_offset: 500,
                len: 50,
            },
            Segment::Zero { len: 16 },
            Segment::Zero { len: 32 },
            Segment::Copy {
                source: b,
                source_offset: 0,
                len: 64,
            },
        ]);
        assert_eq!(
            segments,
            vec![
                Segment::Copy {
                    source: a,
                    source_offset: 0,
                    len: 300,
                },
                Segment::Copy {
                    source: a,
                    source_offset: 500,
                    len: 50,
                },
                Segment::Zero { len: 48 },
                Segment::Copy {
                    source: b,
                    source_offset: 0,
                    len: 64,
                },
            ]
        );
    }
}
