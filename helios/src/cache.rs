/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Immutable terminal prefix metadata with explicit GPU readiness and retirement.

mod hash;

use std::collections::{BTreeMap, HashMap, HashSet};

use blake2::{Blake2b, Digest, digest::consts::U16};

use crate::Result;
pub use flare_selene::{CheckpointId, PageId};
pub use hash::{ConditioningEvent, PrefixHistory, PrefixKey, HASH_BLOCK_TOKENS};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SnapshotId(pub u32);

/// Completion on one ordered timeline covering every relevant GPU stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Fence(pub u64);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum RetentionRole {
    #[default]
    Endpoint,
    Message,
    Anchor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct RetentionRank {
    pub use_epoch: u64,
    pub role: RetentionRole,
    pub consumed_tokens: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct StateSnapshot {
    pub id: SnapshotId,
    pub consumed_tokens: u64,
}

#[derive(Clone, Debug)]
pub struct Publication {
    pub parent: Option<CheckpointId>,
    pub consumed_tokens: u64,
    pub tail_pages: Vec<PageId>,
    pub snapshot: StateSnapshot,
    pub ready_after: Fence,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublishResult {
    Created { id: CheckpointId, ready: bool },
    Existing { id: CheckpointId, ready: bool },
}

impl PublishResult {
    pub fn id(self) -> CheckpointId {
        match self {
            Self::Created { id, .. } | Self::Existing { id, .. } => id,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Checkpoint {
    id: CheckpointId,
    parent: Option<CheckpointId>,
    prefix: PrefixKey,
    bucket: [u8; 16],
    tail_pages: Vec<PageId>,
    snapshot: SnapshotId,
    ready_after: Fence,
    ready: bool,
    last_use: Fence,
    child_count: usize,
    only_child: Option<CheckpointId>,
    direct_pins: u64,
    pins: u64,
    accessed: u64,
    role: RetentionRole,
    reused: bool,
    reused_at_evicted_pages: u64,
    reused_at_evicted_nodes: u64,
}

impl Checkpoint {
    pub fn retention_rank(&self) -> RetentionRank {
        RetentionRank {
            use_epoch: self.accessed,
            role: self.role,
            consumed_tokens: self.prefix.consumed_tokens,
        }
    }

    pub fn id(&self) -> CheckpointId {
        self.id
    }
    pub fn direct_pins(&self) -> u64 {
        self.direct_pins
    }
    pub fn parent(&self) -> Option<CheckpointId> {
        self.parent
    }
    pub fn prefix(&self) -> PrefixKey {
        self.prefix
    }
    /// Digest of the aligned hash-block boundary at or below the endpoint, which
    /// keys host-store buckets.
    pub fn bucket(&self) -> [u8; 16] {
        self.bucket
    }
    pub fn tail_pages(&self) -> &[PageId] {
        &self.tail_pages
    }
    pub fn snapshot(&self) -> SnapshotId {
        self.snapshot
    }
    pub fn ready(&self) -> bool {
        self.ready
    }

    pub fn pin_count(&self) -> u64 {
        self.pins
    }
    pub fn child_count(&self) -> usize {
        self.child_count
    }
    pub(crate) fn only_child(&self) -> Option<CheckpointId> {
        self.only_child
    }
    pub fn is_protected(&self) -> bool {
        self.reused
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Lookup {
    pub checkpoint: Option<CheckpointId>,
    pub consumed_tokens: u64,
    pub pages: Vec<PageId>,
    pub snapshot: Option<SnapshotId>,
}

/// Logically evicted resources, which are not yet permission to reuse storage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RetiredResources {
    pub checkpoint: CheckpointId,
    pub key: PrefixKey,
    /// The single child that took this checkpoint's pages when it was compacted.
    pub heir: Option<CheckpointId>,
    pub pages: Vec<PageId>,
    pub snapshot: SnapshotId,
    pub retire_after: Fence,
}

/// Storage that eviction could retire, as projected by `reclaimable_if_pinned`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Reclaimable {
    pub pages: Vec<PageId>,
    pub snapshots: Vec<SnapshotId>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReclaimedResources {
    pub pages: Vec<PageId>,
    pub snapshots: Vec<SnapshotId>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompletionUpdate {
    pub published: Vec<CheckpointId>,
    pub reusable: ReclaimedResources,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EvictionTarget {
    pub pages: usize,
    pub snapshots: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EvictionReport {
    pub retired: Vec<RetiredResources>,
    pub pages_scheduled: usize,
    pub snapshots_scheduled: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheStats {
    pub published_checkpoints: usize,
    pub pending_checkpoints: usize,
    pub cached_pages: usize,
    pub retired_pages: usize,
    pub retired_snapshots: usize,
    pub owned_pages: usize,
    pub owned_snapshots: usize,
}

/// Reference count and maximum GPU retirement fence for a `PageId` shared
/// copy-on-write across multiple checkpoints (via `clone_with_replaced_pages`).
#[derive(Clone, Copy, Debug)]
struct SharedPage {
    refs: usize,
    max_fence: Fence,
}

/// CPU cache policy over externally allocated GPU storage.
///
/// A Created result transfers logical ownership of the proposal's private pages
/// and snapshot to this cache. Existing or error retains them with the caller;
/// pending writes to unused duplicate resources still require caller retirement.
/// Snapshot IDs cover the recipe's complete continuation state and saved hidden
/// vector. Page IDs cover every layer's corresponding immutable cache storage.
#[derive(Clone)]
pub struct PrefixCheckpointCache {
    identity: [u8; 32],
    page_tokens: usize,
    page_capacity: u32,
    snapshot_capacity: u32,
    nodes: BTreeMap<CheckpointId, Checkpoint>,
    prefixes: HashMap<PrefixKey, CheckpointId>,
    synthetic_handles: HashMap<String, CheckpointId>,
    checkpoint_handles: HashMap<CheckpointId, String>,
    owned_pages: HashSet<PageId>,
    shared_pages: HashMap<PageId, SharedPage>,
    owned_snapshots: HashSet<SnapshotId>,
    retirement: Vec<RetiredResources>,
    completed: Fence,
    next_id: u64,
    clock: u64,
    /// Ready and unready checkpoints and their tail pages, kept as `nodes` changes so
    /// `stats` does not scan it. The runtime loop reads stats on every pass.
    ready_checkpoints: usize,
    unready_checkpoints: usize,
    tail_pages: usize,
    ready_tail_pages: usize,
    /// Cumulative ready pages and ready checkpoints (leaves and compacted ancestors)
    /// retired from the cache, used to age reuse protection across workload shifts
    /// without configuration knobs.
    evicted_pages: u64,
    evicted_checkpoints: u64,
}

impl PrefixCheckpointCache {
    pub fn new(
        identity: [u8; 32],
        page_capacity: u32,
        snapshot_capacity: u32,
        page_tokens: usize,
    ) -> Result<Self> {
        if page_tokens == 0 {
            return Err("physical cache pages require a positive token capacity".into());
        }
        Ok(Self {
            identity,
            page_tokens,
            page_capacity,
            snapshot_capacity,
            nodes: BTreeMap::new(),
            prefixes: HashMap::new(),
            synthetic_handles: HashMap::new(),
            checkpoint_handles: HashMap::new(),
            owned_pages: HashSet::new(),
            shared_pages: HashMap::new(),
            owned_snapshots: HashSet::new(),
            retirement: Vec::new(),
            completed: Fence(0),
            next_id: 1,
            clock: 0,
            ready_checkpoints: 0,
            unready_checkpoints: 0,
            tail_pages: 0,
            ready_tail_pages: 0,
            evicted_pages: 0,
            evicted_checkpoints: 0,
        })
    }

    /// Add a checkpoint entering `nodes` to the counts `stats` reports.
    fn count(&mut self, node: &Checkpoint) {
        if node.ready {
            self.ready_checkpoints += 1;
            self.ready_tail_pages += node.tail_pages.len();
        } else {
            self.unready_checkpoints += 1;
        }
        self.tail_pages += node.tail_pages.len();
    }

    /// Remove a checkpoint leaving `nodes` from the counts `stats` reports.
    fn uncount(&mut self, node: &Checkpoint) {
        if node.ready {
            self.ready_checkpoints -= 1;
            self.ready_tail_pages -= node.tail_pages.len();
        } else {
            self.unready_checkpoints -= 1;
        }
        self.tail_pages -= node.tail_pages.len();
    }

    pub fn completed(&self) -> Fence {
        self.completed
    }

    pub fn checkpoint(&self, id: CheckpointId) -> Result<&Checkpoint> {
        self.nodes.get(&id).ok_or_else(|| {
            crate::Error::execution(
                crate::ExecutionError::State,
                format!("unknown or retired checkpoint {}", id.value()),
            )
        })
    }

    pub(crate) fn has_pins(&self) -> bool {
        self.nodes.values().any(|node| node.direct_pins != 0)
    }

    pub(crate) fn single_child(&self, id: CheckpointId) -> Option<CheckpointId> {
        let node = self.nodes.get(&id)?;
        debug_assert_eq!(
            node.only_child,
            (node.child_count == 1).then(|| {
                self.nodes
                    .values()
                    .find(|child| child.parent == Some(id))
                    .map(|child| child.id)
                    .unwrap()
            })
        );
        node.only_child
    }

    /// The GPU-ready checkpoint published under `prefix`, if any.
    pub fn ready_by_prefix(&self, prefix: &PrefixKey) -> Option<CheckpointId> {
        let id = *self.prefixes.get(prefix)?;
        self.nodes[&id].ready.then_some(id)
    }

    /// Checkpoints from the root to `id`, each with its parent.
    pub(crate) fn chain(&self, id: CheckpointId) -> Result<Vec<CheckpointId>> {
        let mut chain = Vec::new();
        let mut next = Some(id);
        while let Some(id) = next {
            let checkpoint = self.checkpoint(id)?;
            chain.push(id);
            next = checkpoint.parent;
        }
        Ok(chain)
    }

    fn history_matches(&self, history: &PrefixHistory) -> Result<()> {
        if history.identity() != self.identity {
            return Err("prefix history belongs to a different model/recipe identity".into());
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn publish(
        &mut self,
        history: &PrefixHistory,
        proposal: &Publication,
    ) -> Result<PublishResult> {
        self.publish_with_retention(history, proposal, RetentionRole::Endpoint, 0)
    }

    pub fn new_use_epoch(&mut self) -> Result<u64> {
        self.clock = self
            .clock
            .checked_add(1)
            .ok_or("cache demand epoch exhausted")?;
        Ok(self.clock)
    }

    /// Whether a checkpoint retains reuse protection over un-reused entries.
    /// Demotion is sticky once turnover expires and only a new reuse hit restores it.
    fn is_protected(&self, node: &Checkpoint) -> bool {
        node.reused
    }

    /// Permanently demote reused checkpoints whose elapsed retirements since their last
    /// reuse hit have turned over either both the ready-page footprint and ready-checkpoint
    /// count, or twice the ready-checkpoint count under snapshot-bound pressure.
    fn demote_expired_reused(&mut self, page_horizon: u64, node_horizon: u64) {
        let evicted_pages = self.evicted_pages;
        let evicted_checkpoints = self.evicted_checkpoints;
        let snapshot_horizon = node_horizon.saturating_mul(2);
        for node in self.nodes.values_mut() {
            if !node.reused {
                continue;
            }
            let page_turnover = evicted_pages.saturating_sub(node.reused_at_evicted_pages);
            let node_turnover = evicted_checkpoints.saturating_sub(node.reused_at_evicted_nodes);
            if (page_turnover >= page_horizon && node_turnover >= node_horizon)
                || node_turnover >= snapshot_horizon
            {
                node.reused = false;
            }
        }
    }

    pub(crate) fn eviction_key(&self, node: &Checkpoint) -> (bool, RetentionRank, CheckpointId) {
        (self.is_protected(node), node.retention_rank(), node.id)
    }

    fn mark_reused(&mut self, id: CheckpointId) {
        let evicted_pages = self.evicted_pages;
        let evicted_checkpoints = self.evicted_checkpoints;
        let node = self.nodes.get_mut(&id).unwrap();
        node.reused = true;
        node.reused_at_evicted_pages = evicted_pages;
        node.reused_at_evicted_nodes = evicted_checkpoints;
    }

    /// Refresh this snapshot's demand; sharing ancestor pages does not reuse their snapshots.
    pub fn touch(&mut self, id: CheckpointId, use_epoch: u64) -> Result<()> {
        self.checkpoint(id)?;
        let node = self.nodes.get_mut(&id).unwrap();
        node.accessed = node.accessed.max(use_epoch);
        Ok(())
    }

    /// Refresh demand recency and record a cross-request prefix reuse hit.
    pub fn touch_hit(&mut self, id: CheckpointId, use_epoch: u64) -> Result<()> {
        self.touch(id, use_epoch)?;
        self.mark_reused(id);
        Ok(())
    }

    pub fn promote(&mut self, id: CheckpointId, role: RetentionRole, use_epoch: u64) -> Result<()> {
        self.touch(id, use_epoch)?;
        let node = self.nodes.get_mut(&id).unwrap();
        node.role = node.role.max(role);
        Ok(())
    }

    pub fn publish_with_retention(
        &mut self,
        history: &PrefixHistory,
        proposal: &Publication,
        role: RetentionRole,
        use_epoch: u64,
    ) -> Result<PublishResult> {
        self.publish_with_retention_with_hit(history, proposal, role, use_epoch, true)
    }

    pub(crate) fn publish_with_retention_with_hit(
        &mut self,
        history: &PrefixHistory,
        proposal: &Publication,
        role: RetentionRole,
        use_epoch: u64,
        record_existing_hit: bool,
    ) -> Result<PublishResult> {
        self.history_matches(history)?;
        let prefix = history.key_at(proposal.consumed_tokens).ok_or(
            "checkpoint endpoint must be an existing nonempty prefix in the supplied history",
        )?;
        let bucket = history.bucket_at(proposal.consumed_tokens).ok_or(
            "checkpoint endpoint has no aligned hash-block boundary in the supplied history",
        )?;
        if proposal.consumed_tokens == 0
            || proposal.snapshot.consumed_tokens != proposal.consumed_tokens
        {
            return Err(
                "snapshot consumed-token length must exactly equal the checkpoint endpoint".into(),
            );
        }
        let parent_chain = match proposal.parent {
            Some(id) => self.chain(id)?,
            None => Vec::new(),
        };
        let parent_len = if let Some(id) = proposal.parent {
            let parent = self.checkpoint(id)?;
            if !parent.ready {
                return Err("checkpoint parent is not GPU-ready".into());
            }
            if history.key_at(parent.prefix.consumed_tokens) != Some(parent.prefix) {
                return Err("checkpoint parent does not match the supplied prefix history".into());
            }
            parent.prefix.consumed_tokens
        } else {
            0
        };
        let tail_tokens = proposal
            .consumed_tokens
            .checked_sub(parent_len)
            .ok_or("checkpoint endpoint precedes its parent")?;
        if tail_tokens == 0
            || proposal.consumed_tokens / self.page_tokens as u64
                - parent_len / self.page_tokens as u64
                != proposal.tail_pages.len() as u64
        {
            return Err(
                "checkpoint must extend its parent and transfer exactly the additional complete pages"
                    .into(),
            );
        }
        let mut candidate_pages = HashSet::new();
        for page in &proposal.tail_pages {
            if page.0 >= self.page_capacity
                || self.owned_pages.contains(page)
                || !candidate_pages.insert(*page)
            {
                return Err(
                    "checkpoint tail pages are out of capacity, duplicated, or already owned"
                        .into(),
                );
            }
        }
        if proposal.snapshot.id.0 >= self.snapshot_capacity
            || self.owned_snapshots.contains(&proposal.snapshot.id)
        {
            return Err("checkpoint snapshot is out of capacity or already owned".into());
        }
        if let Some(id) = self.prefixes.get(&prefix).copied() {
            let existing = self.nodes.get_mut(&id).unwrap();
            existing.role = existing.role.max(role);
            let ready = existing.ready;
            if record_existing_hit {
                self.touch_hit(id, use_epoch)?;
            } else {
                self.touch(id, use_epoch)?;
            }
            for ancestor in parent_chain {
                let node = self.nodes.get_mut(&ancestor).unwrap();
                node.last_use = node.last_use.max(proposal.ready_after);
            }
            return Ok(PublishResult::Existing { id, ready });
        }
        let inherited_reuse = proposal.parent.is_some_and(|parent_id| {
            let parent = &self.nodes[&parent_id];
            self.is_protected(parent) && parent_len.saturating_mul(2) >= tail_tokens
        });
        let next_id = self
            .next_id
            .checked_add(1)
            .ok_or("checkpoint ID counter exhausted")?;
        let id = CheckpointId::new(self.next_id);
        let ready = proposal.ready_after <= self.completed;
        let node = Checkpoint {
            id,
            parent: proposal.parent,
            prefix,
            bucket,
            tail_pages: proposal.tail_pages.clone(),
            snapshot: proposal.snapshot.id,
            ready_after: proposal.ready_after,
            ready,
            last_use: proposal.ready_after,
            child_count: 0,
            only_child: None,
            direct_pins: 0,
            pins: 0,
            accessed: use_epoch,
            role,
            reused: inherited_reuse,
            reused_at_evicted_pages: self.evicted_pages,
            reused_at_evicted_nodes: self.evicted_checkpoints,
        };
        self.next_id = next_id;
        self.owned_pages.extend(candidate_pages);
        self.owned_snapshots.insert(proposal.snapshot.id);
        if let Some(parent) = proposal.parent {
            let parent_node = self.nodes.get_mut(&parent).unwrap();
            parent_node.child_count += 1;
            parent_node.only_child = if parent_node.child_count == 1 {
                Some(id)
            } else {
                None
            };
        }
        for ancestor in parent_chain {
            let node = self.nodes.get_mut(&ancestor).unwrap();
            node.last_use = node.last_use.max(proposal.ready_after);
        }
        self.prefixes.insert(prefix, id);
        self.count(&node);
        self.nodes.insert(id, node);
        Ok(PublishResult::Created { id, ready })
    }

    pub fn lookup(&self, history: &PrefixHistory) -> Result<Lookup> {
        self.lookup_up_to(history, u64::MAX)
    }

    /// Looks up the deepest GPU-ready checkpoint matching `history` whose `consumed_tokens`
    /// is at most `max_consumed_tokens` (enabling strict-prefix exact-match backoff so at
    /// least one tail token remains to prefill).
    pub fn lookup_up_to(
        &self,
        history: &PrefixHistory,
        max_consumed_tokens: u64,
    ) -> Result<Lookup> {
        self.history_matches(history)?;
        let selected = self
            .nodes
            .values()
            .filter(|node| {
                node.ready
                    && node.prefix.consumed_tokens <= max_consumed_tokens
                    && history.key_at(node.prefix.consumed_tokens) == Some(node.prefix)
            })
            .max_by_key(|node| node.prefix.consumed_tokens)
            .map(|node| node.id);
        match selected {
            None => Ok(Lookup::default()),
            Some(id) => {
                let node = &self.nodes[&id];
                Ok(Lookup {
                    checkpoint: Some(id),
                    consumed_tokens: node.prefix.consumed_tokens,
                    pages: self.page_chain(id)?,
                    snapshot: Some(node.snapshot),
                })
            }
        }
    }

    /// Returns any GPU-ready, unpinned leaf checkpoint (`child_count == 0`, `pins == 0`)
    /// strictly beneath `root` in the checkpoint tree so callers can reclaim an entire
    /// branching unpinned subtree bottom-up cleanly.
    pub fn unpinned_ready_leaf_descendant(&self, root: CheckpointId) -> Option<CheckpointId> {
        if !self.nodes.contains_key(&root) {
            return None;
        }
        for node in self.nodes.values() {
            if node.id == root || !node.ready || node.pins != 0 || node.child_count != 0 {
                continue;
            }
            let mut cur = node.parent;
            while let Some(pid) = cur {
                if pid == root {
                    return Some(node.id);
                }
                cur = self.nodes.get(&pid).and_then(|parent| parent.parent);
            }
        }
        None
    }

    pub fn page_chain(&self, id: CheckpointId) -> Result<Vec<PageId>> {
        let mut pages = Vec::new();
        for ancestor in self.chain(id)?.into_iter().rev() {
            pages.extend_from_slice(&self.nodes[&ancestor].tail_pages);
        }
        Ok(pages)
    }

    /// Whether `page` is currently shared copy-on-write across multiple live checkpoints.
    pub fn is_page_shared(&self, page: PageId) -> bool {
        self.shared_pages.get(&page).is_some_and(|s| s.refs > 1)
    }

    fn synthetic_prefix_key(
        identity: [u8; 32],
        handle: &str,
        consumed_tokens: u64,
        core_parameters_digest: [u8; 16],
    ) -> PrefixKey {
        let mut hash = Blake2b::<U16>::new();
        hash.update(b"kvlink-synthetic-cp-v1");
        hash.update(identity);
        hash.update(core_parameters_digest);
        hash.update(consumed_tokens.to_le_bytes());
        hash.update((handle.len() as u64).to_le_bytes());
        hash.update(handle.as_bytes());
        PrefixKey {
            consumed_tokens,
            digest: hash.finalize().into(),
        }
    }

    /// Publishes an immutable synthetic checkpoint (for mounted `.kvb` brick chains or
    /// CoW-patched resident page chains) registered under a `kvlink_checkpoint_id` handle,
    /// bypassing contiguous token-0 prefix hashing while preserving `Fence` and `SharedPage` safety.
    #[allow(clippy::too_many_arguments)]
    pub fn publish_synthetic_checkpoint(
        &mut self,
        handle: Option<String>,
        pages: &[PageId],
        snapshot: StateSnapshot,
        core_parameters_digest: [u8; 16],
        ready_after: Fence,
        role: RetentionRole,
        use_epoch: u64,
    ) -> Result<(CheckpointId, String)> {
        let consumed_tokens = snapshot.consumed_tokens;
        if consumed_tokens == 0
            || consumed_tokens / self.page_tokens as u64 != pages.len() as u64
        {
            return Err(
                "synthetic checkpoint snapshot consumed-token length must match its page count"
                    .into(),
            );
        }
        if snapshot.id.0 >= self.snapshot_capacity || self.owned_snapshots.contains(&snapshot.id) {
            return Err("synthetic checkpoint snapshot is out of capacity or already owned".into());
        }
        let mut seen = HashSet::with_capacity(pages.len());
        let mut newly_owned = Vec::new();
        let mut shared_existing = Vec::new();
        for &page in pages {
            if page.0 >= self.page_capacity || !seen.insert(page) {
                return Err("synthetic checkpoint pages are out of capacity or duplicated".into());
            }
            if self.owned_pages.contains(&page) {
                shared_existing.push(page);
            } else {
                newly_owned.push(page);
            }
        }
        let next_id = self
            .next_id
            .checked_add(1)
            .ok_or("checkpoint ID counter exhausted")?;
        let id = CheckpointId::new(self.next_id);
        let handle = match handle {
            Some(h) => {
                if h.trim().is_empty() {
                    return Err("synthetic checkpoint handle must be nonempty".into());
                }
                if self.synthetic_handles.contains_key(&h) {
                    return Err(format!("synthetic checkpoint handle {h:?} already exists").into());
                }
                h
            }
            None => format!("kvlink-cp-{}", id.value()),
        };
        let prefix =
            Self::synthetic_prefix_key(self.identity, &handle, consumed_tokens, core_parameters_digest);
        let bucket = prefix.digest;
        let ready = ready_after <= self.completed;
        for shared_page in shared_existing {
            let entry = self.shared_pages.entry(shared_page).or_insert(SharedPage {
                refs: 1,
                max_fence: Fence(0),
            });
            entry.refs += 1;
        }
        let node = Checkpoint {
            id,
            parent: None,
            prefix,
            bucket,
            tail_pages: pages.to_vec(),
            snapshot: snapshot.id,
            ready_after,
            ready,
            last_use: ready_after,
            child_count: 0,
            only_child: None,
            direct_pins: 0,
            pins: 0,
            accessed: use_epoch,
            role,
            reused: false,
            reused_at_evicted_pages: self.evicted_pages,
            reused_at_evicted_nodes: self.evicted_checkpoints,
        };
        self.next_id = next_id;
        self.owned_pages.extend(newly_owned);
        self.owned_snapshots.insert(snapshot.id);
        self.prefixes.insert(prefix, id);
        self.synthetic_handles.insert(handle.clone(), id);
        self.checkpoint_handles.insert(id, handle.clone());
        self.count(&node);
        self.nodes.insert(id, node);
        Ok((id, handle))
    }

    /// Associates a synthetic `kvlink_checkpoint_id` handle with an existing checkpoint.
    pub fn register_synthetic_handle(
        &mut self,
        id: CheckpointId,
        handle: Option<String>,
    ) -> Result<String> {
        self.checkpoint(id)?;
        let handle = match handle {
            Some(h) => {
                if h.trim().is_empty() {
                    return Err("synthetic checkpoint handle must be nonempty".into());
                }
                if let Some(&existing) = self.synthetic_handles.get(&h)
                    && existing != id
                {
                    return Err(format!("synthetic checkpoint handle {h:?} already exists").into());
                }
                h
            }
            None => format!("kvlink-cp-{}", id.value()),
        };
        if let Some(prev) = self.checkpoint_handles.insert(id, handle.clone())
            && prev != handle
        {
            self.synthetic_handles.remove(&prev);
        }
        self.synthetic_handles.insert(handle.clone(), id);
        Ok(handle)
    }

    /// Looks up a GPU-ready synthetic checkpoint by its `kvlink_checkpoint_id` handle.
    pub fn lookup_synthetic(&self, handle: &str) -> Result<Option<Lookup>> {
        let Some(&id) = self.synthetic_handles.get(handle) else {
            return Ok(None);
        };
        let node = self.checkpoint(id)?;
        if !node.ready {
            return Ok(None);
        }
        Ok(Some(Lookup {
            checkpoint: Some(id),
            consumed_tokens: node.prefix.consumed_tokens,
            pages: self.page_chain(id)?,
            snapshot: Some(node.snapshot),
        }))
    }

    /// Resolves a synthetic `kvlink_checkpoint_id` handle to its [`CheckpointId`].
    pub fn synthetic_checkpoint_id(&self, handle: &str) -> Option<CheckpointId> {
        self.synthetic_handles.get(handle).copied()
    }

    /// Returns the registered synthetic handle for `id`, if any.
    pub fn synthetic_checkpoint_handle(&self, id: CheckpointId) -> Option<&str> {
        self.checkpoint_handles.get(&id).map(String::as_str)
    }

    /// Publishes an immutable synthetic child checkpoint extending an existing ready checkpoint
    /// `parent` (typically a mounted synthetic KVLink view) with newly completed `tail_pages`
    /// and a `STATE_ROWS` snapshot at `snapshot.consumed_tokens`, keyed under a fresh synthetic
    /// handle (`"kvlink-park-{id}"` by default) so it never collides with token-0 `PrefixHistory`
    /// lookups while preserving full parent-chain page sharing and zero-leak tree eviction.
    #[allow(clippy::too_many_arguments)]
    pub fn publish_synthetic_child_checkpoint(
        &mut self,
        parent: Option<CheckpointId>,
        tail_pages: &[PageId],
        snapshot: StateSnapshot,
        core_parameters_digest: [u8; 16],
        ready_after: Fence,
        role: RetentionRole,
        use_epoch: u64,
        handle_prefix: &str,
    ) -> Result<(CheckpointId, String)> {
        let consumed_tokens = snapshot.consumed_tokens;
        let parent_chain = match parent {
            Some(id) => self.chain(id)?,
            None => Vec::new(),
        };
        let parent_len = if let Some(id) = parent {
            let parent_node = self.checkpoint(id)?;
            if !parent_node.ready {
                return Err("synthetic child checkpoint parent is not GPU-ready".into());
            }
            parent_node.prefix.consumed_tokens
        } else {
            0
        };
        let tail_tokens = consumed_tokens
            .checked_sub(parent_len)
            .ok_or("synthetic child checkpoint endpoint precedes its parent")?;
        if tail_tokens == 0
            || consumed_tokens / self.page_tokens as u64
                - parent_len / self.page_tokens as u64
                != tail_pages.len() as u64
        {
            return Err(
                "synthetic child checkpoint must extend its parent and transfer exactly the additional complete pages"
                    .into(),
            );
        }
        let mut candidate_pages = HashSet::with_capacity(tail_pages.len());
        for &page in tail_pages {
            if page.0 >= self.page_capacity
                || self.owned_pages.contains(&page)
                || !candidate_pages.insert(page)
            {
                return Err(
                    "synthetic child checkpoint tail pages are out of capacity, duplicated, or already owned"
                        .into(),
                );
            }
        }
        if snapshot.id.0 >= self.snapshot_capacity || self.owned_snapshots.contains(&snapshot.id) {
            return Err(
                "synthetic child checkpoint snapshot is out of capacity or already owned".into(),
            );
        }
        let next_id = self
            .next_id
            .checked_add(1)
            .ok_or("checkpoint ID counter exhausted")?;
        let id = CheckpointId::new(self.next_id);
        let handle = format!("{handle_prefix}{}", id.value());
        if self.synthetic_handles.contains_key(&handle) {
            return Err(format!("synthetic checkpoint handle {handle:?} already exists").into());
        }
        let prefix = Self::synthetic_prefix_key(
            self.identity,
            &handle,
            consumed_tokens,
            core_parameters_digest,
        );
        let bucket = prefix.digest;
        let ready = ready_after <= self.completed;
        let node = Checkpoint {
            id,
            parent,
            prefix,
            bucket,
            tail_pages: tail_pages.to_vec(),
            snapshot: snapshot.id,
            ready_after,
            ready,
            last_use: ready_after,
            child_count: 0,
            only_child: None,
            direct_pins: 0,
            pins: 0,
            accessed: use_epoch,
            role,
            reused: false,
            reused_at_evicted_pages: self.evicted_pages,
            reused_at_evicted_nodes: self.evicted_checkpoints,
        };
        self.next_id = next_id;
        self.owned_pages.extend(candidate_pages);
        self.owned_snapshots.insert(snapshot.id);
        if let Some(pid) = parent {
            let parent_node = self.nodes.get_mut(&pid).unwrap();
            parent_node.child_count += 1;
            parent_node.only_child = if parent_node.child_count == 1 {
                Some(id)
            } else {
                None
            };
        }
        for ancestor in parent_chain {
            let anc = self.nodes.get_mut(&ancestor).unwrap();
            anc.last_use = anc.last_use.max(ready_after);
        }
        self.prefixes.insert(prefix, id);
        self.synthetic_handles.insert(handle.clone(), id);
        self.checkpoint_handles.insert(id, handle.clone());
        self.count(&node);
        self.nodes.insert(id, node);
        Ok((id, handle))
    }

    /// Copy-on-write clone of `source_id` replacing `[p_start..p_end)` with `replacement_pages`
    /// and registering the resulting immutable checkpoint under a synthetic `kvlink_checkpoint_id`
    /// handle (supports both prefix-hashed and synthetic base checkpoints).
    #[allow(clippy::too_many_arguments)]
    pub fn clone_with_replaced_pages_synthetic(
        &mut self,
        source_id: CheckpointId,
        p_start: usize,
        p_end: usize,
        replacement_pages: &[PageId],
        new_snapshot: StateSnapshot,
        core_parameters_digest: [u8; 16],
        ready_after: Fence,
        role: RetentionRole,
        use_epoch: u64,
        handle: Option<String>,
    ) -> Result<(CheckpointId, String)> {
        let source_ready = self.checkpoint(source_id)?.ready;
        if !source_ready {
            return Err("cannot clone a checkpoint before GPU readiness".into());
        }
        let source_chain = self.page_chain(source_id)?;
        let total_pages = source_chain.len();
        if p_start > p_end || p_end > total_pages {
            return Err(format!(
                "replacement page range [{p_start}..{p_end}) exceeds source chain length {total_pages}"
            )
            .into());
        }
        for page in replacement_pages {
            if page.0 >= self.page_capacity || self.owned_pages.contains(page) {
                return Err(
                    "replacement pages are out of capacity or already owned (must be CoW pages)"
                        .into(),
                );
            }
        }
        let mut new_pages =
            Vec::with_capacity(p_start + replacement_pages.len() + (total_pages - p_end));
        new_pages.extend_from_slice(&source_chain[..p_start]);
        new_pages.extend_from_slice(replacement_pages);
        new_pages.extend_from_slice(&source_chain[p_end..]);
        self.publish_synthetic_checkpoint(
            handle,
            &new_pages,
            new_snapshot,
            core_parameters_digest,
            ready_after,
            role,
            use_epoch,
        )
    }

    /// Creates a new immutable checkpoint cloning `source_id`'s `PageId` chain with
    /// `[p_start..p_end)` replaced copy-on-write by `replacement_pages`.
    ///
    /// Existing checkpoints and pinned pages remain strictly immutable: shared pages
    /// outside `[p_start..p_end)` are reference-counted and will not be retired until
    /// every checkpoint referencing them has retired past the maximum GPU `Fence` of
    /// all holders.
    #[allow(clippy::too_many_arguments)]
    pub fn clone_with_replaced_pages(
        &mut self,
        source_id: CheckpointId,
        p_start: usize,
        p_end: usize,
        replacement_pages: &[PageId],
        new_history: &PrefixHistory,
        new_snapshot: StateSnapshot,
        ready_after: Fence,
        role: RetentionRole,
        use_epoch: u64,
    ) -> Result<PublishResult> {
        self.history_matches(new_history)?;
        let source_ready = self.checkpoint(source_id)?.ready;
        if !source_ready {
            return Err("cannot clone a checkpoint before GPU readiness".into());
        }
        let source_chain = self.page_chain(source_id)?;
        let total_pages = source_chain.len();
        if p_start > p_end || p_end > total_pages {
            return Err(format!(
                "replacement page range [{p_start}..{p_end}) exceeds source chain length {total_pages}"
            )
            .into());
        }
        let new_total_pages = p_start
            .checked_add(replacement_pages.len())
            .and_then(|n| n.checked_add(total_pages - p_end))
            .ok_or("patched checkpoint page count overflow")?;
        let consumed_tokens = new_snapshot.consumed_tokens;
        if consumed_tokens == 0
            || consumed_tokens / self.page_tokens as u64 != new_total_pages as u64
        {
            return Err(
                "patched snapshot consumed-token length must match the resulting page chain".into(),
            );
        }
        let prefix = new_history.key_at(consumed_tokens).ok_or(
            "patched checkpoint endpoint must be an existing nonempty prefix in the supplied history",
        )?;
        let bucket = new_history.bucket_at(consumed_tokens).ok_or(
            "patched checkpoint endpoint has no aligned hash-block boundary in the supplied history",
        )?;
        let mut candidate_pages = HashSet::with_capacity(replacement_pages.len());
        for page in replacement_pages {
            if page.0 >= self.page_capacity
                || self.owned_pages.contains(page)
                || !candidate_pages.insert(*page)
            {
                return Err(
                    "replacement pages are out of capacity, duplicated, or already owned".into(),
                );
            }
        }
        if new_snapshot.id.0 >= self.snapshot_capacity
            || self.owned_snapshots.contains(&new_snapshot.id)
        {
            return Err("patched checkpoint snapshot is out of capacity or already owned".into());
        }
        // Reuse the deepest ready ancestor in `source_id`'s chain whose prefix matches
        // `new_history` and ends at or before `p_start` on a page boundary.
        let p_start_tokens = (p_start as u64).saturating_mul(self.page_tokens as u64);
        let source_ancestors = self.chain(source_id)?;
        let parent = source_ancestors.into_iter().find(|&anc_id| {
            let anc = &self.nodes[&anc_id];
            anc.ready
                && anc.prefix.consumed_tokens <= p_start_tokens
                && anc.prefix.consumed_tokens % self.page_tokens as u64 == 0
                && new_history.key_at(anc.prefix.consumed_tokens) == Some(anc.prefix)
        });
        let parent_chain = match parent {
            Some(pid) => self.chain(pid)?,
            None => Vec::new(),
        };
        if let Some(id) = self.prefixes.get(&prefix).copied() {
            let existing = self.nodes.get_mut(&id).unwrap();
            existing.role = existing.role.max(role);
            let ready = existing.ready;
            self.touch_hit(id, use_epoch)?;
            for ancestor in parent_chain {
                let node = self.nodes.get_mut(&ancestor).unwrap();
                node.last_use = node.last_use.max(ready_after);
            }
            return Ok(PublishResult::Existing { id, ready });
        }
        let anc_pages = parent
            .map(|pid| (self.nodes[&pid].prefix.consumed_tokens / self.page_tokens as u64) as usize)
            .unwrap_or(0);
        let shared_prefix = &source_chain[anc_pages..p_start];
        let shared_suffix = &source_chain[p_end..total_pages];
        let mut tail_pages =
            Vec::with_capacity(shared_prefix.len() + replacement_pages.len() + shared_suffix.len());
        tail_pages.extend_from_slice(shared_prefix);
        tail_pages.extend_from_slice(replacement_pages);
        tail_pages.extend_from_slice(shared_suffix);
        let next_id = self
            .next_id
            .checked_add(1)
            .ok_or("checkpoint ID counter exhausted")?;
        let id = CheckpointId::new(self.next_id);
        let ready = ready_after <= self.completed;
        for &shared_page in shared_prefix.iter().chain(shared_suffix.iter()) {
            let entry = self.shared_pages.entry(shared_page).or_insert(SharedPage {
                refs: 1,
                max_fence: Fence(0),
            });
            entry.refs += 1;
        }
        let node = Checkpoint {
            id,
            parent,
            prefix,
            bucket,
            tail_pages,
            snapshot: new_snapshot.id,
            ready_after,
            ready,
            last_use: ready_after,
            child_count: 0,
            only_child: None,
            direct_pins: 0,
            pins: 0,
            accessed: use_epoch,
            role,
            reused: false,
            reused_at_evicted_pages: self.evicted_pages,
            reused_at_evicted_nodes: self.evicted_checkpoints,
        };
        self.next_id = next_id;
        self.owned_pages.extend(candidate_pages);
        self.owned_snapshots.insert(new_snapshot.id);
        if let Some(pid) = parent {
            let parent_node = self.nodes.get_mut(&pid).unwrap();
            parent_node.child_count += 1;
            parent_node.only_child = if parent_node.child_count == 1 {
                Some(id)
            } else {
                None
            };
        }
        for ancestor in parent_chain {
            let node = self.nodes.get_mut(&ancestor).unwrap();
            node.last_use = node.last_use.max(ready_after);
        }
        self.prefixes.insert(prefix, id);
        self.count(&node);
        self.nodes.insert(id, node);
        Ok(PublishResult::Created { id, ready })
    }

    pub fn pin(&mut self, id: CheckpointId) -> Result<()> {
        if !self.checkpoint(id)?.ready {
            return Err("cannot pin a checkpoint before GPU readiness".into());
        }
        let chain = self.chain(id)?;
        if self.nodes[&id].direct_pins == u64::MAX
            || chain.iter().any(|id| self.nodes[id].pins == u64::MAX)
        {
            return Err("checkpoint reference count exhausted".into());
        }
        self.nodes.get_mut(&id).unwrap().direct_pins += 1;
        for ancestor in chain {
            self.nodes.get_mut(&ancestor).unwrap().pins += 1;
        }
        Ok(())
    }

    pub fn unpin(&mut self, id: CheckpointId) -> Result<()> {
        if self.checkpoint(id)?.direct_pins == 0 {
            return Err("checkpoint has no direct pin to release".into());
        }
        let chain = self.chain(id)?;
        self.nodes.get_mut(&id).unwrap().direct_pins -= 1;
        for ancestor in chain {
            self.nodes.get_mut(&ancestor).unwrap().pins -= 1;
        }
        Ok(())
    }

    /// Record GPU reads before submission; pinning alone does not track GPU use.
    pub fn mark_used(&mut self, id: CheckpointId, through: Fence) -> Result<()> {
        if !self.checkpoint(id)?.ready {
            return Err("cannot use a checkpoint before GPU readiness".into());
        }
        for ancestor in self.chain(id)? {
            let node = self.nodes.get_mut(&ancestor).unwrap();
            node.last_use = node.last_use.max(through);
        }
        Ok(())
    }

    fn retire_leaf(&mut self, id: CheckpointId) -> RetiredResources {
        let page_horizon = self.ready_tail_pages.max(1) as u64;
        let node_horizon = self.ready_checkpoints.max(1) as u64;
        let node = self.nodes.remove(&id).unwrap();
        self.uncount(&node);
        if node.ready {
            self.evicted_pages = self
                .evicted_pages
                .saturating_add(node.tail_pages.len() as u64);
            self.evicted_checkpoints = self.evicted_checkpoints.saturating_add(1);
            self.demote_expired_reused(page_horizon, node_horizon);
        }
        self.prefixes.remove(&node.prefix);
        if let Some(handle) = self.checkpoint_handles.remove(&id) {
            self.synthetic_handles.remove(&handle);
        }
        if let Some(parent) = node.parent {
            let new_count = {
                let parent_node = self.nodes.get_mut(&parent).unwrap();
                parent_node.child_count -= 1;
                parent_node.child_count
            };
            let only_child = if new_count == 1 {
                self.nodes
                    .values()
                    .find(|child| child.parent == Some(parent))
                    .map(|child| child.id)
            } else {
                None
            };
            self.nodes.get_mut(&parent).unwrap().only_child = only_child;
        }
        let mut retire_after = node.last_use.max(node.ready_after);
        let mut retired_pages = Vec::with_capacity(node.tail_pages.len());
        for page in node.tail_pages {
            if let Some(shared) = self.shared_pages.get_mut(&page) {
                shared.max_fence = shared.max_fence.max(retire_after);
                shared.refs -= 1;
                if shared.refs == 0 {
                    retire_after = retire_after.max(shared.max_fence);
                    self.shared_pages.remove(&page);
                    retired_pages.push(page);
                }
            } else {
                retired_pages.push(page);
            }
        }
        let retired = RetiredResources {
            checkpoint: id,
            key: node.prefix,
            heir: None,
            pages: retired_pages,
            snapshot: node.snapshot,
            retire_after,
        };
        self.retirement.push(retired.clone());
        retired
    }

    fn compact_ancestor(&mut self, id: CheckpointId) -> RetiredResources {
        let page_horizon = self.ready_tail_pages.max(1) as u64;
        let node_horizon = self.ready_checkpoints.max(1) as u64;
        let node = self.nodes.remove(&id).unwrap();
        let moved_pages = node.tail_pages.len();
        // The ancestor leaves the counts, while its pages stay cached in its heir.
        self.uncount(&node);
        self.tail_pages += moved_pages;
        let (heir, child_ready) = {
            let heir = node
                .only_child
                .expect("single-child ancestor must track its heir");
            let child = self.nodes.get_mut(&heir).unwrap();
            debug_assert_eq!(child.parent, Some(id));
            debug_assert_eq!(node.direct_pins, 0);
            debug_assert_eq!(node.child_count, 1);
            debug_assert_eq!(node.pins, child.pins);
            let mut pages = node.tail_pages;
            pages.append(&mut child.tail_pages);
            child.tail_pages = pages;
            child.parent = node.parent;
            // Transferred pages retain outstanding reads from the removed ancestor.
            child.last_use = child.last_use.max(node.last_use).max(node.ready_after);
            (heir, child.ready)
        };
        if let Some(parent) = node.parent {
            let parent_node = self.nodes.get_mut(&parent).unwrap();
            if parent_node.only_child == Some(id) {
                parent_node.only_child = Some(heir);
            }
        }
        if child_ready {
            self.ready_tail_pages += moved_pages;
        }
        if node.ready {
            self.evicted_checkpoints = self.evicted_checkpoints.saturating_add(1);
            self.demote_expired_reused(page_horizon, node_horizon);
        }
        self.prefixes.remove(&node.prefix);
        if let Some(handle) = self.checkpoint_handles.remove(&id) {
            self.synthetic_handles.remove(&handle);
        }
        let retired = RetiredResources {
            checkpoint: id,
            key: node.prefix,
            heir: Some(heir),
            pages: Vec::new(),
            snapshot: node.snapshot,
            retire_after: node.last_use.max(node.ready_after),
        };
        self.retirement.push(retired.clone());
        retired
    }

    pub fn cancel_publication(&mut self, id: CheckpointId) -> Result<RetiredResources> {
        let node = self.checkpoint(id)?;
        if node.ready || node.pins != 0 || node.child_count != 0 {
            return Err(
                "only an unpublished, unreferenced leaf publication can be cancelled".into(),
            );
        }
        Ok(self.retire_leaf(id))
    }

    fn eviction_candidates(&self) -> impl Iterator<Item = &Checkpoint> {
        self.nodes.values().filter(|node| {
            node.ready
                && ((node.pins == 0 && node.child_count == 0)
                    || (node.direct_pins == 0 && node.child_count == 1))
        })
    }

    fn age_discounted_protected_tokens(&self, node: &Checkpoint, rank: RetentionRank) -> u64 {
        let parent_tokens = node
            .parent
            .and_then(|parent| self.nodes.get(&parent))
            .map_or(0, |parent| parent.prefix.consumed_tokens);
        let leaf_tokens = node.prefix.consumed_tokens.saturating_sub(parent_tokens);
        let age = rank.use_epoch.saturating_sub(node.accessed);
        leaf_tokens / age.saturating_add(1)
    }

    fn is_role_preserving(&self, node: &Checkpoint) -> bool {
        node.child_count != 0
            && (node.role == RetentionRole::Endpoint
                || node
                    .only_child
                    .and_then(|child_id| self.nodes.get(&child_id))
                    .is_some_and(|child| child.role >= node.role))
    }

    fn eligible_eviction_candidates(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_token_budget: Option<u64>,
        track_role_preserving: bool,
    ) -> impl Iterator<Item = (&Checkpoint, u64, bool)> {
        self.eviction_candidates()
            .filter(move |node| {
                below.is_none_or(|rank| {
                    (node.retention_rank(), node.id.value()) < (rank, self.next_id)
                })
            })
            .filter(move |node| !immediate || node.last_use.max(node.ready_after) <= self.completed)
            .filter_map(move |node| {
                let role_preserving = track_role_preserving && self.is_role_preserving(node);
                let cost = match (below, protected_token_budget) {
                    (Some(rank), Some(budget)) => {
                        let tokens = if role_preserving
                            || (node.child_count == 0
                                && node.role == RetentionRole::Endpoint
                                && node.parent.is_some())
                        {
                            0
                        } else {
                            self.age_discounted_protected_tokens(node, rank)
                        };
                        if tokens > budget {
                            return None;
                        }
                        tokens
                    }
                    _ => 0,
                };
                Some((node, cost, role_preserving))
            })
    }

    pub(crate) fn evictable_snapshots(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_token_budget: Option<u64>,
    ) -> impl Iterator<Item = SnapshotId> {
        let track_role_preserving = below.is_some() && protected_token_budget.is_some();
        self.eligible_eviction_candidates(
            below,
            immediate,
            protected_token_budget,
            track_role_preserving,
        )
        .map(|(node, _, _)| node.snapshot)
    }

    fn select_eviction_candidate<K: Ord>(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_token_budget: Option<u64>,
        priority_uses_role_preserving: bool,
        mut priority: impl FnMut(&Checkpoint, bool) -> K,
    ) -> Option<(CheckpointId, u64)> {
        let track_role_preserving =
            priority_uses_role_preserving || (below.is_some() && protected_token_budget.is_some());
        self.eligible_eviction_candidates(
            below,
            immediate,
            protected_token_budget,
            track_role_preserving,
        )
        .min_by_key(|(node, _, role_preserving)| {
            (priority(node, *role_preserving), self.eviction_key(node))
        })
        .map(|(node, cost, _)| (node.id, cost))
    }

    pub(crate) fn eviction_candidate_with_priority<K: Ord>(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_token_budget: Option<u64>,
        priority: impl FnMut(&Checkpoint, bool) -> K,
    ) -> Option<(CheckpointId, u64)> {
        self.select_eviction_candidate(below, immediate, protected_token_budget, true, priority)
    }

    pub(crate) fn eviction_candidate_within_budget(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_token_budget: Option<u64>,
    ) -> Option<(CheckpointId, u64)> {
        self.select_eviction_candidate(below, immediate, protected_token_budget, false, |_, _| ())
    }

    pub(crate) fn eviction_candidate(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
    ) -> Option<CheckpointId> {
        self.eviction_candidate_within_budget(below, immediate, None)
            .map(|(id, _)| id)
    }

    pub(crate) fn evict_checkpoint(&mut self, id: CheckpointId) -> Result<RetiredResources> {
        if !self.eviction_candidates().any(|node| node.id == id) {
            return Err("checkpoint is pinned or required by cache branches".into());
        }
        Ok(if self.nodes[&id].child_count == 0 {
            self.retire_leaf(id)
        } else {
            self.compact_ancestor(id)
        })
    }

    /// Retire removable checkpoints preferring un-reused entries before actively
    /// reused checkpoints, ordered by demand recency and retention role within
    /// each tier. Only advance_completed permits reuse of the returned storage.
    pub fn evict(&mut self, target: EvictionTarget) -> EvictionReport {
        let mut report = EvictionReport::default();
        while report.pages_scheduled < target.pages || report.snapshots_scheduled < target.snapshots
        {
            let Some(id) = self.eviction_candidate(None, false) else {
                break;
            };
            let retired = self.evict_checkpoint(id).unwrap();
            report.pages_scheduled += retired.pages.len();
            report.snapshots_scheduled += 1;
            report.retired.push(retired);
            if target.pages != 0 && report.snapshots_scheduled >= target.snapshots {
                break;
            }
        }
        report
    }

    /// What `evict` could retire if `pin(id)` had happened: both of its rules
    /// run to a fixpoint on the pin-adjusted counts, read-only. A node's
    /// unready children count as live; compaction keeps a node's pages (they
    /// move to its child and are reclaimed with it) and reclaims its snapshot.
    pub fn reclaimable_if_pinned(&self, id: CheckpointId) -> Result<Reclaimable> {
        Ok(self.reclaimable(&self.chain(id)?))
    }

    fn reclaimable(&self, chain: &[CheckpointId]) -> Reclaimable {
        let pinned = |node: &Checkpoint| node.pins + u64::from(chain.contains(&node.id));
        let direct =
            |node: &Checkpoint| node.direct_pins + u64::from(chain.first() == Some(&node.id));
        let mut live: HashMap<CheckpointId, usize> = HashMap::new();
        let mut kids: HashMap<CheckpointId, Vec<CheckpointId>> = HashMap::new();
        let mut parent: HashMap<CheckpointId, Option<CheckpointId>> = HashMap::new();
        for node in self.nodes.values() {
            live.insert(node.id, node.child_count);
            parent.insert(node.id, node.parent);
            if let Some(up) = node.parent {
                kids.entry(up).or_default().push(node.id);
            }
        }
        // Nodes whose pages a node now holds because they were compacted into it.
        let mut absorbed: HashMap<CheckpointId, Vec<CheckpointId>> = HashMap::new();
        let mut shared_retired: HashMap<PageId, usize> = HashMap::new();
        let mut removed = HashSet::new();
        let mut out = Reclaimable::default();
        let mut push_reclaimable = |pages: &[PageId]| {
            for &page in pages {
                if let Some(shared) = self.shared_pages.get(&page) {
                    let count = shared_retired.entry(page).or_insert(0);
                    *count += 1;
                    if *count >= shared.refs {
                        out.pages.push(page);
                    }
                } else {
                    out.pages.push(page);
                }
            }
        };
        let mut work: Vec<_> = self.nodes.keys().copied().collect();
        while let Some(next) = work.pop() {
            if removed.contains(&next) {
                continue;
            }
            let node = &self.nodes[&next];
            if !node.ready {
                continue;
            }
            let children = live[&next];
            if pinned(node) == 0 && children == 0 {
                removed.insert(next);
                out.snapshots.push(node.snapshot);
                push_reclaimable(&node.tail_pages);
                for from in absorbed.remove(&next).unwrap_or_default() {
                    push_reclaimable(&self.nodes[&from].tail_pages);
                }
                if let Some(up) = parent[&next] {
                    *live.get_mut(&up).unwrap() -= 1;
                    work.push(up);
                }
            } else if direct(node) == 0 && children == 1 {
                let heir = kids[&next]
                    .iter()
                    .copied()
                    .find(|child| !removed.contains(child) && parent[child] == Some(next))
                    .unwrap();
                removed.insert(next);
                out.snapshots.push(node.snapshot);
                let mut moved = absorbed.remove(&next).unwrap_or_default();
                moved.push(next);
                absorbed.entry(heir).or_default().extend(moved);
                let up = parent[&next];
                parent.insert(heir, up);
                if let Some(up) = up {
                    kids.entry(up).or_default().push(heir);
                }
            }
        }
        out
    }

    pub(crate) fn pending_retirement(&self) -> &[RetiredResources] {
        &self.retirement
    }

    /// Publish completed snapshots and release retired IDs on an ordered fence.
    /// The caller must cover model work and asynchronous copies with this fence.
    pub fn advance_completed(&mut self, completed: Fence) -> Result<CompletionUpdate> {
        if completed < self.completed {
            return Err("completed GPU fence must not move backwards".into());
        }
        self.completed = completed;
        let mut update = CompletionUpdate::default();
        for node in self.nodes.values_mut() {
            if !node.ready && node.ready_after <= completed {
                node.ready = true;
                self.ready_tail_pages += node.tail_pages.len();
                update.published.push(node.id);
            }
        }
        self.unready_checkpoints -= update.published.len();
        self.ready_checkpoints += update.published.len();
        self.retirement.retain(|record| {
            if record.retire_after > completed {
                return true;
            }
            for page in &record.pages {
                self.owned_pages.remove(page);
            }
            self.owned_snapshots.remove(&record.snapshot);
            update.reusable.pages.extend_from_slice(&record.pages);
            update.reusable.snapshots.push(record.snapshot);
            false
        });
        Ok(update)
    }

    pub fn stats(&self) -> CacheStats {
        // Tests check the kept counts against a full scan on every read.
        #[cfg(test)]
        assert_eq!(
            (
                self.ready_checkpoints,
                self.unready_checkpoints,
                self.tail_pages,
                self.ready_tail_pages,
            ),
            (
                self.nodes.values().filter(|node| node.ready).count(),
                self.nodes.values().filter(|node| !node.ready).count(),
                self.nodes.values().map(|node| node.tail_pages.len()).sum::<usize>(),
                self.nodes
                    .values()
                    .filter(|node| node.ready)
                    .map(|node| node.tail_pages.len())
                    .sum::<usize>(),
            ),
            "cache counts drifted from the checkpoints they count"
        );
        #[cfg(test)]
        for node in self.nodes.values() {
            let expected = (node.child_count == 1).then(|| {
                self.nodes
                    .values()
                    .find(|child| child.parent == Some(node.id))
                    .map(|child| child.id)
                    .expect("single-child checkpoint missing its child")
            });
            assert_eq!(
                node.only_child, expected,
                "only_child drifted for checkpoint {:?}",
                node.id
            );
        }
        CacheStats {
            published_checkpoints: self.ready_checkpoints,
            pending_checkpoints: self.unready_checkpoints,
            cached_pages: self.tail_pages,
            retired_pages: self
                .retirement
                .iter()
                .map(|record| record.pages.len())
                .sum(),
            retired_snapshots: self.retirement.len(),
            owned_pages: self.owned_pages.len(),
            owned_snapshots: self.owned_snapshots.len(),
        }
    }
}

/// Logical page identifier inside the decoupled `Lightning-5M` FP8 QSA key index
/// (`0..78_125` for `5,000,000` tokens at `64` tokens/page).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IndexPageId(pub u32);

/// Decoupled logical-index vs. resident-VRAM page capacities (`Lightning-5M` Pillar 1).
///
/// Separates the resident hot working set (`vram_kv_page_capacity`, e.g. `4,096` pages ~ `2.5 GiB`
/// covering `C8 * top-2048` + active tails) from the `5,000,000`-token FP8 selector index
/// (`index_page_capacity`, e.g. `78,125` pages in `5.96 GiB` VRAM).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LogicalIndexCapacity {
    pub vram_kv_page_capacity: u32,
    pub index_page_capacity: u32,
    pub page_tokens: usize,
}

impl LogicalIndexCapacity {
    pub fn new(
        vram_kv_page_capacity: u32,
        index_page_capacity: u32,
        page_tokens: usize,
    ) -> Result<Self> {
        if vram_kv_page_capacity == 0 || index_page_capacity == 0 || page_tokens == 0 {
            return Err(
                "LogicalIndexCapacity requires positive vram_kv_page_capacity, index_page_capacity, and page_tokens"
                    .into(),
            );
        }
        if index_page_capacity < vram_kv_page_capacity {
            return Err("index_page_capacity must be >= vram_kv_page_capacity".into());
        }
        Ok(Self {
            vram_kv_page_capacity,
            index_page_capacity,
            page_tokens,
        })
    }

    /// Standard Qwen4 `Lightning-5M` configuration (`4,096` resident VRAM pages, `78,125` logical
    /// index pages = `5,000,000` tokens @ `64` tokens/page).
    pub const fn lightning_5m_default() -> Self {
        Self {
            vram_kv_page_capacity: 4_096,
            index_page_capacity: 78_125,
            page_tokens: 64,
        }
    }

    pub const fn max_logical_tokens(&self) -> u64 {
        (self.index_page_capacity as u64) * (self.page_tokens as u64)
    }

    pub const fn max_resident_tokens(&self) -> u64 {
        (self.vram_kv_page_capacity as u64) * (self.page_tokens as u64)
    }
}

/// Maps hot selected logical [`IndexPageId`]s into physical resident VRAM [`PageId`]s without
/// allocating physical VRAM for cold archived pages.
#[derive(Clone, Debug)]
pub struct ResidentPageTable {
    capacity: LogicalIndexCapacity,
    logical_to_vram: HashMap<IndexPageId, PageId>,
    vram_to_logical: HashMap<PageId, IndexPageId>,
}

impl ResidentPageTable {
    pub fn new(capacity: LogicalIndexCapacity) -> Self {
        Self {
            capacity,
            logical_to_vram: HashMap::new(),
            vram_to_logical: HashMap::new(),
        }
    }

    pub fn capacity(&self) -> LogicalIndexCapacity {
        self.capacity
    }

    pub fn resident_count(&self) -> usize {
        self.logical_to_vram.len()
    }

    pub fn lookup(&self, logical: IndexPageId) -> Option<PageId> {
        self.logical_to_vram.get(&logical).copied()
    }

    /// Binds `logical` to physical `vram_page`, evicting any stale reverse mapping on `vram_page`.
    pub fn bind(&mut self, logical: IndexPageId, vram_page: PageId) -> Result<Option<IndexPageId>> {
        if logical.0 >= self.capacity.index_page_capacity {
            return Err(format!(
                "IndexPageId({}) exceeds index_page_capacity {}",
                logical.0, self.capacity.index_page_capacity
            )
            .into());
        }
        if vram_page.0 >= self.capacity.vram_kv_page_capacity {
            return Err(format!(
                "PageId({}) exceeds vram_kv_page_capacity {}",
                vram_page.0, self.capacity.vram_kv_page_capacity
            )
            .into());
        }
        if let Some(prev_vram) = self.logical_to_vram.remove(&logical) {
            self.vram_to_logical.remove(&prev_vram);
        }
        let evicted = self.vram_to_logical.insert(vram_page, logical);
        if let Some(evicted_logical) = evicted {
            self.logical_to_vram.remove(&evicted_logical);
        }
        self.logical_to_vram.insert(logical, vram_page);
        Ok(evicted)
    }

    pub fn unbind(&mut self, logical: IndexPageId) -> Option<PageId> {
        let vram = self.logical_to_vram.remove(&logical)?;
        self.vram_to_logical.remove(&vram);
        Some(vram)
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod lifecycle_tests;
