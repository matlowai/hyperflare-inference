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

/// Reuse priority multiplier for cross-request reused checkpoints in GDSF
/// eviction ordering (`f = 4` for reused entries, `1` for un-reused entries).
const REUSE_PRIORITY_MULTIPLIER: u128 = 4;

/// Cold-start prefill cost fallback (8,000 tokens/s = 125,000 ns/token) used
/// when a checkpoint is published before prefill graphs have been measured.
pub(crate) const FALLBACK_NS_PER_TOKEN: u64 = 125_000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CheckpointCost {
    pub prefill_ns: u64,
    pub snapshot_backing_pages: usize,
    pub host_restore_ns: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct Checkpoint {
    id: CheckpointId,
    parent: Option<CheckpointId>,
    prefix: PrefixKey,
    bucket: [u8; 16],
    tail_pages: Vec<PageId>,
    /// None: it only holds pages, see [`PrefixCheckpointCache::hold_pages`].
    snapshot: Option<SnapshotId>,
    ready_after: Fence,
    ready: bool,
    last_use: Fence,
    child_count: usize,
    only_child: Option<CheckpointId>,
    direct_pins: u64,
    pins: u64,
    accessed: u64,
    role: RetentionRole,
    preserve_boundary: bool,
    front_of_files: bool,
    reused: bool,
    prefill_ns: u64,
    snapshot_backing_pages: usize,
    host_restore_ns: Option<u64>,
    clock_base_l: u128,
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
    /// None: it only holds pages. Nobody finds such a one by a text or a name, only its owner by its number.
    pub fn snapshot(&self) -> Option<SnapshotId> {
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
    pub fn prefill_ns(&self) -> u64 {
        self.prefill_ns
    }
    pub fn host_restore_ns(&self) -> Option<u64> {
        self.host_restore_ns
    }
    #[cfg(test)]
    pub(crate) fn preserves_boundary(&self) -> bool {
        self.preserve_boundary
    }
    pub(crate) fn is_front_of_files(&self) -> bool {
        self.front_of_files
    }
    pub(crate) fn last_use_fence(&self) -> Fence {
        self.last_use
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
    pub snapshot: Option<SnapshotId>,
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
    pub pinned_cached_pages: usize,
    pub idle_cached_pages: usize,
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
    pinned_tail_pages: usize,
    /// How often `tail_pages` counts a page again that several checkpoints share.
    shared_again: usize,
    /// Changes whenever eviction could free other pages than before.
    changes: u64,
    direct_pinned_checkpoints: usize,
    /// Monotonic GDSF inflation clock (ns per freed VRAM page) advanced on leaf
    /// evictions so recomputation value and recency unify without turnover cliffs.
    inflation_l: u128,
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
            pinned_tail_pages: 0,
            shared_again: 0,
            changes: 0,
            direct_pinned_checkpoints: 0,
            inflation_l: 0,
        })
    }

    /// Add a checkpoint entering `nodes` to the counts `stats` reports.
    fn count(&mut self, node: &Checkpoint) {
        self.changes += 1;
        debug_assert_eq!(node.pins, 0);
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
        self.changes += 1;
        debug_assert_eq!(node.direct_pins, 0);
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
        self.direct_pinned_checkpoints != 0
    }

    #[cfg(test)]
    pub(crate) fn unpinned(&self) -> Vec<CheckpointId> {
        self.nodes.values().filter(|node| node.ready && node.pins == 0).map(|node| node.id).collect()
    }

    /// Whether something else than the owners keeps a checkpoint in the cache: a request, or a copy on its way to a
    /// host store. `owned`: how many pins each checkpoint has from owners.
    pub(crate) fn pinned_beside(&self, owned: &HashMap<CheckpointId, u64>) -> bool {
        self.nodes.values().any(|node| node.direct_pins > owned.get(&node.id).copied().unwrap_or(0))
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

    /// Whether a checkpoint carries cross-request reuse protection weight.
    fn is_protected(&self, node: &Checkpoint) -> bool {
        node.reused
    }

    fn node_span_tokens(&self, node: &Checkpoint) -> u64 {
        let parent_tokens = node
            .parent
            .and_then(|parent| self.nodes.get(&parent))
            .map_or(0, |parent| parent.prefix.consumed_tokens);
        node.prefix.consumed_tokens.saturating_sub(parent_tokens)
    }

    fn effective_prefill_ns(&self, node: &Checkpoint) -> u64 {
        if node.prefill_ns > 0 {
            node.prefill_ns
        } else {
            self.node_span_tokens(node)
                .saturating_mul(FALLBACK_NS_PER_TOKEN)
        }
    }

    fn miss_cost_ns(&self, node: &Checkpoint, role_preserving: bool) -> u64 {
        if role_preserving {
            return 0;
        }
        let prefill = self.effective_prefill_ns(node);
        match node.host_restore_ns {
            Some(restore_ns) => prefill.min(restore_ns),
            None => prefill,
        }
    }

    fn freed_pages(node: &Checkpoint, freeable_snapshot_pages: Option<usize>) -> u64 {
        let snap = freeable_snapshot_pages.unwrap_or(node.snapshot_backing_pages);
        // The end of a chain of stored files frees its state only: the text is held by the files.
        if node.child_count == 0 && !node.front_of_files {
            node.tail_pages.len().saturating_add(snap).max(1) as u64
        } else {
            snap.max(1) as u64
        }
    }

    /// GDSF eviction priority (ns per freed VRAM page, smallest evicted first).
    pub(crate) fn gdsf_priority(
        &self,
        node: &Checkpoint,
        role_preserving: bool,
        freeable_snapshot_pages: Option<usize>,
    ) -> u128 {
        let miss = self.miss_cost_ns(node, role_preserving);
        if miss == 0 {
            return 0;
        }
        // In the middle of a chain of stored files: used again only to store the next file, and wanted
        // again only if just that one changes. So it leaves before a conversation of the same length.
        let middle_of_files = node.front_of_files && node.child_count != 0;
        let mult = if node.reused && !middle_of_files {
            REUSE_PRIORITY_MULTIPLIER
        } else {
            1
        };
        let freed = u128::from(Self::freed_pages(node, freeable_snapshot_pages));
        let mut density = u128::from(miss).saturating_mul(mult) / freed;
        if middle_of_files {
            density /= 2;
        }
        node.clock_base_l.saturating_add(density)
    }

    #[cfg(test)]
    pub(crate) fn eviction_key(&self, node: &Checkpoint) -> (u128, RetentionRank, CheckpointId) {
        let role_preserving = self.is_role_preserving(node);
        (
            self.gdsf_priority(node, role_preserving, None),
            node.retention_rank(),
            node.id,
        )
    }

    /// Record or clear the host-RAM restore latency for a checkpoint without
    /// advancing its recency clock.
    pub fn set_host_restore_ns(&mut self, id: CheckpointId, restore_ns: Option<u64>) {
        if let Some(node) = self.nodes.get_mut(&id) {
            node.host_restore_ns = restore_ns;
        }
    }

    /// Clear all host-resident restore latency hints (for example, after the host
    /// store evicts or expires records so VRAM eviction never relies on stale hints).
    pub fn clear_host_restore_hints(&mut self) {
        for node in self.nodes.values_mut() {
            node.host_restore_ns = None;
        }
    }

    fn mark_reused(&mut self, id: CheckpointId) {
        let node = self.nodes.get_mut(&id).unwrap();
        node.reused = true;
    }

    /// Refresh this snapshot's demand; sharing ancestor pages does not reuse their snapshots.
    pub fn touch(&mut self, id: CheckpointId, use_epoch: u64) -> Result<()> {
        self.checkpoint(id)?;
        let base_l = self.inflation_l;
        let node = self.nodes.get_mut(&id).unwrap();
        node.accessed = node.accessed.max(use_epoch);
        node.clock_base_l = node.clock_base_l.max(base_l);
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

    /// Marks an interior boundary checkpoint (such as a message anchor preceding
    /// an open reasoning block) so single-child compaction into a descendant is
    /// not treated as role-preserving cost-zero compaction.
    pub(crate) fn preserve_boundary(&mut self, id: CheckpointId) -> Result<()> {
        self.checkpoint(id)?;
        self.nodes.get_mut(&id).unwrap().preserve_boundary = true;
        Ok(())
    }

    /// What it costs to have this state again, when that is not reading its text.
    pub(crate) fn set_cost(&mut self, id: CheckpointId, ns: u64) {
        if let Some(node) = self.nodes.get_mut(&id) {
            node.prefill_ns = ns;
        }
    }

    /// A stored file ends here. The next one is stored behind it, and again when it changes, so this state is
    /// not free to drop in the middle of a chain, as the one behind a turn of a conversation is: it costs what
    /// reading its own text again costs.
    pub(crate) fn mark_front_of_files(&mut self, id: CheckpointId, front: bool) {
        if let Some(node) = self.nodes.get_mut(&id) {
            node.front_of_files = front;
        }
    }

    pub fn publish_with_retention(
        &mut self,
        history: &PrefixHistory,
        proposal: &Publication,
        role: RetentionRole,
        use_epoch: u64,
    ) -> Result<PublishResult> {
        self.publish_with_retention_and_cost(
            history,
            proposal,
            role,
            use_epoch,
            true,
            CheckpointCost::default(),
        )
    }

    pub(crate) fn publish_with_retention_and_cost(
        &mut self,
        history: &PrefixHistory,
        proposal: &Publication,
        role: RetentionRole,
        use_epoch: u64,
        record_existing_hit: bool,
        cost: CheckpointCost,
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
            existing.prefill_ns = existing.prefill_ns.max(cost.prefill_ns);
            if let Some(restore_ns) = cost.host_restore_ns {
                existing.host_restore_ns = Some(
                    existing
                        .host_restore_ns
                        .map_or(restore_ns, |prev| prev.min(restore_ns)),
                );
            }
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
            snapshot: Some(proposal.snapshot.id),
            ready_after: proposal.ready_after,
            ready,
            last_use: proposal.ready_after,
            child_count: 0,
            only_child: None,
            direct_pins: 0,
            pins: 0,
            accessed: use_epoch,
            role,
            preserve_boundary: false,
            front_of_files: false,
            reused: inherited_reuse,
            prefill_ns: cost.prefill_ns,
            snapshot_backing_pages: cost.snapshot_backing_pages,
            host_restore_ns: cost.host_restore_ns,
            clock_base_l: self.inflation_l,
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
                    && node.snapshot.is_some()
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
                    snapshot: node.snapshot,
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

    /// An unpinned, ready leaf child of `parent` that ends at most `tokens` after it.
    pub fn unpinned_ready_leaf_child_within(
        &self,
        parent: CheckpointId,
        tokens: u64,
    ) -> Option<CheckpointId> {
        let end = self.nodes.get(&parent)?.prefix.consumed_tokens + tokens;
        self.nodes
            .values()
            .find(|node| {
                node.parent == Some(parent)
                    && node.ready
                    && node.pins == 0
                    && node.child_count == 0
                    && node.prefix.consumed_tokens <= end
            })
            .map(|node| node.id)
    }

    pub fn page_chain(&self, id: CheckpointId) -> Result<Vec<PageId>> {
        let mut pages = Vec::new();
        for ancestor in self.chain(id)?.into_iter().rev() {
            pages.extend_from_slice(&self.nodes[&ancestor].tail_pages);
        }
        Ok(pages)
    }

    /// Whether everything `id` holds is free the moment it is evicted: nobody uses it, goes on from it, or
    /// has work on the card that still reads it.
    pub(crate) fn retires_at_once(&self, id: CheckpointId) -> bool {
        self.nodes.get(&id).is_some_and(|node| {
            node.ready
                && node.pins == 0
                && node.child_count == 0
                && node.last_use.max(node.ready_after) <= self.completed
                && node.tail_pages.iter().all(|page| {
                    self.shared_pages.get(page).is_none_or(|shared| shared.max_fence <= self.completed)
                })
        })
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
            self.shared_again += 1;
        }
        let node = Checkpoint {
            id,
            parent: None,
            prefix,
            bucket,
            tail_pages: pages.to_vec(),
            snapshot: Some(snapshot.id),
            ready_after,
            ready,
            last_use: ready_after,
            child_count: 0,
            only_child: None,
            direct_pins: 0,
            pins: 0,
            accessed: use_epoch,
            role,
            preserve_boundary: false,
            front_of_files: false,
            reused: false,
            prefill_ns: 0,
            snapshot_backing_pages: 0,
            host_restore_ns: None,
            clock_base_l: self.inflation_l,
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

    /// Holds the pages of a stored file whose state lies in host memory. Like [`Self::publish_synthetic_checkpoint`] it shares
    /// pages with others that have them. It has no state and no name, so no text goes on from it: it is only pinned by the
    /// file, and evicted when the file lets go.
    pub(crate) fn hold_pages(&mut self, pages: &[PageId], use_epoch: u64) -> Result<CheckpointId> {
        let own: HashSet<_> = pages.iter().copied().collect();
        if pages.is_empty() || own.len() != pages.len() || pages.iter().any(|page| page.0 >= self.page_capacity) {
            return Err("pages to hold must be there, each once".into());
        }
        let next_id = self.next_id.checked_add(1).ok_or("checkpoint ID counter exhausted")?;
        let id = CheckpointId::new(self.next_id);
        for &page in pages {
            if !self.owned_pages.insert(page) {
                self.shared_pages.entry(page).or_insert(SharedPage { refs: 1, max_fence: Fence(0) }).refs += 1;
                self.shared_again += 1;
            }
        }
        let consumed_tokens = (pages.len() * self.page_tokens) as u64;
        // Not entered under `prefixes`: a key that no text has.
        let prefix = Self::synthetic_prefix_key(self.identity, &format!("kvlink-pages-{}", id.value()), consumed_tokens, [0; 16]);
        let node = Checkpoint {
            id,
            parent: None,
            prefix,
            bucket: prefix.digest,
            tail_pages: pages.to_vec(),
            snapshot: None,
            ready_after: self.completed,
            ready: true,
            last_use: self.completed,
            child_count: 0,
            only_child: None,
            direct_pins: 0,
            pins: 0,
            accessed: use_epoch,
            role: RetentionRole::Anchor,
            preserve_boundary: false,
            front_of_files: false,
            reused: false,
            prefill_ns: 0,
            snapshot_backing_pages: 0,
            host_restore_ns: None,
            clock_base_l: self.inflation_l,
        };
        self.next_id = next_id;
        self.count(&node);
        self.nodes.insert(id, node);
        Ok(id)
    }

    /// The text in front of stored files as a checkpoint of its own again, made of the pages that the files hold.
    /// Like [`Self::publish_synthetic_checkpoint`] it shares pages, but every text that begins like `history` finds it.
    pub(crate) fn publish_front_of_files(
        &mut self,
        history: &PrefixHistory,
        parent: Option<CheckpointId>,
        pages: &[PageId],
        snapshot: StateSnapshot,
        ready_after: Fence,
        use_epoch: u64,
    ) -> Result<CheckpointId> {
        self.history_matches(history)?;
        let end = snapshot.consumed_tokens;
        let prefix = history.key_at(end).ok_or("the front must end inside its text")?;
        let bucket = history.bucket_at(end).ok_or("the front must end at a whole block")?;
        let from = match parent {
            Some(id) => {
                let node = self.checkpoint(id)?;
                if !node.ready || history.key_at(node.prefix.consumed_tokens) != Some(node.prefix) {
                    return Err("the front does not go on from that checkpoint".into());
                }
                node.prefix.consumed_tokens
            }
            None => 0,
        };
        let page_tokens = self.page_tokens as u64;
        if end <= from
            || !end.is_multiple_of(page_tokens)
            || !from.is_multiple_of(page_tokens)
            || (end - from) / page_tokens != pages.len() as u64
        {
            return Err("the front must consist of whole pages".into());
        }
        let own: HashSet<_> = pages.iter().copied().collect();
        if own.len() != pages.len() || pages.iter().any(|page| !self.owned_pages.contains(page)) {
            return Err("the front must consist of pages that files hold, each once".into());
        }
        if let Some(parent) = parent
            && self.page_chain(parent)?.iter().any(|page| own.contains(page))
        {
            return Err("a page cannot stand twice in one text".into());
        }
        if self.prefixes.contains_key(&prefix) {
            return Err("that front is there already".into());
        }
        if snapshot.id.0 >= self.snapshot_capacity || self.owned_snapshots.contains(&snapshot.id) {
            return Err("the state of the front is out of capacity or already owned".into());
        }
        let next_id = self.next_id.checked_add(1).ok_or("checkpoint ID counter exhausted")?;
        let id = CheckpointId::new(self.next_id);
        for &page in pages {
            self.shared_pages.entry(page).or_insert(SharedPage { refs: 1, max_fence: Fence(0) }).refs += 1;
            self.shared_again += 1;
        }
        let node = Checkpoint {
            id,
            parent,
            prefix,
            bucket,
            tail_pages: pages.to_vec(),
            snapshot: Some(snapshot.id),
            ready_after,
            ready: ready_after <= self.completed,
            last_use: ready_after,
            child_count: 0,
            only_child: None,
            direct_pins: 0,
            pins: 0,
            accessed: use_epoch,
            role: RetentionRole::Anchor,
            preserve_boundary: false,
            front_of_files: true,
            reused: false,
            prefill_ns: 0,
            snapshot_backing_pages: 0,
            host_restore_ns: None,
            clock_base_l: self.inflation_l,
        };
        self.next_id = next_id;
        self.owned_snapshots.insert(snapshot.id);
        if let Some(parent) = parent {
            let node = self.nodes.get_mut(&parent).unwrap();
            node.child_count += 1;
            node.only_child = (node.child_count == 1).then_some(id);
        }
        self.prefixes.insert(prefix, id);
        self.count(&node);
        self.nodes.insert(id, node);
        Ok(id)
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
            snapshot: node.snapshot,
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
            snapshot: Some(snapshot.id),
            ready_after,
            ready,
            last_use: ready_after,
            child_count: 0,
            only_child: None,
            direct_pins: 0,
            pins: 0,
            accessed: use_epoch,
            role,
            preserve_boundary: false,
            front_of_files: false,
            reused: false,
            prefill_ns: 0,
            snapshot_backing_pages: 0,
            host_restore_ns: None,
            clock_base_l: self.inflation_l,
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
            self.shared_again += 1;
        }
        let node = Checkpoint {
            id,
            parent,
            prefix,
            bucket,
            tail_pages,
            snapshot: Some(new_snapshot.id),
            ready_after,
            ready,
            last_use: ready_after,
            child_count: 0,
            only_child: None,
            direct_pins: 0,
            pins: 0,
            accessed: use_epoch,
            role,
            preserve_boundary: false,
            front_of_files: false,
            reused: false,
            prefill_ns: 0,
            snapshot_backing_pages: 0,
            host_restore_ns: None,
            clock_base_l: self.inflation_l,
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
        let node = self.nodes.get_mut(&id).unwrap();
        if node.direct_pins == 0 {
            self.direct_pinned_checkpoints += 1;
        }
        node.direct_pins += 1;
        self.changes += 1;
        for ancestor in chain {
            let ancestor_node = self.nodes.get_mut(&ancestor).unwrap();
            if ancestor_node.pins == 0 {
                self.pinned_tail_pages += ancestor_node.tail_pages.len();
            }
            ancestor_node.pins += 1;
        }
        Ok(())
    }

    pub fn unpin(&mut self, id: CheckpointId) -> Result<()> {
        if self.checkpoint(id)?.direct_pins == 0 {
            return Err("checkpoint has no direct pin to release".into());
        }
        let chain = self.chain(id)?;
        let node = self.nodes.get_mut(&id).unwrap();
        node.direct_pins -= 1;
        self.changes += 1;
        if node.direct_pins == 0 {
            self.direct_pinned_checkpoints -= 1;
        }
        for ancestor in chain {
            let ancestor_node = self.nodes.get_mut(&ancestor).unwrap();
            ancestor_node.pins -= 1;
            if ancestor_node.pins == 0 {
                self.pinned_tail_pages -= ancestor_node.tail_pages.len();
            }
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

    fn demotion_subtree_state(
        &self,
        exclude_leaf: Option<CheckpointId>,
    ) -> (
        HashSet<CheckpointId>,
        HashMap<CheckpointId, u64>,
        HashMap<CheckpointId, bool>,
    ) {
        let excluded: HashSet<CheckpointId> = exclude_leaf
            .and_then(|leaf| self.chain(leaf).ok())
            .map(|chain| chain.into_iter().collect())
            .unwrap_or_default();
        let mut subtree_accessed: HashMap<CheckpointId, u64> =
            HashMap::with_capacity(self.nodes.len());
        let mut subtree_protected: HashMap<CheckpointId, bool> =
            HashMap::with_capacity(self.nodes.len());
        for node in self.nodes.values().rev() {
            let acc = subtree_accessed
                .get(&node.id)
                .copied()
                .unwrap_or(0)
                .max(node.accessed);
            subtree_accessed.insert(node.id, acc);
            let prot = subtree_protected
                .get(&node.id)
                .copied()
                .unwrap_or(false)
                || self.is_protected(node);
            subtree_protected.insert(node.id, prot);
            if let Some(parent) = node.parent {
                debug_assert!(parent < node.id);
                let p_acc = subtree_accessed.entry(parent).or_insert(0);
                *p_acc = (*p_acc).max(acc);
                let p_prot = subtree_protected.entry(parent).or_insert(false);
                *p_prot |= prot;
            }
        }
        (excluded, subtree_accessed, subtree_protected)
    }

    fn demotion_key(
        node: &Checkpoint,
        subtree_accessed: &HashMap<CheckpointId, u64>,
        subtree_protected: &HashMap<CheckpointId, bool>,
    ) -> (bool, u64, bool, RetentionRole, CheckpointId) {
        (
            subtree_protected.get(&node.id).copied().unwrap_or(false),
            subtree_accessed.get(&node.id).copied().unwrap_or(node.accessed),
            node.child_count > 0,
            node.role,
            node.id,
        )
    }

    /// Returns all idle, unpinned, GPU-quiescent checkpoints that still hold at least one
    /// device-VRAM page (`page_id < device_pages`), excluding `exclude_leaf` and its ancestor
    /// chain when specified, ordered from lowest to highest demotion priority.
    ///
    /// Descendant reuse protection and access recency propagate upward in one pass so shared
    /// system-prompt roots reflect active child sessions and every descendant demotes before its
    /// own ancestor (tie-breaking equal `subtree_accessed` via `child_count > 0`). Within each
    /// protection tier, access recency precedes `child_count > 0` and `RetentionRole`, so hot
    /// session leaves are not demoted ahead of cold sessions' interior checkpoints.
    pub fn demotable_device_checkpoints_excluding(
        &self,
        device_pages: u32,
        exclude_leaf: Option<CheckpointId>,
    ) -> Vec<CheckpointId> {
        let (excluded, subtree_accessed, subtree_protected) =
            self.demotion_subtree_state(exclude_leaf);
        let mut candidates: Vec<_> = self
            .nodes
            .values()
            .filter(|node| {
                node.ready
                    && node.pins == 0
                    && node.last_use <= self.completed
                    && !excluded.contains(&node.id)
                    && node.tail_pages.iter().any(|p| p.0 < device_pages && !self.is_page_shared(*p))
            })
            .map(|node| {
                (
                    Self::demotion_key(node, &subtree_accessed, &subtree_protected),
                    node.id,
                )
            })
            .collect();
        candidates.sort_unstable_by_key(|&(key, _)| key);
        candidates.into_iter().map(|(_, id)| id).collect()
    }

    /// Selects the lowest-priority idle, unpinned, GPU-quiescent checkpoint that still holds at
    /// least one device-VRAM page (`page_id < device_pages`), excluding `exclude_leaf` and its
    /// ancestor chain when specified.
    pub fn demotable_device_checkpoint_excluding(
        &self,
        device_pages: u32,
        exclude_leaf: Option<CheckpointId>,
    ) -> Option<CheckpointId> {
        let (excluded, subtree_accessed, subtree_protected) =
            self.demotion_subtree_state(exclude_leaf);
        self.nodes
            .values()
            .filter(|node| {
                node.ready
                    && node.pins == 0
                    && node.last_use <= self.completed
                    && !excluded.contains(&node.id)
                    && node.tail_pages.iter().any(|p| p.0 < device_pages && !self.is_page_shared(*p))
            })
            .min_by_key(|node| Self::demotion_key(node, &subtree_accessed, &subtree_protected))
            .map(|node| node.id)
    }

    /// Selects the nearest idle, unpinned, GPU-quiescent ancestor in `leaf`'s chain (from leaf
    /// toward root) that still holds at least one host VMM page (`page_id >= device_pages`).
    pub fn promotable_host_checkpoint(
        &self,
        leaf: CheckpointId,
        device_pages: u32,
    ) -> Option<CheckpointId> {
        let chain = self.chain(leaf).ok()?;
        chain.into_iter().find(|id| {
            let node = &self.nodes[id];
            node.ready
                && node.pins == 0
                && node.last_use <= self.completed
                && node.tail_pages.iter().any(|p| p.0 >= device_pages && !self.is_page_shared(*p))
        })
    }

    /// Counts host VMM pages (`page_id >= device_pages`) held by idle, unpinned, GPU-quiescent
    /// checkpoints along `leaf`'s ancestor chain.
    pub fn promotable_host_page_count(&self, leaf: CheckpointId, device_pages: u32) -> usize {
        let Ok(chain) = self.chain(leaf) else {
            return 0;
        };
        chain
            .into_iter()
            .filter_map(|id| {
                let node = &self.nodes[&id];
                (node.ready && node.pins == 0 && node.last_use <= self.completed)
                    .then(|| node.tail_pages.iter().filter(|p| p.0 >= device_pages && !self.is_page_shared(**p)).count())
            })
            .sum()
    }

    /// Atomically replaces physical page IDs owned by an idle, unpinned, GPU-quiescent
    /// checkpoint after its KV planes have been copied to the destination page slots.
    ///
    /// A page that another checkpoint holds too cannot move: that one would go on reading the old
    /// place, which counts as free from here on.
    pub fn remap_tail_pages(
        &mut self,
        id: CheckpointId,
        swaps: &[(PageId, PageId)],
    ) -> Result<()> {
        if swaps.is_empty() {
            return Ok(());
        }
        let node = self.checkpoint(id)?;
        if !node.ready || node.pins != 0 || node.last_use > self.completed {
            return Err("cannot remap pages of an active, pinned, or unreadied checkpoint".into());
        }
        let mut mapping = HashMap::with_capacity(swaps.len());
        let mut destinations = HashSet::with_capacity(swaps.len());
        for &(old, new) in swaps {
            if old == new || new.0 >= self.page_capacity {
                return Err("invalid page migration destination".into());
            }
            if mapping.insert(old, new).is_some() || !destinations.insert(new) {
                return Err("duplicate source or destination page in migration".into());
            }
            if self.is_page_shared(old) {
                return Err("cannot remap a page that another checkpoint holds too".into());
            }
            if !self.owned_pages.contains(&old) || self.owned_pages.contains(&new) {
                return Err("page migration violates cache ownership".into());
            }
        }
        let node = self.nodes.get_mut(&id).unwrap();
        let mut matched = 0usize;
        for page in &node.tail_pages {
            if mapping.contains_key(page) {
                matched += 1;
            }
        }
        if matched != swaps.len() {
            return Err("page migration source does not belong to target checkpoint".into());
        }
        for page in &mut node.tail_pages {
            if let Some(&new) = mapping.get(page) {
                self.owned_pages.remove(page);
                self.owned_pages.insert(new);
                *page = new;
            }
        }
        Ok(())
    }

    fn retire_leaf(&mut self, id: CheckpointId) -> RetiredResources {
        self.retire_leaf_with_only_child(id, None, None)
    }

    fn retire_leaf_with_only_child(
        &mut self,
        id: CheckpointId,
        known_only_child: Option<Option<CheckpointId>>,
        freeable_snapshot_pages: Option<usize>,
    ) -> RetiredResources {
        let leaf_priority = self
            .nodes
            .get(&id)
            .filter(|node| node.ready)
            .map(|node| self.gdsf_priority(node, false, freeable_snapshot_pages))
            .unwrap_or(0);
        let node = self.nodes.remove(&id).unwrap();
        self.uncount(&node);
        if node.ready && leaf_priority > 0 {
            self.inflation_l = self.inflation_l.max(leaf_priority);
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
            let only_child = if let Some(known) = known_only_child {
                known
            } else if new_count == 1 {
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
                } else {
                    self.shared_again -= 1;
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
        self.compact_ancestor_with_freeable_snapshot_pages(id, None)
    }

    fn compact_ancestor_with_freeable_snapshot_pages(
        &mut self,
        id: CheckpointId,
        freeable_snapshot_pages: Option<usize>,
    ) -> RetiredResources {
        let (compaction_priority, node_eff_prefill_ns, child_eff_prefill_ns) = {
            let node = &self.nodes[&id];
            let role_preserving = self.is_role_preserving(node);
            let prio = if node.ready {
                self.gdsf_priority(node, role_preserving, freeable_snapshot_pages)
            } else {
                0
            };
            let heir = node
                .only_child
                .expect("single-child ancestor must track its heir");
            (
                prio,
                self.effective_prefill_ns(node),
                self.effective_prefill_ns(&self.nodes[&heir]),
            )
        };
        let node = self.nodes.remove(&id).unwrap();
        let moved_pages = node.tail_pages.len();
        let moved_prefill_ns = node.prefill_ns;
        let moved_unoffloaded_pages = moved_pages > 0 && node.host_restore_ns.is_none();
        // The ancestor leaves the counts, while its pages stay cached in its heir.
        // `uncount` intentionally leaves `pinned_tail_pages` unchanged because
        // `node.pins == child.pins`, so pinned pages transfer 1:1 into `child`.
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
            if child.prefill_ns > 0 || moved_prefill_ns > 0 {
                child.prefill_ns = child_eff_prefill_ns.saturating_add(node_eff_prefill_ns);
            }
            if moved_unoffloaded_pages {
                child.host_restore_ns = None;
            }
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
        if node.ready && compaction_priority > 0 {
            self.inflation_l = self.inflation_l.max(compaction_priority);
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

    fn age_discounted_protected_cost_ns(&self, node: &Checkpoint, rank: RetentionRank) -> u64 {
        let miss = self.miss_cost_ns(node, false);
        if miss == 0 {
            return 0;
        }
        let age = rank.use_epoch.saturating_sub(node.accessed);
        miss / age.saturating_add(1)
    }

    fn is_role_preserving(&self, node: &Checkpoint) -> bool {
        !node.preserve_boundary
            && !node.front_of_files
            && node.child_count != 0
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
        protected_cost_budget_ns: Option<u64>,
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
                let cost = match (below, protected_cost_budget_ns) {
                    (Some(rank), Some(budget_ns)) => {
                        let cost_ns = if role_preserving
                            || (node.child_count == 0
                                && node.role == RetentionRole::Endpoint
                                && node.parent.is_some())
                        {
                            0
                        } else {
                            self.age_discounted_protected_cost_ns(node, rank)
                        };
                        if cost_ns > budget_ns {
                            return None;
                        }
                        cost_ns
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
        .filter_map(|(node, _, _)| node.snapshot)
    }

    fn select_eviction_candidate<K: Ord>(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_token_budget: Option<u64>,
        mut priority: impl FnMut(&Checkpoint, bool, bool) -> K,
    ) -> Option<(CheckpointId, u64)> {
        self.eligible_eviction_candidates(below, immediate, protected_token_budget, true)
            .min_by_key(|(node, cost, role_preserving)| {
                let spends_protected_budget = protected_token_budget.is_some() && *cost > 0;
                (
                    priority(node, *role_preserving, spends_protected_budget),
                    node.retention_rank(),
                    node.id,
                )
            })
            .map(|(node, cost, _)| (node.id, cost))
    }

    pub(crate) fn eviction_candidate_with_priority<K: Ord>(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_token_budget: Option<u64>,
        priority: impl FnMut(&Checkpoint, bool, bool) -> K,
    ) -> Option<(CheckpointId, u64)> {
        self.select_eviction_candidate(below, immediate, protected_token_budget, priority)
    }

    pub(crate) fn eviction_candidate_within_budget(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_token_budget: Option<u64>,
    ) -> Option<(CheckpointId, u64)> {
        self.select_eviction_candidate(
            below,
            immediate,
            protected_token_budget,
            |node, role_preserving, spends_protected_budget| {
                (
                    spends_protected_budget,
                    self.gdsf_priority(node, role_preserving, None),
                )
            },
        )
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
        self.evict_checkpoint_with_freeable_snapshot_pages(id, None)
    }

    pub(crate) fn evict_checkpoint_with_freeable_snapshot_pages(
        &mut self,
        id: CheckpointId,
        freeable_snapshot_pages: Option<usize>,
    ) -> Result<RetiredResources> {
        if !self.eviction_candidates().any(|node| node.id == id) {
            return Err("checkpoint is pinned or required by cache branches".into());
        }
        Ok(if self.nodes[&id].child_count == 0 {
            self.retire_leaf_with_only_child(id, None, freeable_snapshot_pages)
        } else {
            self.compact_ancestor_with_freeable_snapshot_pages(id, freeable_snapshot_pages)
        })
    }

    /// Retire removable checkpoints ordered by GDSF priority (cost-zero
    /// role-preserving compactions first when only snapshots are needed, and
    /// page-releasing victims first when KV pages are required). Only
    /// advance_completed permits reuse of the returned storage.
    pub fn evict(&mut self, target: EvictionTarget) -> EvictionReport {
        let mut report = EvictionReport::default();
        while report.pages_scheduled < target.pages || report.snapshots_scheduled < target.snapshots
        {
            let need_pages = report.pages_scheduled < target.pages;
            let id = if need_pages {
                self.eviction_candidate_with_priority(
                    None,
                    false,
                    None,
                    |node, role_preserving, spends_protected_budget| {
                        let can_free_page = (node.child_count == 0 && !node.tail_pages.is_empty())
                            || node.snapshot_backing_pages > 0;
                        (
                            !can_free_page,
                            spends_protected_budget,
                            self.gdsf_priority(node, role_preserving, None),
                        )
                    },
                )
                .map(|(id, _)| id)
            } else {
                self.eviction_candidate(None, false)
            };
            let Some(id) = id else {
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

    /// Retire every removable ready checkpoint (unpinned leaves and compactable ancestors)
    /// in O(N) bottom-up worklist order without disturbing pinned entries or bypassing GPU
    /// read retirement fences.
    pub fn evict_all_unpinned(&mut self) -> EvictionReport {
        let mut report = EvictionReport::default();
        if self.nodes.is_empty() {
            return report;
        }
        let mut children: HashMap<CheckpointId, Vec<CheckpointId>> = HashMap::new();
        let mut worklist: Vec<CheckpointId> = Vec::new();
        for node in self.nodes.values() {
            if let Some(parent) = node.parent {
                children.entry(parent).or_default().push(node.id);
            }
            if node.ready
                && ((node.pins == 0 && node.child_count == 0)
                    || (node.direct_pins == 0 && node.child_count == 1))
            {
                worklist.push(node.id);
            }
        }
        while let Some(id) = worklist.pop() {
            let Some((ready, pins, direct_pins, child_count, parent)) = self.nodes.get(&id).map(
                |node| {
                    (
                        node.ready,
                        node.pins,
                        node.direct_pins,
                        node.child_count,
                        node.parent,
                    )
                },
            ) else {
                continue;
            };
            if !ready {
                continue;
            }
            let retired = if pins == 0 && child_count == 0 {
                let only_child = if let Some(parent_id) = parent {
                    let list = children.entry(parent_id).or_default();
                    if let Some(pos) = list.iter().position(|&c| c == id) {
                        list.swap_remove(pos);
                    }
                    Some(if list.len() == 1 { Some(list[0]) } else { None })
                } else {
                    None
                };
                children.remove(&id);
                let retired = self.retire_leaf_with_only_child(id, only_child, None);
                if let Some(parent_id) = parent {
                    worklist.push(parent_id);
                }
                retired
            } else if direct_pins == 0 && child_count == 1 {
                let retired = self.compact_ancestor(id);
                let heir = retired.heir.expect("compact_ancestor must report heir");
                children.remove(&id);
                if let Some(parent_id) = parent {
                    let list = children.entry(parent_id).or_default();
                    if let Some(slot) = list.iter_mut().find(|c| **c == id) {
                        *slot = heir;
                    }
                    worklist.push(parent_id);
                }
                worklist.push(heir);
                retired
            } else {
                continue;
            };
            report.pages_scheduled += retired.pages.len();
            report.snapshots_scheduled += 1;
            report.retired.push(retired);
        }
        report
    }

    /// What `evict` could retire if `pin(id)` had happened: both of its rules
    /// run to a fixpoint on the pin-adjusted counts, read-only. A node's
    /// unready children count as live; compaction keeps a node's pages (they
    /// move to its child and are reclaimed with it) and reclaims its snapshot.
    pub fn reclaimable_if_pinned(&self, id: CheckpointId) -> Result<Reclaimable> {
        Ok(self.reclaimable(&self.chain(id)?, &HashSet::new()))
    }

    /// Read-only projection of what `evict` could retire without pinning any additional chain.
    pub fn reclaimable_unpinned(&self) -> Reclaimable {
        self.reclaimable(&[], &HashSet::new())
    }

    /// Like [`Self::reclaimable_unpinned`], and each of `idle` without the one pin of its owner. Another pin of
    /// it, such as that of a request that still reads it, counts as ever.
    pub(crate) fn reclaimable_without_owners_of(&self, idle: &HashSet<CheckpointId>) -> Reclaimable {
        self.reclaimable(&[], idle)
    }

    fn reclaimable(&self, chain: &[CheckpointId], idle: &HashSet<CheckpointId>) -> Reclaimable {
        let pinned = |node: &Checkpoint| {
            (node.pins + u64::from(chain.contains(&node.id))).saturating_sub(u64::from(idle.contains(&node.id)))
        };
        let direct =
            |node: &Checkpoint| {
                (node.direct_pins + u64::from(chain.first() == Some(&node.id)))
                    .saturating_sub(u64::from(idle.contains(&node.id)))
            };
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
                out.snapshots.extend(node.snapshot);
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
                out.snapshots.extend(node.snapshot);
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
                self.changes += 1;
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
            if let Some(snapshot) = record.snapshot {
                self.owned_snapshots.remove(&snapshot);
            }
            update.reusable.pages.extend_from_slice(&record.pages);
            update.reusable.snapshots.extend(record.snapshot);
            false
        });
        Ok(update)
    }

    /// True when the cache holds zero published, pending, owned, or retiring resources.
    pub fn is_empty(&self) -> bool {
        self.ready_checkpoints == 0
            && self.unready_checkpoints == 0
            && self.owned_pages.is_empty()
            && self.owned_snapshots.is_empty()
            && self.retirement.is_empty()
    }

    /// Pages that checkpoints hold, each once: a joined view shares those of its bricks.
    pub fn distinct_pages(&self) -> usize {
        let pages = self.tail_pages - self.shared_again;
        #[cfg(test)]
        assert_eq!(
            pages,
            self.nodes.values().flat_map(|node| &node.tail_pages).collect::<HashSet<_>>().len(),
            "shared pages drifted from the checkpoints that share them"
        );
        pages
    }

    #[cfg(test)]
    pub(crate) fn held_pages(&self) -> HashSet<PageId> {
        self.nodes.values().flat_map(|node| node.tail_pages.iter().copied()).collect()
    }

    pub(crate) fn changes(&self) -> u64 {
        self.changes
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
                self.pinned_tail_pages,
                self.direct_pinned_checkpoints,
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
                self.nodes
                    .values()
                    .filter(|node| node.pins != 0)
                    .map(|node| node.tail_pages.len())
                    .sum::<usize>(),
                self.nodes.values().filter(|node| node.direct_pins != 0).count(),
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
        debug_assert!(self.pinned_tail_pages <= self.tail_pages);
        CacheStats {
            published_checkpoints: self.ready_checkpoints,
            pending_checkpoints: self.unready_checkpoints,
            cached_pages: self.tail_pages,
            pinned_cached_pages: self.pinned_tail_pages,
            idle_cached_pages: self.tail_pages.saturating_sub(self.pinned_tail_pages),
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
