/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use blake2::digest::consts::U16;
use blake2::{Blake2b, Digest};

use crate::Result;

pub use flare_selene::{HASH_BLOCK_TOKENS, PrefixKey};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConditioningEvent {
    pub position: u64,
    pub identity: [u8; 32],
}

/// Incremental token and conditioning identity for a single model/recipe.
/// Hash blocks contain 64 tokens independently of physical cache page geometry.
///
/// Events belong to token positions in the appended segment. Events at the same
/// position retain caller order. A boundary at N contains positions less than N;
/// appending conditioning at N cannot change that boundary's digest.
#[derive(Clone, Debug)]
pub struct PrefixHistory {
    identity: [u8; 32],
    /// Token count anchored by a mounted KVLink synthetic root (`0` for standard token-0 histories).
    root_tokens: usize,
    boundaries: Vec<PrefixKey>,
    tail: Vec<u32>,
    tail_events: Vec<ConditioningEvent>,
    tokens: Vec<u32>,
    events: Vec<ConditioningEvent>,
}

impl PrefixHistory {
    pub fn new(identity: [u8; 32]) -> Self {
        Self::with_core_parameters(identity, std::iter::empty::<(&str, f32)>())
    }

    pub fn with_core_parameters<'a>(
        identity: [u8; 32],
        parameters: impl IntoIterator<Item = (&'a str, f32)>,
    ) -> Self {
        Self::with_core_parameters_and_salt(identity, parameters, None)
    }

    pub fn with_core_parameters_and_salt<'a>(
        identity: [u8; 32],
        parameters: impl IntoIterator<Item = (&'a str, f32)>,
        cache_salt: Option<&str>,
    ) -> Self {
        let mut hash = Blake2b::<U16>::new();
        hash.update(b"flare-prefix-root-v1\0");
        hash.update(identity);
        for (name, value) in parameters {
            let value = crate::model::contract::canonical_core_parameter(value);
            hash.update((name.len() as u64).to_le_bytes());
            hash.update(name.as_bytes());
            hash.update(value.to_bits().to_le_bytes());
        }
        if let Some(salt) = cache_salt.filter(|s| !s.is_empty()) {
            hash.update(b"flare-prefix-salt-v1\0");
            hash.update((salt.len() as u64).to_le_bytes());
            hash.update(salt.as_bytes());
        }
        Self {
            identity,
            root_tokens: 0,
            boundaries: vec![PrefixKey {
                consumed_tokens: 0,
                digest: hash.finalize().into(),
            }],
            tail: Vec::with_capacity(HASH_BLOCK_TOKENS),
            tail_events: Vec::new(),
            tokens: Vec::new(),
            events: Vec::new(),
        }
    }

    /// Creates a domain-separated `PrefixHistory` anchored at a mounted KVLink synthetic root
    /// checkpoint `root_key` (`root_key.consumed_tokens == root_tokens.len()`, aligned to
    /// `HASH_BLOCK_TOKENS`).
    ///
    /// - `key_at(pos)` returns `None` for all `pos < root_tokens.len()`, preventing any
    ///   cross-match against normal token-0 prefix checkpoints.
    /// - `key_at(root_tokens.len())` returns `Some(root_key)`, matching the mounted `H_bus` root
    ///   checkpoint natively in `PrefixCheckpointCache::lookup_up_to` and `publish_with_retention`.
    /// - Subsequent `append(tail_tokens, tail_events)` chains 64-token hash blocks directly from
    ///   `root_key.digest`, strictly isolating every `H_bus` manifest namespace.
    pub fn with_synthetic_root(
        identity: [u8; 32],
        root_key: PrefixKey,
        root_tokens: &[u32],
    ) -> Result<Self> {
        let root_len = root_tokens.len();
        if root_len == 0
            || root_key.consumed_tokens != root_len as u64
            || !root_len.is_multiple_of(HASH_BLOCK_TOKENS)
        {
            return Err(
                "synthetic prefix root must be nonempty, block-aligned, and match root_key.consumed_tokens"
                    .into(),
            );
        }
        let root_blocks = root_len / HASH_BLOCK_TOKENS;
        let mut boundaries = Vec::with_capacity(root_blocks + 1);
        boundaries.resize(
            root_blocks,
            PrefixKey {
                consumed_tokens: 0,
                digest: [0u8; 16],
            },
        );
        boundaries.push(root_key);
        Ok(Self {
            identity,
            root_tokens: root_len,
            boundaries,
            tail: Vec::with_capacity(HASH_BLOCK_TOKENS),
            tail_events: Vec::new(),
            tokens: root_tokens.to_vec(),
            events: Vec::new(),
        })
    }

    pub fn identity(&self) -> [u8; 32] {
        self.identity
    }

    pub fn token_count(&self) -> u64 {
        self.boundaries.last().unwrap().consumed_tokens + self.tail.len() as u64
    }

    pub fn key_at(&self, consumed_tokens: u64) -> Option<PrefixKey> {
        let end = usize::try_from(consumed_tokens).ok()?;
        if end < self.root_tokens || end > self.tokens.len() {
            return None;
        }
        let index = end / HASH_BLOCK_TOKENS;
        let parent = *self.boundaries.get(index)?;
        if end.is_multiple_of(HASH_BLOCK_TOKENS) {
            return Some(parent);
        }
        let start = index * HASH_BLOCK_TOKENS;
        let mut hash = Blake2b::<U16>::new();
        hash.update(b"flare-prefix-tail-v1\0");
        hash.update(self.identity);
        hash.update(parent.digest);
        hash.update(consumed_tokens.to_le_bytes());
        for token in &self.tokens[start..end] {
            hash.update(token.to_le_bytes());
        }
        let first = self.events.partition_point(|e| e.position < start as u64);
        let last = self
            .events
            .partition_point(|e| e.position < consumed_tokens);
        hash.update(((last - first) as u64).to_le_bytes());
        for event in &self.events[first..last] {
            hash.update(event.position.to_le_bytes());
            hash.update(event.identity);
        }
        Some(PrefixKey {
            consumed_tokens,
            digest: hash.finalize().into(),
        })
    }

    pub fn aligned_boundaries(&self) -> &[PrefixKey] {
        let start = self.root_tokens / HASH_BLOCK_TOKENS + 1;
        self.boundaries.get(start..).unwrap_or(&[])
    }

    /// Digest of the aligned boundary at or below `consumed_tokens`, which keys
    /// every endpoint inside that hash block in host-store buckets.
    pub fn bucket_at(&self, consumed_tokens: u64) -> Option<[u8; 16]> {
        let aligned = consumed_tokens - consumed_tokens % HASH_BLOCK_TOKENS as u64;
        self.key_at(aligned).map(|key| key.digest)
    }

    pub fn append(&mut self, tokens: &[u32], events: &[ConditioningEvent]) -> Result<()> {
        let start = self.token_count();
        let end = start
            .checked_add(tokens.len() as u64)
            .ok_or("token length overflow")?;
        let mut last_position = start;
        for event in events {
            if event.position < last_position || event.position >= end {
                return Err(
                    "conditioning events must be ordered within the appended token segment".into(),
                );
            }
            last_position = event.position;
        }
        self.tokens.extend_from_slice(tokens);
        self.events.extend_from_slice(events);
        let mut event_index = 0;
        for (index, token) in tokens.iter().enumerate() {
            let position = start + index as u64;
            while event_index < events.len() && events[event_index].position == position {
                self.tail_events.push(events[event_index]);
                event_index += 1;
            }
            self.tail.push(*token);
            if self.tail.len() == HASH_BLOCK_TOKENS {
                let parent = *self.boundaries.last().unwrap();
                let consumed_tokens = parent.consumed_tokens + HASH_BLOCK_TOKENS as u64;
                let mut hash = Blake2b::<U16>::new();
                hash.update(b"flare-prefix-block-v1\0");
                hash.update(self.identity);
                hash.update(parent.digest);
                hash.update(consumed_tokens.to_le_bytes());
                for token in &self.tail {
                    hash.update(token.to_le_bytes());
                }
                hash.update((self.tail_events.len() as u64).to_le_bytes());
                for event in &self.tail_events {
                    hash.update(event.position.to_le_bytes());
                    hash.update(event.identity);
                }
                self.boundaries.push(PrefixKey {
                    consumed_tokens,
                    digest: hash.finalize().into(),
                });
                self.tail.clear();
                self.tail_events.clear();
            }
        }
        Ok(())
    }
}

impl flare_selene::History for PrefixHistory {
    fn token_count(&self) -> u64 {
        PrefixHistory::token_count(self)
    }

    fn key_at(&self, consumed_tokens: u64) -> Option<PrefixKey> {
        PrefixHistory::key_at(self, consumed_tokens)
    }

    fn aligned_boundaries(&self) -> &[PrefixKey] {
        PrefixHistory::aligned_boundaries(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_history_cache_salt_isolates_root_and_blocks() {
        let identity = [7u8; 32];
        let tokens: Vec<u32> = (1..=(HASH_BLOCK_TOKENS as u32 * 2)).collect();

        let mut unsalted = PrefixHistory::with_core_parameters(identity, []);
        unsalted.append(&tokens, &[]).unwrap();

        let mut none_salt = PrefixHistory::with_core_parameters_and_salt(identity, [], None);
        none_salt.append(&tokens, &[]).unwrap();

        let mut empty_salt = PrefixHistory::with_core_parameters_and_salt(identity, [], Some(""));
        empty_salt.append(&tokens, &[]).unwrap();

        let mut salt_a1 = PrefixHistory::with_core_parameters_and_salt(identity, [], Some("cold-1"));
        salt_a1.append(&tokens, &[]).unwrap();

        let mut salt_a2 = PrefixHistory::with_core_parameters_and_salt(identity, [], Some("cold-1"));
        salt_a2.append(&tokens, &[]).unwrap();

        let mut salt_b = PrefixHistory::with_core_parameters_and_salt(identity, [], Some("cold-2"));
        salt_b.append(&tokens, &[]).unwrap();

        assert_eq!(unsalted.aligned_boundaries(), none_salt.aligned_boundaries());
        assert_eq!(unsalted.aligned_boundaries(), empty_salt.aligned_boundaries());
        assert_eq!(salt_a1.aligned_boundaries(), salt_a2.aligned_boundaries());
        assert_ne!(unsalted.aligned_boundaries()[0], salt_a1.aligned_boundaries()[0]);
        assert_ne!(salt_a1.aligned_boundaries()[0], salt_b.aligned_boundaries()[0]);
        assert_ne!(
            salt_a1.key_at(HASH_BLOCK_TOKENS as u64),
            salt_b.key_at(HASH_BLOCK_TOKENS as u64)
        );
        assert_ne!(
            unsalted.key_at(HASH_BLOCK_TOKENS as u64),
            salt_a1.key_at(HASH_BLOCK_TOKENS as u64)
        );
    }
}
