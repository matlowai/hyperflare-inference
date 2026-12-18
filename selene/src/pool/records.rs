/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::{Checksums, RankRecords, wire};
use crate::{
    CacheGeometry, Layout, PrefixKey, Result,
    geometry::invalid,
    record::{self, Header},
};
use std::{
    collections::{HashMap, VecDeque},
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
    sync::{Arc, Mutex},
};

const MAX_CACHED_RECORDS: usize = 32;

struct CachedRecord {
    file: std::fs::File,
    header: Header,
    file_len: u64,
    #[cfg(unix)]
    file_id: (u64, u64),
}

/// Filled after cache allocation and scanning, before the peer can serve a pool command.
#[derive(Clone, Default)]
pub struct DeferredRecords(Arc<Mutex<Option<Records>>>);

struct Records {
    directory: PathBuf,
    identity: [u8; 32],
    fingerprint: [u8; 16],
    geometry: Vec<CacheGeometry>,
    layout: Layout,
    _lock: record::DirectoryLock,
    cache: HashMap<PrefixKey, CachedRecord>,
    cache_order: VecDeque<PrefixKey>,
    #[cfg(test)]
    metadata_reads: usize,
}

impl DeferredRecords {
    pub fn bind(
        &self,
        directory: PathBuf,
        identity: [u8; 32],
        fingerprint: [u8; 16],
        geometry: Vec<CacheGeometry>,
        lock: record::DirectoryLock,
    ) -> Result<()> {
        *self.0.lock().unwrap() = Some(Records {
            directory,
            identity,
            fingerprint,
            layout: Layout::new(&geometry)?,
            geometry,
            _lock: lock,
            cache: HashMap::new(),
            cache_order: VecDeque::new(),
            #[cfg(test)]
            metadata_reads: 0,
        });
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn metadata_reads(&self) -> usize {
        self.0
            .lock()
            .unwrap()
            .as_ref()
            .map_or(0, |r| r.metadata_reads)
    }
}

impl Records {
    fn clear_cache(&mut self) {
        self.cache.clear();
        self.cache_order.clear();
    }

    fn open_cached(&mut self, key: PrefixKey) -> Result<&mut CachedRecord> {
        let path = self.directory.join(record::file_name(&key));
        let meta = std::fs::metadata(&path)
            .map_err(|e| record::io_failure("stat a rank record", e))?;
        let file_len = meta.len();
        #[cfg(unix)]
        let file_id = {
            use std::os::unix::fs::MetadataExt;
            (meta.dev(), meta.ino())
        };
        let hit = self.cache.get(&key).is_some_and(|cached| {
            #[cfg(unix)]
            let same_id = cached.file_id == file_id;
            #[cfg(not(unix))]
            let same_id = true;
            same_id && cached.file_len == file_len
        });
        if !hit {
            let mut file = std::fs::File::open(&path)
                .map_err(|e| record::io_failure("open a rank record", e))?;
            let open_meta = file
                .metadata()
                .map_err(|e| record::io_failure("stat a rank record", e))?;
            let open_len = open_meta.len();
            #[cfg(unix)]
            let open_id = {
                use std::os::unix::fs::MetadataExt;
                (open_meta.dev(), open_meta.ino())
            };
            let metadata = Header::read_metadata(&mut file)
                .map_err(|e| record::io_failure("read a rank record header", e))?;
            #[cfg(test)]
            {
                self.metadata_reads += 1;
            }
            let header = Header::decode(&metadata)?;
            if header.key != key
                || header.identity != self.identity
                || header.fingerprint != self.fingerprint
                || !header.matches(&self.geometry)
            {
                return Err(invalid(
                    "a pool rank record has a different identity or layout",
                ));
            }
            if self.cache.remove(&key).is_some() {
                self.cache_order.retain(|k| *k != key);
            }
            while self.cache.len() >= MAX_CACHED_RECORDS {
                if let Some(oldest) = self.cache_order.pop_front() {
                    self.cache.remove(&oldest);
                } else {
                    break;
                }
            }
            self.cache.insert(
                key,
                CachedRecord {
                    file,
                    header,
                    file_len: open_len,
                    #[cfg(unix)]
                    file_id: open_id,
                },
            );
            self.cache_order.push_back(key);
        }
        Ok(self.cache.get_mut(&key).expect("cached"))
    }

    fn packed_offer(
        &mut self,
        key: PrefixKey,
        first: u32,
        pages: u32,
        row: bool,
    ) -> Result<(bool, wire::PackedOffer)> {
        let page_bytes = self.layout.page_record_bytes;
        let row_bytes = self.layout.row_record_bytes;
        let cached = self.open_cached(key)?;
        let file = &mut cached.file;
        let header = &cached.header;
        let file_len = cached.file_len;
        if let Some(layout) = &header.packed {
            let first_idx = first as usize;
            let count = pages as usize;
            let end = first_idx
                .checked_add(count)
                .ok_or_else(|| invalid("packed rank record slice overflow"))?;
            if end > layout.page_count()
                || (row && (layout.row_bytes() == 0 || end != layout.page_count()))
            {
                return Err(invalid(
                    "a packed pool rank record slice exceeds its record",
                ));
            }
            let required_rel = if row {
                layout.physical_bytes()
            } else {
                layout.page_offset(end)
            };
            let required_end = header
                .page_segment
                .checked_add(required_rel)
                .ok_or_else(|| invalid("packed rank record end overflow"))?;
            if file_len < required_end {
                return Err(invalid("a packed pool rank record is truncated on disk"));
            }
            let units = layout
                .units(first_idx, count, row)
                .ok_or_else(|| invalid("packed rank record units out of bounds"))?
                .to_vec();
            let offer_first = layout
                .offer()
                .first_page
                .checked_add(u64::from(first))
                .ok_or_else(|| invalid("packed rank record first page overflow"))?;
            return Ok((
                true,
                wire::PackedOffer {
                    first_page: offer_first,
                    units,
                },
            ));
        }
        let end = first
            .checked_add(pages)
            .ok_or_else(|| invalid("rank record slice overflow"))?;
        if end > header.tail_pages || (row && end != header.tail_pages) {
            return Err(invalid("a pool rank record slice exceeds its record"));
        }
        let required_end = if row {
            header.length_with_row()
        } else {
            header
                .page_segment
                .checked_add(u64::from(end) * page_bytes)
                .ok_or_else(|| invalid("rank record end overflow"))?
        };
        if file_len < required_end {
            return Err(invalid("a pool rank record is truncated on disk"));
        }
        let mut stored = vec![0u8; pages as usize * 8];
        if pages > 0 {
            file.seek(SeekFrom::Start(
                header.checksum_segment() + u64::from(first) * 8,
            ))
            .and_then(|_| file.read_exact(&mut stored))
            .map_err(|e| record::io_failure("read rank record checksums", e))?;
        }
        let record_first = header
            .parent
            .map_or(0, |p| p.consumed_tokens / header.page_tokens);
        let offer_first = record_first
            .checked_add(u64::from(first))
            .ok_or_else(|| invalid("rank record first page overflow"))?;
        let page_checksums: Vec<u64> = stored
            .chunks_exact(8)
            .map(|chunk| u64::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        Ok((
            false,
            crate::shared::packed::literal_offer(
                offer_first,
                page_bytes,
                row_bytes,
                &page_checksums,
                row.then_some(header.row_checksum),
            ),
        ))
    }

    fn read_packed(
        &mut self,
        key: PrefixKey,
        first: u32,
        pages: u32,
        row: bool,
        dst: &mut [u8],
    ) -> Result<usize> {
        let is_raw = {
            let cached = self.open_cached(key)?;
            if cached.header.packed.is_none() {
                let end = first
                    .checked_add(pages)
                    .ok_or_else(|| invalid("rank record slice overflow"))?;
                if end > cached.header.tail_pages || (row && end != cached.header.tail_pages) {
                    return Err(invalid(
                        "a packed pool rank record slice exceeds its record",
                    ));
                }
                true
            } else {
                false
            }
        };
        if is_raw {
            self.read(key, first, pages, row, dst)?;
            return Ok(dst.len());
        }
        let cached = self.cache.get_mut(&key).expect("cached");
        let file = &mut cached.file;
        let header = &cached.header;
        let layout = header.packed.as_ref().expect("packed");
        let first_idx = first as usize;
        let count = pages as usize;
        let end = first_idx
            .checked_add(count)
            .ok_or_else(|| invalid("packed rank record slice overflow"))?;
        if end > layout.page_count()
            || (row && (layout.row_bytes() == 0 || end != layout.page_count()))
        {
            return Err(invalid(
                "a packed pool rank record slice exceeds its record",
            ));
        }
        let start_rel = if count == 0 && row {
            layout.page_offset(layout.page_count())
        } else {
            layout.page_offset(first_idx)
        };
        let end_rel = if row {
            layout.physical_bytes()
        } else {
            layout.page_offset(end)
        };
        let len = end_rel
            .checked_sub(start_rel)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| invalid("packed rank record range is inverted"))?;
        if dst.len() != len {
            return Err(invalid(
                "a packed pool rank record slice disagrees with its destination",
            ));
        }
        if len > 0 {
            let at = header
                .page_segment
                .checked_add(start_rel)
                .ok_or_else(|| invalid("packed rank record offset overflow"))?;
            file.seek(SeekFrom::Start(at))
                .and_then(|_| file.read_exact(dst))
                .map_err(|e| record::io_failure("read packed rank record bytes", e))?;
        }
        Ok(len)
    }

    fn fill_packed(
        &mut self,
        key: PrefixKey,
        first: u32,
        pages: u32,
        row: bool,
        dst: &mut [u8],
    ) -> Result<usize> {
        let mut chain = Vec::new();
        let mut cursor = key;
        loop {
            let header = self.open_cached(cursor)?.header.clone();
            let parent = header.parent;
            let record_first = parent.map_or(0, |p| p.consumed_tokens / header.page_tokens);
            chain.push(header);
            if (pages == 0 && row) || u64::from(first) >= record_first {
                break;
            }
            let Some(parent) = parent else { break };
            if parent.consumed_tokens >= cursor.consumed_tokens {
                return Err(invalid("a pool rank record chain does not decrease"));
            }
            cursor = parent;
        }
        chain.reverse();
        let end = u64::from(first) + u64::from(pages);
        let endpoint = chain
            .last()
            .ok_or_else(|| invalid("empty pool rank record chain"))?;
        let chain_total = endpoint
            .parent
            .map_or(0, |p| p.consumed_tokens / endpoint.page_tokens)
            .checked_add(u64::from(endpoint.tail_pages))
            .ok_or_else(|| invalid("pool rank record chain page overflow"))?;
        if end > chain_total || (row && end != chain_total) {
            return Err(invalid("a packed pool rank spill exceeds its record"));
        }
        let start_base = chain
            .first()
            .map_or(0, |h| h.parent.map_or(0, |p| p.consumed_tokens / h.page_tokens));
        let (mut base, mut offset) = (start_base, 0usize);
        for header in &chain {
            let from = u64::from(first).max(base);
            let to = end.min(base + u64::from(header.tail_pages));
            let count = to.saturating_sub(from) as u32;
            let with_row = row && header.key == key;
            if count > 0 || with_row {
                let local_first = if count > 0 {
                    (from - base) as u32
                } else {
                    header.tail_pages
                };
                let bytes = match &header.packed {
                    Some(layout) => {
                        let lf = local_first as usize;
                        let lc = count as usize;
                        let lend = lf
                            .checked_add(lc)
                            .ok_or_else(|| invalid("packed chain slice overflow"))?;
                        if lend > layout.page_count()
                            || (with_row && (layout.row_bytes() == 0 || lend != layout.page_count()))
                        {
                            return Err(invalid("a packed pool rank spill exceeds its record"));
                        }
                        let start_rel = if lc == 0 && with_row {
                            layout.page_offset(layout.page_count())
                        } else {
                            layout.page_offset(lf)
                        };
                        let end_rel = if with_row {
                            layout.physical_bytes()
                        } else {
                            layout.page_offset(lend)
                        };
                        end_rel
                            .checked_sub(start_rel)
                            .and_then(|n| usize::try_from(n).ok())
                            .ok_or_else(|| invalid("packed chain range is inverted"))?
                    }
                    None => {
                        count as usize * self.layout.page_record_bytes as usize
                            + if with_row {
                                self.layout.row_record_bytes as usize
                            } else {
                                0
                            }
                    }
                };
                let chunk = dst
                    .get_mut(offset..offset + bytes)
                    .ok_or_else(|| invalid("a packed pool rank spill destination is too small"))?;
                let written = self.read_packed(header.key, local_first, count, with_row, chunk)?;
                offset += written;
            }
            base += u64::from(header.tail_pages);
        }
        if end > base || offset != dst.len() {
            return Err(invalid(
                "a packed pool rank spill exceeds its chain or destination",
            ));
        }
        Ok(offset)
    }

    fn read(
        &mut self,
        key: PrefixKey,
        first: u32,
        pages: u32,
        row: bool,
        dst: &mut [u8],
    ) -> Result<Checksums> {
        let page_bytes = self.layout.page_record_bytes;
        let row_bytes = self.layout.row_record_bytes;
        let cached = self.open_cached(key)?;
        let file = &mut cached.file;
        let header = &cached.header;
        if header.packed.is_some() {
            return Err(invalid("cannot raw-read a v4 packed pool rank record"));
        }
        let page_bytes = page_bytes as usize;
        let length = pages as usize * page_bytes
            + if row {
                row_bytes as usize
            } else {
                0
            };
        if first
            .checked_add(pages)
            .is_none_or(|end| end > header.tail_pages)
            || dst.len() != length
        {
            return Err(invalid(
                "a pool rank record slice exceeds its record or destination",
            ));
        }
        let mut stored = vec![0; pages as usize * 8];
        file.seek(SeekFrom::Start(
            header.checksum_segment() + u64::from(first) * 8,
        ))
        .and_then(|_| file.read_exact(&mut stored))
        .map_err(|e| record::io_failure("read rank record checksums", e))?;
        let sums = Checksums {
            pages: stored
                .chunks_exact(8)
                .map(|sum| u64::from_le_bytes(sum.try_into().unwrap()))
                .collect(),
            row: row.then_some(header.row_checksum),
        };
        let page_length = pages as usize * page_bytes;
        file.seek(SeekFrom::Start(
            header.page_segment + u64::from(first) * page_bytes as u64,
        ))
        .and_then(|_| file.read_exact(&mut dst[..page_length]))
        .map_err(|e| record::io_failure("read rank record pages", e))?;
        if row {
            file.seek(SeekFrom::Start(header.row_segment))
                .and_then(|_| file.read_exact(&mut dst[page_length..]))
                .map_err(|e| record::io_failure("read a rank record row", e))?;
        }
        Ok(sums)
    }

    fn fill(
        &mut self,
        key: PrefixKey,
        first: u32,
        pages: u32,
        row: bool,
        dst: &mut [u8],
    ) -> Result<Checksums> {
        let mut chain = Vec::new();
        let mut cursor = key;
        loop {
            let header = self.open_cached(cursor)?.header.clone();
            let parent = header.parent;
            chain.push(header);
            let Some(parent) = parent else { break };
            if parent.consumed_tokens >= cursor.consumed_tokens {
                return Err(invalid("a pool rank record chain does not decrease"));
            }
            cursor = parent;
        }
        chain.reverse();
        let end = u64::from(first) + u64::from(pages);
        let (mut base, mut offset) = (0u64, 0usize);
        let mut sums = Checksums {
            pages: Vec::new(),
            row: None,
        };
        for header in &chain {
            let from = u64::from(first).max(base);
            let to = end.min(base + u64::from(header.tail_pages));
            let count = to.saturating_sub(from) as u32;
            let with_row = row && header.key == key;
            if count > 0 || with_row {
                let local_first = if count > 0 {
                    (from - base) as u32
                } else {
                    header.tail_pages
                };
                let bytes = count as usize * self.layout.page_record_bytes as usize
                    + if with_row {
                        self.layout.row_record_bytes as usize
                    } else {
                        0
                    };
                let chunk = dst
                    .get_mut(offset..offset + bytes)
                    .ok_or_else(|| invalid("a pool rank spill destination is too small"))?;
                let read = self.read(header.key, local_first, count, with_row, chunk)?;
                sums.pages.extend(read.pages);
                if with_row {
                    sums.row = read.row;
                }
                offset += bytes;
            }
            base += u64::from(header.tail_pages);
        }
        if end > base || offset != dst.len() {
            return Err(invalid(
                "a pool rank spill exceeds its chain or destination",
            ));
        }
        Ok(sums)
    }
}

impl RankRecords for DeferredRecords {
    fn read(
        &mut self,
        key: PrefixKey,
        first: u32,
        pages: u32,
        row: bool,
        dst: &mut [u8],
    ) -> Result<Checksums> {
        // Rank zero holds every shard until the agent's read drains.
        self.0
            .lock()
            .unwrap()
            .as_mut()
            .ok_or_else(|| invalid("pool rank records are not initialized"))?
            .read(key, first, pages, row, dst)
    }

    fn fill(
        &mut self,
        key: PrefixKey,
        first: u32,
        pages: u32,
        row: bool,
        dst: &mut [u8],
    ) -> Result<Checksums> {
        self.0
            .lock()
            .unwrap()
            .as_mut()
            .ok_or_else(|| invalid("pool rank records are not initialized"))?
            .fill(key, first, pages, row, dst)
    }

    fn packed_offer(
        &mut self,
        key: PrefixKey,
        first: u32,
        pages: u32,
        row: bool,
    ) -> Result<(bool, Option<wire::PackedOffer>)> {
        let (is_v4, offer) = self
            .0
            .lock()
            .unwrap()
            .as_mut()
            .ok_or_else(|| invalid("pool rank records are not initialized"))?
            .packed_offer(key, first, pages, row)?;
        Ok((is_v4, Some(offer)))
    }

    fn read_packed(
        &mut self,
        key: PrefixKey,
        first: u32,
        pages: u32,
        row: bool,
        dst: &mut [u8],
    ) -> Result<usize> {
        self.0
            .lock()
            .unwrap()
            .as_mut()
            .ok_or_else(|| invalid("pool rank records are not initialized"))?
            .read_packed(key, first, pages, row, dst)
    }

    fn fill_packed(
        &mut self,
        key: PrefixKey,
        first: u32,
        pages: u32,
        row: bool,
        dst: &mut [u8],
    ) -> Result<usize> {
        self.0
            .lock()
            .unwrap()
            .as_mut()
            .ok_or_else(|| invalid("pool rank records are not initialized"))?
            .fill_packed(key, first, pages, row, dst)
    }

    fn clear_cache(&mut self) {
        if let Some(records) = self.0.lock().unwrap().as_mut() {
            records.clear_cache();
        }
    }
}

#[cfg(test)]
mod tests;
