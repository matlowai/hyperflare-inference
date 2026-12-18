/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use crate::record::HEADER_BYTES;
use crate::{pool::RankRecords, testing::geometry};
use std::{path::Path, time::SystemTime};

fn key(tokens: u64) -> PrefixKey {
    PrefixKey {
        consumed_tokens: tokens,
        digest: [tokens as u8; 16],
    }
}

fn write(
    directory: &Path,
    geometry: &[CacheGeometry],
    tokens: u64,
    parent: Option<PrefixKey>,
    values: &[u8],
) -> Header {
    let mut header = Header::new(
        geometry,
        [1; 32],
        [2; 16],
        key(tokens),
        parent,
        [0; 16],
        values.len() as u32,
        SystemTime::now(),
    )
    .unwrap();
    header.row_checksum = record::checksum(&vec![tokens as u8; 4096]);
    let mut bytes = vec![0; header.length_with_row() as usize];
    bytes[..HEADER_BYTES].copy_from_slice(&header.encode().unwrap());
    for (page, &value) in values.iter().enumerate() {
        let at = header.page_segment as usize + page * 4096;
        bytes[at..at + 4096].fill(value);
        let sum = record::checksum(&bytes[at..at + 4096]);
        let at = header.checksum_segment() as usize + page * 8;
        bytes[at..at + 8].copy_from_slice(&sum.to_le_bytes());
    }
    bytes[header.row_segment as usize..].fill(tokens as u8);
    std::fs::write(directory.join(record::file_name(&header.key)), bytes).unwrap();
    header
}

#[test]
fn rank_records_read_slices_rows_and_chain_spills_with_persisted_sums() {
    let directory =
        std::env::temp_dir().join(format!("selene-pool-records-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let geometry = vec![geometry(64, &[("kv", 4096)], 4096)];
    let root = write(&directory, &geometry, 128, None, &[11, 22]);
    let tail = write(&directory, &geometry, 256, Some(root.key), &[33, 44]);
    let lock = crate::testing::directory_lock(&directory).unwrap();
    let mut records = DeferredRecords(Arc::new(Mutex::new(Some(Records {
        directory: directory.clone(),
        identity: [1; 32],
        fingerprint: [2; 16],
        layout: Layout::new(&geometry).unwrap(),
        geometry,

        _lock: lock,
        cache: HashMap::new(),
        cache_order: VecDeque::new(),
        metadata_reads: 0,
    }))));
    let mut storage = vec![0; 4 * 4096];
    let offset = storage.as_ptr().align_offset(4096);
    let dst = &mut storage[offset..offset + 3 * 4096];
    let sums = records
        .read(root.key, 1, 1, true, &mut dst[..8192])
        .unwrap();
    assert_eq!(&dst[..4096], vec![22; 4096]);
    assert_eq!(&dst[4096..8192], vec![128; 4096]);
    assert_eq!(sums.pages, vec![record::checksum(&vec![22; 4096])]);
    assert_eq!(sums.row, Some(root.row_checksum));
    let sums = records.fill(tail.key, 1, 2, true, dst).unwrap();
    assert_eq!(&dst[..4096], vec![22; 4096]);
    assert_eq!(&dst[4096..8192], vec![33; 4096]);
    assert_eq!(&dst[8192..], vec![0; 4096]);
    assert_eq!(sums.pages.len(), 2);
    assert_eq!(sums.row, Some(tail.row_checksum));
    assert!(
        records
            .read(root.key, 2, 1, false, &mut dst[..4096])
            .is_err()
    );
    assert!(
        records
            .read(root.key, 0, 1, false, &mut dst[..12])
            .is_err()
    );
    // A damaged slice still serves the persisted checksum for the manager to verify.
    let path = directory.join(record::file_name(&root.key));
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[root.page_segment as usize] ^= 1;
    std::fs::write(path, bytes).unwrap();
    let sums = records
        .read(root.key, 0, 1, false, &mut dst[..4096])
        .unwrap();
    assert_eq!(sums.pages, vec![record::checksum(&vec![11; 4096])]);
    assert_ne!(sums.pages[0], record::checksum(&dst[..4096]));
    drop(records);
    std::fs::remove_dir_all(directory).unwrap();
}


fn write_packed(
    directory: &Path,
    geometry: &[CacheGeometry],
    tokens: u64,
    parent: Option<PrefixKey>,
    pages: &[&[u8]],
    row: Option<&[u8]>,
) -> Header {
    use crate::shared::wire::{
        PackedOffer, PackedUnit,
        packed_unit::{Kind, Representation},
    };
    let first_page = parent.map_or(0, |p| p.consumed_tokens / 64);
    let mut units = Vec::new();
    let mut payload = Vec::new();
    for (i, bytes) in pages.iter().enumerate() {
        units.push(PackedUnit {
            kind: Kind::Page as i32,
            logical_index: first_page + i as u64,
            stored_rank: 0,
            representation: Representation::Packet as i32,
            profile: vec![0xA5; 32],
            original_length: 4096,
            stored_length: bytes.len() as u64,
            replicas: Vec::new(),
            stored_crc: crate::shared::packed::crc32(bytes),
            original_crc: 11 + i as u32,
            raw_xxh3: 0,
        });
        payload.extend_from_slice(bytes);
    }
    if let Some(row_bytes) = row {
        units.push(PackedUnit {
            kind: Kind::Row as i32,
            logical_index: 0,
            stored_rank: 0,
            representation: Representation::Packet as i32,
            profile: vec![0xA5; 32],
            original_length: 4096,
            stored_length: row_bytes.len() as u64,
            replicas: Vec::new(),
            stored_crc: crate::shared::packed::crc32(row_bytes),
            original_crc: 99,
            raw_xxh3: 0,
        });
        payload.extend_from_slice(row_bytes);
    }
    let header = Header::new(
        geometry,
        [1; 32],
        [2; 16],
        key(tokens),
        parent,
        [0; 16],
        pages.len() as u32,
        SystemTime::now(),
    )
    .unwrap()
    .with_packed(PackedOffer { first_page, units })
    .unwrap();
    let mut bytes = header.packed_metadata().unwrap();
    bytes.extend_from_slice(&payload);
    std::fs::write(directory.join(record::file_name(&header.key)), bytes).unwrap();
    header
}

#[test]
fn rank_records_v4_packed_offers_slicing_chain_fills_and_truncation() {
    let directory = std::env::temp_dir().join(format!(
        "selene-pool-records-v4-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let geometry = vec![geometry(64, &[("kv", 4096)], 4096)];

    let raw_root = write(&directory, &geometry, 128, None, &[11, 22]);
    let v4_child = write_packed(
        &directory,
        &geometry,
        256,
        Some(raw_root.key),
        &[b"page2-compressed", b"p3-cmp"],
        Some(b"row-compressed!"),
    );
    let lock = crate::testing::directory_lock(&directory).unwrap();
    let mut records = DeferredRecords(Arc::new(Mutex::new(Some(Records {
        directory: directory.clone(),
        identity: [1; 32],
        fingerprint: [2; 16],
        layout: Layout::new(&geometry).unwrap(),
        geometry,
        _lock: lock,
        cache: HashMap::new(),
        cache_order: VecDeque::new(),
        metadata_reads: 0,
    }))));

    // Raw v3 file synthesizes Literal offer with persisted checksums.
    let (is_v4, raw_offer) = records.packed_offer(raw_root.key, 1, 1, false).unwrap();
    let raw_offer = raw_offer.unwrap();
    assert!(!is_v4);
    assert_eq!(raw_offer.first_page, 1);
    assert_eq!(raw_offer.units.len(), 1);
    assert_eq!(
        raw_offer.units[0].raw_xxh3,
        record::checksum(&vec![22; 4096])
    );

    // v4 file returns exact packed offer and slices cleanly.
    let (is_v4, v4_offer) = records.packed_offer(v4_child.key, 0, 2, true).unwrap();
    let v4_offer = v4_offer.unwrap();
    assert!(is_v4);
    assert_eq!(v4_offer.first_page, 2);
    assert_eq!(v4_offer.units.len(), 3);

    let mut slice = vec![0u8; b"p3-cmp".len() + b"row-compressed!".len()];
    let n = records
        .read_packed(v4_child.key, 1, 1, true, &mut slice)
        .unwrap();
    assert_eq!(n, slice.len());
    assert_eq!(&slice, b"p3-cmprow-compressed!");

    let mut row_only = vec![0u8; b"row-compressed!".len()];
    let n = records
        .read_packed(v4_child.key, 2, 0, true, &mut row_only)
        .unwrap();
    assert_eq!(n, row_only.len());
    assert_eq!(&row_only, b"row-compressed!");

    // Raw read refuses v4 files.
    let mut raw_buf = vec![0u8; 4096];
    assert!(records.read(v4_child.key, 0, 1, false, &mut raw_buf).is_err());

    // Chain fill_packed spans raw v3 parent page 1 + v4 child pages 2..4 + row.
    let expected_len = 4096 + b"page2-compressed".len() + b"p3-cmp".len() + b"row-compressed!".len();
    let mut chain_buf = vec![0u8; expected_len];
    let n = records
        .fill_packed(v4_child.key, 1, 3, true, &mut chain_buf)
        .unwrap();
    assert_eq!(n, expected_len);
    assert_eq!(&chain_buf[..4096], vec![22; 4096]);
    assert_eq!(&chain_buf[4096..], b"page2-compressedp3-cmprow-compressed!");

    // Nonterminal row == true fails closed across raw v3 and v4 packed_offer, read_packed, and fill_packed.
    assert!(records.packed_offer(raw_root.key, 0, 1, true).is_err());
    let mut raw_nonterm = vec![0u8; 4096 + 4096];
    assert!(records.read_packed(raw_root.key, 0, 1, true, &mut raw_nonterm).is_err());
    assert!(records.packed_offer(v4_child.key, 0, 1, true).is_err());
    let mut nonterm = vec![0u8; b"page2-compressed".len() + b"row-compressed!".len()];
    assert!(records.read_packed(v4_child.key, 0, 1, true, &mut nonterm).is_err());
    let mut nonterm_chain = vec![0u8; 4096 + b"page2-compressed".len() + b"row-compressed!".len()];
    assert!(
        records
            .fill_packed(v4_child.key, 1, 2, true, &mut nonterm_chain)
            .is_err()
    );
    let mut nonterm_row_only = vec![0u8; b"row-compressed!".len()];
    assert!(
        records
            .fill_packed(v4_child.key, 3, 0, true, &mut nonterm_row_only)
            .is_err()
    );

    // Wrong buffer size fails closed.
    let mut short = vec![0u8; 4];
    assert!(records.read_packed(v4_child.key, 0, 1, false, &mut short).is_err());

    // Evicting an unneeded root ancestor file still allows suffix-only and row-only fill_packed.
    let root_path = directory.join(record::file_name(&raw_root.key));
    std::fs::remove_file(&root_path).unwrap();
    let suffix_expected = b"page2-compressedp3-cmprow-compressed!";
    let mut suffix_buf = vec![0u8; suffix_expected.len()];
    assert_eq!(
        records
            .fill_packed(v4_child.key, 2, 2, true, &mut suffix_buf)
            .unwrap(),
        suffix_expected.len()
    );
    assert_eq!(&suffix_buf, suffix_expected);
    let mut row_only_fill = vec![0u8; b"row-compressed!".len()];
    assert_eq!(
        records
            .fill_packed(v4_child.key, 4, 0, true, &mut row_only_fill)
            .unwrap(),
        b"row-compressed!".len()
    );
    assert_eq!(&row_only_fill, b"row-compressed!");

    // Truncating v4 row on disk rejects row=true while still allowing page-only offers.
    let child_path = directory.join(record::file_name(&v4_child.key));
    std::fs::OpenOptions::new()
        .write(true)
        .open(&child_path)
        .unwrap()
        .set_len(v4_child.row_segment)
        .unwrap();
    assert!(records.packed_offer(v4_child.key, 0, 2, true).is_err());
    let (is_v4, pages_only) = records.packed_offer(v4_child.key, 0, 2, false).unwrap();
    let pages_only = pages_only.unwrap();
    assert!(is_v4);
    assert_eq!(pages_only.units.len(), 2);

    drop(records);
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn rank_records_caches_v4_metadata_across_windows_and_invalidates_on_change() {
    let directory = std::env::temp_dir().join(format!(
        "selene-rank-records-cache-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();

    let geometry = vec![geometry(64, &[("kv", 4096)], 4096)];
    let k = key(192);
    let p0 = b"page0-cached-pkt";
    let p1 = b"page1-cached-pkt";
    let p2 = b"page2-cached-pkt";
    let row = b"row-cached-pkt";
    let h = write_packed(
        &directory,
        &geometry,
        192,
        None,
        &[p0.as_slice(), p1.as_slice(), p2.as_slice()],
        Some(row.as_slice()),
    );
    let mut records = DeferredRecords::default();
    records
        .bind(
            directory.clone(),
            [1; 32],
            [2; 16],
            geometry,
            crate::testing::directory_lock(&directory).unwrap(),
        )
        .unwrap();

    // Offer query populates the cache with one metadata read.
    let (is_v4, offer) = records.packed_offer(k, 0, 3, true).unwrap();
    assert!(is_v4 && offer.is_some());
    assert_eq!(records.metadata_reads(), 1);

    // Four separate window reads (pages 0, 1, 2, then row-only) must reuse the cached v4 header.
    for (first, pages, want_row, expected) in [
        (0u32, 1u32, false, p0.as_slice()),
        (1, 1, false, p1.as_slice()),
        (2, 1, false, p2.as_slice()),
        (3, 0, true, row.as_slice()),
    ] {
        let mut buf = vec![0u8; expected.len()];
        let n = records.read_packed(k, first, pages, want_row, &mut buf).unwrap();
        assert_eq!(n, expected.len());
        assert_eq!(buf.as_slice(), expected);
    }
    assert_eq!(
        records.metadata_reads(),
        1,
        "v4 metadata must be read once across repeated windows on the same record"
    );

    // Chain fill_packed across two windows also hits the same cached header.
    let mut chain0 = vec![0u8; p0.len() + p1.len()];
    assert_eq!(
        records.fill_packed(k, 0, 2, false, &mut chain0).unwrap(),
        chain0.len()
    );
    let mut chain1 = vec![0u8; p2.len() + row.len()];
    assert_eq!(
        records.fill_packed(k, 2, 1, true, &mut chain1).unwrap(),
        chain1.len()
    );
    assert_eq!(records.metadata_reads(), 1);

    // Truncating the file row changes file length and invalidates the cache entry.
    let path = directory.join(record::file_name(&k));
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(h.row_segment)
        .unwrap();
    let mut page_buf = vec![0u8; p0.len()];
    assert_eq!(records.read_packed(k, 0, 1, false, &mut page_buf).unwrap(), p0.len());
    assert_eq!(records.metadata_reads(), 2, "truncation must re-read metadata");

    // clear_cache drops cached entries so the next access re-reads metadata.
    records.clear_cache();
    assert_eq!(records.read_packed(k, 1, 1, false, &mut page_buf).unwrap(), p1.len());
    assert_eq!(records.metadata_reads(), 3, "clear_cache must drop cached headers");

    drop(records);
    std::fs::remove_dir_all(directory).unwrap();
}
