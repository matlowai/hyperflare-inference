/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Pure-Rust standard KVB3 v3.0 container parser, validator, and Flare KVB2-FP8 encoder.
//!
//! Bit-exact wire parity with `/mnt/work/AI/KVLink/kvlink/kvb_format.py`:
//! - 4,096-byte little-endian `Kvb3Superblock` (`136` B header + `3,960` B zero pad)
//! - 64-byte fixed `Kvb3Section` table (4 KiB-aligned) with per-section 4 KiB offsets
//! - Castagnoli CRC32C (`0x82F63B78`) over superblock+table and each section payload
//! - BLAKE2b-128 `payload_hash` over concatenated unpadded section payloads
//! - Contiguous `IDX_K`-first range detection (`find_contiguous_idx_k_range`)
//! - Fail-closed 4-tuple identity check (`encoding_id`, `model_arch_id`, `primer_hash`,
//!   `params_hash`) returning HTTP `409 Conflict` on mismatch and HTTP `400 Bad Request`
//!   on truncated/corrupt containers.

use std::{
    path::Path,
    time::Instant,
};

use blake2::{Blake2b, Digest, digest::consts::U16};

use super::{BrickRecord, KVLINK_PAGE_TOKENS, OffloadedBrickPayload, hex_digest16};
use crate::{AdmissionError, Error, Result};

/// 4 KiB page/DMA alignment required for KVB3 superblock, section table, and section offsets.
pub const KVB3_ALIGN: usize = 4096;
/// 8-byte KVB3 container magic (`"KVB3\0\0\0\0"`).
pub const KVB3_MAGIC: [u8; 8] = *b"KVB3\0\0\0\0";
/// Supported KVB3 container major version.
pub const KVB3_VERSION_MAJOR: u16 = 3;
/// Default KVB3 container minor version emitted by encoder.
pub const KVB3_VERSION_MINOR: u16 = 0;
/// Exact packed size of the superblock header fields before zero padding.
pub const KVB3_SUPERBLOCK_HDR_SIZE: usize = 136;
/// Exact packed size of one section table entry.
pub const KVB3_SECTION_SIZE: usize = 64;

/// `encoding_id` for llama.cpp GGML bricks.
pub const ENCODING_LLAMA_CPP_GGML: u32 = 1;
/// `encoding_id` for Helios/Flare SM120 KVB2-FP8 bricks.
pub const ENCODING_FLARE_KVB2_FP8: u32 = 2;

/// Section flag bit marking an unknown section kind as safely skippable.
pub const SECTION_FLAG_OPTIONAL: u16 = 1 << 0;
/// Superblock flag bit marking position-bound bricks.
pub const SUPERBLOCK_FLAG_POSITION_BOUND: u32 = 1 << 0;

/// Standard KVB3 section kinds matching `kvlink.kvb_format.KvbSectionKind`.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum KvbSectionKind {
    Tokens = 1,
    AttnK = 2,
    AttnV = 3,
    AttnKvGroup = 4,
    IdxK = 5,
    RecrB = 6,
    RecrA = 7,
    RecrR = 8,
    PleP = 9,
    HotGroups = 10,
}

impl KvbSectionKind {
    pub const fn from_u16(value: u16) -> Option<Self> {
        match value {
            1 => Some(Self::Tokens),
            2 => Some(Self::AttnK),
            3 => Some(Self::AttnV),
            4 => Some(Self::AttnKvGroup),
            5 => Some(Self::IdxK),
            6 => Some(Self::RecrB),
            7 => Some(Self::RecrA),
            8 => Some(Self::RecrR),
            9 => Some(Self::PleP),
            10 => Some(Self::HotGroups),
            _ => None,
        }
    }

    pub const fn idx_k_first_rank(kind: u16) -> u8 {
        match kind {
            1 => 0,  // TOKENS
            5 => 1,  // IDX_K contiguous first -> single sequential read
            10 => 2, // HOT_GROUPS
            2 => 3,  // ATTN_K
            3 => 4,  // ATTN_V
            4 => 5,  // ATTN_KV_GROUP
            6 => 6,  // RECR_B
            7 => 7,  // RECR_A
            8 => 8,  // RECR_R
            9 => 9,  // PLE_P
            _ => 99,
        }
    }
}

const fn make_crc32c_table() -> [u32; 256] {
    const POLY: u32 = 0x82F6_3B78;
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (c & 1) != 0 {
                c = (c >> 1) ^ POLY;
            } else {
                c >>= 1;
            }
            bit += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

const CRC32C_TABLE: [u32; 256] = make_crc32c_table();

/// Computes Castagnoli CRC32C (polynomial `0x82F63B78`, bit-exact with `kvb_format.py::crc32c`
/// and x86 SSE4.2 `_mm_crc32_u*`).
pub fn crc32c(data: &[u8], seed: u32) -> u32 {
    let mut crc = !seed;
    for &b in data {
        crc = CRC32C_TABLE[((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

/// Rounds `n` up to the next multiple of `KVB3_ALIGN` (4,096 bytes).
#[inline]
pub const fn align_up_kvb3(n: usize) -> usize {
    (n + KVB3_ALIGN - 1) & !(KVB3_ALIGN - 1)
}

/// Rounds `n` (`u64`) up to the next multiple of `KVB3_ALIGN` (4,096 bytes).
#[inline]
pub const fn align_up_kvb3_u64(n: u64) -> u64 {
    let align = KVB3_ALIGN as u64;
    (n + align - 1) & !(align - 1)
}

/// Computes BLAKE2b-128 over a sequence of byte slices (bit-exact with `kvb_format.py::blake2b_128`).
pub fn blake2b_128(parts: &[&[u8]]) -> [u8; 16] {
    let mut hasher = Blake2b::<U16>::new();
    for part in parts {
        hasher.update(part);
    }
    let digest = hasher.finalize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest);
    out
}

/// Computes BLAKE2b-128 over a single identity tag (bit-exact with `kvb_format.py::hash_identity_tag`).
pub fn hash_identity_tag(raw: &[u8]) -> [u8; 16] {
    blake2b_128(&[raw])
}

/// Computes token-level 16-byte `primer_hash` matching `kvb_format.py::compute_token_primer_hash`
/// bit-for-bit.
pub fn compute_token_primer_hash(
    primer_id: &str,
    tokenizer_sha: &str,
    primer_token_ids: &[u32],
    chat_prefix_token_ids: &[u32],
    align_tokens: u32,
) -> [u8; 16] {
    let mut hasher = Blake2b::<U16>::new();
    hasher.update(primer_id.as_bytes());
    hasher.update([0u8]);
    hasher.update(tokenizer_sha.as_bytes());
    hasher.update(align_tokens.to_le_bytes());
    hasher.update((chat_prefix_token_ids.len() as u32).to_le_bytes());
    hasher.update((primer_token_ids.len() as u32).to_le_bytes());
    for &tok in chat_prefix_token_ids {
        hasher.update(tok.to_le_bytes());
    }
    for &tok in primer_token_ids {
        hasher.update(tok.to_le_bytes());
    }
    let digest = hasher.finalize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest);
    out
}

/// Parses a 32-character hexadecimal string into a 16-byte digest.
pub fn parse_hex_digest16(hex: &str, field_name: &str) -> Result<[u8; 16]> {
    let s = hex.trim();
    if s.len() != 32 {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("{field_name} must be 32 hex chars (16 bytes), got {} chars", s.len()),
        ));
    }
    let mut out = [0u8; 16];
    let bytes = s.as_bytes();
    for i in 0..16 {
        let hi = decode_hex_nibble(bytes[2 * i]).ok_or_else(|| {
            Error::admission(
                AdmissionError::Invalid,
                format!("{field_name} contains invalid hex character"),
            )
        })?;
        let lo = decode_hex_nibble(bytes[2 * i + 1]).ok_or_else(|| {
            Error::admission(
                AdmissionError::Invalid,
                format!("{field_name} contains invalid hex character"),
            )
        })?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

#[inline]
const fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Fail-closed 4-tuple identity verified before admitting any KVB3 brick.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Kvb3Identity {
    pub model_arch_id: Option<[u8; 16]>,
    pub primer_hash: Option<[u8; 16]>,
    pub params_hash: Option<[u8; 16]>,
    pub encoding_id: Option<u32>,
}

/// Parsed 4 KiB KVB3 superblock.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kvb3Superblock {
    pub version_major: u16,
    pub version_minor: u16,
    pub header_crc32c: u32,
    pub file_bytes: u64,
    pub table_offset: u64,
    pub section_count: u32,
    pub encoding_id: u32,
    pub n_tokens: u32,
    pub align_tokens: u32,
    pub orig_pos_offset: u32,
    pub flags: u32,
    pub model_arch_id: [u8; 16],
    pub primer_hash: [u8; 16],
    pub params_hash: [u8; 16],
    pub content_hash: [u8; 16],
    pub payload_hash: [u8; 16],
}

impl Default for Kvb3Superblock {
    fn default() -> Self {
        Self {
            version_major: KVB3_VERSION_MAJOR,
            version_minor: KVB3_VERSION_MINOR,
            header_crc32c: 0,
            file_bytes: 0,
            table_offset: KVB3_ALIGN as u64,
            section_count: 0,
            encoding_id: ENCODING_FLARE_KVB2_FP8,
            n_tokens: 0,
            align_tokens: KVLINK_PAGE_TOKENS as u32,
            orig_pos_offset: 0,
            flags: 0,
            model_arch_id: [0u8; 16],
            primer_hash: [0u8; 16],
            params_hash: [0u8; 16],
            content_hash: [0u8; 16],
            payload_hash: [0u8; 16],
        }
    }
}

/// Single KVB3 section descriptor + unpadded payload bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kvb3SectionSpec {
    pub kind: u16,
    pub layer: u16,
    pub dtype: u16,
    pub flags: u16,
    pub row_bytes: u32,
    pub row_tokens: u32,
    pub rows: u64,
    pub offset: u64,
    pub crc32c_val: u32,
    pub payload: Vec<u8>,
}

/// Parsed and validated KVB3 v3.0 container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kvb3Brick {
    pub superblock: Kvb3Superblock,
    pub sections: Vec<Kvb3SectionSpec>,
    pub skipped_optional_sections: usize,
}

/// Contiguous on-disk `IDX_K` extent returned by [`find_contiguous_idx_k_range`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdxKRange {
    pub start_offset: u64,
    pub aligned_bytes: u64,
    pub layers: Vec<u16>,
}

/// Orders KVB3 sections so all `IDX_K` layers lie contiguously (`0` duplicate bytes),
/// matching `kvb_format.py::order_sections_idx_k_first`.
pub fn order_sections_idx_k_first(mut sections: Vec<Kvb3SectionSpec>) -> Vec<Kvb3SectionSpec> {
    sections.sort_by_key(|s| (KvbSectionKind::idx_k_first_rank(s.kind), s.layer, s.kind));
    sections
}

/// Returns `Some(IdxKRange)` if all `IDX_K (kind=5)` sections in `brick` lie contiguously at
/// 4 KiB-aligned offsets on disk, matching `kvb_format.py::find_contiguous_idx_k_range`.
pub fn find_contiguous_idx_k_range(brick: &Kvb3Brick) -> Option<IdxKRange> {
    let mut idx_secs: Vec<&Kvb3SectionSpec> = brick
        .sections
        .iter()
        .filter(|s| s.kind == KvbSectionKind::IdxK as u16)
        .collect();
    if idx_secs.is_empty() {
        return None;
    }
    idx_secs.sort_by_key(|s| s.offset);
    let start = idx_secs[0].offset;
    let mut cursor = start;
    let mut layers = Vec::with_capacity(idx_secs.len());
    for s in idx_secs {
        if s.offset != cursor {
            return None;
        }
        layers.push(s.layer);
        if !s.payload.is_empty() {
            cursor = cursor.checked_add(align_up_kvb3_u64(s.payload.len() as u64))?;
        }
    }
    Some(IdxKRange {
        start_offset: start,
        aligned_bytes: cursor.saturating_sub(start),
        layers,
    })
}

fn pack_superblock(sb: &Kvb3Superblock, zero_crc: bool) -> [u8; KVB3_ALIGN] {
    let mut out = [0u8; KVB3_ALIGN];
    out[0..8].copy_from_slice(&KVB3_MAGIC);
    out[8..10].copy_from_slice(&sb.version_major.to_le_bytes());
    out[10..12].copy_from_slice(&sb.version_minor.to_le_bytes());
    let crc = if zero_crc { 0 } else { sb.header_crc32c };
    out[12..16].copy_from_slice(&crc.to_le_bytes());
    out[16..24].copy_from_slice(&sb.file_bytes.to_le_bytes());
    out[24..32].copy_from_slice(&sb.table_offset.to_le_bytes());
    out[32..36].copy_from_slice(&sb.section_count.to_le_bytes());
    out[36..40].copy_from_slice(&sb.encoding_id.to_le_bytes());
    out[40..44].copy_from_slice(&sb.n_tokens.to_le_bytes());
    out[44..48].copy_from_slice(&sb.align_tokens.to_le_bytes());
    out[48..52].copy_from_slice(&sb.orig_pos_offset.to_le_bytes());
    out[52..56].copy_from_slice(&sb.flags.to_le_bytes());
    out[56..72].copy_from_slice(&sb.model_arch_id);
    out[72..88].copy_from_slice(&sb.primer_hash);
    out[88..104].copy_from_slice(&sb.params_hash);
    out[104..120].copy_from_slice(&sb.content_hash);
    out[120..136].copy_from_slice(&sb.payload_hash);
    out
}

fn unpack_superblock(buf: &[u8]) -> Result<Kvb3Superblock> {
    if buf.len() < KVB3_ALIGN {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "truncated KVB3 superblock ({} < {} bytes)",
                buf.len(),
                KVB3_ALIGN
            ),
        ));
    }
    if buf[0..8] != KVB3_MAGIC {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("invalid KVB3 magic: {:?}", &buf[0..8]),
        ));
    }
    let version_major = u16::from_le_bytes(buf[8..10].try_into().unwrap());
    if version_major != KVB3_VERSION_MAJOR {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "unsupported KVB3 major version: {version_major} (expected {KVB3_VERSION_MAJOR})"
            ),
        ));
    }
    let version_minor = u16::from_le_bytes(buf[10..12].try_into().unwrap());
    let header_crc32c = u32::from_le_bytes(buf[12..16].try_into().unwrap());
    let file_bytes = u64::from_le_bytes(buf[16..24].try_into().unwrap());
    let table_offset = u64::from_le_bytes(buf[24..32].try_into().unwrap());
    let section_count = u32::from_le_bytes(buf[32..36].try_into().unwrap());
    let encoding_id = u32::from_le_bytes(buf[36..40].try_into().unwrap());
    let n_tokens = u32::from_le_bytes(buf[40..44].try_into().unwrap());
    let align_tokens = u32::from_le_bytes(buf[44..48].try_into().unwrap());
    let orig_pos_offset = u32::from_le_bytes(buf[48..52].try_into().unwrap());
    let flags = u32::from_le_bytes(buf[52..56].try_into().unwrap());
    let mut model_arch_id = [0u8; 16];
    let mut primer_hash = [0u8; 16];
    let mut params_hash = [0u8; 16];
    let mut content_hash = [0u8; 16];
    let mut payload_hash = [0u8; 16];
    model_arch_id.copy_from_slice(&buf[56..72]);
    primer_hash.copy_from_slice(&buf[72..88]);
    params_hash.copy_from_slice(&buf[88..104]);
    content_hash.copy_from_slice(&buf[104..120]);
    payload_hash.copy_from_slice(&buf[120..136]);

    Ok(Kvb3Superblock {
        version_major,
        version_minor,
        header_crc32c,
        file_bytes,
        table_offset,
        section_count,
        encoding_id,
        n_tokens,
        align_tokens,
        orig_pos_offset,
        flags,
        model_arch_id,
        primer_hash,
        params_hash,
        content_hash,
        payload_hash,
    })
}

/// Parses and fail-closed verifies a KVB3 v3.0 container from raw bytes.
///
/// - Corrupt/truncated/misaligned/unsupported format errors return `AdmissionError::Invalid` (HTTP 400).
/// - Identity tuple mismatches (`encoding_id`, `model_arch_id`, `primer_hash`, `params_hash`)
///   return `AdmissionError::Conflict` (HTTP 409).
pub fn parse_kvb3_bytes(
    raw: &[u8],
    expected_identity: Option<&Kvb3Identity>,
    verify_sections: bool,
    require_identity: bool,
) -> Result<Kvb3Brick> {
    let actual_bytes = raw.len();
    if actual_bytes < KVB3_ALIGN || !actual_bytes.is_multiple_of(KVB3_ALIGN) {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "KVB3 file length {actual_bytes} is not a positive multiple of {KVB3_ALIGN} bytes"
            ),
        ));
    }

    let sb = unpack_superblock(&raw[..KVB3_ALIGN])?;
    if sb.file_bytes != actual_bytes as u64 {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "KVB3 truncation/size mismatch: superblock file_bytes={} != actual={actual_bytes}",
                sb.file_bytes
            ),
        ));
    }
    if sb.table_offset != KVB3_ALIGN as u64 {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "unsupported KVB3 table_offset={} (expected {KVB3_ALIGN})",
                sb.table_offset
            ),
        ));
    }

    let n_sec = sb.section_count as usize;
    let table_raw_bytes = n_sec
        .max(1)
        .checked_mul(KVB3_SECTION_SIZE)
        .ok_or_else(|| Error::admission(AdmissionError::Invalid, "KVB3 section_count overflow"))?;
    let table_bytes = align_up_kvb3(table_raw_bytes);
    if KVB3_ALIGN
        .checked_add(table_bytes)
        .is_none_or(|end| end > actual_bytes)
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "KVB3 section table exceeds file size",
        ));
    }

    // Verify header_crc32c over the 4 KiB superblock (with CRC field zeroed) + padded section table.
    let mut sb_zero = [0u8; KVB3_ALIGN];
    sb_zero.copy_from_slice(&raw[..KVB3_ALIGN]);
    sb_zero[12..16].fill(0);
    let table_slice = &raw[KVB3_ALIGN..KVB3_ALIGN + table_bytes];
    let calc_hcrc = crc32c(table_slice, crc32c(&sb_zero, 0));
    if calc_hcrc != sb.header_crc32c {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "KVB3 header_crc32c mismatch: got 0x{calc_hcrc:08x}, expected 0x{:08x}",
                sb.header_crc32c
            ),
        ));
    }

    // Fail-closed 4-tuple identity check -> HTTP 409 Conflict on mismatch.
    if require_identity {
        let complete = expected_identity.is_some_and(|id| {
            id.model_arch_id.is_some()
                && id.primer_hash.is_some()
                && id.params_hash.is_some()
                && id.encoding_id.is_some()
        });
        if !complete {
            return Err(Error::admission(
                AdmissionError::Conflict,
                "require_identity=true requires full Kvb3Identity(model_arch_id, primer_hash, params_hash, encoding_id)",
            ));
        }
    }
    if let Some(id) = expected_identity {
        if let Some(expected_enc) = id.encoding_id
            && sb.encoding_id != expected_enc
        {
            return Err(Error::admission(
                AdmissionError::Conflict,
                format!(
                    "incompatible encoding_id for Helios Flare engine: file={}, expected={expected_enc}",
                    sb.encoding_id
                ),
            ));
        }
        if let Some(expected_arch) = id.model_arch_id
            && sb.model_arch_id != expected_arch
        {
            return Err(Error::admission(
                AdmissionError::Conflict,
                format!(
                    "KVB3 model_arch_id mismatch: file={}, expected={}",
                    hex_digest16(&sb.model_arch_id),
                    hex_digest16(&expected_arch)
                ),
            ));
        }
        if let Some(expected_primer) = id.primer_hash
            && sb.primer_hash != expected_primer
        {
            return Err(Error::admission(
                AdmissionError::Conflict,
                format!(
                    "KVB3 primer_hash mismatch: file={}, expected={}",
                    hex_digest16(&sb.primer_hash),
                    hex_digest16(&expected_primer)
                ),
            ));
        }
        if let Some(expected_params) = id.params_hash
            && sb.params_hash != expected_params
        {
            return Err(Error::admission(
                AdmissionError::Conflict,
                format!(
                    "KVB3 params_hash mismatch: file={}, expected={}",
                    hex_digest16(&sb.params_hash),
                    hex_digest16(&expected_params)
                ),
            ));
        }
    }

    let mut sections = Vec::with_capacity(n_sec);
    let mut payload_hasher = Blake2b::<U16>::new();
    let mut skipped_optional_sections = 0usize;

    for idx in 0..n_sec {
        let off = KVB3_ALIGN + idx * KVB3_SECTION_SIZE;
        let entry = &raw[off..off + KVB3_SECTION_SIZE];
        let kind = u16::from_le_bytes(entry[0..2].try_into().unwrap());
        let layer = u16::from_le_bytes(entry[2..4].try_into().unwrap());
        let dtype = u16::from_le_bytes(entry[4..6].try_into().unwrap());
        let flags = u16::from_le_bytes(entry[6..8].try_into().unwrap());
        let row_bytes = u32::from_le_bytes(entry[8..12].try_into().unwrap());
        let row_tokens = u32::from_le_bytes(entry[12..16].try_into().unwrap());
        let rows = u64::from_le_bytes(entry[16..24].try_into().unwrap());
        let sec_off = u64::from_le_bytes(entry[24..32].try_into().unwrap());
        let sec_bytes = u64::from_le_bytes(entry[32..40].try_into().unwrap());
        let sec_crc = u32::from_le_bytes(entry[40..44].try_into().unwrap());

        if sec_bytes > 0 && !sec_off.is_multiple_of(KVB3_ALIGN as u64) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("KVB3 section {idx} offset {sec_off} is not 4 KiB-aligned"),
            ));
        }
        let sec_end = sec_off
            .checked_add(sec_bytes)
            .ok_or_else(|| Error::admission(AdmissionError::Invalid, "KVB3 section offset overflow"))?;
        if sec_end > actual_bytes as u64 {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("KVB3 section {idx} extends past EOF ({sec_end} > {actual_bytes})"),
            ));
        }
        let expected_bytes = rows
            .checked_mul(u64::from(row_bytes))
            .ok_or_else(|| Error::admission(AdmissionError::Invalid, "KVB3 rows*row_bytes overflow"))?;
        if sec_bytes != expected_bytes {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "KVB3 section {idx} bytes={sec_bytes} != rows*row_bytes={expected_bytes}"
                ),
            ));
        }

        let start_usize = usize::try_from(sec_off)
            .map_err(|_| Error::admission(AdmissionError::Invalid, "KVB3 section offset exceeds usize"))?;
        let end_usize = usize::try_from(sec_end)
            .map_err(|_| Error::admission(AdmissionError::Invalid, "KVB3 section end exceeds usize"))?;
        let payload_slice = &raw[start_usize..end_usize];
        payload_hasher.update(payload_slice);

        if KvbSectionKind::from_u16(kind).is_none() {
            if (flags & SECTION_FLAG_OPTIONAL) != 0 {
                skipped_optional_sections += 1;
                continue;
            }
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("unknown required KVB3 section kind={kind} at index {idx}"),
            ));
        }

        if verify_sections {
            let calc_scrc = crc32c(payload_slice, 0);
            if calc_scrc != sec_crc {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "KVB3 section {idx} (kind={kind}, layer={layer}) CRC32C mismatch: got 0x{calc_scrc:08x}, expected 0x{sec_crc:08x}"
                    ),
                ));
            }
        }

        sections.push(Kvb3SectionSpec {
            kind,
            layer,
            dtype,
            flags,
            row_bytes,
            row_tokens,
            rows,
            offset: sec_off,
            crc32c_val: sec_crc,
            payload: payload_slice.to_vec(),
        });
    }

    if verify_sections {
        let digest = payload_hasher.finalize();
        let mut calc_phash = [0u8; 16];
        calc_phash.copy_from_slice(&digest);
        if calc_phash != sb.payload_hash {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "KVB3 payload_hash mismatch: got {}, expected {}",
                    hex_digest16(&calc_phash),
                    hex_digest16(&sb.payload_hash)
                ),
            ));
        }
    }

    Ok(Kvb3Brick {
        superblock: sb,
        sections,
        skipped_optional_sections,
    })
}

/// Strictly read-only single-read KVB3 loader (never touches SSD for writes).
pub fn read_kvb3_file(
    path: &Path,
    expected_identity: Option<&Kvb3Identity>,
    verify_sections: bool,
    require_identity: bool,
) -> Result<(Kvb3Brick, f64)> {
    let t0 = Instant::now();
    let raw = std::fs::read(path).map_err(|e| {
        Error::admission(
            AdmissionError::Invalid,
            format!("failed to read KVB3 file {}: {e}", path.display()),
        )
    })?;
    let read_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let brick = parse_kvb3_bytes(&raw, expected_identity, verify_sections, require_identity)?;
    Ok((brick, read_ms))
}

/// Encodes a KVB3 v3.0 byte stream (4 KiB-aligned, Castagnoli CRC32C, BLAKE2b-128 payload_hash)
/// bit-exact with `kvb_format.py::write_kvb3`.
pub fn encode_kvb3_bytes(
    sections: &mut [Kvb3SectionSpec],
    sb_template: &Kvb3Superblock,
) -> Result<Vec<u8>> {
    let n_sec = sections.len();
    let table_bytes = align_up_kvb3(n_sec.max(1) * KVB3_SECTION_SIZE);
    let data_offset = (KVB3_ALIGN + table_bytes) as u64;

    let mut cursor = data_offset;
    let mut packed_secs = Vec::with_capacity(table_bytes);
    let mut payload_hasher = Blake2b::<U16>::new();

    for sec in sections.iter_mut() {
        let expected_bytes = sec
            .rows
            .checked_mul(u64::from(sec.row_bytes))
            .ok_or("KVB3 section rows*row_bytes overflow")?;
        if sec.payload.len() as u64 != expected_bytes {
            return Err(format!(
                "section kind={} layer={}: len(payload)={} != rows*row_bytes={expected_bytes}",
                sec.kind,
                sec.layer,
                sec.payload.len()
            )
            .into());
        }
        let sec_crc = crc32c(&sec.payload, 0);
        sec.offset = cursor;
        sec.crc32c_val = sec_crc;

        let mut entry = [0u8; KVB3_SECTION_SIZE];
        entry[0..2].copy_from_slice(&sec.kind.to_le_bytes());
        entry[2..4].copy_from_slice(&sec.layer.to_le_bytes());
        entry[4..6].copy_from_slice(&sec.dtype.to_le_bytes());
        entry[6..8].copy_from_slice(&sec.flags.to_le_bytes());
        entry[8..12].copy_from_slice(&sec.row_bytes.to_le_bytes());
        entry[12..16].copy_from_slice(&sec.row_tokens.to_le_bytes());
        entry[16..24].copy_from_slice(&sec.rows.to_le_bytes());
        entry[24..32].copy_from_slice(&cursor.to_le_bytes());
        entry[32..40].copy_from_slice(&(sec.payload.len() as u64).to_le_bytes());
        entry[40..44].copy_from_slice(&sec_crc.to_le_bytes());
        packed_secs.extend_from_slice(&entry);

        payload_hasher.update(&sec.payload);
        if !sec.payload.is_empty() {
            cursor += align_up_kvb3_u64(sec.payload.len() as u64);
        }
    }
    packed_secs.resize(table_bytes, 0u8);

    let digest = payload_hasher.finalize();
    let mut payload_hash = [0u8; 16];
    payload_hash.copy_from_slice(&digest);

    let mut sb = sb_template.clone();
    sb.version_major = KVB3_VERSION_MAJOR;
    sb.version_minor = KVB3_VERSION_MINOR;
    sb.file_bytes = cursor;
    sb.table_offset = KVB3_ALIGN as u64;
    sb.section_count = n_sec as u32;
    sb.payload_hash = payload_hash;
    let sb_zero = pack_superblock(&sb, true);
    sb.header_crc32c = crc32c(&packed_secs, crc32c(&sb_zero, 0));
    let sb_final = pack_superblock(&sb, false);

    let mut out = Vec::with_capacity(cursor as usize);
    out.extend_from_slice(&sb_final);
    out.extend_from_slice(&packed_secs);
    for sec in sections.iter() {
        if !sec.payload.is_empty() {
            out.extend_from_slice(&sec.payload);
            let aligned = align_up_kvb3(sec.payload.len());
            if aligned > sec.payload.len() {
                out.resize(out.len() + (aligned - sec.payload.len()), 0u8);
            }
        }
    }
    debug_assert_eq!(out.len() as u64, cursor);
    Ok(out)
}

/// Encodes a Flare `KVB2-FP8` brick (`encoding_id = 2`) into a standard `IDX_K`-first KVB3 v3.0
/// container (`0` duplicate bytes on disk) ready for zero-re-prefill import via
/// `POST /v1/kv/register_kvb3`.
///
/// Each Flare cache plane index `p` is stored as a section with `layer = p as u16`, `rows = n_pages`,
/// and `row_bytes = plane_unit_bytes[p]`: planes listed in `idx_k_plane_indices` use
/// [`KvbSectionKind::IdxK`] (placed contiguously first on disk), while other planes use
/// [`KvbSectionKind::AttnKvGroup`].
#[allow(clippy::too_many_arguments)]
pub fn encode_flare_kvb3(
    brick: &BrickRecord,
    payload: &OffloadedBrickPayload,
    idx_k_plane_indices: &[usize],
    model_arch_id: [u8; 16],
    primer_hash: [u8; 16],
    content_hash: [u8; 16],
) -> Result<Vec<u8>> {
    let n_pages = brick.n_pages;
    let mut sections = Vec::new();

    if !brick.tokens.is_empty() {
        let mut tok_bytes = Vec::with_capacity(brick.tokens.len() * 4);
        for &tok in &brick.tokens {
            tok_bytes.extend_from_slice(&tok.to_le_bytes());
        }
        sections.push(Kvb3SectionSpec {
            kind: KvbSectionKind::Tokens as u16,
            layer: 0xFFFF,
            dtype: 0,
            flags: 0,
            row_bytes: 4,
            row_tokens: 1,
            rows: brick.tokens.len() as u64,
            offset: 0,
            crc32c_val: 0,
            payload: tok_bytes,
        });
    }

    let mut cursor = 0usize;
    for (plane_idx, &unit_bytes) in payload.plane_unit_bytes.iter().enumerate() {
        let plane_len = usize::try_from(unit_bytes)
            .ok()
            .and_then(|u| u.checked_mul(n_pages))
            .ok_or("Flare KVB3 plane byte length overflow")?;
        if cursor + plane_len > payload.pages_blob.len() {
            return Err("Flare pages_blob is shorter than sum(plane_unit_bytes * n_pages)".into());
        }
        let kind = if idx_k_plane_indices.contains(&plane_idx) {
            KvbSectionKind::IdxK as u16
        } else {
            KvbSectionKind::AttnKvGroup as u16
        };
        sections.push(Kvb3SectionSpec {
            kind,
            layer: u16::try_from(plane_idx).map_err(|_| "plane index exceeds u16")?,
            dtype: 2, // FP8/BF16 Flare plane payload
            flags: 0,
            row_bytes: u32::try_from(unit_bytes).map_err(|_| "plane unit_bytes exceeds u32")?,
            row_tokens: brick.page_tokens.max(1) as u32,
            rows: n_pages as u64,
            offset: 0,
            crc32c_val: 0,
            payload: payload.pages_blob[cursor..cursor + plane_len].to_vec(),
        });
        cursor += plane_len;
    }

    if !payload.state_stripped && !payload.state_row_blob.is_empty() {
        let row_bytes = u32::try_from(payload.state_row_blob.len())
            .map_err(|_| "state_row_blob exceeds u32")?;
        sections.push(Kvb3SectionSpec {
            kind: KvbSectionKind::RecrR as u16,
            layer: 0xFFFF,
            dtype: 0,
            flags: 0,
            row_bytes,
            row_tokens: brick.n_tokens as u32,
            rows: 1,
            offset: 0,
            crc32c_val: 0,
            payload: payload.state_row_blob.clone(),
        });
    }

    let mut ordered = order_sections_idx_k_first(sections);
    let sb = Kvb3Superblock {
        encoding_id: ENCODING_FLARE_KVB2_FP8,
        n_tokens: u32::try_from(brick.n_tokens).map_err(|_| "n_tokens exceeds u32")?,
        align_tokens: brick.page_tokens.max(1) as u32,
        orig_pos_offset: u32::try_from(brick.orig_pos_offset)
            .map_err(|_| "orig_pos_offset exceeds u32")?,
        flags: 0,
        model_arch_id,
        primer_hash,
        params_hash: brick.core_parameters_digest,
        content_hash,
        ..Default::default()
    };
    encode_kvb3_bytes(&mut ordered, &sb)
}

/// Extracts `(tokens, n_pages, OffloadedBrickPayload)` from a validated `ENCODING_FLARE_KVB2_FP8`
/// KVB3 container, reassembling KV planes in `(layer, kind)` order so `pages_blob` and
/// `plane_unit_bytes` match `reload_brick_gpu` directly.
pub fn extract_flare_offload_payload(
    brick: &Kvb3Brick,
    state_stripped: bool,
) -> Result<(Vec<u32>, usize, OffloadedBrickPayload)> {
    if brick.superblock.encoding_id != ENCODING_FLARE_KVB2_FP8 {
        return Err(Error::admission(
            AdmissionError::Conflict,
            format!(
                "incompatible encoding_id for Helios Flare engine: file={}, expected={ENCODING_FLARE_KVB2_FP8}",
                brick.superblock.encoding_id
            ),
        ));
    }

    let mut tokens = Vec::new();
    if let Some(tok_sec) = brick
        .sections
        .iter()
        .find(|s| s.kind == KvbSectionKind::Tokens as u16)
    {
        if !tok_sec.payload.len().is_multiple_of(4) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "KVB3 TOKENS section byte length is not a multiple of 4",
            ));
        }
        tokens.reserve(tok_sec.payload.len() / 4);
        for chunk in tok_sec.payload.chunks_exact(4) {
            tokens.push(u32::from_le_bytes(chunk.try_into().unwrap()));
        }
    }

    // Collect page-bearing KV sections (`IDX_K`, `ATTN_K`, `ATTN_V`, `ATTN_KV_GROUP`) and
    // reassemble in `(layer, kind)` order to match Helios `geometry.planes`.
    let mut page_secs: Vec<&Kvb3SectionSpec> = brick
        .sections
        .iter()
        .filter(|s| {
            matches!(
                KvbSectionKind::from_u16(s.kind),
                Some(
                    KvbSectionKind::IdxK
                        | KvbSectionKind::AttnK
                        | KvbSectionKind::AttnV
                        | KvbSectionKind::AttnKvGroup
                )
            )
        })
        .collect();
    if page_secs.is_empty() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "KVB3 Flare container has no KV page sections (IDX_K/ATTN_K/ATTN_V/ATTN_KV_GROUP)",
        ));
    }
    page_secs.sort_by_key(|s| (s.layer, s.kind));

    let first_rows = page_secs[0].rows;
    if first_rows == 0 {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "KVB3 Flare page section has 0 rows",
        ));
    }
    for s in &page_secs {
        if s.rows != first_rows {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "KVB3 Flare page sections disagree on row/page count: {} vs {}",
                    s.rows, first_rows
                ),
            ));
        }
    }
    let n_pages = usize::try_from(first_rows)
        .map_err(|_| Error::admission(AdmissionError::Invalid, "KVB3 n_pages exceeds usize"))?;

    let total_page_bytes: usize = page_secs.iter().map(|s| s.payload.len()).sum();
    let mut pages_blob = Vec::with_capacity(total_page_bytes);
    let mut plane_unit_bytes = Vec::with_capacity(page_secs.len());
    for s in page_secs {
        pages_blob.extend_from_slice(&s.payload);
        plane_unit_bytes.push(u64::from(s.row_bytes));
    }

    let (state_row_blob, row_unit_bytes, effective_stripped) = if state_stripped {
        (Vec::new(), 0u64, true)
    } else if let Some(recr) = brick
        .sections
        .iter()
        .find(|s| s.kind == KvbSectionKind::RecrR as u16)
    {
        (recr.payload.clone(), recr.payload.len() as u64, false)
    } else {
        (Vec::new(), 0u64, true)
    };

    Ok((
        tokens,
        n_pages,
        OffloadedBrickPayload {
            pages_blob,
            state_row_blob,
            plane_unit_bytes,
            row_unit_bytes,
            state_stripped: effective_stripped,
        },
    ))
}

fn default_true() -> bool {
    true
}

/// Request payload for `POST /v1/kv/register_kvb3` (matches `HeliosAdapter.register_kvb3`).
#[cfg(any(feature = "server", feature = "runtime-core"))]
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct KvRegisterKvb3Request {
    pub brick_id: String,
    pub path: String,
    #[serde(default)]
    pub primer_hash_hex: Option<String>,
    #[serde(default = "default_true")]
    pub state_stripped: bool,
    #[serde(default)]
    pub snapshot_slots: Option<usize>,
    #[serde(default)]
    pub expected_model_arch_id_hex: Option<String>,
    #[serde(default)]
    pub expected_params_hash_hex: Option<String>,
    #[serde(default)]
    pub expected_encoding_id: Option<u32>,
    #[serde(default)]
    pub require_contiguous_idx_k: bool,
    #[serde(default)]
    pub core_parameters: crate::model::CoreParameters,
}

/// Response payload for `POST /v1/kv/register_kvb3`.
#[cfg(any(feature = "server", feature = "runtime-core"))]
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct KvRegisterKvb3Response {
    pub ok: bool,
    pub brick_id: String,
    pub n_tokens: u64,
    pub n_pages: usize,
    pub state: String,
    pub snapshot_slots: usize,
    pub encoding_id: u32,
    pub primer_hash_hex: String,
    pub model_arch_id_hex: String,
    pub params_hash_hex: String,
    pub content_hash_hex: String,
    pub payload_hash_hex: String,
    pub idx_k_contiguous: bool,
    pub idx_k_offset: Option<u64>,
    pub idx_k_bytes: u64,
    pub idx_k_layers: Vec<u16>,
    pub ram_bytes: u64,
    pub read_ms: f64,
}

/// Core fail-closed read-only KVB3 v3.0 import into [`super::BrickRegistry`] Host RAM
/// (`BrickState::Stripped`, `snapshot_slots = 0` when stripped), shared directly between
/// `POST /v1/kv/register_kvb3` and offline unit tests.
///
/// Returns `(response, replaced_vram_brick)` so the caller can symmetrically release any
/// replaced VRAM checkpoint or raw `page_ids` AFTER registration succeeds.
#[cfg(any(feature = "server", feature = "runtime-core"))]
pub fn register_kvb3_into_registry(
    registry: &mut super::BrickRegistry,
    ram_gdsf_clock: &mut f64,
    geometry: Option<&flare_selene::CacheGeometry>,
    request: &KvRegisterKvb3Request,
    core_parameters: crate::model::CoreParameters,
    mem_available_bytes: u64,
) -> Result<(KvRegisterKvb3Response, Option<BrickRecord>)> {
    if request.brick_id.trim().is_empty() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "brick_id must be nonempty",
        ));
    }
    if request.path.trim().is_empty() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "path must be nonempty",
        ));
    }
    let expected_enc = request.expected_encoding_id.unwrap_or(ENCODING_FLARE_KVB2_FP8);
    if expected_enc != ENCODING_FLARE_KVB2_FP8 {
        return Err(Error::admission(
            AdmissionError::Conflict,
            format!(
                "incompatible encoding_id for Helios Flare engine: requested={expected_enc}, expected={ENCODING_FLARE_KVB2_FP8}"
            ),
        ));
    }

    let parse_opt_hex = |opt: &Option<String>, field: &str| -> Result<Option<[u8; 16]>> {
        match opt.as_deref().map(str::trim) {
            None | Some("") => Ok(None),
            Some(hex) => Ok(Some(parse_hex_digest16(hex, field)?)),
        }
    };
    let expected_identity = Kvb3Identity {
        encoding_id: Some(ENCODING_FLARE_KVB2_FP8),
        model_arch_id: parse_opt_hex(&request.expected_model_arch_id_hex, "expected_model_arch_id_hex")?,
        primer_hash: parse_opt_hex(&request.primer_hash_hex, "primer_hash_hex")?,
        params_hash: parse_opt_hex(&request.expected_params_hash_hex, "expected_params_hash_hex")?,
    };

    let path = Path::new(&request.path);
    let (kvb3, read_ms) = read_kvb3_file(path, Some(&expected_identity), true, false)?;

    let idx_k_range = find_contiguous_idx_k_range(&kvb3);
    if request.require_contiguous_idx_k && idx_k_range.is_none() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "KVB3 file {} does not have a contiguous IDX_K section range",
                path.display()
            ),
        ));
    }

    let (tokens, n_pages, payload) = extract_flare_offload_payload(&kvb3, request.state_stripped)?;
    if let Some(geom) = geometry {
        let expected_planes: Vec<u64> = geom.planes.iter().map(|p| p.unit_bytes).collect();
        if payload.plane_unit_bytes != expected_planes {
            return Err(Error::admission(
                AdmissionError::Conflict,
                format!(
                    "KVB3 plane geometry mismatch: file={:?}, active model={expected_planes:?}",
                    payload.plane_unit_bytes
                ),
            ));
        }
        let (expected_pages_bytes, expected_row_bytes) =
            super::brick_geometry_bytes(geom, n_pages);
        if payload.pages_blob.len() as u64 != expected_pages_bytes {
            return Err(Error::admission(
                AdmissionError::Conflict,
                format!(
                    "KVB3 page payload bytes ({}) != expected model geometry ({expected_pages_bytes})",
                    payload.pages_blob.len()
                ),
            ));
        }
        if !payload.state_stripped && payload.state_row_blob.len() as u64 != expected_row_bytes {
            return Err(Error::admission(
                AdmissionError::Conflict,
                format!(
                    "KVB3 STATE_ROWS bytes ({}) != expected model geometry ({expected_row_bytes})",
                    payload.state_row_blob.len()
                ),
            ));
        }
    }

    // Honor the 14 GiB Host RAM floor + GDSF Host RAM eviction before admitting payload.
    let ram_bytes = payload.byte_len();
    let mut freed_ram_bytes = 0u64;
    if mem_available_bytes.saturating_sub(ram_bytes) < super::MIN_RAM_AVAILABLE_BYTES {
        let shortfall = super::MIN_RAM_AVAILABLE_BYTES
            .saturating_sub(mem_available_bytes.saturating_sub(ram_bytes));
        let ram_refs: Vec<&BrickRecord> = registry
            .iter()
            .filter(|b| b.tier == super::BrickTier::Ram && b.brick_id != request.brick_id)
            .collect();
        let (victims, next_clock) = super::select_gdsf_victims(&ram_refs, *ram_gdsf_clock, shortfall);
        *ram_gdsf_clock = next_clock;
        for victim_id in victims {
            if let Some(evicted_payload) = registry.take_ram_payload(&victim_id) {
                freed_ram_bytes = freed_ram_bytes.saturating_add(evicted_payload.byte_len());
            }
            if let Some(rec) = registry.get_mut(&victim_id) {
                if rec.nvme_path.is_some() {
                    rec.tier = super::BrickTier::Nvme;
                    rec.ram_bytes = 0;
                } else {
                    registry.remove(&victim_id);
                }
            }
        }
    }
    super::check_ram_offload_headroom(
        mem_available_bytes.saturating_add(freed_ram_bytes),
        ram_bytes,
        super::MIN_RAM_AVAILABLE_BYTES,
    )?;

    let prev_vram = registry
        .get(&request.brick_id)
        .filter(|b| b.tier == super::BrickTier::Vram)
        .cloned();

    let n_tokens = u64::from(kvb3.superblock.n_tokens);
    let effective_stripped = payload.state_stripped;
    let snapshot_slots = if effective_stripped {
        0
    } else {
        request.snapshot_slots.unwrap_or(1)
    };
    let mut record = BrickRecord::new(
        request.brick_id.clone(),
        Vec::new(),
        flare_selene::StateSlotId(0),
        None,
        u64::from(kvb3.superblock.orig_pos_offset),
        n_tokens,
        tokens,
        core_parameters,
    )
    .with_page_tokens(kvb3.superblock.align_tokens.max(1) as usize)
    .with_immutable(true)
    .with_build_ms(read_ms.max(1.0))
    .with_state(if effective_stripped {
        super::BrickState::Stripped
    } else {
        super::BrickState::Present(flare_selene::StateSlotId(0))
    });
    record.tier = super::BrickTier::Ram;
    record.n_pages = n_pages;
    record.vram_bytes = 0;
    record.ram_bytes = ram_bytes;
    record.disk_bytes = kvb3.superblock.file_bytes;
    record.nvme_path = Some(path.to_path_buf());
    record.nvme_owned = false;
    record.kvb3_identity = Some(Kvb3Identity {
        encoding_id: Some(kvb3.superblock.encoding_id),
        model_arch_id: Some(kvb3.superblock.model_arch_id),
        primer_hash: Some(kvb3.superblock.primer_hash),
        params_hash: Some(kvb3.superblock.params_hash),
    });
    record.stamp_gdsf_h(*ram_gdsf_clock);

    // Stage payload + register metadata atomically (roll back payload on registry error).
    registry.set_ram_payload(request.brick_id.clone(), payload);
    if let Err(err) = registry.register(record) {
        let _ = registry.take_ram_payload(&request.brick_id);
        return Err(err);
    }

    let (idx_k_contiguous, idx_k_offset, idx_k_bytes, idx_k_layers) = match idx_k_range {
        Some(range) => (true, Some(range.start_offset), range.aligned_bytes, range.layers),
        None => (false, None, 0, Vec::new()),
    };
    let sb = &kvb3.superblock;
    let resp = KvRegisterKvb3Response {
        ok: true,
        brick_id: request.brick_id.clone(),
        n_tokens,
        n_pages,
        state: if effective_stripped {
            "stripped".to_owned()
        } else {
            "present".to_owned()
        },
        snapshot_slots,
        encoding_id: sb.encoding_id,
        primer_hash_hex: hex_digest16(&sb.primer_hash),
        model_arch_id_hex: hex_digest16(&sb.model_arch_id),
        params_hash_hex: hex_digest16(&sb.params_hash),
        content_hash_hex: hex_digest16(&sb.content_hash),
        payload_hash_hex: hex_digest16(&sb.payload_hash),
        idx_k_contiguous,
        idx_k_offset,
        idx_k_bytes,
        idx_k_layers,
        ram_bytes,
        read_ms,
    };
    Ok((resp, prev_vram))
}
