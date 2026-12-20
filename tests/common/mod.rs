// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! A reference reader written from `FORMAT.md` alone, sharing no code with the crate's decoders.

#![allow(dead_code, reason = "each test crate uses a different subset")]

use binned::BinnedParts;
use binned::TableKind;
use binned::ValueType;

/// The implicit `Pow2` table, built from the spec: bin `b` starts at `0`, `1`, then `2^(b-1)`.
pub fn pow2_table() -> (Vec<u64>, Vec<u8>) {
    (0..=64u32)
        .map(|b| match b {
            0 | 1 => (u64::from(b), 0),
            _ => (1u64 << (b - 1), (b - 1) as u8),
        })
        .unzip()
}

/// Reads `width` bits LSB-first starting at bit `pos`, one bit at a time.
fn read_bits(bytes: &[u8], pos: usize, width: u8) -> u64 {
    (0..usize::from(width)).fold(0, |acc, i| {
        let bit = pos + i;
        acc | (u64::from((bytes[bit / 8] >> (bit % 8)) & 1) << i)
    })
}

fn lane_offset(offsets: &[u8], index: usize) -> usize {
    let b = &offsets[index * 4..index * 4 + 4];
    u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize
}

/// Decodes ordered values. The caller must have validated `parts`.
pub fn reference_ordered(parts: &BinnedParts<'_>) -> Vec<u64> {
    let (lowers, ebits) = match parts.table {
        TableKind::Pow2 => pow2_table(),
        TableKind::Explicit => (parts.lowers.to_vec(), parts.ebits.to_vec()),
    };
    let ids = parts.bin_ids;
    if parts.raw_bits.is_empty() {
        return ids.iter().map(|&s| lowers[usize::from(s)]).collect();
    }
    let block = parts.block_size as usize;
    let mut out = Vec::with_capacity(ids.len());
    for (b, rows) in ids.chunks(block).enumerate() {
        let mut cursor: [usize; 4] =
            core::array::from_fn(|lane| lane_offset(parts.raw_lane_offsets, 4 * b + lane) * 8);
        let quads = rows.len() / 4 * 4;
        for (i, &s) in rows.iter().enumerate() {
            let lane = if i < quads { i % 4 } else { 0 };
            let width = ebits[usize::from(s)];
            let rem = read_bits(parts.raw_bits, cursor[lane], width);
            cursor[lane] += usize::from(width);
            out.push(lowers[usize::from(s)].wrapping_add(rem));
        }
    }
    out
}

/// The forward bijection from a value's raw bits (zero-extended) to its ordered value `q`.
pub fn to_ordered(value_type: ValueType, table: TableKind, tz: u8, bits: u64) -> u64 {
    let width = u32::from(value_type.bit_width());
    let ones = u64::MAX >> (64 - width);
    if value_type.is_float() {
        let negative = (bits >> (width - 1)) & 1 == 1;
        let width_mask = ones >> tz;
        let top_bit = 1u64 << (width - 1 - u32::from(tz));
        (bits >> tz) ^ if negative { width_mask } else { top_bit }
    } else if value_type.is_signed_int() && table == TableKind::Explicit {
        bits ^ (1u64 << (width - 1))
    } else {
        bits
    }
}
