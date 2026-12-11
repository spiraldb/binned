// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Generic safe reference implementation of 4-way interleaved `raw_bits` packing and unpacking.

use alloc::vec;
use alloc::vec::Vec;

use crate::float::ordered_quant_to_f64;

/// Precomputed 256-entry lookup tables `(lowers, ebits, masks)` for 4-way unpacking.
pub struct DecodeLuts {
    /// Per-bin lower bound in ordered-`u64` space.
    pub lo: [u64; 256],
    /// Per-bin extra bit width (`0..=64`).
    pub eb: [u8; 256],
    /// Per-bin bit mask (`(1 << eb) - 1`, or `u64::MAX` when `eb == 64`).
    pub mask: [u64; 256],
}

impl DecodeLuts {
    /// Builds 256-entry lookup tables from `lowers` and `ebits` slices of equal length (`<= 256`).
    #[must_use]
    pub fn from_slices(lowers: &[u64], ebits: &[u8]) -> Self {
        let mut lo = [0u64; 256];
        let mut eb = [0u8; 256];
        let mut mask = [0u64; 256];
        let n = lowers.len().min(ebits.len()).min(256);
        for i in 0..n {
            lo[i] = lowers[i];
            eb[i] = ebits[i];
            mask[i] = if ebits[i] >= 64 {
                u64::MAX
            } else {
                (1u64 << ebits[i]) - 1
            };
        }
        Self { lo, eb, mask }
    }
}

fn write_bits_safe(lane: &mut Vec<u8>, bit_off: &mut usize, value: u64, nbits: u8) {
    for b in 0..usize::from(nbits) {
        let byte_idx = *bit_off >> 3;
        let bit_idx = *bit_off & 7;
        if byte_idx >= lane.len() {
            lane.resize(byte_idx + 1, 0);
        }
        if ((value >> b) & 1) != 0 {
            lane[byte_idx] |= 1u8 << bit_idx;
        }
        *bit_off += 1;
    }
}

fn read_bits_safe(raw_bits: &[u8], bit_off: &mut usize, nbits: u8) -> u64 {
    let mut out = 0u64;
    for b in 0..usize::from(nbits) {
        let byte_idx = *bit_off >> 3;
        let bit_idx = *bit_off & 7;
        if ((raw_bits[byte_idx] >> bit_idx) & 1) != 0 {
            out |= 1u64 << b;
        }
        *bit_off += 1;
    }
    out
}

/// Packs `ordered` values into `(bin_ids, raw_lane_offsets, raw_bits)` with `block_size`-row blocks.
#[must_use]
pub fn pack_4way_from_ordered(
    ordered: &[u64],
    lowers: &[u64],
    ebits: &[u8],
    block_size: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    pack_4way_streaming(ordered.len(), lowers, ebits, block_size, |start, dst| {
        dst.copy_from_slice(&ordered[start..start + dst.len()]);
    })
}

/// Reference streaming 4-way packer: emits `(bin_ids, raw_lane_offsets, raw_bits)` with 16 bytes
/// of trailing slack on `raw_bits`.
#[must_use]
pub fn pack_4way_streaming(
    n: usize,
    lowers: &[u64],
    ebits: &[u8],
    block_size: usize,
    mut fill_block: impl FnMut(usize, &mut [u64]),
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    if n == 0 || lowers.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let block_size = block_size.max(1);
    let num_bins = lowers.len().min(ebits.len()).min(256);
    let lowers = &lowers[..num_bins];
    let ebits = &ebits[..num_bins];
    let max_ebits = ebits.iter().copied().max().unwrap_or(0);

    let mut syms = vec![0u8; n];
    let mut block_buf = vec![0u64; block_size.min(n)];
    let mut raw_lane_offsets = Vec::new();
    let mut raw_bits = Vec::new();

    for (b_idx, block_syms) in syms.chunks_mut(block_size).enumerate() {
        let blen = block_syms.len();
        fill_block(b_idx * block_size, &mut block_buf[..blen]);

        let mut lanes: [Vec<u8>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut bit_offs = [0usize; 4];
        let quads = blen / 4;

        for (i, &u) in block_buf[..blen].iter().enumerate() {
            let bin = lowers.partition_point(|&lo| lo <= u).saturating_sub(1);
            block_syms[i] = bin as u8;
            if max_ebits > 0 {
                let lane_idx = if i < quads * 4 { i & 3 } else { 0 };
                let rem = u.wrapping_sub(lowers[bin]);
                write_bits_safe(
                    &mut lanes[lane_idx],
                    &mut bit_offs[lane_idx],
                    rem,
                    ebits[bin],
                );
            }
        }

        if max_ebits > 0 {
            for lane in &lanes {
                let off = raw_bits.len() as u32;
                raw_lane_offsets.extend_from_slice(&off.to_le_bytes());
                raw_bits.extend_from_slice(lane);
            }
        }
    }

    if max_ebits > 0 {
        let end_off = raw_bits.len() as u32;
        raw_lane_offsets.extend_from_slice(&end_off.to_le_bytes());
        raw_bits.resize(raw_bits.len() + 16, 0);
    }
    (syms, raw_lane_offsets, raw_bits)
}

/// Reads the 4 lane byte offsets for `block_idx` from a little-endian `u32` `raw_lane_offsets` slice.
#[inline]
#[must_use]
pub fn read_lane_offsets(raw_lane_offsets: &[u8], block_idx: usize) -> [usize; 4] {
    let base = block_idx * 16;
    [
        u32::from_le_bytes([
            raw_lane_offsets[base],
            raw_lane_offsets[base + 1],
            raw_lane_offsets[base + 2],
            raw_lane_offsets[base + 3],
        ]) as usize,
        u32::from_le_bytes([
            raw_lane_offsets[base + 4],
            raw_lane_offsets[base + 5],
            raw_lane_offsets[base + 6],
            raw_lane_offsets[base + 7],
        ]) as usize,
        u32::from_le_bytes([
            raw_lane_offsets[base + 8],
            raw_lane_offsets[base + 9],
            raw_lane_offsets[base + 10],
            raw_lane_offsets[base + 11],
        ]) as usize,
        u32::from_le_bytes([
            raw_lane_offsets[base + 12],
            raw_lane_offsets[base + 13],
            raw_lane_offsets[base + 14],
            raw_lane_offsets[base + 15],
        ]) as usize,
    ]
}

/// Unpacks one 4-way interleaved block of `syms` into `dst_ordered` (`u64` ordered values).
///
/// # Safety
///
/// When `max_ebits > 0`, `raw_bits` must have at least 16 bytes of trailing slack past the end of
/// all 4 lanes for this block, and `dst_ordered.len() == syms.len()`.
pub unsafe fn unpack_block_4way_u64(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst_ordered: &mut [u64],
) {
    let blen = syms.len();
    debug_assert_eq!(dst_ordered.len(), blen);
    if max_ebits == 0 {
        for (dst, &s) in dst_ordered.iter_mut().zip(syms.iter()) {
            *dst = luts.lo[usize::from(s)];
        }
        return;
    }
    let mut bit_offs = [
        lane_byte_offs[0] * 8,
        lane_byte_offs[1] * 8,
        lane_byte_offs[2] * 8,
        lane_byte_offs[3] * 8,
    ];
    let quads = blen / 4;
    for (i, &s) in syms.iter().enumerate() {
        let s = usize::from(s);
        let lane_idx = if i < quads * 4 { i & 3 } else { 0 };
        let rem = read_bits_safe(raw_bits, &mut bit_offs[lane_idx], luts.eb[s]);
        dst_ordered[i] = luts.lo[s].wrapping_add(rem);
    }
}

/// Unpacks one 4-way interleaved block directly into `f64`.
///
/// # Safety
///
/// Same preconditions as [`unpack_block_4way_u64`], plus `tz <= 52`.
pub unsafe fn unpack_block_4way_f64(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    tz: u8,
    dst: &mut [f64],
) {
    let mut scratch = vec![0u64; syms.len()];
    // SAFETY: Caller upholds `unpack_block_4way_u64` preconditions.
    unsafe {
        unpack_block_4way_u64(
            syms,
            lane_byte_offs,
            raw_bits,
            luts,
            max_ebits,
            &mut scratch,
        );
    }
    let width_mask = u64::MAX >> tz;
    let top_bit = 1u64 << (63 - tz);
    for (d, &q) in dst.iter_mut().zip(&scratch) {
        *d = ordered_quant_to_f64(q, tz, width_mask, top_bit);
    }
}

/// Unpacks one 4-way interleaved block directly into `i64` (unbiasing `^ (1 << 63)`).
///
/// # Safety
///
/// Same preconditions as [`unpack_block_4way_u64`].
pub unsafe fn unpack_block_4way_i64(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: &mut [i64],
) {
    let mut scratch = vec![0u64; syms.len()];
    // SAFETY: Caller upholds `unpack_block_4way_u64` preconditions.
    unsafe {
        unpack_block_4way_u64(
            syms,
            lane_byte_offs,
            raw_bits,
            luts,
            max_ebits,
            &mut scratch,
        );
    }
    for (d, &u) in dst.iter_mut().zip(&scratch) {
        *d = (u ^ (1u64 << 63)) as i64;
    }
}
