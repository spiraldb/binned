// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Lookup tables, lane offsets and typed block decoders.

use alloc::vec;

use crate::float::ordered_quant_to_f64;
use crate::float::ordered_to_f64_tz0;

/// Precomputed 256-entry lookup tables `(lowers, ebits, masks)` for branchless 4-way unpacking.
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
    // SAFETY: Caller upholds `unpack_block_4way_u64` preconditions.
    if unsafe {
        crate::simd::try_unpack_4way_u64(
            syms,
            lane_byte_offs,
            raw_bits,
            luts,
            max_ebits,
            dst_ordered,
        )
    } {
        return;
    }
    if max_ebits == 0 {
        for (dst, &s) in dst_ordered.iter_mut().zip(syms.iter()) {
            *dst = luts.lo[usize::from(s)];
        }
        return;
    }
    let raw_ptr = raw_bits.as_ptr();
    let (mut bo0, mut bo1, mut bo2, mut bo3) = (
        lane_byte_offs[0] * 8,
        lane_byte_offs[1] * 8,
        lane_byte_offs[2] * 8,
        lane_byte_offs[3] * 8,
    );
    let quads = blen / 4;
    if max_ebits <= 57 {
        // SAFETY: Caller guarantees `raw_bits` has >= 16 bytes trailing slack and `dst_ordered.len() == blen`.
        unsafe {
            for q in 0..quads {
                let base = q * 4;
                let s0 = usize::from(*syms.get_unchecked(base));
                let s1 = usize::from(*syms.get_unchecked(base + 1));
                let s2 = usize::from(*syms.get_unchecked(base + 2));
                let s3 = usize::from(*syms.get_unchecked(base + 3));
                let w0 = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                let w1 = raw_ptr.add(bo1 >> 3).cast::<u64>().read_unaligned();
                let w2 = raw_ptr.add(bo2 >> 3).cast::<u64>().read_unaligned();
                let w3 = raw_ptr.add(bo3 >> 3).cast::<u64>().read_unaligned();
                *dst_ordered.get_unchecked_mut(base) = luts
                    .lo
                    .get_unchecked(s0)
                    .wrapping_add((w0 >> (bo0 & 7)) & *luts.mask.get_unchecked(s0));
                *dst_ordered.get_unchecked_mut(base + 1) = luts
                    .lo
                    .get_unchecked(s1)
                    .wrapping_add((w1 >> (bo1 & 7)) & *luts.mask.get_unchecked(s1));
                *dst_ordered.get_unchecked_mut(base + 2) = luts
                    .lo
                    .get_unchecked(s2)
                    .wrapping_add((w2 >> (bo2 & 7)) & *luts.mask.get_unchecked(s2));
                *dst_ordered.get_unchecked_mut(base + 3) = luts
                    .lo
                    .get_unchecked(s3)
                    .wrapping_add((w3 >> (bo3 & 7)) & *luts.mask.get_unchecked(s3));
                bo0 += usize::from(*luts.eb.get_unchecked(s0));
                bo1 += usize::from(*luts.eb.get_unchecked(s1));
                bo2 += usize::from(*luts.eb.get_unchecked(s2));
                bo3 += usize::from(*luts.eb.get_unchecked(s3));
            }
            for i in (quads * 4)..blen {
                let s = usize::from(*syms.get_unchecked(i));
                let w = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                *dst_ordered.get_unchecked_mut(i) = luts
                    .lo
                    .get_unchecked(s)
                    .wrapping_add((w >> (bo0 & 7)) & *luts.mask.get_unchecked(s));
                bo0 += usize::from(*luts.eb.get_unchecked(s));
            }
        }
    } else {
        // SAFETY: Caller guarantees `raw_bits` has >= 16 bytes trailing slack for u128 unaligned reads.
        unsafe {
            for q in 0..quads {
                let base = q * 4;
                let s0 = usize::from(*syms.get_unchecked(base));
                let s1 = usize::from(*syms.get_unchecked(base + 1));
                let s2 = usize::from(*syms.get_unchecked(base + 2));
                let s3 = usize::from(*syms.get_unchecked(base + 3));
                let w0 = raw_ptr.add(bo0 >> 3).cast::<u128>().read_unaligned();
                let w1 = raw_ptr.add(bo1 >> 3).cast::<u128>().read_unaligned();
                let w2 = raw_ptr.add(bo2 >> 3).cast::<u128>().read_unaligned();
                let w3 = raw_ptr.add(bo3 >> 3).cast::<u128>().read_unaligned();
                *dst_ordered.get_unchecked_mut(base) = luts
                    .lo
                    .get_unchecked(s0)
                    .wrapping_add(((w0 >> (bo0 & 7)) as u64) & *luts.mask.get_unchecked(s0));
                *dst_ordered.get_unchecked_mut(base + 1) = luts
                    .lo
                    .get_unchecked(s1)
                    .wrapping_add(((w1 >> (bo1 & 7)) as u64) & *luts.mask.get_unchecked(s1));
                *dst_ordered.get_unchecked_mut(base + 2) = luts
                    .lo
                    .get_unchecked(s2)
                    .wrapping_add(((w2 >> (bo2 & 7)) as u64) & *luts.mask.get_unchecked(s2));
                *dst_ordered.get_unchecked_mut(base + 3) = luts
                    .lo
                    .get_unchecked(s3)
                    .wrapping_add(((w3 >> (bo3 & 7)) as u64) & *luts.mask.get_unchecked(s3));
                bo0 += usize::from(*luts.eb.get_unchecked(s0));
                bo1 += usize::from(*luts.eb.get_unchecked(s1));
                bo2 += usize::from(*luts.eb.get_unchecked(s2));
                bo3 += usize::from(*luts.eb.get_unchecked(s3));
            }
            for i in (quads * 4)..blen {
                let s = usize::from(*syms.get_unchecked(i));
                let w = raw_ptr.add(bo0 >> 3).cast::<u128>().read_unaligned();
                *dst_ordered.get_unchecked_mut(i) = luts
                    .lo
                    .get_unchecked(s)
                    .wrapping_add(((w >> (bo0 & 7)) as u64) & *luts.mask.get_unchecked(s));
                bo0 += usize::from(*luts.eb.get_unchecked(s));
            }
        }
    }
}

/// Fused 4-way branchless block unpack directly into `f64`.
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
    let blen = syms.len();
    debug_assert_eq!(dst.len(), blen);
    // SAFETY: Caller upholds `unpack_block_4way_f64` preconditions.
    if unsafe {
        crate::simd::try_unpack_4way_f64(syms, lane_byte_offs, raw_bits, luts, max_ebits, tz, dst)
    } {
        return;
    }
    let width_mask = u64::MAX >> tz;
    let top_bit = 1u64 << (63 - tz);
    if max_ebits == 0 {
        if tz == 0 {
            for (d, &s) in dst.iter_mut().zip(syms.iter()) {
                *d = ordered_to_f64_tz0(luts.lo[usize::from(s)]);
            }
        } else {
            for (d, &s) in dst.iter_mut().zip(syms.iter()) {
                *d = ordered_quant_to_f64(luts.lo[usize::from(s)], tz, width_mask, top_bit);
            }
        }
        return;
    }
    let raw_ptr = raw_bits.as_ptr();
    let (mut bo0, mut bo1, mut bo2, mut bo3) = (
        lane_byte_offs[0] * 8,
        lane_byte_offs[1] * 8,
        lane_byte_offs[2] * 8,
        lane_byte_offs[3] * 8,
    );
    let quads = blen / 4;
    if tz == 0 && max_ebits <= 57 {
        // SAFETY: Caller guarantees `raw_bits` has >= 16 bytes trailing slack.
        unsafe {
            for q in 0..quads {
                let base = q * 4;
                let s0 = usize::from(*syms.get_unchecked(base));
                let s1 = usize::from(*syms.get_unchecked(base + 1));
                let s2 = usize::from(*syms.get_unchecked(base + 2));
                let s3 = usize::from(*syms.get_unchecked(base + 3));
                let w0 = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                let w1 = raw_ptr.add(bo1 >> 3).cast::<u64>().read_unaligned();
                let w2 = raw_ptr.add(bo2 >> 3).cast::<u64>().read_unaligned();
                let w3 = raw_ptr.add(bo3 >> 3).cast::<u64>().read_unaligned();
                let u0 = luts
                    .lo
                    .get_unchecked(s0)
                    .wrapping_add((w0 >> (bo0 & 7)) & *luts.mask.get_unchecked(s0));
                let u1 = luts
                    .lo
                    .get_unchecked(s1)
                    .wrapping_add((w1 >> (bo1 & 7)) & *luts.mask.get_unchecked(s1));
                let u2 = luts
                    .lo
                    .get_unchecked(s2)
                    .wrapping_add((w2 >> (bo2 & 7)) & *luts.mask.get_unchecked(s2));
                let u3 = luts
                    .lo
                    .get_unchecked(s3)
                    .wrapping_add((w3 >> (bo3 & 7)) & *luts.mask.get_unchecked(s3));
                bo0 += usize::from(*luts.eb.get_unchecked(s0));
                bo1 += usize::from(*luts.eb.get_unchecked(s1));
                bo2 += usize::from(*luts.eb.get_unchecked(s2));
                bo3 += usize::from(*luts.eb.get_unchecked(s3));
                *dst.get_unchecked_mut(base) = ordered_to_f64_tz0(u0);
                *dst.get_unchecked_mut(base + 1) = ordered_to_f64_tz0(u1);
                *dst.get_unchecked_mut(base + 2) = ordered_to_f64_tz0(u2);
                *dst.get_unchecked_mut(base + 3) = ordered_to_f64_tz0(u3);
            }
            for i in (quads * 4)..blen {
                let s = usize::from(*syms.get_unchecked(i));
                let w = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                let u = luts
                    .lo
                    .get_unchecked(s)
                    .wrapping_add((w >> (bo0 & 7)) & *luts.mask.get_unchecked(s));
                bo0 += usize::from(*luts.eb.get_unchecked(s));
                *dst.get_unchecked_mut(i) = ordered_to_f64_tz0(u);
            }
        }
    } else if max_ebits <= 57 {
        // SAFETY: Caller guarantees `raw_bits` has >= 16 bytes trailing slack.
        unsafe {
            for q in 0..quads {
                let base = q * 4;
                let s0 = usize::from(*syms.get_unchecked(base));
                let s1 = usize::from(*syms.get_unchecked(base + 1));
                let s2 = usize::from(*syms.get_unchecked(base + 2));
                let s3 = usize::from(*syms.get_unchecked(base + 3));
                let w0 = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                let w1 = raw_ptr.add(bo1 >> 3).cast::<u64>().read_unaligned();
                let w2 = raw_ptr.add(bo2 >> 3).cast::<u64>().read_unaligned();
                let w3 = raw_ptr.add(bo3 >> 3).cast::<u64>().read_unaligned();
                let u0 = luts
                    .lo
                    .get_unchecked(s0)
                    .wrapping_add((w0 >> (bo0 & 7)) & *luts.mask.get_unchecked(s0));
                let u1 = luts
                    .lo
                    .get_unchecked(s1)
                    .wrapping_add((w1 >> (bo1 & 7)) & *luts.mask.get_unchecked(s1));
                let u2 = luts
                    .lo
                    .get_unchecked(s2)
                    .wrapping_add((w2 >> (bo2 & 7)) & *luts.mask.get_unchecked(s2));
                let u3 = luts
                    .lo
                    .get_unchecked(s3)
                    .wrapping_add((w3 >> (bo3 & 7)) & *luts.mask.get_unchecked(s3));
                bo0 += usize::from(*luts.eb.get_unchecked(s0));
                bo1 += usize::from(*luts.eb.get_unchecked(s1));
                bo2 += usize::from(*luts.eb.get_unchecked(s2));
                bo3 += usize::from(*luts.eb.get_unchecked(s3));
                *dst.get_unchecked_mut(base) = ordered_quant_to_f64(u0, tz, width_mask, top_bit);
                *dst.get_unchecked_mut(base + 1) =
                    ordered_quant_to_f64(u1, tz, width_mask, top_bit);
                *dst.get_unchecked_mut(base + 2) =
                    ordered_quant_to_f64(u2, tz, width_mask, top_bit);
                *dst.get_unchecked_mut(base + 3) =
                    ordered_quant_to_f64(u3, tz, width_mask, top_bit);
            }
            for i in (quads * 4)..blen {
                let s = usize::from(*syms.get_unchecked(i));
                let w = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                let u = luts
                    .lo
                    .get_unchecked(s)
                    .wrapping_add((w >> (bo0 & 7)) & *luts.mask.get_unchecked(s));
                bo0 += usize::from(*luts.eb.get_unchecked(s));
                *dst.get_unchecked_mut(i) = ordered_quant_to_f64(u, tz, width_mask, top_bit);
            }
        }
    } else {
        let mut scratch = vec![0u64; blen];
        // SAFETY: Same preconditions as caller.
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
        for (d, &q) in dst.iter_mut().zip(&scratch) {
            *d = ordered_quant_to_f64(q, tz, width_mask, top_bit);
        }
    }
}

/// Fused 4-way branchless block unpack directly into `i64` (unbiasing `^ (1 << 63)` in registers).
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
    let blen = syms.len();
    debug_assert_eq!(dst.len(), blen);
    // SAFETY: Caller upholds `unpack_block_4way_i64` preconditions.
    if unsafe {
        crate::simd::try_unpack_4way_i64(syms, lane_byte_offs, raw_bits, luts, max_ebits, dst)
    } {
        return;
    }
    if max_ebits == 0 {
        for (d, &s) in dst.iter_mut().zip(syms.iter()) {
            *d = (luts.lo[usize::from(s)] ^ (1u64 << 63)) as i64;
        }
        return;
    }
    let raw_ptr = raw_bits.as_ptr();
    let (mut bo0, mut bo1, mut bo2, mut bo3) = (
        lane_byte_offs[0] * 8,
        lane_byte_offs[1] * 8,
        lane_byte_offs[2] * 8,
        lane_byte_offs[3] * 8,
    );
    let quads = blen / 4;
    if max_ebits <= 57 {
        // SAFETY: Caller guarantees `raw_bits` has >= 16 bytes trailing slack.
        unsafe {
            for q in 0..quads {
                let base = q * 4;
                let s0 = usize::from(*syms.get_unchecked(base));
                let s1 = usize::from(*syms.get_unchecked(base + 1));
                let s2 = usize::from(*syms.get_unchecked(base + 2));
                let s3 = usize::from(*syms.get_unchecked(base + 3));
                let w0 = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                let w1 = raw_ptr.add(bo1 >> 3).cast::<u64>().read_unaligned();
                let w2 = raw_ptr.add(bo2 >> 3).cast::<u64>().read_unaligned();
                let w3 = raw_ptr.add(bo3 >> 3).cast::<u64>().read_unaligned();
                let u0 = luts
                    .lo
                    .get_unchecked(s0)
                    .wrapping_add((w0 >> (bo0 & 7)) & *luts.mask.get_unchecked(s0));
                let u1 = luts
                    .lo
                    .get_unchecked(s1)
                    .wrapping_add((w1 >> (bo1 & 7)) & *luts.mask.get_unchecked(s1));
                let u2 = luts
                    .lo
                    .get_unchecked(s2)
                    .wrapping_add((w2 >> (bo2 & 7)) & *luts.mask.get_unchecked(s2));
                let u3 = luts
                    .lo
                    .get_unchecked(s3)
                    .wrapping_add((w3 >> (bo3 & 7)) & *luts.mask.get_unchecked(s3));
                bo0 += usize::from(*luts.eb.get_unchecked(s0));
                bo1 += usize::from(*luts.eb.get_unchecked(s1));
                bo2 += usize::from(*luts.eb.get_unchecked(s2));
                bo3 += usize::from(*luts.eb.get_unchecked(s3));
                *dst.get_unchecked_mut(base) = (u0 ^ (1u64 << 63)) as i64;
                *dst.get_unchecked_mut(base + 1) = (u1 ^ (1u64 << 63)) as i64;
                *dst.get_unchecked_mut(base + 2) = (u2 ^ (1u64 << 63)) as i64;
                *dst.get_unchecked_mut(base + 3) = (u3 ^ (1u64 << 63)) as i64;
            }
            for i in (quads * 4)..blen {
                let s = usize::from(*syms.get_unchecked(i));
                let w = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                let u = luts
                    .lo
                    .get_unchecked(s)
                    .wrapping_add((w >> (bo0 & 7)) & *luts.mask.get_unchecked(s));
                bo0 += usize::from(*luts.eb.get_unchecked(s));
                *dst.get_unchecked_mut(i) = (u ^ (1u64 << 63)) as i64;
            }
        }
    } else {
        let mut scratch = vec![0u64; blen];
        // SAFETY: Same preconditions as caller.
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
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;
    use crate::pack::pack_4way_from_ordered;

    #[test]
    fn typed_decode_across_word_boundaries() {
        for width in [1, 7, 28, 56, 57, 58, 63, 64] {
            let mask = u64::MAX >> (64 - width);
            let lowers = [0, 1];
            let widths = [0, width];
            let luts = DecodeLuts::from_slices(&lowers, &widths);
            let values: Vec<_> = (0..259u64)
                .map(|i| match i % 9 {
                    0..=2 => 0,
                    3 => mask,
                    4 => mask.saturating_add(1),
                    _ => i.wrapping_mul(0x9e37_79b9_7f4a_7c15) & mask,
                })
                .collect();
            for size in [1, 3, 4, 7, 16, 19, 32, 63, 8192] {
                let (ids, offsets, raw) = pack_4way_from_ordered(&values, &lowers, &widths, size);
                for (b, (block, syms)) in values.chunks(size).zip(ids.chunks(size)).enumerate() {
                    let starts = read_lane_offsets(&offsets, b);
                    let mut u = vec![0; block.len()];
                    let mut s = vec![0; block.len()];
                    let mut f = vec![0.0; block.len()];
                    // SAFETY: The encoder supplied offsets, IDs, and 16 bytes of slack.
                    unsafe {
                        unpack_block_4way_u64(syms, starts, &raw, &luts, width, &mut u);
                        unpack_block_4way_i64(syms, starts, &raw, &luts, width, &mut s);
                        unpack_block_4way_f64(syms, starts, &raw, &luts, width, 0, &mut f);
                    }
                    assert_eq!(u, block);
                    for (i, &v) in block.iter().enumerate() {
                        assert_eq!(s[i], (v ^ (1u64 << 63)) as i64);
                        assert_eq!(f[i].to_bits(), ordered_to_f64_tz0(v).to_bits());
                    }
                }
            }
        }
    }
}
