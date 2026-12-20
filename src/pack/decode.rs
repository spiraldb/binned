// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Lookup tables, lane offsets and typed block decoders.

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
    let offsets = &raw_lane_offsets[base..base + 16];
    core::array::from_fn(|lane| {
        let i = lane * 4;
        u32::from_le_bytes([offsets[i], offsets[i + 1], offsets[i + 2], offsets[i + 3]]) as usize
    })
}

// An unaligned field can start seven bits into the first byte.
pub(crate) const MAX_SINGLE_WORD_BITS: u8 = 64 - 7;

/// Read the four interleaved lanes, leaving mask selection and conversion to the caller.
///
/// # Safety
///
/// Same buffer and width requirements as [`unpack_block_4way_u64`], with nonzero `max_ebits`.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "specialize the loop for the caller's CPU features"
)]
pub(crate) unsafe fn unpack_lanes<T>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    widths: &[u8; 256],
    max_ebits: u8,
    dst: &mut [T],
    decode: impl Fn(usize, u64) -> T,
) {
    // Specialize before entering the loop so the four bit cursors can stay in registers.
    // SAFETY: The caller guarantees the lane bounds and padding. The narrow
    // load covers up to 57 bits even at the last bit of a byte.
    unsafe {
        if max_ebits <= MAX_SINGLE_WORD_BITS {
            unpack_fixed::<false, _>(
                syms,
                &mut lane_byte_offs.map(|offset| offset * 8),
                raw_bits,
                widths,
                dst,
                decode,
            );
        } else {
            unpack_fixed::<true, _>(
                syms,
                &mut lane_byte_offs.map(|offset| offset * 8),
                raw_bits,
                widths,
                dst,
                decode,
            );
        }
    }
}

/// Advance the four bit cursors. Only the last chunk may end with a partial quad.
///
/// # Safety
///
/// The cursors must address valid lanes with 16 bytes of trailing padding.
/// Every symbol's width must fit in 64 bits, or 57 when `WIDE` is false.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "keep BMI2 extraction in the target-feature caller"
)]
pub(crate) unsafe fn unpack_fixed<const WIDE: bool, T>(
    syms: &[u8],
    bits: &mut [usize; 4],
    raw_bits: &[u8],
    widths: &[u8; 256],
    dst: &mut [T],
    decode: impl Fn(usize, u64) -> T,
) {
    let mut read = |s: u8, lane: usize| {
        let i = usize::from(s);
        let bit = bits[lane];
        bits[lane] += usize::from(widths[i]);
        // SAFETY: The caller guarantees valid cursors and 16 bytes of padding.
        let word = unsafe {
            let ptr = raw_bits.as_ptr().add(bit >> 3);
            if WIDE {
                (ptr.cast::<u128>().read_unaligned() >> (bit & 7)) as u64
            } else {
                ptr.cast::<u64>().read_unaligned() >> (bit & 7)
            }
        };
        decode(i, word)
    };
    let (quads, tail) = syms.as_chunks::<4>();
    let (out, rest) = dst.as_chunks_mut::<4>();
    for (symbols, values) in quads.iter().zip(out) {
        for lane in 0..4 {
            values[lane] = read(symbols[lane], lane);
        }
    }
    // The packer appends the last one to three rows to lane zero.
    for (&s, value) in tail.iter().zip(rest) {
        *value = read(s, 0);
    }
}

/// The portable reader, and the reference for the SIMD tests.
#[inline]
pub(crate) unsafe fn unpack_scalar<T>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: &mut [T],
    convert: impl Fn(u64) -> T,
) {
    if max_ebits == 0 {
        for (value, &s) in dst.iter_mut().zip(syms) {
            *value = convert(luts.lo[usize::from(s)]);
        }
        return;
    }
    // SAFETY: The public unpacker guarantees the lane bounds and padding.
    unsafe {
        unpack_lanes(
            syms,
            lane_byte_offs,
            raw_bits,
            &luts.eb,
            max_ebits,
            dst,
            |i, word| convert(luts.lo[i].wrapping_add(word & luts.mask[i])),
        );
    }
}

/// Unpacks one 4-way interleaved block of `syms` into `dst_ordered` (`u64` ordered values).
///
/// # Safety
///
/// The destination must have one element per symbol. Each symbol's bit width must
/// be at most `max_ebits <= 64`. For nonzero `max_ebits`, the offsets must address
/// the four encoded lanes in `raw_bits`, with 16 readable bytes after the last
/// lane. The bit positions, including the starting offsets, must fit in `usize`.
pub unsafe fn unpack_block_4way_u64(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst_ordered: &mut [u64],
) {
    debug_assert_eq!(dst_ordered.len(), syms.len());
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
    // SAFETY: The same lane and output bounds apply to the scalar fallback.
    unsafe {
        unpack_scalar(
            syms,
            lane_byte_offs,
            raw_bits,
            luts,
            max_ebits,
            dst_ordered,
            core::convert::identity,
        );
    }
}

/// Decode a four-lane block directly into `f64` values.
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
    debug_assert_eq!(dst.len(), syms.len());
    // SAFETY: Caller upholds `unpack_block_4way_f64` preconditions.
    if unsafe {
        crate::simd::try_unpack_4way_f64(syms, lane_byte_offs, raw_bits, luts, max_ebits, tz, dst)
    } {
        return;
    }
    // SAFETY: The same lane and output bounds apply to the scalar fallback.
    unsafe {
        if tz == 0 {
            unpack_scalar(
                syms,
                lane_byte_offs,
                raw_bits,
                luts,
                max_ebits,
                dst,
                ordered_to_f64_tz0,
            );
        } else {
            let width_mask = u64::MAX >> tz;
            let top_bit = 1u64 << (63 - tz);
            unpack_scalar(syms, lane_byte_offs, raw_bits, luts, max_ebits, dst, |q| {
                ordered_quant_to_f64(q, tz, width_mask, top_bit)
            });
        }
    }
}

/// Decode a four-lane block into `u32` values. Each row is the low 32 bits of its `u64` value,
/// as if decoded with [`unpack_block_4way_u64`] and truncated.
///
/// # Safety
///
/// Same preconditions as [`unpack_block_4way_u64`].
pub unsafe fn unpack_block_4way_u32(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: &mut [u32],
) {
    debug_assert_eq!(dst.len(), syms.len());
    // SAFETY: Caller upholds `unpack_block_4way_u64` preconditions.
    if unsafe {
        crate::simd::try_unpack_4way_u32(syms, lane_byte_offs, raw_bits, luts, max_ebits, dst)
    } {
        return;
    }
    // SAFETY: The same lane and output bounds apply to the scalar fallback.
    unsafe {
        unpack_scalar(syms, lane_byte_offs, raw_bits, luts, max_ebits, dst, |u| {
            u as u32
        });
    }
}

/// Decode a four-lane block into `u16` values. Each row is the low 16 bits of its `u64` value,
/// as if decoded with [`unpack_block_4way_u64`] and truncated.
///
/// # Safety
///
/// Same preconditions as [`unpack_block_4way_u64`].
pub unsafe fn unpack_block_4way_u16(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: &mut [u16],
) {
    debug_assert_eq!(dst.len(), syms.len());
    // SAFETY: Caller upholds `unpack_block_4way_u64` preconditions.
    if unsafe {
        crate::simd::try_unpack_4way_u16(syms, lane_byte_offs, raw_bits, luts, max_ebits, dst)
    } {
        return;
    }
    // SAFETY: The same lane and output bounds apply to the scalar fallback.
    unsafe {
        unpack_scalar(syms, lane_byte_offs, raw_bits, luts, max_ebits, dst, |u| {
            u as u16
        });
    }
}

/// Decode a four-lane block directly into `i64` values, undoing the sign-bit bias.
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
    debug_assert_eq!(dst.len(), syms.len());
    // SAFETY: Caller upholds `unpack_block_4way_i64` preconditions.
    if unsafe {
        crate::simd::try_unpack_4way_i64(syms, lane_byte_offs, raw_bits, luts, max_ebits, dst)
    } {
        return;
    }
    // SAFETY: The same lane and output bounds apply to the scalar fallback.
    unsafe {
        unpack_scalar(syms, lane_byte_offs, raw_bits, luts, max_ebits, dst, |u| {
            (u ^ (1 << 63)) as i64
        });
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::*;
    use crate::pack::pack_4way_from_ordered;

    #[test]
    fn float_chunks_keep_bit_offsets_across_width_changes() {
        // Place an occasional wide value in an otherwise narrow stream. None
        // of the lanes is byte aligned when the first chunk ends.
        for wide_bins in 1..=3 {
            let mut widths = [3, 4, 0, 0, 0];
            widths[2..2 + wide_bins].fill(63);
            let lowers = [0, 8, 24, 1 << 63, u64::MAX];
            let mut luts = DecodeLuts::from_slices(&lowers, &widths);
            let mut values: Vec<u64> = (0..1027).map(|i| i % 8).collect();
            values[..12].fill(9);
            values[257] = (1 << 62) + 24;
            values[1026] = (1 << 62) + 25;
            let (mut ids, offsets, raw) =
                pack_4way_from_ordered(&values, &lowers, &widths, values.len());
            // A high symbol ID must also trigger the wide reader.
            luts.lo.swap(2, 255);
            luts.eb.swap(2, 255);
            luts.mask.swap(2, 255);
            for id in &mut ids {
                if *id == 2 {
                    *id = 255;
                }
            }
            let mut out = vec![0.0; values.len()];
            // SAFETY: The encoder supplied the offsets and padded lanes.
            unsafe {
                unpack_block_4way_f64(
                    &ids,
                    read_lane_offsets(&offsets, 0),
                    &raw,
                    &luts,
                    63,
                    0,
                    &mut out,
                );
            }
            for (value, got) in values.iter().zip(out) {
                assert_eq!(got.to_bits(), ordered_to_f64_tz0(*value).to_bits());
            }
        }
    }

    #[test]
    fn shifted_floats_match_scalar_at_the_word_boundary() {
        for width in [57, 58, 63] {
            let tz = 64 - width;
            let mask = u64::MAX >> tz;
            let top = 1 << (width - 1);
            let values = [0, mask, top, 1, mask - 1, top - 1, 17, 42, mask, top, 0];
            let luts = DecodeLuts::from_slices(&[0], &[width]);
            let (ids, offsets, raw) = pack_4way_from_ordered(&values, &[0], &[width], values.len());
            let starts = read_lane_offsets(&offsets, 0);
            let mut floats = vec![0.0; values.len()];
            let mut scalar = vec![0; values.len()];
            // SAFETY: The packer supplied valid, padded lanes. Both outputs have one slot per ID.
            unsafe {
                unpack_scalar(
                    &ids,
                    starts,
                    &raw,
                    &luts,
                    width,
                    &mut scalar,
                    core::convert::identity,
                );
                unpack_block_4way_f64(&ids, starts, &raw, &luts, width, tz, &mut floats);
            }
            assert_eq!(scalar, values);
            for (q, decoded) in values.into_iter().zip(floats) {
                assert_eq!(
                    decoded.to_bits(),
                    ordered_quant_to_f64(q, tz, mask, top).to_bits()
                );
            }
        }
    }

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
            for size in [1, 3, 4, 7, 16, 19, 32, 63, 64, 127, 128, 129, 8192] {
                let (ids, offsets, raw) = pack_4way_from_ordered(&values, &lowers, &widths, size);
                for (b, (block, syms)) in values.chunks(size).zip(ids.chunks(size)).enumerate() {
                    let starts = read_lane_offsets(&offsets, b);
                    let mut u = vec![0; block.len()];
                    let mut s = vec![0; block.len()];
                    let mut f = vec![0.0; block.len()];
                    let mut narrow = vec![0u32; block.len()];
                    let mut short = vec![0u16; block.len()];
                    // SAFETY: The encoder supplied offsets, IDs, and 16 bytes of slack.
                    unsafe {
                        unpack_block_4way_u32(syms, starts, &raw, &luts, width, &mut narrow);
                        unpack_block_4way_u16(syms, starts, &raw, &luts, width, &mut short);
                        unpack_block_4way_u64(syms, starts, &raw, &luts, width, &mut u);
                        unpack_block_4way_i64(syms, starts, &raw, &luts, width, &mut s);
                        unpack_block_4way_f64(syms, starts, &raw, &luts, width, 0, &mut f);
                    }
                    assert_eq!(u, block);
                    for (i, &v) in block.iter().enumerate() {
                        assert_eq!(narrow[i], v as u32);
                        assert_eq!(short[i], v as u16);
                        assert_eq!(s[i], (v ^ (1u64 << 63)) as i64);
                        assert_eq!(f[i].to_bits(), ordered_to_f64_tz0(v).to_bits());
                    }
                }
            }
        }
    }
}
