// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Lookup tables, lane offsets and typed block decoders.

use crate::float::ordered_quant_to_f32;
use crate::float::ordered_quant_to_f64;
use crate::float::ordered_to_f64_tz0;
use crate::simd::Narrow;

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
#[cfg(all(
    not(miri),
    any(
        target_arch = "x86_64",
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        )
    )
))]
pub(crate) const MAX_U32_BITS: u8 = 32 - 7;
pub(crate) const MAX_SINGLE_WORD_BITS: u8 = 64 - 7;

// Only choose the sparse loop when at least half of four evenly spaced
// probes are singleton runs. It still checks each chunk before skipping reads.
#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
#[inline]
pub(crate) fn prefer_singleton_loop(syms: &[u8], widths: &[u8]) -> bool {
    if syms.len() < 128 {
        return false;
    }
    let (chunks, _) = syms.as_chunks::<16>();
    let last = syms.len() - 16;
    [0, last / 3, 2 * last / 3, last]
        .iter()
        .filter(|&&at| chunks[at / 16].iter().all(|&s| widths[usize::from(s)] == 0))
        .count()
        >= 2
}

// Two separated probes keep dispatch cheap and avoid selecting the
// all-wide loop for isolated outliers. Incorrect guesses only affect
// speed: a wide read can handle any width, and the mixed loop checks
// every group independently.
#[cfg(any(test, all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
#[inline]
pub(crate) fn prefer_wide_loop(ids: &[u8], widths: &[u8]) -> bool {
    ids.len() >= 256
        && widths[usize::from(ids[0])] > MAX_SINGLE_WORD_BITS
        && widths[usize::from(ids[ids.len() / 2])] > MAX_SINGLE_WORD_BITS
}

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

// A prefix can reject a block cheaply. Always verify the full ID range
// before using a register table that omits any upper entries.
#[cfg(all(
    not(miri),
    any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    )
))]
#[inline]
pub(crate) fn ids_below(ids: &[u8], limit: u8) -> bool {
    ids.len() >= 256
        && ids[..8].iter().all(|&id| id < limit)
        && ids.iter().copied().max().is_some_and(|id| id < limit)
}

// Different lower bounds can still share a bit cursor. Check the table
// prefix through the largest ID used by this block. A gap with a different
// width is a conservative miss. A narrow integer gather with a small table
// is already faster on the measured NEON target.
#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
#[inline]
pub(crate) fn uniform_width(ids: &[u8], widths: &[u8], max: u8, float: bool) -> bool {
    if ids.len() < 256
        || !(1..=MAX_SINGLE_WORD_BITS).contains(&max)
        || widths.first() != Some(&max)
        || widths.get(1) != Some(&max)
        || (!float && max <= MAX_U32_BITS && widths.get(64) != Some(&max))
    {
        return false;
    }
    let end = usize::from(ids.iter().copied().max().unwrap_or(0));
    widths[..=end].iter().all(|&w| w == max)
}

/// A whole block in one bin needs just one lookup and one shared bit
/// cursor. Reject mixed IDs cheaply before comparing the full slices.
#[inline]
pub(crate) fn repeated_id(ids: &[u8]) -> Option<usize> {
    if ids.len() < 128 {
        return None;
    }
    let first = ids[0];
    (ids[..8] == [first; 8] && ids[ids.len() - 1] == first && ids[8..] == ids[..ids.len() - 8])
        .then_some(usize::from(first))
}

/// Decode a single-bin block. The width can be smaller than the global
/// bound, and a repeated ID does not imply repeated values.
#[inline(never)]
unsafe fn unpack_repeated<T: Copy>(
    lo: u64,
    eb: u8,
    mask: u64,
    offsets: [usize; 4],
    raw: &[u8],
    dst: &mut [T],
    convert: impl Fn(u64) -> T,
) {
    let width = usize::from(eb);
    if width == 0 {
        dst.fill(convert(lo));
        return;
    }

    let (quads, tail) = dst.as_chunks_mut::<4>();
    // SAFETY: Nonzero width implies valid lane starts. Every read below
    // starts at the byte containing a field and uses at most the 16 bytes
    // of slack provided by the caller.
    unsafe {
        let lanes = offsets.map(|off| raw.as_ptr().add(off));
        let read = |lane: *const u8, bit: usize, wide: bool| {
            let p = lane.add(bit >> 3);
            let word = if wide {
                (u128::from_le(p.cast::<u128>().read_unaligned()) >> (bit & 7)) as u64
            } else {
                u64::from_le(p.cast::<u64>().read_unaligned()) >> (bit & 7)
            };
            convert(lo.wrapping_add(word & mask))
        };
        let mut bit = 0;
        if width.is_multiple_of(8) {
            // All fields start on a byte boundary, even for width 64.
            let stride = width / 8;
            for (i, quad) in quads.iter_mut().enumerate() {
                for lane in 0..4 {
                    let p = lanes[lane].add(i * stride);
                    let word = u64::from_le(p.cast::<u64>().read_unaligned());
                    quad[lane] = convert(lo.wrapping_add(word & mask));
                }
            }
            bit = quads.len() * width;
        } else {
            // Each pair shares its position calculation across four lanes.
            let decode_quad = |out: &mut [T; 4], at, wide| {
                for lane in 0..4 {
                    out[lane] = read(lanes[lane], at, wide);
                }
            };
            let (pairs, rest) = quads.as_chunks_mut::<2>();
            let wide = eb > MAX_SINGLE_WORD_BITS;
            if wide {
                for [a, b] in pairs {
                    decode_quad(a, bit, true);
                    decode_quad(b, bit + width, true);
                    bit += 2 * width;
                }
            } else {
                for [a, b] in pairs {
                    decode_quad(a, bit, false);
                    decode_quad(b, bit + width, false);
                    bit += 2 * width;
                }
            }
            for quad in rest {
                decode_quad(quad, bit, wide);
                bit += width;
            }
        }
        // As in the variable-width reader, the tail is entirely on lane 0.
        for slot in tail {
            *slot = read(lanes[0], bit, true);
            bit += width;
        }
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
    // Where AVX-512 decodes one-ID blocks faster, only zero-width fills skip it, so the scan
    // runs only when it can pay off.
    if (max_ebits == 0 || !crate::simd::vector_takes_repeated())
        && let Some(id) = repeated_id(syms)
    {
        // SAFETY: All IDs match and the caller supplies valid padded lanes.
        unsafe {
            unpack_repeated(
                luts.lo[id],
                luts.eb[id],
                luts.mask[id],
                lane_byte_offs,
                raw_bits,
                dst_ordered,
                core::convert::identity,
            );
        }
        return;
    }
    // SAFETY: One output slot per ID; every bit pattern is a valid value.
    if max_ebits == 0
        && unsafe {
            crate::simd::try_expand_dictionary(
                syms,
                luts,
                dst_ordered.as_mut_ptr().cast(),
                core::convert::identity,
            )
        }
    {
        return;
    }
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
    if (max_ebits == 0 || !crate::simd::vector_takes_repeated())
        && let Some(id) = repeated_id(syms)
    {
        // SAFETY: All IDs match and the caller supplies valid padded lanes and tz.
        unsafe {
            if tz == 0 {
                unpack_repeated(
                    luts.lo[id],
                    luts.eb[id],
                    luts.mask[id],
                    lane_byte_offs,
                    raw_bits,
                    dst,
                    ordered_to_f64_tz0,
                );
            } else {
                unpack_repeated(
                    luts.lo[id],
                    luts.eb[id],
                    luts.mask[id],
                    lane_byte_offs,
                    raw_bits,
                    dst,
                    |u| ordered_quant_to_f64(u, tz, u64::MAX >> tz, 1 << (63 - tz)),
                );
            }
        }
        return;
    }
    // SAFETY: One output slot per ID; every bit pattern is a valid value.
    if max_ebits == 0
        && unsafe {
            crate::simd::try_expand_dictionary(syms, luts, dst.as_mut_ptr().cast(), |u| {
                ordered_quant_to_f64(u, tz, u64::MAX >> tz, 1 << (63 - tz)).to_bits()
            })
        }
    {
        return;
    }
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

/// Decode a four-lane block directly into `f32` values.
///
/// # Safety
///
/// Same preconditions as [`unpack_block_4way_u64`], plus `tz <= 23`.
pub unsafe fn unpack_block_4way_f32(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    tz: u8,
    dst: &mut [f32],
) {
    debug_assert_eq!(dst.len(), syms.len());
    let width_mask = u32::MAX >> tz;
    let top_bit = 1u32 << (31 - tz);
    if (max_ebits == 0 || !crate::simd::vector_takes_repeated())
        && let Some(id) = repeated_id(syms)
    {
        // SAFETY: All IDs match and the caller supplies valid padded lanes and tz.
        unsafe {
            unpack_repeated(
                luts.lo[id],
                luts.eb[id],
                luts.mask[id],
                lane_byte_offs,
                raw_bits,
                dst,
                |u| ordered_quant_to_f32(u, tz, width_mask, top_bit),
            );
        }
        return;
    }
    // SAFETY: One output slot per ID; every bit pattern is a valid value.
    if max_ebits == 0
        && unsafe {
            crate::simd::try_expand_dictionary_u32(syms, luts, dst.as_mut_ptr().cast(), |u| {
                ordered_quant_to_f32(u, tz, width_mask, top_bit).to_bits()
            })
        }
    {
        return;
    }
    // SAFETY: Caller upholds `unpack_block_4way_f32` preconditions.
    if unsafe {
        crate::simd::try_unpack_4way_f32(syms, lane_byte_offs, raw_bits, luts, max_ebits, tz, dst)
    } {
        return;
    }
    // Fallback: unpack ordered `u32` (using SIMD narrow kernels where available), then invert
    // the order-preserving bijection in-place over the L1-hot block.
    // SAFETY: `f32` and `u32` have identical layout and every bit pattern is valid.
    let words =
        unsafe { core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u32>(), dst.len()) };
    // SAFETY: Same lane and output bounds apply to `unpack_block_4way_u32`.
    unsafe {
        unpack_block_4way_u32(syms, lane_byte_offs, raw_bits, luts, max_ebits, words);
    }
    if tz == 0 {
        for q in words {
            let u = *q;
            let mask = (((u ^ (1u32 << 31)) as i32) >> 31) as u32 | (1u32 << 31);
            *q = u ^ mask;
        }
    } else {
        for q in words {
            let u = *q;
            let mask = if (u & top_bit) == 0 {
                width_mask
            } else {
                top_bit
            };
            *q = (u ^ mask) << tz;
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
    // SAFETY: Caller upholds `unpack_block_4way_u64` preconditions.
    unsafe { unpack_narrow(syms, lane_byte_offs, raw_bits, luts, max_ebits, dst) }
}

/// Decode a four-lane block into `i32` values. Each row is the low 32 bits of its `u64` value
/// with bit 31 flipped, which undoes ordering signed values by flipping their sign bit.
///
/// # Safety
///
/// Same preconditions as [`unpack_block_4way_u64`].
pub unsafe fn unpack_block_4way_i32(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: &mut [i32],
) {
    // SAFETY: Caller upholds `unpack_block_4way_u64` preconditions.
    unsafe { unpack_narrow(syms, lane_byte_offs, raw_bits, luts, max_ebits, dst) }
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
    // SAFETY: Caller upholds `unpack_block_4way_u64` preconditions.
    unsafe { unpack_narrow(syms, lane_byte_offs, raw_bits, luts, max_ebits, dst) }
}

/// Decode a four-lane block into `i16` values. Each row is the low 16 bits of its `u64` value
/// with bit 15 flipped, which undoes ordering signed values by flipping their sign bit.
///
/// # Safety
///
/// Same preconditions as [`unpack_block_4way_u64`].
pub unsafe fn unpack_block_4way_i16(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: &mut [i16],
) {
    // SAFETY: Caller upholds `unpack_block_4way_u64` preconditions.
    unsafe { unpack_narrow(syms, lane_byte_offs, raw_bits, luts, max_ebits, dst) }
}

/// Decodes a block into a narrow output, with a vector kernel where the CPU has one.
///
/// # Safety
///
/// Same preconditions as [`unpack_block_4way_u64`].
#[inline]
unsafe fn unpack_narrow<T: Narrow>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: &mut [T],
) {
    debug_assert_eq!(dst.len(), syms.len());
    if max_ebits == 0 {
        let handled = match size_of::<T>() {
            4 => {
                // SAFETY: `T` is 4-byte `u32` or `i32`; one output slot per ID.
                unsafe {
                    crate::simd::try_expand_dictionary_u32(
                        syms,
                        luts,
                        dst.as_mut_ptr().cast(),
                        |u| (u ^ T::SIGN) as u32,
                    )
                }
            }
            2 => {
                // SAFETY: `T` is 2-byte `u16` or `i16`; one output slot per ID.
                unsafe {
                    crate::simd::try_expand_dictionary_u16(
                        syms,
                        luts,
                        dst.as_mut_ptr().cast(),
                        |u| (u ^ T::SIGN) as u16,
                    )
                }
            }
            _ => false,
        };
        if handled {
            return;
        }
    }
    // SAFETY: Caller upholds `unpack_block_4way_u64` preconditions.
    if unsafe {
        crate::simd::try_unpack_4way_narrow(syms, lane_byte_offs, raw_bits, luts, max_ebits, dst)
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
            dst,
            T::narrow,
        );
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
    // Where AVX-512 decodes one-ID blocks faster, only zero-width fills skip it, so the scan
    // runs only when it can pay off.
    if (max_ebits == 0 || !crate::simd::vector_takes_repeated())
        && let Some(id) = repeated_id(syms)
    {
        // SAFETY: All IDs match and the caller supplies valid padded lanes.
        unsafe {
            // Toggling bit 63 is addition modulo 2^64. Apply it just once.
            unpack_repeated(
                luts.lo[id] ^ (1 << 63),
                luts.eb[id],
                luts.mask[id],
                lane_byte_offs,
                raw_bits,
                dst,
                |u| u as i64,
            );
        }
        return;
    }
    // SAFETY: One output slot per ID; every bit pattern is a valid value.
    if max_ebits == 0
        && unsafe {
            crate::simd::try_expand_dictionary(syms, luts, dst.as_mut_ptr().cast(), |u| {
                u ^ (1 << 63)
            })
        }
    {
        return;
    }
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
    use crate::pack::tests::two_bin_values;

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

    fn check_block(
        values: &[u64],
        ids: &[u8],
        starts: [usize; 4],
        raw: &[u8],
        luts: &DecodeLuts,
        max: u8,
        tz: u8,
    ) {
        let mut u = vec![0; values.len()];
        let mut s = vec![0; values.len()];
        let mut f = vec![0.0; values.len()];
        let mut f32_out = vec![0.0f32; values.len()];
        let mut narrow = vec![0u32; values.len()];
        let mut short = vec![0u16; values.len()];
        let tz32 = tz.min(crate::MAX_TZ_F32);
        // SAFETY: The packer supplied valid lanes and 16 bytes of padding
        // when max is nonzero. Every output has one slot per ID.
        unsafe {
            unpack_block_4way_u32(ids, starts, raw, luts, max, &mut narrow);
            unpack_block_4way_u16(ids, starts, raw, luts, max, &mut short);
            unpack_block_4way_u64(ids, starts, raw, luts, max, &mut u);
            unpack_block_4way_i64(ids, starts, raw, luts, max, &mut s);
            unpack_block_4way_f64(ids, starts, raw, luts, max, tz, &mut f);
            unpack_block_4way_f32(ids, starts, raw, luts, max, tz32, &mut f32_out);
        }
        assert_eq!(u, values);
        for (i, &v) in values.iter().enumerate() {
            assert_eq!(narrow[i], v as u32);
            assert_eq!(short[i], v as u16);
            assert_eq!(s[i], (v ^ (1 << 63)) as i64);
            let expected = ordered_quant_to_f64(v, tz, u64::MAX >> tz, 1 << (63 - tz));
            assert_eq!(f[i].to_bits(), expected.to_bits());
            let expected32 = ordered_quant_to_f32(v, tz32, u32::MAX >> tz32, 1 << (31 - tz32));
            assert_eq!(f32_out[i].to_bits(), expected32.to_bits());
        }
    }

    /// Packs `values` as one block, checks every decoder and returns the IDs.
    fn check_packed(values: &[u64], lowers: &[u64], widths: &[u8], max: u8, tzs: &[u8]) -> Vec<u8> {
        let luts = DecodeLuts::from_slices(lowers, widths);
        let (ids, offsets, raw) = pack_4way_from_ordered(values, lowers, widths, values.len());
        let starts = read_lane_offsets(&offsets, 0);
        for &tz in tzs {
            check_block(values, &ids, starts, &raw, &luts, max, tz);
        }
        ids
    }

    #[test]
    fn repeated_bin_all_widths_and_tails() {
        for width in 0..=64u8 {
            // Miri is slow, so it checks only the widths where the reader changes.
            if cfg!(miri) && ![0, 1, 7, 8, 56, 57, 58, 64].contains(&width) {
                continue;
            }
            let tz = (64 - width).min(52);
            let lo = if width == 64 { 0 } else { 73 };
            let mask = 1u64
                .checked_shl(u32::from(width))
                .unwrap_or(0)
                .wrapping_sub(1);
            let values: Vec<_> = (0..135u64)
                .map(|i| {
                    lo + (i.wrapping_mul(0x9e37_79b9_7f4a_7c15) & mask).min((u64::MAX >> tz) - lo)
                })
                .collect();
            let mut luts = DecodeLuts::from_slices(&[lo], &[width]);
            // A repeated ID need not be zero or the only bin in the table.
            luts.lo[255] = lo;
            luts.eb[255] = width;
            luts.mask[255] = mask;
            for n in 127..=135 {
                let (mut ids, offsets, raw) =
                    pack_4way_from_ordered(&values[..n], &[lo], &[width], n);
                ids.fill(255);
                let starts = if width == 0 {
                    [0; 4]
                } else {
                    read_lane_offsets(&offsets, 0)
                };
                check_block(&values[..n], &ids, starts, &raw, &luts, width, 0);
                check_block(&values[..n], &ids, starts, &raw, &luts, width, tz);
            }
        }
        let mut ids = [3; 257];
        assert_eq!(repeated_id(&ids), Some(3));
        for i in 0..ids.len() {
            ids[i] = 2;
            assert_eq!(repeated_id(&ids), None);
            ids[i] = 3;
        }
    }

    #[test]
    fn zero_width_dictionary_has_no_lane_data() {
        let lowers: [u64; 256] = core::array::from_fn(|i| (i as u64) << 56);
        let luts = DecodeLuts::from_slices(&lowers, &[0; 256]);
        let ids: [u8; 31] = core::array::from_fn(|i| (255 - 7 * i) as u8);
        let values = ids.map(|id| lowers[usize::from(id)]);
        for n in 0..=ids.len() {
            check_block(&values[..n], &ids[..n], [0; 4], &[], &luts, 0, 0);
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    #[test]
    fn same_width_distinct_bases_and_late_exceptions() {
        for width in 1..=MAX_SINGLE_WORD_BITS {
            let count = if width <= MAX_U32_BITS { 65 } else { 4 };
            let mut widths = vec![width; count];
            let lowers: Vec<_> = (0..count).map(|i| (i as u64 * 3) << width).collect();
            for mixed in [false, true] {
                if mixed {
                    widths[count - 1] -= 1;
                }
                let lut = DecodeLuts::from_slices(&lowers, &widths);
                for n in 256..264 {
                    // The sole different width can be the last symbol of a
                    // full quad or one of the fields appended to lane zero.
                    let values: Vec<_> = (0..n)
                        .map(|i| {
                            let id = if i == n - 1 {
                                count - 1
                            } else {
                                i % (count - 1)
                            };
                            lowers[id]
                                + ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) & lut.mask[id])
                        })
                        .collect();
                    let tzs = [0, (60 - width).min(19)];
                    let ids = check_packed(&values, &lowers, &widths, width, &tzs);
                    assert_eq!(uniform_width(&ids, &widths, width, true), !mixed);
                    assert_eq!(uniform_width(&ids, &widths, width, false), !mixed);
                }
            }
        }
    }

    #[test]
    fn register_dictionary_limits_and_tails() {
        let lo: [u64; 256] =
            core::array::from_fn(|i| (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let luts = DecodeLuts::from_slices(&lo, &[0; 256]);
        for count in [2, 4, 8, 9, 16, 17, 256] {
            let mut ids: [u8; 1040] = core::array::from_fn(|i| ((13 * i + i / 5) % count) as u8);
            // Miri is slow, so it checks every fifth length.
            let step = if cfg!(miri) { 5 } else { 1 };
            for n in (255..272).chain(1023..1040).step_by(step) {
                let values = ids.map(|id| lo[usize::from(id)]);
                for tz in [0, 7, 52] {
                    check_block(&values[..n], &ids[..n], [0; 4], &[], &luts, 0, tz);
                }
            }
            // A single ID outside the register table must never alias
            // a small ID, even when all early probes are in range.
            for id in [count as u8, 255] {
                ids[247] = id;
                let values = ids.map(|s| lo[usize::from(s)]);
                check_block(&values, &ids, [0; 4], &[], &luts, 0, 0);
            }
        }
    }

    #[test]
    fn register_float_tables_keep_four_independent_cursors() {
        let widths = [7, 57, 0, 39, 25, 0, 31, 3, 17];
        let lowers: [u64; 9] = core::array::from_fn(|i| (i as u64) << 59);
        let luts = DecodeLuts::from_slices(&lowers, &widths);
        for count in [4, 8, 9] {
            let values: [u64; 263] = core::array::from_fn(|i| {
                let id = (i * 11 + i / 3 + i / 7) % count;
                lowers[id] + ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) & luts.mask[id])
            });
            for n in 256..264 {
                check_packed(&values[..n], &lowers, &widths, 57, &[0, 1]);
            }
        }
    }

    #[test]
    fn wide_probes_are_only_a_hint() {
        let lowers = [0, 1 << 13];
        let widths = [13, 64];
        for n in 256..264 {
            for dense in [false, true] {
                // Force both probe positions to misrepresent the whole block.
                // This exercises both readers with unaligned 64-bit fields.
                let values: Vec<_> = (0..n)
                    .map(|i| {
                        if dense ^ (i == 0 || i == n / 2) {
                            u64::MAX - i as u64
                        } else {
                            i as u64
                        }
                    })
                    .collect();
                let ids = check_packed(&values, &lowers, &widths, 64, &[0]);
                assert_eq!(prefer_wide_loop(&ids, &widths), !dense);
            }
        }
    }

    #[test]
    fn narrow_fields_at_bit_seven_and_all_chunk_tails() {
        // End the first chunk seven bits into a byte in every lane.
        // Follow with four full fields per lane, then mix widths and IDs.
        for width in [MAX_U32_BITS, MAX_U32_BITS + 1] {
            let mut widths = [0; 256];
            widths[1] = 7;
            widths[64] = 3;
            widths[128] = 15;
            widths[255] = width;
            let lowers: [u64; 256] = core::array::from_fn(|i| (i as u64) << 56);
            let luts = DecodeLuts::from_slices(&lowers, &widths);
            let values: Vec<_> = (0..175)
                .map(|i| {
                    let id = match i {
                        0..4 => 1,
                        4..16 => 0,
                        16..32 => 255,
                        _ => [1, 0, 64, 128, 255][i % 5],
                    };
                    lowers[id] + (luts.mask[id].wrapping_sub(i as u64) & luts.mask[id])
                })
                .collect();
            for n in 160..=175 {
                check_packed(&values[..n], &lowers, &widths, width, &[0]);
            }
        }
    }

    #[test]
    fn typed_decode_across_word_boundaries() {
        for width in [1, 7, 28, 56, 57, 58, 63, 64] {
            let lowers = [0, 1];
            let widths = [0, width];
            let luts = DecodeLuts::from_slices(&lowers, &widths);
            let values = two_bin_values(259, width);
            for size in [1, 3, 4, 7, 16, 19, 32, 63, 64, 127, 128, 129, 8192] {
                let (ids, offsets, raw) = pack_4way_from_ordered(&values, &lowers, &widths, size);
                for (b, (block, syms)) in values.chunks(size).zip(ids.chunks(size)).enumerate() {
                    let starts = read_lane_offsets(&offsets, b);
                    check_block(block, syms, starts, &raw, &luts, width, 0);
                }
            }
        }
    }
}
