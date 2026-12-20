// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Four independent bit cursors on x86-64 with BMI2.

use core::arch::x86_64::_bzhi_u64;

use crate::pack::DecodeLuts;
use crate::pack::decode::MAX_SINGLE_WORD_BITS;
use crate::pack::decode::unpack_fixed;
use crate::pack::decode::unpack_lanes;

/// Keep the wide float loop separate from the AVX paths to reduce register spills.
/// Caller must check BMI2 and supply an unshifted block with valid padded lanes.
#[inline(never)]
#[target_feature(enable = "bmi2")]
pub(super) unsafe fn unpack_wide_f64(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    dst: &mut [f64],
) {
    let mut bits = lane_byte_offs.map(|offset| offset * 8);
    let mut wide = luts
        .eb
        .iter()
        .enumerate()
        .filter_map(|(id, &width)| (width > MAX_SINGLE_WORD_BITS).then_some(id as u8));
    // A pair of comparisons can check both wide IDs in one vector pass.
    let first = wide.next().unwrap_or(0);
    let second = wide.next().unwrap_or(first);
    // SAFETY: The caller supplies valid, padded lanes. The narrow loop runs
    // only when none of the wide IDs occur, and each chunk has whole quads.
    unsafe {
        if wide.next().is_some() {
            unpack_float_chunk::<true>(syms, &mut bits, raw_bits, luts, dst);
            return;
        }
        let (chunks, tail) = syms.as_chunks::<256>();
        let (out, rest) = dst.as_chunks_mut::<256>();
        for (ids, values) in chunks.iter().zip(out) {
            let mut needs_wide = false;
            for &id in ids {
                needs_wide |= id == first;
                needs_wide |= id == second;
            }
            if needs_wide {
                unpack_float_chunk::<true>(ids, &mut bits, raw_bits, luts, values);
            } else {
                unpack_float_chunk::<false>(ids, &mut bits, raw_bits, luts, values);
            }
        }
        unpack_float_chunk::<true>(tail, &mut bits, raw_bits, luts, rest);
    }
}

// Inlining on AVX-512 avoids a second gather for the lane loads. On AVX2
// the separate loop keeps the symbol scan out of the decoder's registers.
#[cfg_attr(target_feature = "avx512f", inline)]
#[cfg_attr(not(target_feature = "avx512f"), inline(never))]
#[target_feature(enable = "bmi2")]
unsafe fn unpack_float_chunk<const WIDE: bool>(
    syms: &[u8],
    bits: &mut [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    dst: &mut [f64],
) {
    // SAFETY: The caller has checked the chunk widths and lane bounds.
    unsafe {
        unpack_fixed::<WIDE, _>(syms, bits, raw_bits, &luts.eb, dst, |i, word| {
            let extra = _bzhi_u64(word, u32::from(luts.eb[i]));
            crate::float::ordered_to_f64_tz0(luts.lo[i].wrapping_add(extra))
        });
    }
}

/// Caller must check BMI2 and uphold the block unpacking preconditions.
#[target_feature(enable = "bmi2")]
pub(super) unsafe fn unpack<T>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: &mut [T],
    convert: impl Fn(u64, u64) -> T,
) {
    // SAFETY: The caller guarantees valid cursors and 16 bytes of padding.
    unsafe {
        unpack_lanes(
            syms,
            lane_byte_offs,
            raw_bits,
            &luts.eb,
            max_ebits,
            dst,
            |i, word| {
                // BZHI reuses the cursor increment. Width 0 clears the word and 64 keeps it intact.
                convert(luts.lo[i], _bzhi_u64(word, u32::from(luts.eb[i])))
            },
        );
    }
}

/// Finishes a block for the vector unpackers: `u64` values, or `i64` bit patterns when `SIGNED`,
/// from bit cursors that need not be byte aligned.
///
/// # Safety
///
/// The CPU supports BMI2, `syms` starts at a multiple of 4 rows into the block, `bits` holds the
/// lanes' bit cursors at that row, every width is at most [`MAX_SINGLE_WORD_BITS`], and the
/// lanes are followed by 16 bytes of padding.
// Out of line, so the kernels stay small: this runs once per block.
#[inline(never)]
#[target_feature(enable = "bmi2")]
pub(super) unsafe fn unpack_rest<const SIGNED: bool>(
    syms: &[u8],
    mut bits: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    dst: &mut [u64],
) {
    let sign = if SIGNED { 1 << 63 } else { 0 };
    // SAFETY: The caller guarantees the cursors and the 16 bytes of padding.
    unsafe {
        unpack_fixed::<false, _>(syms, &mut bits, raw_bits, &luts.eb, dst, |i, word| {
            (luts.lo[i] ^ sign).wrapping_add(_bzhi_u64(word, u32::from(luts.eb[i])))
        });
    }
}
