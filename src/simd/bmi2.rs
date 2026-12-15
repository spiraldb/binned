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
    // A few rarely used bins can force wide loads across an entire column.
    // Limit the pre-scan to two symbol searches per chunk.
    let mut wide = [0u8; 2];
    let mut count = 0;
    for (id, &width) in luts.eb.iter().enumerate() {
        if width > MAX_SINGLE_WORD_BITS {
            if count == wide.len() {
                count += 1;
                break;
            }
            wide[count] = id as u8;
            count += 1;
        }
    }
    let mut bits = lane_byte_offs.map(|offset| offset * 8);
    let decode = |i: usize, word: u64| {
        let extra = _bzhi_u64(word, u32::from(luts.eb[i]));
        crate::float::ordered_to_f64_tz0(luts.lo[i].wrapping_add(extra))
    };
    // Chunk boundaries must be whole quads so only the final tail uses lane zero.
    let chunk_size = if count > wide.len() {
        syms.len().max(1)
    } else {
        256
    };
    for (ids, out) in syms.chunks(chunk_size).zip(dst.chunks_mut(chunk_size)) {
        // SAFETY: The caller supplies valid lanes and padding. The narrow
        // reader runs only when every bin in this chunk fits one word.
        unsafe {
            if count > wide.len() || wide[..count].iter().any(|id| ids.contains(id)) {
                unpack_fixed::<true, _>(ids, &mut bits, raw_bits, &luts.eb, out, decode);
            } else {
                unpack_fixed::<false, _>(ids, &mut bits, raw_bits, &luts.eb, out, decode);
            }
        }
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
