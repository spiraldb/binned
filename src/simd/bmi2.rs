// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Four independent bit cursors on x86-64 with BMI2.

use core::arch::x86_64::_bzhi_u64;

use crate::pack::DecodeLuts;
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
    // SAFETY: The caller guarantees the lane bounds. The 64-bit upper bound
    // selects wide loads for all remainders, including those spanning two words.
    unsafe {
        unpack(
            syms,
            lane_byte_offs,
            raw_bits,
            luts,
            64,
            dst,
            |base, extra| crate::float::ordered_to_f64_tz0(base.wrapping_add(extra)),
        );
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
