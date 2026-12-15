// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Four independent bit cursors on x86-64 with BMI2.

use core::arch::x86_64::_bzhi_u64;

use crate::pack::DecodeLuts;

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
    // At most seven carry bits precede the remainder. Wider fields can
    // straddle the end of an unaligned 64-bit load.
    // SAFETY: The caller guarantees the lane offsets and 16 bytes of slack.
    unsafe {
        if max_ebits <= 57 {
            unpack_block::<false, _>(syms, lane_byte_offs, raw_bits, luts, dst, convert);
        } else {
            unpack_block::<true, _>(syms, lane_byte_offs, raw_bits, luts, dst, convert);
        }
    }
}

#[inline]
#[target_feature(enable = "bmi2")]
unsafe fn unpack_block<const WIDE: bool, T>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    dst: &mut [T],
    convert: impl Fn(u64, u64) -> T,
) {
    let mut bits = lane_byte_offs.map(|offset| offset * 8);
    let mut read = |s: u8, lane: usize| {
        let i = usize::from(s);
        let bit = bits[lane];
        let width = luts.eb[i];
        bits[lane] += usize::from(width);
        // SAFETY: Each lane ends at or before the 16 bytes of trailing slack.
        let word = unsafe {
            let ptr = raw_bits.as_ptr().add(bit >> 3);
            if WIDE {
                (ptr.cast::<u128>().read_unaligned() >> (bit & 7)) as u64
            } else {
                ptr.cast::<u64>().read_unaligned() >> (bit & 7)
            }
        };
        // BZHI uses the width we already loaded for advancing this lane.
        // Width 0 clears the word and width 64 keeps it intact.
        convert(luts.lo[i], _bzhi_u64(word, u32::from(width)))
    };
    let (quads, tail) = syms.as_chunks::<4>();
    let (out, rest) = dst.as_chunks_mut::<4>();
    for (symbols, values) in quads.iter().zip(out) {
        for lane in 0..4 {
            values[lane] = read(symbols[lane], lane);
        }
    }
    for (&s, value) in tail.iter().zip(rest) {
        *value = read(s, 0);
    }
}
