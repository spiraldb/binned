// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Implicit power-of-2 bin table (`0, 1, 2..3, 4..7, ..., 2^63..2^64-1`) and reference encoder.

use alloc::vec::Vec;

use crate::pack::pack_4way_from_ordered;

/// Implicit power-of-2 bin lower bounds (`0, 1, 2, 4, ..., 1 << 63`).
pub const POW2_LOWERS: [u64; 65] = {
    let mut arr = [0u64; 65];
    let mut i = 1;
    while i < 65 {
        arr[i] = 1u64 << (i - 1);
        i += 1;
    }
    arr
};

/// Implicit power-of-2 per-bin extra bit widths (`0, 0, 1, 2, ..., 63`).
pub const POW2_EBITS: [u8; 65] = {
    let mut arr = [0u8; 65];
    let mut i = 2;
    while i < 65 {
        arr[i] = (i - 1) as u8;
        i += 1;
    }
    arr
};

/// Maps a non-negative `u64` to its `Pow2` bin symbol in `0..=64` in `O(1)`.
#[inline]
#[must_use]
pub const fn pow2_sym(v: u64) -> u8 {
    if v == 0 {
        0
    } else {
        (64 - v.leading_zeros()) as u8
    }
}

/// Reference encoder for non-negative `u64` values using the implicit `Pow2` bin table.
///
/// Returns `(bin_ids, raw_lane_offsets, raw_bits, max_ebits)`.
#[must_use]
pub fn encode_pow2_u64(vals: &[u64], block_size: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>, u8) {
    if vals.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new(), 0);
    }
    let mut max_val = 0u64;
    for &v in vals {
        max_val = max_val.max(v);
    }
    let active_bins = usize::from(pow2_sym(max_val)) + 1;
    let max_ebits = POW2_EBITS[active_bins - 1];
    let (syms, raw_lane_offsets, raw_bits) = pack_4way_from_ordered(
        vals,
        &POW2_LOWERS[..active_bins],
        &POW2_EBITS[..active_bins],
        block_size,
    );
    (syms, raw_lane_offsets, raw_bits, max_ebits)
}
