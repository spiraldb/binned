// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Implicit power-of-2 bin table (`0, 1, 2..3, 4..7, ..., 2^63..2^64-1`) and `O(1)` encoder.

use alloc::vec;
use alloc::vec::Vec;

use crate::pack::write_bits_u128;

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

/// Encodes non-negative `u64` values using the implicit `Pow2` bin table (`O(1)` `leading_zeros`,
/// zero DP, zero binary search) and 4-way interleaved `raw_bits`.
///
/// Returns `(bin_ids, raw_lane_offsets, raw_bits, max_ebits)`.
#[must_use]
pub fn encode_pow2_u64(vals: &[u64], block_size: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>, u8) {
    let n = vals.len();
    if n == 0 {
        return (Vec::new(), Vec::new(), Vec::new(), 0);
    }
    let block_size = block_size.max(1);
    let mut max_val = 0u64;
    for &v in vals {
        max_val = max_val.max(v);
    }
    let max_sym = pow2_sym(max_val);
    let max_ebits = POW2_EBITS[usize::from(max_sym)];
    let mut syms = vec![0u8; n];
    if max_ebits == 0 {
        for (dst, &u) in syms.iter_mut().zip(vals.iter()) {
            *dst = u as u8;
        }
        return (syms, Vec::new(), Vec::new(), 0);
    }

    let num_blocks = n.div_ceil(block_size);
    let lane_cap = block_size.div_ceil(4);
    let lane_max_bytes = (lane_cap * usize::from(max_ebits)).div_ceil(8) + 16;
    let mut l0 = vec![0u8; lane_max_bytes];
    let mut l1 = vec![0u8; lane_max_bytes];
    let mut l2 = vec![0u8; lane_max_bytes];
    let mut l3 = vec![0u8; lane_max_bytes];
    let mut prev_b = [lane_max_bytes; 4];

    let mut raw_lane_offsets = Vec::with_capacity((num_blocks * 4 + 1) * 4);
    let mut raw_bits =
        Vec::with_capacity((n * usize::from(max_ebits)).div_ceil(8) + num_blocks * 4 + 16);

    for (block_vals, block_syms) in vals.chunks(block_size).zip(syms.chunks_mut(block_size)) {
        let blen = block_vals.len();
        l0[..prev_b[0].min(lane_max_bytes)].fill(0);
        l1[..prev_b[1].min(lane_max_bytes)].fill(0);
        l2[..prev_b[2].min(lane_max_bytes)].fill(0);
        l3[..prev_b[3].min(lane_max_bytes)].fill(0);

        let (mut bo0, mut bo1, mut bo2, mut bo3) = (0usize, 0usize, 0usize, 0usize);
        let quads = blen / 4;
        let (p0, p1, p2, p3) = (
            l0.as_mut_ptr(),
            l1.as_mut_ptr(),
            l2.as_mut_ptr(),
            l3.as_mut_ptr(),
        );
        // SAFETY: lane scratch buffers are sized for `lane_cap * max_ebits` bits + 16 bytes slack.
        unsafe {
            for q in 0..quads {
                let base = q * 4;
                let u0 = *block_vals.get_unchecked(base);
                let u1 = *block_vals.get_unchecked(base + 1);
                let u2 = *block_vals.get_unchecked(base + 2);
                let u3 = *block_vals.get_unchecked(base + 3);
                let s0 = pow2_sym(u0);
                let s1 = pow2_sym(u1);
                let s2 = pow2_sym(u2);
                let s3 = pow2_sym(u3);
                *block_syms.get_unchecked_mut(base) = s0;
                *block_syms.get_unchecked_mut(base + 1) = s1;
                *block_syms.get_unchecked_mut(base + 2) = s2;
                *block_syms.get_unchecked_mut(base + 3) = s3;
                let eb0 = *POW2_EBITS.get_unchecked(usize::from(s0));
                let eb1 = *POW2_EBITS.get_unchecked(usize::from(s1));
                let eb2 = *POW2_EBITS.get_unchecked(usize::from(s2));
                let eb3 = *POW2_EBITS.get_unchecked(usize::from(s3));
                write_bits_u128(
                    p0,
                    bo0,
                    u0.wrapping_sub(*POW2_LOWERS.get_unchecked(usize::from(s0))),
                );
                write_bits_u128(
                    p1,
                    bo1,
                    u1.wrapping_sub(*POW2_LOWERS.get_unchecked(usize::from(s1))),
                );
                write_bits_u128(
                    p2,
                    bo2,
                    u2.wrapping_sub(*POW2_LOWERS.get_unchecked(usize::from(s2))),
                );
                write_bits_u128(
                    p3,
                    bo3,
                    u3.wrapping_sub(*POW2_LOWERS.get_unchecked(usize::from(s3))),
                );
                bo0 += usize::from(eb0);
                bo1 += usize::from(eb1);
                bo2 += usize::from(eb2);
                bo3 += usize::from(eb3);
            }
            for i in (quads * 4)..blen {
                let u = *block_vals.get_unchecked(i);
                let s = pow2_sym(u);
                *block_syms.get_unchecked_mut(i) = s;
                let eb = *POW2_EBITS.get_unchecked(usize::from(s));
                write_bits_u128(
                    p0,
                    bo0,
                    u.wrapping_sub(*POW2_LOWERS.get_unchecked(usize::from(s))),
                );
                bo0 += usize::from(eb);
            }
        }

        let b0 = bo0.div_ceil(8);
        let b1 = bo1.div_ceil(8);
        let b2 = bo2.div_ceil(8);
        let b3 = bo3.div_ceil(8);
        prev_b = [b0 + 16, b1 + 16, b2 + 16, b3 + 16];

        let o0 = raw_bits.len() as u32;
        raw_bits.extend_from_slice(&l0[..b0]);
        let o1 = raw_bits.len() as u32;
        raw_bits.extend_from_slice(&l1[..b1]);
        let o2 = raw_bits.len() as u32;
        raw_bits.extend_from_slice(&l2[..b2]);
        let o3 = raw_bits.len() as u32;
        raw_bits.extend_from_slice(&l3[..b3]);

        raw_lane_offsets.extend_from_slice(&o0.to_le_bytes());
        raw_lane_offsets.extend_from_slice(&o1.to_le_bytes());
        raw_lane_offsets.extend_from_slice(&o2.to_le_bytes());
        raw_lane_offsets.extend_from_slice(&o3.to_le_bytes());
    }
    let end_off = raw_bits.len() as u32;
    raw_lane_offsets.extend_from_slice(&end_off.to_le_bytes());
    raw_bits.resize(raw_bits.len() + 16, 0);
    (syms, raw_lane_offsets, raw_bits, max_ebits)
}
