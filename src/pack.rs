// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! 4-way interleaved branchless `raw_bits` packing and unpacking.

#![expect(
    clippy::cast_ptr_alignment,
    reason = "all u64/u128 pointer casts use read_unaligned/write_unaligned"
)]

use alloc::vec;
use alloc::vec::Vec;

use crate::dp::find_bin_8;
use crate::dp::find_bin_16;
use crate::dp::find_bin_32;
use crate::dp::find_bin_64;
use crate::dp::find_bin_128;
use crate::dp::find_bin_256;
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

#[inline]
pub(crate) unsafe fn write_bits_u128(ptr: *mut u8, bit_off: usize, delta: u64) {
    // SAFETY: Caller guarantees `ptr` has >= 16 bytes slack past `bit_off >> 3`.
    unsafe {
        let p = ptr.add(bit_off >> 3).cast::<u128>();
        p.write_unaligned(p.read_unaligned() | (u128::from(delta) << (bit_off & 7)));
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn pack_block_4way(
    block_vals: &[u64],
    block_syms: &mut [u8],
    lowers_256: &[u64; 256],
    ebits_256: &[u8; 256],
    num_bins: usize,
    max_ebits: u8,
    p0: *mut u8,
    p1: *mut u8,
    p2: *mut u8,
    p3: *mut u8,
) -> [usize; 4] {
    let blen = block_vals.len();
    let quads = blen / 4;
    let last_bin = num_bins - 1;
    let (mut bo0, mut bo1, mut bo2, mut bo3) = (0usize, 0usize, 0usize, 0usize);

    macro_rules! pack_loop_u64 {
        ($n:expr, $find:ident) => {{
            let mut l = [u64::MAX; $n];
            l.copy_from_slice(&lowers_256[..$n]);
            let (mut buf0, mut buf1, mut buf2, mut buf3) = (0u64, 0u64, 0u64, 0u64);
            let sym_ptr = block_syms.as_mut_ptr();
            for q in 0..quads {
                let base = q * 4;
                let (u0, u1, u2, u3) = (
                    block_vals[base],
                    block_vals[base + 1],
                    block_vals[base + 2],
                    block_vals[base + 3],
                );
                let i0 = $find(&l, last_bin, u0);
                let i1 = $find(&l, last_bin, u1);
                let i2 = $find(&l, last_bin, u2);
                let i3 = $find(&l, last_bin, u3);
                let eb0 = usize::from(ebits_256[i0]);
                let eb1 = usize::from(ebits_256[i1]);
                let eb2 = usize::from(ebits_256[i2]);
                let eb3 = usize::from(ebits_256[i3]);
                let d0 = u0.wrapping_sub(l[i0]);
                let d1 = u1.wrapping_sub(l[i1]);
                let d2 = u2.wrapping_sub(l[i2]);
                let d3 = u3.wrapping_sub(l[i3]);
                // SAFETY: `p0..p3` have >= 16B slack past max written bit, `eb <= 56`,
                // and `base + 4 <= block_syms.len()`.
                unsafe {
                    sym_ptr
                        .add(base)
                        .cast::<u32>()
                        .write_unaligned(u32::from_le_bytes([
                            i0 as u8, i1 as u8, i2 as u8, i3 as u8,
                        ]));
                    let sh0 = bo0 & 7;
                    let w0 = buf0 | (d0 << sh0);
                    p0.add(bo0 >> 3).cast::<u64>().write_unaligned(w0);
                    buf0 = w0 >> ((sh0 + eb0) & !7);
                    bo0 += eb0;

                    let sh1 = bo1 & 7;
                    let w1 = buf1 | (d1 << sh1);
                    p1.add(bo1 >> 3).cast::<u64>().write_unaligned(w1);
                    buf1 = w1 >> ((sh1 + eb1) & !7);
                    bo1 += eb1;

                    let sh2 = bo2 & 7;
                    let w2 = buf2 | (d2 << sh2);
                    p2.add(bo2 >> 3).cast::<u64>().write_unaligned(w2);
                    buf2 = w2 >> ((sh2 + eb2) & !7);
                    bo2 += eb2;

                    let sh3 = bo3 & 7;
                    let w3 = buf3 | (d3 << sh3);
                    p3.add(bo3 >> 3).cast::<u64>().write_unaligned(w3);
                    buf3 = w3 >> ((sh3 + eb3) & !7);
                    bo3 += eb3;
                }
            }
            for i in (quads * 4)..blen {
                let u = block_vals[i];
                let idx = $find(&l, last_bin, u);
                block_syms[i] = idx as u8;
                let eb = usize::from(ebits_256[idx]);
                let d = u.wrapping_sub(l[idx]);
                // SAFETY: `p0` has >= 16B slack and `eb <= 56`.
                unsafe {
                    let sh = bo0 & 7;
                    let w = buf0 | (d << sh);
                    p0.add(bo0 >> 3).cast::<u64>().write_unaligned(w);
                    buf0 = w >> ((sh + eb) & !7);
                    bo0 += eb;
                }
            }
        }};
    }

    if max_ebits <= 56 {
        if num_bins <= 8 {
            pack_loop_u64!(8, find_bin_8);
        } else if num_bins <= 16 {
            pack_loop_u64!(16, find_bin_16);
        } else if num_bins <= 32 {
            pack_loop_u64!(32, find_bin_32);
        } else if num_bins <= 64 {
            pack_loop_u64!(64, find_bin_64);
        } else if num_bins <= 128 {
            pack_loop_u64!(128, find_bin_128);
        } else {
            pack_loop_u64!(256, find_bin_256);
        }
    } else {
        for q in 0..quads {
            let base = q * 4;
            let (u0, u1, u2, u3) = (
                block_vals[base],
                block_vals[base + 1],
                block_vals[base + 2],
                block_vals[base + 3],
            );
            let i0 = find_bin_256(lowers_256, last_bin, u0);
            let i1 = find_bin_256(lowers_256, last_bin, u1);
            let i2 = find_bin_256(lowers_256, last_bin, u2);
            let i3 = find_bin_256(lowers_256, last_bin, u3);
            block_syms[base] = i0 as u8;
            block_syms[base + 1] = i1 as u8;
            block_syms[base + 2] = i2 as u8;
            block_syms[base + 3] = i3 as u8;
            // SAFETY: `p0..p3` have >= 16B slack.
            unsafe {
                write_bits_u128(p0, bo0, u0.wrapping_sub(lowers_256[i0]));
                write_bits_u128(p1, bo1, u1.wrapping_sub(lowers_256[i1]));
                write_bits_u128(p2, bo2, u2.wrapping_sub(lowers_256[i2]));
                write_bits_u128(p3, bo3, u3.wrapping_sub(lowers_256[i3]));
            }
            bo0 += usize::from(ebits_256[i0]);
            bo1 += usize::from(ebits_256[i1]);
            bo2 += usize::from(ebits_256[i2]);
            bo3 += usize::from(ebits_256[i3]);
        }
        for i in (quads * 4)..blen {
            let u = block_vals[i];
            let idx = find_bin_256(lowers_256, last_bin, u);
            block_syms[i] = idx as u8;
            // SAFETY: `p0` has >= 16B slack.
            unsafe { write_bits_u128(p0, bo0, u.wrapping_sub(lowers_256[idx])) };
            bo0 += usize::from(ebits_256[idx]);
        }
    }
    [bo0, bo1, bo2, bo3]
}

/// Packs `ordered` values into `(bin_ids, raw_lane_offsets, raw_bits)` with `block_size`-row blocks.
#[must_use]
pub fn pack_4way_from_ordered(
    ordered: &[u64],
    lowers: &[u64],
    ebits: &[u8],
    block_size: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let n = ordered.len();
    if n == 0 || lowers.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let block_size = block_size.max(1);
    let num_bins = lowers.len().min(ebits.len()).min(256);
    let mut lowers_256 = [u64::MAX; 256];
    let mut ebits_256 = [0u8; 256];
    let mut max_ebits = 0u8;
    for i in 0..num_bins {
        lowers_256[i] = lowers[i];
        ebits_256[i] = ebits[i];
        max_ebits = max_ebits.max(ebits[i]);
    }

    let mut syms = vec![0u8; n];
    if max_ebits == 0 {
        let last_bin = num_bins - 1;
        if num_bins <= 8 {
            let mut l = [u64::MAX; 8];
            l.copy_from_slice(&lowers_256[..8]);
            for (dst, &u) in syms.iter_mut().zip(ordered) {
                *dst = find_bin_8(&l, last_bin, u) as u8;
            }
        } else if num_bins <= 64 {
            let mut l = [u64::MAX; 64];
            l.copy_from_slice(&lowers_256[..64]);
            for (dst, &u) in syms.iter_mut().zip(ordered) {
                *dst = find_bin_64(&l, last_bin, u) as u8;
            }
        } else if num_bins <= 128 {
            let mut l = [u64::MAX; 128];
            l.copy_from_slice(&lowers_256[..128]);
            for (dst, &u) in syms.iter_mut().zip(ordered) {
                *dst = find_bin_128(&l, last_bin, u) as u8;
            }
        } else {
            for (dst, &u) in syms.iter_mut().zip(ordered) {
                *dst = find_bin_256(&lowers_256, last_bin, u) as u8;
            }
        }
        return (syms, Vec::new(), Vec::new());
    }

    let num_blocks = n.div_ceil(block_size);
    // All trailing values go to lane 0; account for both full and final blocks.
    let last_block = n % block_size;
    let lane_cap = (block_size / 4 + block_size % 4).max(last_block / 4 + last_block % 4);
    let lane_max_bytes = (lane_cap * usize::from(max_ebits)).div_ceil(8) + 16;
    let mut l0 = vec![0u8; lane_max_bytes];
    let mut l1 = vec![0u8; lane_max_bytes];
    let mut l2 = vec![0u8; lane_max_bytes];
    let mut l3 = vec![0u8; lane_max_bytes];
    let mut prev_b = [lane_max_bytes; 4];

    let mut raw_lane_offsets = Vec::with_capacity((num_blocks * 4 + 1) * 4);
    let mut raw_bits =
        Vec::with_capacity((n * usize::from(max_ebits)).div_ceil(8) + num_blocks * 4 + 16);

    for (block_vals, block_syms) in ordered.chunks(block_size).zip(syms.chunks_mut(block_size)) {
        if max_ebits > 56 {
            l0[..prev_b[0].min(lane_max_bytes)].fill(0);
            l1[..prev_b[1].min(lane_max_bytes)].fill(0);
            l2[..prev_b[2].min(lane_max_bytes)].fill(0);
            l3[..prev_b[3].min(lane_max_bytes)].fill(0);
        }
        let [bo0, bo1, bo2, bo3] = pack_block_4way(
            block_vals,
            block_syms,
            &lowers_256,
            &ebits_256,
            num_bins,
            max_ebits,
            l0.as_mut_ptr(),
            l1.as_mut_ptr(),
            l2.as_mut_ptr(),
            l3.as_mut_ptr(),
        );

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
    (syms, raw_lane_offsets, raw_bits)
}

/// Streams blocks of ordered `u64` values via `fill_block(start, dst)` and packs them into
/// `(bin_ids, raw_lane_offsets, raw_bits)` with 16 bytes of trailing slack on `raw_bits`.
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
    let mut lowers_256 = [u64::MAX; 256];
    let mut ebits_256 = [0u8; 256];
    let mut max_ebits = 0u8;
    for i in 0..num_bins {
        lowers_256[i] = lowers[i];
        ebits_256[i] = ebits[i];
        max_ebits = max_ebits.max(ebits[i]);
    }

    let mut syms = vec![0u8; n];
    let mut block_buf = vec![0u64; block_size.min(n)];
    if max_ebits == 0 {
        let last_bin = num_bins - 1;
        for (b_idx, block_syms) in syms.chunks_mut(block_size).enumerate() {
            let blen = block_syms.len();
            fill_block(b_idx * block_size, &mut block_buf[..blen]);
            if num_bins <= 8 {
                let mut l = [u64::MAX; 8];
                l.copy_from_slice(&lowers_256[..8]);
                for (dst, &u) in block_syms.iter_mut().zip(&block_buf[..blen]) {
                    *dst = find_bin_8(&l, last_bin, u) as u8;
                }
            } else if num_bins <= 64 {
                let mut l = [u64::MAX; 64];
                l.copy_from_slice(&lowers_256[..64]);
                for (dst, &u) in block_syms.iter_mut().zip(&block_buf[..blen]) {
                    *dst = find_bin_64(&l, last_bin, u) as u8;
                }
            } else if num_bins <= 128 {
                let mut l = [u64::MAX; 128];
                l.copy_from_slice(&lowers_256[..128]);
                for (dst, &u) in block_syms.iter_mut().zip(&block_buf[..blen]) {
                    *dst = find_bin_128(&l, last_bin, u) as u8;
                }
            } else {
                for (dst, &u) in block_syms.iter_mut().zip(&block_buf[..blen]) {
                    *dst = find_bin_256(&lowers_256, last_bin, u) as u8;
                }
            }
        }
        return (syms, Vec::new(), Vec::new());
    }

    let num_blocks = n.div_ceil(block_size);
    // All trailing values go to lane 0; account for both full and final blocks.
    let last_block = n % block_size;
    let lane_cap = (block_size / 4 + block_size % 4).max(last_block / 4 + last_block % 4);
    let lane_max_bytes = (lane_cap * usize::from(max_ebits)).div_ceil(8) + 16;
    let mut l0 = vec![0u8; lane_max_bytes];
    let mut l1 = vec![0u8; lane_max_bytes];
    let mut l2 = vec![0u8; lane_max_bytes];
    let mut l3 = vec![0u8; lane_max_bytes];
    let mut prev_b = [lane_max_bytes; 4];

    let mut raw_lane_offsets = Vec::with_capacity((num_blocks * 4 + 1) * 4);
    let mut raw_bits =
        Vec::with_capacity((n * usize::from(max_ebits)).div_ceil(8) + num_blocks * 4 + 16);

    for (b_idx, block_syms) in syms.chunks_mut(block_size).enumerate() {
        let blen = block_syms.len();
        fill_block(b_idx * block_size, &mut block_buf[..blen]);
        if max_ebits > 56 {
            l0[..prev_b[0].min(lane_max_bytes)].fill(0);
            l1[..prev_b[1].min(lane_max_bytes)].fill(0);
            l2[..prev_b[2].min(lane_max_bytes)].fill(0);
            l3[..prev_b[3].min(lane_max_bytes)].fill(0);
        }
        let [bo0, bo1, bo2, bo3] = pack_block_4way(
            &block_buf[..blen],
            block_syms,
            &lowers_256,
            &ebits_256,
            num_bins,
            max_ebits,
            l0.as_mut_ptr(),
            l1.as_mut_ptr(),
            l2.as_mut_ptr(),
            l3.as_mut_ptr(),
        );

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
