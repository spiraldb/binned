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
    (64 - v.leading_zeros()) as u8
}

/// Encodes non-negative `u64` values using the implicit `Pow2` bin table (`O(1)` `leading_zeros`,
/// zero DP, zero binary search) and 4-way interleaved `raw_bits`.
///
/// Returns `(bin_ids, raw_lane_offsets, raw_bits, max_ebits)`.
#[must_use]
pub fn encode_pow2_u64(vals: &[u64], block_size: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>, u8) {
    if cfg!(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little",
        not(miri)
    )) && block_size >= 64
    {
        encode_pow2_impl::<true>(vals, block_size)
    } else {
        encode_pow2_impl::<false>(vals, block_size)
    }
}

// Select once per column so small blocks do not pay for SIMD dispatch.
// Keep the original encoder inlined on non-ARM targets.
#[cfg_attr(not(target_arch = "aarch64"), inline(always))]
#[cfg_attr(
    not(target_arch = "aarch64"),
    expect(
        clippy::inline_always,
        reason = "preserve non-ARM encoder code generation"
    )
)]
fn encode_pow2_impl<const ARM_SIMD: bool>(
    vals: &[u64],
    block_size: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>, u8) {
    let n = vals.len();
    if n == 0 {
        return (Vec::new(), Vec::new(), Vec::new(), 0);
    }
    let block_size = block_size.max(1);
    // The highest set bit of the bitwise OR equals the highest set bit of the maximum,
    // and auto-vectorizes cleanly without a loop-carried compare/select chain.
    let mut or_val = 0u64;
    for &v in vals {
        or_val |= v;
    }
    let max_sym = pow2_sym(or_val);
    let max_ebits = POW2_EBITS[usize::from(max_sym)];
    let mut syms = vec![0u8; n];
    if max_ebits == 0 {
        for (dst, &u) in syms.iter_mut().zip(vals.iter()) {
            *dst = u as u8;
        }
        return (syms, Vec::new(), Vec::new(), 0);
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

    for (block_vals, block_syms) in vals.chunks(block_size).zip(syms.chunks_mut(block_size)) {
        let blen = block_vals.len();
        let (mut bo0, mut bo1, mut bo2, mut bo3) = (0usize, 0usize, 0usize, 0usize);
        let quads = blen / 4;
        // SAFETY: The global OR bounds every remainder width; scratch lanes include 16B slack.
        let simd_bits = unsafe {
            crate::simd::try_pack_pow2(
                block_vals,
                block_syms,
                max_ebits,
                [&mut l0, &mut l1, &mut l2, &mut l3],
            )
        };
        let (p0, p1, p2, p3) = (
            l0.as_mut_ptr(),
            l1.as_mut_ptr(),
            l2.as_mut_ptr(),
            l3.as_mut_ptr(),
        );

        let packed = if ARM_SIMD && max_ebits <= 28 && blen >= 64 {
            // SAFETY: Values fit in 29 bits, symbols cover the block, and each
            // lane scratch buffer has room for its packed bits plus 16B slack.
            unsafe { crate::simd::try_pack_pow2_narrow(block_vals, block_syms, [p0, p1, p2, p3]) }
        } else {
            simd_bits
        };
        if let Some(offsets) = packed {
            [bo0, bo1, bo2, bo3] = offsets;
        } else if max_ebits <= 28 {
            // 2-quad (8-element) fused pure-write 64-bit register bit-buffer path:
            // since `eb <= 28`, `(bo & 7) + eb_a + eb_b <= 7 + 28 + 28 = 63`, so two consecutive
            // elements per lane pack into a single 64-bit store (halving store pressure).
            let (mut buf0, mut buf1, mut buf2, mut buf3) = (0u64, 0u64, 0u64, 0u64);
            let sym_ptr = block_syms.as_mut_ptr();
            let pairs = blen / 8;
            // SAFETY: lane scratch buffers are sized for `lane_cap * max_ebits` bits + 16B slack,
            // and `eb <= 28` so `(bo & 7) + eb_a + eb_b <= 63`.
            unsafe {
                for p in 0..pairs {
                    let base = p * 8;
                    let u0a = *block_vals.get_unchecked(base);
                    let u1a = *block_vals.get_unchecked(base + 1);
                    let u2a = *block_vals.get_unchecked(base + 2);
                    let u3a = *block_vals.get_unchecked(base + 3);
                    let u0b = *block_vals.get_unchecked(base + 4);
                    let u1b = *block_vals.get_unchecked(base + 5);
                    let u2b = *block_vals.get_unchecked(base + 6);
                    let u3b = *block_vals.get_unchecked(base + 7);

                    let s0a = pow2_sym(u0a);
                    let s1a = pow2_sym(u1a);
                    let s2a = pow2_sym(u2a);
                    let s3a = pow2_sym(u3a);
                    let s0b = pow2_sym(u0b);
                    let s1b = pow2_sym(u1b);
                    let s2b = pow2_sym(u2b);
                    let s3b = pow2_sym(u3b);

                    sym_ptr
                        .add(base)
                        .cast::<u64>()
                        .write_unaligned(u64::from_le_bytes([
                            s0a, s1a, s2a, s3a, s0b, s1b, s2b, s3b,
                        ]));

                    let b0_a = usize::from(s0a.saturating_sub(1));
                    let b1_a = usize::from(s1a.saturating_sub(1));
                    let b2_a = usize::from(s2a.saturating_sub(1));
                    let b3_a = usize::from(s3a.saturating_sub(1));
                    let b0_b = usize::from(s0b.saturating_sub(1));
                    let b1_b = usize::from(s1b.saturating_sub(1));
                    let b2_b = usize::from(s2b.saturating_sub(1));
                    let b3_b = usize::from(s3b.saturating_sub(1));

                    let d0a = u0a & !(!0u64 << b0_a);
                    let d1a = u1a & !(!0u64 << b1_a);
                    let d2a = u2a & !(!0u64 << b2_a);
                    let d3a = u3a & !(!0u64 << b3_a);
                    let d0b = u0b & !(!0u64 << b0_b);
                    let d1b = u1b & !(!0u64 << b1_b);
                    let d2b = u2b & !(!0u64 << b2_b);
                    let d3b = u3b & !(!0u64 << b3_b);

                    let sh0 = bo0 & 7;
                    let w0 = buf0 | (d0a << sh0) | (d0b << (sh0 + b0_a));
                    p0.add(bo0 >> 3).cast::<u64>().write_unaligned(w0);
                    let tot0 = b0_a + b0_b;
                    buf0 = w0 >> ((sh0 + tot0) & !7);
                    bo0 += tot0;

                    let sh1 = bo1 & 7;
                    let w1 = buf1 | (d1a << sh1) | (d1b << (sh1 + b1_a));
                    p1.add(bo1 >> 3).cast::<u64>().write_unaligned(w1);
                    let tot1 = b1_a + b1_b;
                    buf1 = w1 >> ((sh1 + tot1) & !7);
                    bo1 += tot1;

                    let sh2 = bo2 & 7;
                    let w2 = buf2 | (d2a << sh2) | (d2b << (sh2 + b2_a));
                    p2.add(bo2 >> 3).cast::<u64>().write_unaligned(w2);
                    let tot2 = b2_a + b2_b;
                    buf2 = w2 >> ((sh2 + tot2) & !7);
                    bo2 += tot2;

                    let sh3 = bo3 & 7;
                    let w3 = buf3 | (d3a << sh3) | (d3b << (sh3 + b3_a));
                    p3.add(bo3 >> 3).cast::<u64>().write_unaligned(w3);
                    let tot3 = b3_a + b3_b;
                    buf3 = w3 >> ((sh3 + tot3) & !7);
                    bo3 += tot3;
                }
                for q in (pairs * 2)..quads {
                    let base = q * 4;
                    let u0 = *block_vals.get_unchecked(base);
                    let u1 = *block_vals.get_unchecked(base + 1);
                    let u2 = *block_vals.get_unchecked(base + 2);
                    let u3 = *block_vals.get_unchecked(base + 3);

                    let s0 = pow2_sym(u0);
                    let s1 = pow2_sym(u1);
                    let s2 = pow2_sym(u2);
                    let s3 = pow2_sym(u3);
                    sym_ptr
                        .add(base)
                        .cast::<u32>()
                        .write_unaligned(u32::from_le_bytes([s0, s1, s2, s3]));

                    let eb0 = usize::from(s0.saturating_sub(1));
                    let eb1 = usize::from(s1.saturating_sub(1));
                    let eb2 = usize::from(s2.saturating_sub(1));
                    let eb3 = usize::from(s3.saturating_sub(1));

                    let d0 = u0 & !(!0u64 << eb0);
                    let d1 = u1 & !(!0u64 << eb1);
                    let d2 = u2 & !(!0u64 << eb2);
                    let d3 = u3 & !(!0u64 << eb3);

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
                for i in (quads * 4)..blen {
                    let val = *block_vals.get_unchecked(i);
                    let sym = pow2_sym(val);
                    *block_syms.get_unchecked_mut(i) = sym;
                    let eb = usize::from(sym.saturating_sub(1));
                    let delta = val & !(!0u64 << eb);
                    let sh = bo0 & 7;
                    let word = buf0 | (delta << sh);
                    p0.add(bo0 >> 3).cast::<u64>().write_unaligned(word);
                    buf0 = word >> ((sh + eb) & !7);
                    bo0 += eb;
                }
            }
        } else if max_ebits <= 56 {
            // Pure-write 64-bit register bit-buffer path: zero memory reads from lane scratch
            // buffers, zero store-to-load forwarding stalls, and zero per-block memsets.
            let (mut buf0, mut buf1, mut buf2, mut buf3) = (0u64, 0u64, 0u64, 0u64);
            let sym_ptr = block_syms.as_mut_ptr();
            // SAFETY: lane scratch buffers are sized for `lane_cap * max_ebits` bits + 16B slack,
            // and `eb <= 56` so `(bo & 7) + eb <= 63`.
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
                    sym_ptr
                        .add(base)
                        .cast::<u32>()
                        .write_unaligned(u32::from_le_bytes([s0, s1, s2, s3]));

                    let eb0 = usize::from(s0.saturating_sub(1));
                    let eb1 = usize::from(s1.saturating_sub(1));
                    let eb2 = usize::from(s2.saturating_sub(1));
                    let eb3 = usize::from(s3.saturating_sub(1));

                    let d0 = u0 & !(!0u64 << eb0);
                    let d1 = u1 & !(!0u64 << eb1);
                    let d2 = u2 & !(!0u64 << eb2);
                    let d3 = u3 & !(!0u64 << eb3);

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
                for i in (quads * 4)..blen {
                    let val = *block_vals.get_unchecked(i);
                    let sym = pow2_sym(val);
                    *block_syms.get_unchecked_mut(i) = sym;
                    let eb = usize::from(sym.saturating_sub(1));
                    let delta = val & !(!0u64 << eb);
                    let sh = bo0 & 7;
                    let word = buf0 | (delta << sh);
                    p0.add(bo0 >> 3).cast::<u64>().write_unaligned(word);
                    buf0 = word >> ((sh + eb) & !7);
                    bo0 += eb;
                }
            }
        } else {
            l0[..prev_b[0].min(lane_max_bytes)].fill(0);
            l1[..prev_b[1].min(lane_max_bytes)].fill(0);
            l2[..prev_b[2].min(lane_max_bytes)].fill(0);
            l3[..prev_b[3].min(lane_max_bytes)].fill(0);
            // SAFETY: lane scratch buffers are sized for `lane_cap * max_ebits` bits + 16B slack.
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
                    let eb0 = usize::from(s0.saturating_sub(1));
                    let eb1 = usize::from(s1.saturating_sub(1));
                    let eb2 = usize::from(s2.saturating_sub(1));
                    let eb3 = usize::from(s3.saturating_sub(1));
                    write_bits_u128(p0, bo0, u0 & !(!0u64 << eb0));
                    write_bits_u128(p1, bo1, u1 & !(!0u64 << eb1));
                    write_bits_u128(p2, bo2, u2 & !(!0u64 << eb2));
                    write_bits_u128(p3, bo3, u3 & !(!0u64 << eb3));
                    bo0 += eb0;
                    bo1 += eb1;
                    bo2 += eb2;
                    bo3 += eb3;
                }
                for i in (quads * 4)..blen {
                    let u = *block_vals.get_unchecked(i);
                    let s = pow2_sym(u);
                    *block_syms.get_unchecked_mut(i) = s;
                    let eb = usize::from(s.saturating_sub(1));
                    write_bits_u128(p0, bo0, u & !(!0u64 << eb));
                    bo0 += eb;
                }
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

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::POW2_EBITS;
    use super::POW2_LOWERS;
    use super::encode_pow2_u64;
    use super::pow2_sym;
    use crate::pack::pack_4way_from_ordered;

    #[test]
    fn pow2_matches_explicit_stream_at_width_and_block_boundaries() {
        for width in 0..=30 {
            let mask = if width == 0 {
                0
            } else {
                u64::MAX >> (64 - width)
            };
            let vals: Vec<u64> = (0..259u64)
                .map(|i| match i % 8 {
                    0 => 0,
                    1 => 1 & mask,
                    2 => mask,
                    3 => (mask / 2 + 1) & mask,
                    _ => i.wrapping_mul(0x9e37_79b9_7f4a_7c15) & mask,
                })
                .collect();
            let last = usize::from(pow2_sym(mask)) + 1;
            for block_size in [0, 1, 3, 7, 8, 9, 15, 16, 17, 31, 64, 65, 128, 8192] {
                let (syms, offsets, raw, _) = encode_pow2_u64(&vals, block_size);
                let expected = pack_4way_from_ordered(
                    &vals,
                    &POW2_LOWERS[..last],
                    &POW2_EBITS[..last],
                    block_size,
                );
                assert_eq!(
                    (syms, offsets, raw),
                    expected,
                    "width {width}, block size {block_size}"
                );
            }
        }
    }

    // Deliberately bit-at-a-time: independent of the SIMD and scalar bit buffers.
    fn reference(vals: &[u64], block_size: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>, u8) {
        let syms: Vec<_> = vals.iter().map(|&v| pow2_sym(v)).collect();
        let max_ebits = syms.iter().copied().max().unwrap_or(0).saturating_sub(1);
        if max_ebits == 0 {
            return (syms, Vec::new(), Vec::new(), 0);
        }
        let mut offsets = Vec::new();
        let mut raw = Vec::new();
        for block in vals.chunks(block_size.max(1)) {
            let mut lanes: [Vec<u8>; 4] = core::array::from_fn(|_| Vec::new());
            let mut bits = [0usize; 4];
            for (i, &v) in block.iter().enumerate() {
                let lane = if i < block.len() / 4 * 4 { i % 4 } else { 0 };
                let eb = pow2_sym(v).saturating_sub(1);
                for bit in 0..eb {
                    if bits[lane] % 8 == 0 {
                        lanes[lane].push(0);
                    }
                    lanes[lane][bits[lane] / 8] |= (((v >> bit) & 1) as u8) << (bits[lane] % 8);
                    bits[lane] += 1;
                }
            }
            for lane in lanes {
                offsets.extend_from_slice(&(raw.len() as u32).to_le_bytes());
                raw.extend_from_slice(&lane);
            }
        }
        offsets.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        raw.resize(raw.len() + 16, 0);
        (syms, offsets, raw, max_ebits)
    }

    #[test]
    fn pow2_stream_matches_reference() {
        for width in [0, 1, 7, 8, 15, 24, 25, 27, 28, 29, 55, 56, 57, 63] {
            let top = 1u64 << width;
            let mask = top | (top - 1);
            let mut seed = 42u64;
            let vals: Vec<_> = (0..131)
                .map(|i| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    match i % 8 {
                        0 => 0,
                        1 => 1,
                        2 => top - 1,
                        3 => top,
                        4 => mask,
                        _ => seed & mask,
                    }
                })
                .collect();
            for block_size in [0, 1, 3, 4, 5, 7, 8, 9, 11, 15, 16, 17, 31, 32, 33, 64, 8192] {
                for input in [&[][..], &vals[..7], &vals[1..]] {
                    assert_eq!(
                        encode_pow2_u64(input, block_size),
                        reference(input, block_size),
                        "width={width}, block_size={block_size}, len={}",
                        input.len()
                    );
                }
            }
        }
    }
}
