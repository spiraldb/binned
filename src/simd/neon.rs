// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! `aarch64` NEON 4-way interleaved unpackers (2× `uint64x2_t` per quad).

use core::arch::aarch64::uint64x2_t;
use core::arch::aarch64::vaddq_u64;
use core::arch::aarch64::vandq_u64;
use core::arch::aarch64::vbslq_u64;
use core::arch::aarch64::vdupq_n_s64;
use core::arch::aarch64::vdupq_n_u64;
use core::arch::aarch64::veorq_u64;
use core::arch::aarch64::vld1q_s64;
use core::arch::aarch64::vld1q_u64;
use core::arch::aarch64::vorrq_u64;
use core::arch::aarch64::vreinterpretq_s64_u64;
use core::arch::aarch64::vreinterpretq_u64_s64;
use core::arch::aarch64::vshlq_u64;
use core::arch::aarch64::vshrq_n_s64;
use core::arch::aarch64::vst1q_u64;
use core::arch::aarch64::vtstq_u64;

use crate::float::ordered_quant_to_f64;
use crate::float::ordered_to_f64_tz0;
use crate::pack::DecodeLuts;

/// Decodes one quad `(s0, s1, s2, s3)` into two NEON `uint64x2_t` vectors `(u01, u23)`.
#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn decode_quad_neon(
    syms: &[u8],
    base: usize,
    raw_ptr: *const u8,
    luts: &DecodeLuts,
    bo0: &mut usize,
    bo1: &mut usize,
    bo2: &mut usize,
    bo3: &mut usize,
) -> (uint64x2_t, uint64x2_t) {
    // SAFETY: Caller guarantees `base + 3 < syms.len()` and `raw_ptr` has >= 16B trailing slack.
    unsafe {
        let s0 = usize::from(*syms.get_unchecked(base));
        let s1 = usize::from(*syms.get_unchecked(base + 1));
        let s2 = usize::from(*syms.get_unchecked(base + 2));
        let s3 = usize::from(*syms.get_unchecked(base + 3));

        let w0 = raw_ptr.add(*bo0 >> 3).cast::<u64>().read_unaligned();
        let w1 = raw_ptr.add(*bo1 >> 3).cast::<u64>().read_unaligned();
        let w2 = raw_ptr.add(*bo2 >> 3).cast::<u64>().read_unaligned();
        let w3 = raw_ptr.add(*bo3 >> 3).cast::<u64>().read_unaligned();

        let sh01 = [-((*bo0 & 7) as i64), -((*bo1 & 7) as i64)];
        let sh23 = [-((*bo2 & 7) as i64), -((*bo3 & 7) as i64)];

        *bo0 += usize::from(*luts.eb.get_unchecked(s0));
        *bo1 += usize::from(*luts.eb.get_unchecked(s1));
        *bo2 += usize::from(*luts.eb.get_unchecked(s2));
        *bo3 += usize::from(*luts.eb.get_unchecked(s3));

        let w01 = vld1q_u64([w0, w1].as_ptr());
        let w23 = vld1q_u64([w2, w3].as_ptr());
        let lo01 = vld1q_u64([*luts.lo.get_unchecked(s0), *luts.lo.get_unchecked(s1)].as_ptr());
        let lo23 = vld1q_u64([*luts.lo.get_unchecked(s2), *luts.lo.get_unchecked(s3)].as_ptr());
        let m01 = vld1q_u64([*luts.mask.get_unchecked(s0), *luts.mask.get_unchecked(s1)].as_ptr());
        let m23 = vld1q_u64([*luts.mask.get_unchecked(s2), *luts.mask.get_unchecked(s3)].as_ptr());

        let r01 = vandq_u64(vshlq_u64(w01, vld1q_s64(sh01.as_ptr())), m01);
        let r23 = vandq_u64(vshlq_u64(w23, vld1q_s64(sh23.as_ptr())), m23);

        (vaddq_u64(lo01, r01), vaddq_u64(lo23, r23))
    }
}

/// NEON 4-way unpack into `u64` for `1 <= max_ebits <= 57`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn unpack_block_4way_u64_neon(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    dst: &mut [u64],
) {
    let blen = syms.len();
    let quads = blen / 4;
    let raw_ptr = raw_bits.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let (mut bo0, mut bo1, mut bo2, mut bo3) = (
        lane_byte_offs[0] * 8,
        lane_byte_offs[1] * 8,
        lane_byte_offs[2] * 8,
        lane_byte_offs[3] * 8,
    );

    // SAFETY: Caller guarantees `dst.len() == blen` and `raw_bits` has >= 16B trailing slack.
    unsafe {
        for q in 0..quads {
            let base = q * 4;
            let (u01, u23) = decode_quad_neon(
                syms, base, raw_ptr, luts, &mut bo0, &mut bo1, &mut bo2, &mut bo3,
            );
            vst1q_u64(dst_ptr.add(base), u01);
            vst1q_u64(dst_ptr.add(base + 2), u23);
        }
        for i in (quads * 4)..blen {
            let s = usize::from(*syms.get_unchecked(i));
            let w = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
            *dst.get_unchecked_mut(i) = luts
                .lo
                .get_unchecked(s)
                .wrapping_add((w >> (bo0 & 7)) & *luts.mask.get_unchecked(s));
            bo0 += usize::from(*luts.eb.get_unchecked(s));
        }
    }
}

/// NEON 4-way unpack directly into `i64` (unbiasing `^ (1 << 63)`) for `1 <= max_ebits <= 57`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn unpack_block_4way_i64_neon(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    dst: &mut [i64],
) {
    let blen = syms.len();
    let quads = blen / 4;
    let raw_ptr = raw_bits.as_ptr();
    let dst_ptr = dst.as_mut_ptr().cast::<u64>();
    let sign = vdupq_n_u64(1u64 << 63);
    let (mut bo0, mut bo1, mut bo2, mut bo3) = (
        lane_byte_offs[0] * 8,
        lane_byte_offs[1] * 8,
        lane_byte_offs[2] * 8,
        lane_byte_offs[3] * 8,
    );

    // SAFETY: Caller guarantees `dst.len() == blen` and `raw_bits` has >= 16B trailing slack.
    unsafe {
        for q in 0..quads {
            let base = q * 4;
            let (u01, u23) = decode_quad_neon(
                syms, base, raw_ptr, luts, &mut bo0, &mut bo1, &mut bo2, &mut bo3,
            );
            vst1q_u64(dst_ptr.add(base), veorq_u64(u01, sign));
            vst1q_u64(dst_ptr.add(base + 2), veorq_u64(u23, sign));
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
}

/// NEON 4-way unpack directly into `f64` for `1 <= max_ebits <= 57`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn unpack_block_4way_f64_neon(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    tz: u8,
    dst: &mut [f64],
) {
    let blen = syms.len();
    let quads = blen / 4;
    let raw_ptr = raw_bits.as_ptr();
    let dst_ptr = dst.as_mut_ptr().cast::<u64>();
    let (mut bo0, mut bo1, mut bo2, mut bo3) = (
        lane_byte_offs[0] * 8,
        lane_byte_offs[1] * 8,
        lane_byte_offs[2] * 8,
        lane_byte_offs[3] * 8,
    );

    if tz == 0 {
        let sign = vdupq_n_u64(1u64 << 63);
        // SAFETY: Caller guarantees `dst.len() == blen` and `raw_bits` has >= 16B trailing slack.
        unsafe {
            for q in 0..quads {
                let base = q * 4;
                let (u01, u23) = decode_quad_neon(
                    syms, base, raw_ptr, luts, &mut bo0, &mut bo1, &mut bo2, &mut bo3,
                );
                let m01 = vorrq_u64(
                    vreinterpretq_u64_s64(vshrq_n_s64::<63>(vreinterpretq_s64_u64(veorq_u64(
                        u01, sign,
                    )))),
                    sign,
                );
                let m23 = vorrq_u64(
                    vreinterpretq_u64_s64(vshrq_n_s64::<63>(vreinterpretq_s64_u64(veorq_u64(
                        u23, sign,
                    )))),
                    sign,
                );
                vst1q_u64(dst_ptr.add(base), veorq_u64(u01, m01));
                vst1q_u64(dst_ptr.add(base + 2), veorq_u64(u23, m23));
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
    } else {
        let width_mask = u64::MAX >> tz;
        let top_bit = 1u64 << (63 - tz);
        let wm_v = vdupq_n_u64(width_mask);
        let tb_v = vdupq_n_u64(top_bit);
        let shift_v = vdupq_n_s64(i64::from(tz));
        // SAFETY: Caller guarantees `dst.len() == blen` and `raw_bits` has >= 16B trailing slack.
        unsafe {
            for q in 0..quads {
                let base = q * 4;
                let (u01, u23) = decode_quad_neon(
                    syms, base, raw_ptr, luts, &mut bo0, &mut bo1, &mut bo2, &mut bo3,
                );
                let m01 = vbslq_u64(vtstq_u64(u01, tb_v), tb_v, wm_v);
                let m23 = vbslq_u64(vtstq_u64(u23, tb_v), tb_v, wm_v);
                vst1q_u64(dst_ptr.add(base), vshlq_u64(veorq_u64(u01, m01), shift_v));
                vst1q_u64(
                    dst_ptr.add(base + 2),
                    vshlq_u64(veorq_u64(u23, m23), shift_v),
                );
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
    }
}
