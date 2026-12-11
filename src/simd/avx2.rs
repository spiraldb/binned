// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! `x86_64` AVX2 4-way interleaved unpackers (1× `__m256i` = 4 `u64` lanes per quad).

#![expect(
    clippy::cast_ptr_alignment,
    reason = "_mm256_storeu_si256 and read_unaligned perform unaligned accesses"
)]

use core::arch::x86_64::__m256i;
use core::arch::x86_64::_mm256_add_epi64;
use core::arch::x86_64::_mm256_and_si256;
use core::arch::x86_64::_mm256_blendv_epi8;
use core::arch::x86_64::_mm256_cmpeq_epi64;
use core::arch::x86_64::_mm256_cmpgt_epi64;
use core::arch::x86_64::_mm256_or_si256;
use core::arch::x86_64::_mm256_set_epi64x;
use core::arch::x86_64::_mm256_set1_epi64x;
use core::arch::x86_64::_mm256_setzero_si256;
use core::arch::x86_64::_mm256_sllv_epi64;
use core::arch::x86_64::_mm256_srlv_epi64;
use core::arch::x86_64::_mm256_storeu_si256;
use core::arch::x86_64::_mm256_xor_si256;

use crate::float::ordered_quant_to_f64;
use crate::float::ordered_to_f64_tz0;
use crate::pack::DecodeLuts;

/// Decodes one quad `(s0, s1, s2, s3)` into a single AVX2 `__m256i` (4 `u64` lanes).
#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn decode_quad_avx2(
    syms: &[u8],
    base: usize,
    raw_ptr: *const u8,
    luts: &DecodeLuts,
    bo0: &mut usize,
    bo1: &mut usize,
    bo2: &mut usize,
    bo3: &mut usize,
) -> __m256i {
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

        let sh = _mm256_set_epi64x(
            (*bo3 & 7) as i64,
            (*bo2 & 7) as i64,
            (*bo1 & 7) as i64,
            (*bo0 & 7) as i64,
        );

        *bo0 += usize::from(*luts.eb.get_unchecked(s0));
        *bo1 += usize::from(*luts.eb.get_unchecked(s1));
        *bo2 += usize::from(*luts.eb.get_unchecked(s2));
        *bo3 += usize::from(*luts.eb.get_unchecked(s3));

        let w = _mm256_set_epi64x(w3 as i64, w2 as i64, w1 as i64, w0 as i64);
        let lo = _mm256_set_epi64x(
            *luts.lo.get_unchecked(s3) as i64,
            *luts.lo.get_unchecked(s2) as i64,
            *luts.lo.get_unchecked(s1) as i64,
            *luts.lo.get_unchecked(s0) as i64,
        );
        let mask = _mm256_set_epi64x(
            *luts.mask.get_unchecked(s3) as i64,
            *luts.mask.get_unchecked(s2) as i64,
            *luts.mask.get_unchecked(s1) as i64,
            *luts.mask.get_unchecked(s0) as i64,
        );

        let rem = _mm256_and_si256(_mm256_srlv_epi64(w, sh), mask);
        _mm256_add_epi64(lo, rem)
    }
}

/// AVX2 4-way unpack into `u64` for `1 <= max_ebits <= 57`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn unpack_block_4way_u64_avx2(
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
            let u = decode_quad_avx2(
                syms, base, raw_ptr, luts, &mut bo0, &mut bo1, &mut bo2, &mut bo3,
            );
            _mm256_storeu_si256(dst_ptr.add(base).cast::<__m256i>(), u);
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

/// AVX2 4-way unpack directly into `i64` (unbiasing `^ (1 << 63)`) for `1 <= max_ebits <= 57`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn unpack_block_4way_i64_avx2(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    dst: &mut [i64],
) {
    let blen = syms.len();
    let quads = blen / 4;
    let raw_ptr = raw_bits.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let sign = _mm256_set1_epi64x(i64::MIN);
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
            let u = decode_quad_avx2(
                syms, base, raw_ptr, luts, &mut bo0, &mut bo1, &mut bo2, &mut bo3,
            );
            _mm256_storeu_si256(
                dst_ptr.add(base).cast::<__m256i>(),
                _mm256_xor_si256(u, sign),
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
            *dst.get_unchecked_mut(i) = (u ^ (1u64 << 63)) as i64;
        }
    }
}

/// AVX2 4-way unpack directly into `f64` for `1 <= max_ebits <= 57`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn unpack_block_4way_f64_avx2(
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
    let dst_ptr = dst.as_mut_ptr();
    let (mut bo0, mut bo1, mut bo2, mut bo3) = (
        lane_byte_offs[0] * 8,
        lane_byte_offs[1] * 8,
        lane_byte_offs[2] * 8,
        lane_byte_offs[3] * 8,
    );

    if tz == 0 {
        let sign = _mm256_set1_epi64x(i64::MIN);
        let zero = _mm256_setzero_si256();
        // SAFETY: Caller guarantees `dst.len() == blen` and `raw_bits` has >= 16B trailing slack.
        unsafe {
            for q in 0..quads {
                let base = q * 4;
                let u = decode_quad_avx2(
                    syms, base, raw_ptr, luts, &mut bo0, &mut bo1, &mut bo2, &mut bo3,
                );
                let flipped = _mm256_xor_si256(u, sign);
                let mask = _mm256_or_si256(_mm256_cmpgt_epi64(zero, flipped), sign);
                _mm256_storeu_si256(
                    dst_ptr.add(base).cast::<__m256i>(),
                    _mm256_xor_si256(u, mask),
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
                *dst.get_unchecked_mut(i) = ordered_to_f64_tz0(u);
            }
        }
    } else {
        let width_mask = u64::MAX >> tz;
        let top_bit = 1u64 << (63 - tz);
        let wm_v = _mm256_set1_epi64x(width_mask as i64);
        let tb_v = _mm256_set1_epi64x(top_bit as i64);
        let shift_v = _mm256_set1_epi64x(i64::from(tz));
        // SAFETY: Caller guarantees `dst.len() == blen` and `raw_bits` has >= 16B trailing slack.
        unsafe {
            for q in 0..quads {
                let base = q * 4;
                let u = decode_quad_avx2(
                    syms, base, raw_ptr, luts, &mut bo0, &mut bo1, &mut bo2, &mut bo3,
                );
                let has_top = _mm256_cmpeq_epi64(_mm256_and_si256(u, tb_v), tb_v);
                let mask = _mm256_blendv_epi8(wm_v, tb_v, has_top);
                let out = _mm256_sllv_epi64(_mm256_xor_si256(u, mask), shift_v);
                _mm256_storeu_si256(dst_ptr.add(base).cast::<__m256i>(), out);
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
