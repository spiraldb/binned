// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! `x86_64` AVX2 4-way interleaved `f64` and `f32` unpackers.

use core::arch::x86_64::__m256i;
use core::arch::x86_64::_mm256_and_si256;
use core::arch::x86_64::_mm256_blendv_epi8;
use core::arch::x86_64::_mm256_cmpeq_epi32;
use core::arch::x86_64::_mm256_cmpeq_epi64;
use core::arch::x86_64::_mm256_cmpgt_epi64;
use core::arch::x86_64::_mm256_or_si256;
use core::arch::x86_64::_mm256_set_epi64x;
use core::arch::x86_64::_mm256_set1_epi32;
use core::arch::x86_64::_mm256_set1_epi64x;
use core::arch::x86_64::_mm256_setzero_si256;
use core::arch::x86_64::_mm256_sllv_epi32;
use core::arch::x86_64::_mm256_sllv_epi64;
use core::arch::x86_64::_mm256_srai_epi32;
use core::arch::x86_64::_mm256_storeu_si256;
use core::arch::x86_64::_mm256_xor_si256;

use crate::float::ordered_quant_to_f32;
use crate::float::ordered_quant_to_f64;
use crate::float::ordered_to_f64_tz0;
use crate::pack::DecodeLuts;

/// Decodes one row of a lane and moves the lane's cursor past it.
///
/// # Safety
///
/// `*bit` addresses a remainder of at most 57 bits in a lane of `raw_ptr` with 16 bytes of
/// trailing slack.
#[inline]
pub(super) unsafe fn decode_row(
    id: u8,
    raw_ptr: *const u8,
    luts: &DecodeLuts,
    bit: &mut usize,
) -> u64 {
    let s = usize::from(id);
    // SAFETY: The caller guarantees the slack, and the tables have 256 entries.
    unsafe {
        let w = raw_ptr.add(*bit >> 3).cast::<u64>().read_unaligned();
        let u = luts
            .lo
            .get_unchecked(s)
            .wrapping_add((w >> (*bit & 7)) & *luts.mask.get_unchecked(s));
        *bit += usize::from(*luts.eb.get_unchecked(s));
        u
    }
}

/// Decodes one quad `(s0, s1, s2, s3)` into a single AVX2 `__m256i` (4 `u64` lanes).
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn decode_quad_avx2(
    syms: &[u8],
    base: usize,
    raw_ptr: *const u8,
    luts: &DecodeLuts,
    bits: &mut [usize; 4],
) -> __m256i {
    // SAFETY: Caller guarantees `base + 3 < syms.len()` and `raw_ptr` has >= 16B trailing slack.
    unsafe {
        let u0 = decode_row(*syms.get_unchecked(base), raw_ptr, luts, &mut bits[0]);
        let u1 = decode_row(*syms.get_unchecked(base + 1), raw_ptr, luts, &mut bits[1]);
        let u2 = decode_row(*syms.get_unchecked(base + 2), raw_ptr, luts, &mut bits[2]);
        let u3 = decode_row(*syms.get_unchecked(base + 3), raw_ptr, luts, &mut bits[3]);
        _mm256_set_epi64x(u3 as i64, u2 as i64, u1 as i64, u0 as i64)
    }
}

/// Decodes two consecutive quads (8 `u32` values) into a single AVX2 `__m256i`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn decode_oct_u32_avx2(
    syms: &[u8],
    base: usize,
    raw_ptr: *const u8,
    luts: &DecodeLuts,
    bits: &mut [usize; 4],
) -> __m256i {
    // SAFETY: Caller guarantees `base + 7 < syms.len()` and `raw_ptr` has >= 16B trailing slack.
    unsafe {
        let u0 = decode_row(*syms.get_unchecked(base), raw_ptr, luts, &mut bits[0]) as u32;
        let u1 = decode_row(*syms.get_unchecked(base + 1), raw_ptr, luts, &mut bits[1]) as u32;
        let u2 = decode_row(*syms.get_unchecked(base + 2), raw_ptr, luts, &mut bits[2]) as u32;
        let u3 = decode_row(*syms.get_unchecked(base + 3), raw_ptr, luts, &mut bits[3]) as u32;
        let u4 = decode_row(*syms.get_unchecked(base + 4), raw_ptr, luts, &mut bits[0]) as u32;
        let u5 = decode_row(*syms.get_unchecked(base + 5), raw_ptr, luts, &mut bits[1]) as u32;
        let u6 = decode_row(*syms.get_unchecked(base + 6), raw_ptr, luts, &mut bits[2]) as u32;
        let u7 = decode_row(*syms.get_unchecked(base + 7), raw_ptr, luts, &mut bits[3]) as u32;
        let p0 = u64::from(u0) | (u64::from(u1) << 32);
        let p1 = u64::from(u2) | (u64::from(u3) << 32);
        let p2 = u64::from(u4) | (u64::from(u5) << 32);
        let p3 = u64::from(u6) | (u64::from(u7) << 32);
        _mm256_set_epi64x(p3 as i64, p2 as i64, p1 as i64, p0 as i64)
    }
}

/// AVX2 4-way unpack directly into `f32` (8 lanes/iter) for `1 <= max_ebits <= 32`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn unpack_block_4way_f32_avx2(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    tz: u8,
    dst: &mut [f32],
) {
    let blen = syms.len();
    let octs = blen / 8;
    let raw_ptr = raw_bits.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let width_mask = u32::MAX >> tz;
    let top_bit = 1u32 << (31 - tz);
    let mut bits = [
        lane_byte_offs[0] * 8,
        lane_byte_offs[1] * 8,
        lane_byte_offs[2] * 8,
        lane_byte_offs[3] * 8,
    ];

    // SAFETY: Caller guarantees `dst.len() == blen` and `raw_bits` has >= 16B trailing slack.
    unsafe {
        if tz == 0 {
            let sign = _mm256_set1_epi32(i32::MIN);
            for o in 0..octs {
                let base = o * 8;
                let u = decode_oct_u32_avx2(syms, base, raw_ptr, luts, &mut bits);
                let flipped = _mm256_xor_si256(u, sign);
                let mask = _mm256_or_si256(_mm256_srai_epi32::<31>(flipped), sign);
                #[expect(clippy::cast_ptr_alignment, reason = "the store is unaligned")]
                _mm256_storeu_si256(
                    dst_ptr.add(base).cast::<__m256i>(),
                    _mm256_xor_si256(u, mask),
                );
            }
        } else {
            let wm_v = _mm256_set1_epi32(width_mask as i32);
            let tb_v = _mm256_set1_epi32(top_bit as i32);
            let shift_v = _mm256_set1_epi32(i32::from(tz));
            for o in 0..octs {
                let base = o * 8;
                let u = decode_oct_u32_avx2(syms, base, raw_ptr, luts, &mut bits);
                let has_top = _mm256_cmpeq_epi32(_mm256_and_si256(u, tb_v), tb_v);
                let mask = _mm256_blendv_epi8(wm_v, tb_v, has_top);
                let out = _mm256_sllv_epi32(_mm256_xor_si256(u, mask), shift_v);
                #[expect(clippy::cast_ptr_alignment, reason = "the store is unaligned")]
                _mm256_storeu_si256(dst_ptr.add(base).cast::<__m256i>(), out);
            }
        }
        let mut pos = octs * 8;
        if pos + 4 <= blen {
            for (lane, bit) in bits.iter_mut().enumerate() {
                let u = decode_row(*syms.get_unchecked(pos + lane), raw_ptr, luts, bit);
                *dst.get_unchecked_mut(pos + lane) =
                    ordered_quant_to_f32(u, tz, width_mask, top_bit);
            }
            pos += 4;
        }
        for i in pos..blen {
            let u = decode_row(*syms.get_unchecked(i), raw_ptr, luts, &mut bits[0]);
            *dst.get_unchecked_mut(i) = ordered_quant_to_f32(u, tz, width_mask, top_bit);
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
    let mut bits = [
        lane_byte_offs[0] * 8,
        lane_byte_offs[1] * 8,
        lane_byte_offs[2] * 8,
        lane_byte_offs[3] * 8,
    ];

    if tz == 0 {
        let sign = _mm256_set1_epi64x(i64::MIN);
        let zero = _mm256_setzero_si256();
        // SAFETY: Caller guarantees `dst.len() == blen` and `raw_bits` has >= 16B trailing slack.
        unsafe {
            for q in 0..quads {
                let base = q * 4;
                let u = decode_quad_avx2(syms, base, raw_ptr, luts, &mut bits);
                let flipped = _mm256_xor_si256(u, sign);
                let mask = _mm256_or_si256(_mm256_cmpgt_epi64(zero, flipped), sign);
                #[expect(clippy::cast_ptr_alignment, reason = "the store is unaligned")]
                _mm256_storeu_si256(
                    dst_ptr.add(base).cast::<__m256i>(),
                    _mm256_xor_si256(u, mask),
                );
            }
            for i in (quads * 4)..blen {
                let u = decode_row(*syms.get_unchecked(i), raw_ptr, luts, &mut bits[0]);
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
                let u = decode_quad_avx2(syms, base, raw_ptr, luts, &mut bits);
                let has_top = _mm256_cmpeq_epi64(_mm256_and_si256(u, tb_v), tb_v);
                let mask = _mm256_blendv_epi8(wm_v, tb_v, has_top);
                let out = _mm256_sllv_epi64(_mm256_xor_si256(u, mask), shift_v);
                #[expect(clippy::cast_ptr_alignment, reason = "the store is unaligned")]
                _mm256_storeu_si256(dst_ptr.add(base).cast::<__m256i>(), out);
            }
            for i in (quads * 4)..blen {
                let u = decode_row(*syms.get_unchecked(i), raw_ptr, luts, &mut bits[0]);
                *dst.get_unchecked_mut(i) = ordered_quant_to_f64(u, tz, width_mask, top_bit);
            }
        }
    }
}
