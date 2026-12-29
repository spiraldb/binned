// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! `x86_64` AVX2 (and AVX2 + BMI2) 4-way interleaved `f64` and `f32` unpackers.

use core::arch::x86_64::__m256i;
use core::arch::x86_64::_bzhi_u64;
use core::arch::x86_64::_mm_cvtsi32_si128;
use core::arch::x86_64::_mm256_and_si256;
use core::arch::x86_64::_mm256_blendv_epi8;
use core::arch::x86_64::_mm256_cmpeq_epi64;
use core::arch::x86_64::_mm256_cmpgt_epi64;
use core::arch::x86_64::_mm256_or_si256;
use core::arch::x86_64::_mm256_set_epi64x;
use core::arch::x86_64::_mm256_set1_epi32;
use core::arch::x86_64::_mm256_set1_epi64x;
use core::arch::x86_64::_mm256_setzero_si256;
use core::arch::x86_64::_mm256_sll_epi32;
use core::arch::x86_64::_mm256_sllv_epi64;
use core::arch::x86_64::_mm256_srai_epi32;
use core::arch::x86_64::_mm256_srli_epi32;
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

/// Decodes one row using BMI2 (`shrx` + `bzhi`), avoiding x86 `CL`-register shift serialization
/// across the four independent lanes and eliminating `mask[]` loads.
///
/// # Safety
///
/// CPU supports BMI2; `*bit` addresses a remainder of at most 57 bits with 16 bytes of slack.
#[inline]
#[target_feature(enable = "bmi2")]
pub(super) unsafe fn decode_row_bmi2(
    id: u8,
    raw_ptr: *const u8,
    luts: &DecodeLuts,
    bit: &mut usize,
) -> u64 {
    let s = usize::from(id);
    // SAFETY: The caller guarantees the slack, and the tables have 256 entries.
    unsafe {
        let eb = *luts.eb.get_unchecked(s);
        let w = raw_ptr.add(*bit >> 3).cast::<u64>().read_unaligned() >> (*bit & 7);
        *bit += usize::from(eb);
        luts.lo
            .get_unchecked(s)
            .wrapping_add(_bzhi_u64(w, u32::from(eb)))
    }
}

macro_rules! define_unpack_f64 {
    ($(#[$meta:meta])* $fn_name:ident, $features:literal, $row:ident) => {
        $(#[$meta])*
        #[target_feature(enable = $features)]
        pub(crate) unsafe fn $fn_name(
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
            let mut bits = lane_byte_offs.map(|o| o * 8);

            // SAFETY: Caller guarantees `dst.len() == blen` and `raw_bits` has >= 16B slack.
            unsafe {
                if tz == 0 {
                    let sign = _mm256_set1_epi64x(i64::MIN);
                    let zero = _mm256_setzero_si256();
                    for q in 0..quads {
                        let base = q * 4;
                        let u0 = $row(*syms.get_unchecked(base), raw_ptr, luts, &mut bits[0]);
                        let u1 = $row(*syms.get_unchecked(base + 1), raw_ptr, luts, &mut bits[1]);
                        let u2 = $row(*syms.get_unchecked(base + 2), raw_ptr, luts, &mut bits[2]);
                        let u3 = $row(*syms.get_unchecked(base + 3), raw_ptr, luts, &mut bits[3]);
                        let u = _mm256_set_epi64x(u3 as i64, u2 as i64, u1 as i64, u0 as i64);
                        let flipped = _mm256_xor_si256(u, sign);
                        let mask = _mm256_or_si256(_mm256_cmpgt_epi64(zero, flipped), sign);
                        #[expect(clippy::cast_ptr_alignment, reason = "the store is unaligned")]
                        _mm256_storeu_si256(
                            dst_ptr.add(base).cast::<__m256i>(),
                            _mm256_xor_si256(u, mask),
                        );
                    }
                    for i in (quads * 4)..blen {
                        let u = $row(*syms.get_unchecked(i), raw_ptr, luts, &mut bits[0]);
                        *dst.get_unchecked_mut(i) = ordered_to_f64_tz0(u);
                    }
                } else {
                    let width_mask = u64::MAX >> tz;
                    let top_bit = 1u64 << (63 - tz);
                    let wm_v = _mm256_set1_epi64x(width_mask as i64);
                    let tb_v = _mm256_set1_epi64x(top_bit as i64);
                    let shift_v = _mm256_set1_epi64x(i64::from(tz));
                    for q in 0..quads {
                        let base = q * 4;
                        let u0 = $row(*syms.get_unchecked(base), raw_ptr, luts, &mut bits[0]);
                        let u1 = $row(*syms.get_unchecked(base + 1), raw_ptr, luts, &mut bits[1]);
                        let u2 = $row(*syms.get_unchecked(base + 2), raw_ptr, luts, &mut bits[2]);
                        let u3 = $row(*syms.get_unchecked(base + 3), raw_ptr, luts, &mut bits[3]);
                        let u = _mm256_set_epi64x(u3 as i64, u2 as i64, u1 as i64, u0 as i64);
                        let has_top = _mm256_cmpeq_epi64(_mm256_and_si256(u, tb_v), tb_v);
                        let mask = _mm256_blendv_epi8(wm_v, tb_v, has_top);
                        let out = _mm256_sllv_epi64(_mm256_xor_si256(u, mask), shift_v);
                        #[expect(clippy::cast_ptr_alignment, reason = "the store is unaligned")]
                        _mm256_storeu_si256(dst_ptr.add(base).cast::<__m256i>(), out);
                    }
                    for i in (quads * 4)..blen {
                        let u = $row(*syms.get_unchecked(i), raw_ptr, luts, &mut bits[0]);
                        *dst.get_unchecked_mut(i) = ordered_quant_to_f64(u, tz, width_mask, top_bit);
                    }
                }
            }
        }
    };
}

macro_rules! define_unpack_f32 {
    ($(#[$meta:meta])* $fn_name:ident, $features:literal, $row:ident) => {
        $(#[$meta])*
        #[target_feature(enable = $features)]
        pub(crate) unsafe fn $fn_name(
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
            let mut bits = lane_byte_offs.map(|o| o * 8);

            // SAFETY: Caller guarantees `dst.len() == blen` and `raw_bits` has >= 16B slack.
            unsafe {
                let mut pack_oct = |base: usize| {
                    let u0 = $row(*syms.get_unchecked(base), raw_ptr, luts, &mut bits[0]) as u32;
                    let u1 = $row(*syms.get_unchecked(base + 1), raw_ptr, luts, &mut bits[1]) as u32;
                    let u2 = $row(*syms.get_unchecked(base + 2), raw_ptr, luts, &mut bits[2]) as u32;
                    let u3 = $row(*syms.get_unchecked(base + 3), raw_ptr, luts, &mut bits[3]) as u32;
                    let u4 = $row(*syms.get_unchecked(base + 4), raw_ptr, luts, &mut bits[0]) as u32;
                    let u5 = $row(*syms.get_unchecked(base + 5), raw_ptr, luts, &mut bits[1]) as u32;
                    let u6 = $row(*syms.get_unchecked(base + 6), raw_ptr, luts, &mut bits[2]) as u32;
                    let u7 = $row(*syms.get_unchecked(base + 7), raw_ptr, luts, &mut bits[3]) as u32;
                    let p0 = u64::from(u0) | (u64::from(u1) << 32);
                    let p1 = u64::from(u2) | (u64::from(u3) << 32);
                    let p2 = u64::from(u4) | (u64::from(u5) << 32);
                    let p3 = u64::from(u6) | (u64::from(u7) << 32);
                    _mm256_set_epi64x(p3 as i64, p2 as i64, p1 as i64, p0 as i64)
                };
                let sign = _mm256_set1_epi32(i32::MIN);
                if tz == 0 {
                    for o in 0..octs {
                        let base = o * 8;
                        let u = pack_oct(base);
                        let flipped = _mm256_xor_si256(u, sign);
                        let neg = _mm256_srai_epi32::<31>(flipped);
                        let out = _mm256_xor_si256(flipped, _mm256_srli_epi32::<1>(neg));
                        #[expect(clippy::cast_ptr_alignment, reason = "the store is unaligned")]
                        _mm256_storeu_si256(dst_ptr.add(base).cast::<__m256i>(), out);
                    }
                } else {
                    let shift = _mm_cvtsi32_si128(i32::from(tz));
                    let low_mask = _mm256_set1_epi32(((u32::MAX << tz) & 0x7fff_ffff) as i32);
                    for o in 0..octs {
                        let base = o * 8;
                        let u = pack_oct(base);
                        let shifted = _mm256_sll_epi32(u, shift);
                        let flipped = _mm256_xor_si256(shifted, sign);
                        let neg = _mm256_srai_epi32::<31>(flipped);
                        let out = _mm256_xor_si256(flipped, _mm256_and_si256(neg, low_mask));
                        #[expect(clippy::cast_ptr_alignment, reason = "the store is unaligned")]
                        _mm256_storeu_si256(dst_ptr.add(base).cast::<__m256i>(), out);
                    }
                }
                let mut pos = octs * 8;
                if pos + 4 <= blen {
                    for (lane, bit) in bits.iter_mut().enumerate() {
                        let u = $row(*syms.get_unchecked(pos + lane), raw_ptr, luts, bit);
                        *dst.get_unchecked_mut(pos + lane) =
                            ordered_quant_to_f32(u, tz, width_mask, top_bit);
                    }
                    pos += 4;
                }
                for i in pos..blen {
                    let u = $row(*syms.get_unchecked(i), raw_ptr, luts, &mut bits[0]);
                    *dst.get_unchecked_mut(i) = ordered_quant_to_f32(u, tz, width_mask, top_bit);
                }
            }
        }
    };
}

define_unpack_f64!(
    /// AVX2 + BMI2 4-way unpack directly into `f64` for `1 <= max_ebits <= 57`.
    unpack_block_4way_f64_avx2_bmi2,
    "avx2,bmi2",
    decode_row_bmi2
);

define_unpack_f64!(
    /// AVX2 4-way unpack directly into `f64` for `1 <= max_ebits <= 57`.
    unpack_block_4way_f64_avx2,
    "avx2",
    decode_row
);

define_unpack_f32!(
    /// AVX2 + BMI2 4-way unpack directly into `f32` (8 lanes/iter) for `1 <= max_ebits <= 32`.
    unpack_block_4way_f32_avx2_bmi2,
    "avx2,bmi2",
    decode_row_bmi2
);

define_unpack_f32!(
    /// AVX2 4-way unpack directly into `f32` (8 lanes/iter) for `1 <= max_ebits <= 32`.
    unpack_block_4way_f32_avx2,
    "avx2",
    decode_row
);
