// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! `x86_64` AVX-512F (and AVX-512F + BMI2) 4-way interleaved `f64` and `f32` unpackers.

use core::arch::x86_64::_mm_loadl_epi64;
use core::arch::x86_64::_mm256_loadu_si256;
use core::arch::x86_64::_mm256_storeu_si256;
use core::arch::x86_64::_mm512_add_epi64;
use core::arch::x86_64::_mm512_and_si512;
use core::arch::x86_64::_mm512_broadcast_i64x4;
use core::arch::x86_64::_mm512_castsi512_si256;
use core::arch::x86_64::_mm512_cvtepu8_epi64;
use core::arch::x86_64::_mm512_i64gather_epi64;
use core::arch::x86_64::_mm512_loadu_si512;
use core::arch::x86_64::_mm512_mask_add_epi64;
use core::arch::x86_64::_mm512_mask_mov_epi64;
use core::arch::x86_64::_mm512_permutexvar_epi64;
use core::arch::x86_64::_mm512_set_epi64;
use core::arch::x86_64::_mm512_set1_epi32;
use core::arch::x86_64::_mm512_set1_epi64;
use core::arch::x86_64::_mm512_shuffle_i64x2;
use core::arch::x86_64::_mm512_sllv_epi32;
use core::arch::x86_64::_mm512_sllv_epi64;
use core::arch::x86_64::_mm512_srai_epi32;
use core::arch::x86_64::_mm512_srai_epi64;
use core::arch::x86_64::_mm512_srli_epi64;
use core::arch::x86_64::_mm512_srlv_epi64;
use core::arch::x86_64::_mm512_storeu_si512;
use core::arch::x86_64::_mm512_ternarylogic_epi32;
use core::arch::x86_64::_mm512_ternarylogic_epi64;
use core::arch::x86_64::_mm512_test_epi64_mask;
use core::arch::x86_64::_mm512_xor_si512;

use super::avx2::decode_row;
use super::avx2::decode_row_bmi2;
use crate::float::ordered_quant_to_f32;
use crate::float::ordered_quant_to_f64;
use crate::float::ordered_to_f64_tz0;
use crate::pack::DecodeLuts;
use crate::pack::decode::ids_below;
use crate::pack::decode::unpack_fixed;

/// Two quads share a vector of duplicated lane cursors. Keep the
/// widths, lower bounds and masks in registers for IDs below eight.
#[target_feature(enable = "avx512f")]
unsafe fn small_f64(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    tz: u8,
    dst: &mut [f64],
) {
    let (octs, tail) = syms.as_chunks::<8>();
    let (out, rest) = dst.as_chunks_mut::<8>();
    let mut cursor = lane_byte_offs.map(|offset| (offset * 8) as u64);
    let width_mask = u64::MAX >> tz;
    let top_bit = 1u64 << (63 - tz);
    let wm = _mm512_set1_epi64(width_mask as i64);
    let top = _mm512_set1_epi64(top_bit as i64);
    let shift = _mm512_set1_epi64(i64::from(tz));
    let seven = _mm512_set1_epi64(7);

    // SAFETY: All IDs fit the first eight table entries. The caller
    // supplies padded lanes, widths <=57, and one output per symbol.
    unsafe {
        let widths = _mm512_cvtepu8_epi64(_mm_loadl_epi64(luts.eb.as_ptr().cast()));
        let lowers = _mm512_loadu_si512(luts.lo.as_ptr().cast());
        let masks = _mm512_loadu_si512(luts.mask.as_ptr().cast());
        let mut bits = _mm512_broadcast_i64x4(_mm256_loadu_si256(cursor.as_ptr().cast()));
        for (ids, values) in octs.iter().zip(out) {
            let index = _mm512_cvtepu8_epi64(_mm_loadl_epi64(ids.as_ptr().cast()));
            let width = _mm512_permutexvar_epi64(index, widths);
            let swapped = _mm512_shuffle_i64x2::<0x4e>(width, width);
            // Quad 1 starts just after quad 0. Both halves advance by
            // the sum, independent of the gather and reconstruction.
            let start = _mm512_mask_add_epi64(bits, 0xf0, bits, swapped);
            bits = _mm512_add_epi64(bits, _mm512_add_epi64(width, swapped));
            let word = _mm512_i64gather_epi64::<1>(
                _mm512_srli_epi64::<3>(start),
                raw_bits.as_ptr().cast(),
            );
            let shifted = _mm512_srlv_epi64(word, _mm512_and_si512(start, seven));
            let mask = _mm512_permutexvar_epi64(index, masks);
            let lo = _mm512_permutexvar_epi64(index, lowers);
            let u = _mm512_add_epi64(lo, _mm512_and_si512(shifted, mask));
            let flip = _mm512_mask_mov_epi64(wm, _mm512_test_epi64_mask(u, top), top);
            let result = _mm512_sllv_epi64(_mm512_xor_si512(u, flip), shift);
            _mm512_storeu_si512(values.as_mut_ptr().cast(), result);
        }
        _mm256_storeu_si256(cursor.as_mut_ptr().cast(), _mm512_castsi512_si256(bits));
        let mut bits = cursor.map(|value| value as usize);
        unpack_fixed::<false, _>(tail, &mut bits, raw_bits, &luts.eb, rest, |i, word| {
            let u = luts.lo[i].wrapping_add(word & luts.mask[i]);
            ordered_quant_to_f64(u, tz, width_mask, top_bit)
        });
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
            if ids_below(syms, 8) {
                // SAFETY: AVX-512F, lane bounds and width limit match this caller.
                return unsafe { small_f64(syms, lane_byte_offs, raw_bits, luts, tz, dst) };
            }
            let blen = syms.len();
            let octs = blen / 8;
            let raw_ptr = raw_bits.as_ptr();
            let dst_ptr = dst.as_mut_ptr();
            let mut bits = lane_byte_offs.map(|o| o * 8);
            let sign = _mm512_set1_epi64(i64::MIN);
            let shift_v = _mm512_set1_epi64(i64::from(tz));
            let shifted_mask = _mm512_set1_epi64((u64::MAX << tz) as i64);

            // SAFETY: Caller guarantees `dst.len() == blen` and `raw_bits` has >= 16B slack.
            unsafe {
                let mut pack_oct = |base: usize| {
                    let u0 = $row(*syms.get_unchecked(base), raw_ptr, luts, &mut bits[0]);
                    let u1 = $row(*syms.get_unchecked(base + 1), raw_ptr, luts, &mut bits[1]);
                    let u2 = $row(*syms.get_unchecked(base + 2), raw_ptr, luts, &mut bits[2]);
                    let u3 = $row(*syms.get_unchecked(base + 3), raw_ptr, luts, &mut bits[3]);
                    let u4 = $row(*syms.get_unchecked(base + 4), raw_ptr, luts, &mut bits[0]);
                    let u5 = $row(*syms.get_unchecked(base + 5), raw_ptr, luts, &mut bits[1]);
                    let u6 = $row(*syms.get_unchecked(base + 6), raw_ptr, luts, &mut bits[2]);
                    let u7 = $row(*syms.get_unchecked(base + 7), raw_ptr, luts, &mut bits[3]);
                    _mm512_set_epi64(
                        u7 as i64, u6 as i64, u5 as i64, u4 as i64, u3 as i64, u2 as i64,
                        u1 as i64, u0 as i64,
                    )
                };
                if tz == 0 {
                    for o in 0..octs {
                        let base = o * 8;
                        let u = pack_oct(base);
                        let out = _mm512_ternarylogic_epi64::<0x4B>(
                            u,
                            _mm512_srai_epi64::<63>(u),
                            sign,
                        );
                        _mm512_storeu_si512(dst_ptr.add(base).cast(), out);
                    }
                } else {
                    for o in 0..octs {
                        let base = o * 8;
                        let u = pack_oct(base);
                        let shifted = _mm512_sllv_epi64(u, shift_v);
                        let out = _mm512_and_si512(
                            _mm512_ternarylogic_epi64::<0x4B>(
                                shifted,
                                _mm512_srai_epi64::<63>(shifted),
                                sign,
                            ),
                            shifted_mask,
                        );
                        _mm512_storeu_si512(dst_ptr.add(base).cast(), out);
                    }
                }
                let width_mask = u64::MAX >> tz;
                let top_bit = 1u64 << (63 - tz);
                let mut pos = octs * 8;
                if pos + 4 <= blen {
                    for (lane, bit) in bits.iter_mut().enumerate() {
                        let u = $row(*syms.get_unchecked(pos + lane), raw_ptr, luts, bit);
                        *dst.get_unchecked_mut(pos + lane) = if tz == 0 {
                            ordered_to_f64_tz0(u)
                        } else {
                            ordered_quant_to_f64(u, tz, width_mask, top_bit)
                        };
                    }
                    pos += 4;
                }
                for i in pos..blen {
                    let u = $row(*syms.get_unchecked(i), raw_ptr, luts, &mut bits[0]);
                    *dst.get_unchecked_mut(i) = if tz == 0 {
                        ordered_to_f64_tz0(u)
                    } else {
                        ordered_quant_to_f64(u, tz, width_mask, top_bit)
                    };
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
            let chunks16 = blen / 16;
            let raw_ptr = raw_bits.as_ptr();
            let dst_ptr = dst.as_mut_ptr();
            let mut bits = lane_byte_offs.map(|o| o * 8);
            let sign = _mm512_set1_epi32(i32::MIN);
            let shift_v = _mm512_set1_epi32(i32::from(tz));
            let shifted_mask = _mm512_set1_epi32((u32::MAX << tz) as i32);

            // SAFETY: Caller guarantees `dst.len() == blen` and `raw_bits` has >= 16B slack.
            unsafe {
                let mut pack_16 = |base: usize| {
                    let mut pairs = [0i64; 8];
                    for (q, pair_slot) in pairs.chunks_exact_mut(2).enumerate() {
                        let row_base = base + q * 4;
                        let u0 = $row(*syms.get_unchecked(row_base), raw_ptr, luts, &mut bits[0])
                            as u32;
                        let u1 = $row(
                            *syms.get_unchecked(row_base + 1),
                            raw_ptr,
                            luts,
                            &mut bits[1],
                        ) as u32;
                        let u2 = $row(
                            *syms.get_unchecked(row_base + 2),
                            raw_ptr,
                            luts,
                            &mut bits[2],
                        ) as u32;
                        let u3 = $row(
                            *syms.get_unchecked(row_base + 3),
                            raw_ptr,
                            luts,
                            &mut bits[3],
                        ) as u32;
                        pair_slot[0] = (u64::from(u0) | (u64::from(u1) << 32)) as i64;
                        pair_slot[1] = (u64::from(u2) | (u64::from(u3) << 32)) as i64;
                    }
                    _mm512_set_epi64(
                        pairs[7], pairs[6], pairs[5], pairs[4], pairs[3], pairs[2], pairs[1],
                        pairs[0],
                    )
                };
                if tz == 0 {
                    for c in 0..chunks16 {
                        let base = c * 16;
                        let u = pack_16(base);
                        let out = _mm512_ternarylogic_epi32::<0x4B>(
                            u,
                            _mm512_srai_epi32::<31>(u),
                            sign,
                        );
                        _mm512_storeu_si512(dst_ptr.add(base).cast(), out);
                    }
                } else {
                    for c in 0..chunks16 {
                        let base = c * 16;
                        let u = pack_16(base);
                        let shifted = _mm512_sllv_epi32(u, shift_v);
                        let out = _mm512_and_si512(
                            _mm512_ternarylogic_epi32::<0x4B>(
                                shifted,
                                _mm512_srai_epi32::<31>(shifted),
                                sign,
                            ),
                            shifted_mask,
                        );
                        _mm512_storeu_si512(dst_ptr.add(base).cast(), out);
                    }
                }
                let width_mask = u32::MAX >> tz;
                let top_bit = 1u32 << (31 - tz);
                let mut pos = chunks16 * 16;
                while pos + 4 <= blen {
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
    /// AVX-512F 4-way unpack directly into `f64` (8 lanes/iter) for `1 <= max_ebits <= 57`.
    unpack_block_4way_f64_avx512,
    "avx512f",
    decode_row
);

define_unpack_f64!(
    /// AVX-512F + BMI2 4-way unpack directly into `f64` (8 lanes/iter) for `1 <= max_ebits <= 57`.
    unpack_block_4way_f64_avx512_bmi2,
    "avx512f,bmi2",
    decode_row_bmi2
);

define_unpack_f32!(
    /// AVX-512F 4-way unpack directly into `f32` (16 lanes/iter) for `1 <= max_ebits <= 32`.
    unpack_block_4way_f32_avx512,
    "avx512f",
    decode_row
);

define_unpack_f32!(
    /// AVX-512F + BMI2 4-way unpack directly into `f32` (16 lanes/iter) for `1 <= max_ebits <= 32`.
    unpack_block_4way_f32_avx512_bmi2,
    "avx512f,bmi2",
    decode_row_bmi2
);
