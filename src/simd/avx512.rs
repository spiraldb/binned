// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! `x86_64` AVX-512F 4-way interleaved unpackers (2 quads = 8 `u64` lanes per `__m512i`).

use core::arch::x86_64::__m512i;
use core::arch::x86_64::_mm512_add_epi64;
use core::arch::x86_64::_mm512_and_si512;
use core::arch::x86_64::_mm512_mask_mov_epi64;
use core::arch::x86_64::_mm512_or_si512;
use core::arch::x86_64::_mm512_set_epi64;
use core::arch::x86_64::_mm512_set1_epi64;
use core::arch::x86_64::_mm512_sllv_epi64;
use core::arch::x86_64::_mm512_srav_epi64;
use core::arch::x86_64::_mm512_srlv_epi64;
use core::arch::x86_64::_mm512_storeu_si512;
use core::arch::x86_64::_mm512_test_epi64_mask;
use core::arch::x86_64::_mm512_xor_si512;

use crate::float::ordered_quant_to_f64;
use crate::float::ordered_to_f64_tz0;
use crate::pack::DecodeLuts;

/// Decodes 2 consecutive quads (8 elements) into a single AVX-512 `__m512i`.
#[inline]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn decode_oct_avx512(
    syms: &[u8],
    base: usize,
    raw_ptr: *const u8,
    luts: &DecodeLuts,
    bo0: &mut usize,
    bo1: &mut usize,
    bo2: &mut usize,
    bo3: &mut usize,
) -> __m512i {
    // SAFETY: Caller guarantees `base + 7 < syms.len()` and `raw_ptr` has >= 16B trailing slack.
    unsafe {
        // Quad 0
        let s0 = usize::from(*syms.get_unchecked(base));
        let s1 = usize::from(*syms.get_unchecked(base + 1));
        let s2 = usize::from(*syms.get_unchecked(base + 2));
        let s3 = usize::from(*syms.get_unchecked(base + 3));

        let w0 = raw_ptr.add(*bo0 >> 3).cast::<u64>().read_unaligned();
        let w1 = raw_ptr.add(*bo1 >> 3).cast::<u64>().read_unaligned();
        let w2 = raw_ptr.add(*bo2 >> 3).cast::<u64>().read_unaligned();
        let w3 = raw_ptr.add(*bo3 >> 3).cast::<u64>().read_unaligned();

        let sh0 = (*bo0 & 7) as i64;
        let sh1 = (*bo1 & 7) as i64;
        let sh2 = (*bo2 & 7) as i64;
        let sh3 = (*bo3 & 7) as i64;

        *bo0 += usize::from(*luts.eb.get_unchecked(s0));
        *bo1 += usize::from(*luts.eb.get_unchecked(s1));
        *bo2 += usize::from(*luts.eb.get_unchecked(s2));
        *bo3 += usize::from(*luts.eb.get_unchecked(s3));

        // Quad 1
        let s4 = usize::from(*syms.get_unchecked(base + 4));
        let s5 = usize::from(*syms.get_unchecked(base + 5));
        let s6 = usize::from(*syms.get_unchecked(base + 6));
        let s7 = usize::from(*syms.get_unchecked(base + 7));

        let w4 = raw_ptr.add(*bo0 >> 3).cast::<u64>().read_unaligned();
        let w5 = raw_ptr.add(*bo1 >> 3).cast::<u64>().read_unaligned();
        let w6 = raw_ptr.add(*bo2 >> 3).cast::<u64>().read_unaligned();
        let w7 = raw_ptr.add(*bo3 >> 3).cast::<u64>().read_unaligned();

        let sh4 = (*bo0 & 7) as i64;
        let sh5 = (*bo1 & 7) as i64;
        let sh6 = (*bo2 & 7) as i64;
        let sh7 = (*bo3 & 7) as i64;

        *bo0 += usize::from(*luts.eb.get_unchecked(s4));
        *bo1 += usize::from(*luts.eb.get_unchecked(s5));
        *bo2 += usize::from(*luts.eb.get_unchecked(s6));
        *bo3 += usize::from(*luts.eb.get_unchecked(s7));

        let w = _mm512_set_epi64(
            w7 as i64, w6 as i64, w5 as i64, w4 as i64, w3 as i64, w2 as i64, w1 as i64, w0 as i64,
        );
        let sh = _mm512_set_epi64(sh7, sh6, sh5, sh4, sh3, sh2, sh1, sh0);
        let lo = _mm512_set_epi64(
            *luts.lo.get_unchecked(s7) as i64,
            *luts.lo.get_unchecked(s6) as i64,
            *luts.lo.get_unchecked(s5) as i64,
            *luts.lo.get_unchecked(s4) as i64,
            *luts.lo.get_unchecked(s3) as i64,
            *luts.lo.get_unchecked(s2) as i64,
            *luts.lo.get_unchecked(s1) as i64,
            *luts.lo.get_unchecked(s0) as i64,
        );
        let mask = _mm512_set_epi64(
            *luts.mask.get_unchecked(s7) as i64,
            *luts.mask.get_unchecked(s6) as i64,
            *luts.mask.get_unchecked(s5) as i64,
            *luts.mask.get_unchecked(s4) as i64,
            *luts.mask.get_unchecked(s3) as i64,
            *luts.mask.get_unchecked(s2) as i64,
            *luts.mask.get_unchecked(s1) as i64,
            *luts.mask.get_unchecked(s0) as i64,
        );

        let rem = _mm512_and_si512(_mm512_srlv_epi64(w, sh), mask);
        _mm512_add_epi64(lo, rem)
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn decode_tail_u64(
    syms: &[u8],
    start: usize,
    raw_ptr: *const u8,
    luts: &DecodeLuts,
    bo0: &mut usize,
    bo1: &mut usize,
    bo2: &mut usize,
    bo3: &mut usize,
    mut write: impl FnMut(usize, u64),
) {
    let blen = syms.len();
    let mut pos = start;
    // SAFETY: Caller guarantees `raw_ptr` has >= 16B trailing slack.
    unsafe {
        if pos + 4 <= blen {
            let s0 = usize::from(*syms.get_unchecked(pos));
            let s1 = usize::from(*syms.get_unchecked(pos + 1));
            let s2 = usize::from(*syms.get_unchecked(pos + 2));
            let s3 = usize::from(*syms.get_unchecked(pos + 3));
            let w0 = raw_ptr.add(*bo0 >> 3).cast::<u64>().read_unaligned();
            let w1 = raw_ptr.add(*bo1 >> 3).cast::<u64>().read_unaligned();
            let w2 = raw_ptr.add(*bo2 >> 3).cast::<u64>().read_unaligned();
            let w3 = raw_ptr.add(*bo3 >> 3).cast::<u64>().read_unaligned();
            write(
                pos,
                luts.lo
                    .get_unchecked(s0)
                    .wrapping_add((w0 >> (*bo0 & 7)) & *luts.mask.get_unchecked(s0)),
            );
            write(
                pos + 1,
                luts.lo
                    .get_unchecked(s1)
                    .wrapping_add((w1 >> (*bo1 & 7)) & *luts.mask.get_unchecked(s1)),
            );
            write(
                pos + 2,
                luts.lo
                    .get_unchecked(s2)
                    .wrapping_add((w2 >> (*bo2 & 7)) & *luts.mask.get_unchecked(s2)),
            );
            write(
                pos + 3,
                luts.lo
                    .get_unchecked(s3)
                    .wrapping_add((w3 >> (*bo3 & 7)) & *luts.mask.get_unchecked(s3)),
            );
            *bo0 += usize::from(*luts.eb.get_unchecked(s0));
            *bo1 += usize::from(*luts.eb.get_unchecked(s1));
            *bo2 += usize::from(*luts.eb.get_unchecked(s2));
            *bo3 += usize::from(*luts.eb.get_unchecked(s3));
            pos += 4;
        }
        for i in pos..blen {
            let s = usize::from(*syms.get_unchecked(i));
            let w = raw_ptr.add(*bo0 >> 3).cast::<u64>().read_unaligned();
            let u = luts
                .lo
                .get_unchecked(s)
                .wrapping_add((w >> (*bo0 & 7)) & *luts.mask.get_unchecked(s));
            *bo0 += usize::from(*luts.eb.get_unchecked(s));
            write(i, u);
        }
    }
}

/// AVX-512F 4-way unpack into `u64` (8 lanes/iter) for `1 <= max_ebits <= 57`.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn unpack_block_4way_u64_avx512(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    dst: &mut [u64],
) {
    let blen = syms.len();
    let octs = blen / 8;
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
        for o in 0..octs {
            let base = o * 8;
            let u = decode_oct_avx512(
                syms, base, raw_ptr, luts, &mut bo0, &mut bo1, &mut bo2, &mut bo3,
            );
            _mm512_storeu_si512(dst_ptr.add(base).cast(), u);
        }
        decode_tail_u64(
            syms,
            octs * 8,
            raw_ptr,
            luts,
            &mut bo0,
            &mut bo1,
            &mut bo2,
            &mut bo3,
            |i, u| *dst.get_unchecked_mut(i) = u,
        );
    }
}

/// AVX-512F 4-way unpack directly into `i64` (8 lanes/iter) for `1 <= max_ebits <= 57`.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn unpack_block_4way_i64_avx512(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    dst: &mut [i64],
) {
    let blen = syms.len();
    let octs = blen / 8;
    let raw_ptr = raw_bits.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let sign = _mm512_set1_epi64(i64::MIN);
    let (mut bo0, mut bo1, mut bo2, mut bo3) = (
        lane_byte_offs[0] * 8,
        lane_byte_offs[1] * 8,
        lane_byte_offs[2] * 8,
        lane_byte_offs[3] * 8,
    );

    // SAFETY: Caller guarantees `dst.len() == blen` and `raw_bits` has >= 16B trailing slack.
    unsafe {
        for o in 0..octs {
            let base = o * 8;
            let u = decode_oct_avx512(
                syms, base, raw_ptr, luts, &mut bo0, &mut bo1, &mut bo2, &mut bo3,
            );
            _mm512_storeu_si512(dst_ptr.add(base).cast(), _mm512_xor_si512(u, sign));
        }
        decode_tail_u64(
            syms,
            octs * 8,
            raw_ptr,
            luts,
            &mut bo0,
            &mut bo1,
            &mut bo2,
            &mut bo3,
            |i, u| *dst.get_unchecked_mut(i) = (u ^ (1u64 << 63)) as i64,
        );
    }
}

/// AVX-512F 4-way unpack directly into `f64` (8 lanes/iter) for `1 <= max_ebits <= 57`.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn unpack_block_4way_f64_avx512(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    tz: u8,
    dst: &mut [f64],
) {
    let blen = syms.len();
    let octs = blen / 8;
    let raw_ptr = raw_bits.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let (mut bo0, mut bo1, mut bo2, mut bo3) = (
        lane_byte_offs[0] * 8,
        lane_byte_offs[1] * 8,
        lane_byte_offs[2] * 8,
        lane_byte_offs[3] * 8,
    );

    if tz == 0 {
        let sign = _mm512_set1_epi64(i64::MIN);
        let shift63 = _mm512_set1_epi64(63);
        // SAFETY: Caller guarantees `dst.len() == blen` and `raw_bits` has >= 16B trailing slack.
        unsafe {
            for o in 0..octs {
                let base = o * 8;
                let u = decode_oct_avx512(
                    syms, base, raw_ptr, luts, &mut bo0, &mut bo1, &mut bo2, &mut bo3,
                );
                let flipped = _mm512_xor_si512(u, sign);
                let mask = _mm512_or_si512(_mm512_srav_epi64(flipped, shift63), sign);
                _mm512_storeu_si512(dst_ptr.add(base).cast(), _mm512_xor_si512(u, mask));
            }
            decode_tail_u64(
                syms,
                octs * 8,
                raw_ptr,
                luts,
                &mut bo0,
                &mut bo1,
                &mut bo2,
                &mut bo3,
                |i, u| *dst.get_unchecked_mut(i) = ordered_to_f64_tz0(u),
            );
        }
    } else {
        let width_mask = u64::MAX >> tz;
        let top_bit = 1u64 << (63 - tz);
        let wm_v = _mm512_set1_epi64(width_mask as i64);
        let tb_v = _mm512_set1_epi64(top_bit as i64);
        let shift_v = _mm512_set1_epi64(i64::from(tz));
        // SAFETY: Caller guarantees `dst.len() == blen` and `raw_bits` has >= 16B trailing slack.
        unsafe {
            for o in 0..octs {
                let base = o * 8;
                let u = decode_oct_avx512(
                    syms, base, raw_ptr, luts, &mut bo0, &mut bo1, &mut bo2, &mut bo3,
                );
                let has_top = _mm512_test_epi64_mask(u, tb_v);
                let mask = _mm512_mask_mov_epi64(wm_v, has_top, tb_v);
                let out = _mm512_sllv_epi64(_mm512_xor_si512(u, mask), shift_v);
                _mm512_storeu_si512(dst_ptr.add(base).cast(), out);
            }
            decode_tail_u64(
                syms,
                octs * 8,
                raw_ptr,
                luts,
                &mut bo0,
                &mut bo1,
                &mut bo2,
                &mut bo3,
                |i, u| *dst.get_unchecked_mut(i) = ordered_quant_to_f64(u, tz, width_mask, top_bit),
            );
        }
    }
}
