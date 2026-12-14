// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! SIMD Pow2 encoding for values below 2^29: two rows per lane fit in a u64 store.

use core::arch::x86_64::__m256i;
use core::arch::x86_64::_mm_cvtsi128_si32;
use core::arch::x86_64::_mm_setr_epi8;
use core::arch::x86_64::_mm_shuffle_epi8;
use core::arch::x86_64::_mm_storel_epi64;
use core::arch::x86_64::_mm256_add_epi64;
use core::arch::x86_64::_mm256_and_si256;
use core::arch::x86_64::_mm256_andnot_si256;
use core::arch::x86_64::_mm256_castpd_si256;
use core::arch::x86_64::_mm256_castsi256_si128;
use core::arch::x86_64::_mm256_cmpgt_epi64;
use core::arch::x86_64::_mm256_cvtepi32_pd;
use core::arch::x86_64::_mm256_loadu_si256;
use core::arch::x86_64::_mm256_or_si256;
use core::arch::x86_64::_mm256_permutevar8x32_epi32;
use core::arch::x86_64::_mm256_set1_epi64x;
use core::arch::x86_64::_mm256_setr_epi32;
use core::arch::x86_64::_mm256_setzero_si256;
use core::arch::x86_64::_mm256_sllv_epi64;
use core::arch::x86_64::_mm256_srli_epi64;
use core::arch::x86_64::_mm256_srlv_epi64;
use core::arch::x86_64::_mm256_sub_epi64;
use core::arch::x86_64::_mm256_subs_epu16;
use core::arch::x86_64::_mm512_andnot_si512;
use core::arch::x86_64::_mm512_castsi512_si256;
use core::arch::x86_64::_mm512_cmpneq_epi64_mask;
use core::arch::x86_64::_mm512_cvtepi64_epi8;
use core::arch::x86_64::_mm512_extracti64x4_epi64;
use core::arch::x86_64::_mm512_loadu_si512;
use core::arch::x86_64::_mm512_lzcnt_epi64;
use core::arch::x86_64::_mm512_maskz_sub_epi64;
use core::arch::x86_64::_mm512_set1_epi64;
use core::arch::x86_64::_mm512_setzero_si512;
use core::arch::x86_64::_mm512_sllv_epi64;
use core::arch::x86_64::_mm512_sub_epi64;
use core::mem::transmute;

use crate::pow2::pow2_sym;

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn quad_avx2(vals: *const u64, syms: *mut u8) -> (__m256i, __m256i) {
    // SAFETY: Caller supplies four values below 2^29 and space for four symbols.
    unsafe {
        let values = _mm256_loadu_si256(vals.cast());
        let order = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
        let narrow = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(values, order));
        // Every input converts exactly to f64. Its exponent gives the bit length;
        // zero has a negative biased exponent and is masked back to symbol zero.
        let doubles = _mm256_castpd_si256(_mm256_cvtepi32_pd(narrow));
        let symbols = _mm256_sub_epi64(_mm256_srli_epi64::<52>(doubles), _mm256_set1_epi64x(1022));
        let symbols =
            _mm256_and_si256(symbols, _mm256_cmpgt_epi64(symbols, _mm256_setzero_si256()));
        let narrow = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(symbols, order));
        let bytes = _mm_shuffle_epi8(
            narrow,
            _mm_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1),
        );
        syms.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(bytes));
        // Symbols fit in the low u16 of each u64 lane, so saturating subtraction
        // computes max(symbol - 1, 0) without cross-lane carries.
        let ebits = _mm256_subs_epu16(symbols, _mm256_set1_epi64x(1));
        let delta = _mm256_andnot_si256(_mm256_sllv_epi64(_mm256_set1_epi64x(-1), ebits), values);
        (delta, ebits)
    }
}

#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn write_pair(
    da: __m256i,
    ea: __m256i,
    db: __m256i,
    eb: __m256i,
    bits: &mut __m256i,
    buf: &mut __m256i,
    lanes: &mut [&mut [u8]; 4],
) {
    let seven = _mm256_set1_epi64x(7);
    let shift = _mm256_and_si256(*bits, seven);
    let word = _mm256_or_si256(
        *buf,
        _mm256_or_si256(
            _mm256_sllv_epi64(da, shift),
            _mm256_sllv_epi64(db, _mm256_add_epi64(shift, ea)),
        ),
    );
    let total = _mm256_add_epi64(ea, eb);
    let consumed = _mm256_andnot_si256(seven, _mm256_add_epi64(shift, total));
    *buf = _mm256_srlv_epi64(word, consumed);
    // SAFETY: x86_64 vectors and these arrays both contain four 64-bit lanes.
    let offsets: [usize; 4] = unsafe { transmute(_mm256_srli_epi64::<3>(*bits)) };
    let words: [u64; 4] = unsafe { transmute(word) };
    for lane in 0..4 {
        // SAFETY: Caller guarantees lane capacity for all bits and eight bytes of store slack.
        unsafe {
            lanes[lane]
                .as_mut_ptr()
                .add(offsets[lane])
                .cast::<u64>()
                .write_unaligned(words[lane]);
        }
    }
    *bits = _mm256_add_epi64(*bits, total);
}

/// Caller must check AVX2, values below 2^29, and lane capacity for their bits plus 8B slack.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn pack_avx2(
    vals: &[u64],
    syms: &mut [u8],
    mut lanes: [&mut [u8]; 4],
) -> [usize; 4] {
    assert_eq!(vals.len(), syms.len());
    let mut bits = _mm256_setzero_si256();
    let mut buf = _mm256_setzero_si256();
    let end = vals.len() / 8 * 8;
    // SAFETY: Each iteration reads eight values and writes eight symbols; caller provides sufficient lane capacity.
    unsafe {
        for base in (0..end).step_by(8) {
            let (da, ea) = quad_avx2(vals.as_ptr().add(base), syms.as_mut_ptr().add(base));
            let (db, eb) = quad_avx2(vals.as_ptr().add(base + 4), syms.as_mut_ptr().add(base + 4));
            write_pair(da, ea, db, eb, &mut bits, &mut buf, &mut lanes);
        }
        finish(
            vals,
            syms,
            end,
            transmute::<__m256i, [usize; 4]>(bits),
            transmute::<__m256i, [u64; 4]>(buf),
            &mut lanes,
        )
    }
}

/// Caller must check AVX2, AVX-512F/CD, values below 2^29, and lane capacity plus 8B slack.
#[target_feature(enable = "avx2,avx512f,avx512cd")]
pub(super) unsafe fn pack_avx512(
    vals: &[u64],
    syms: &mut [u8],
    mut lanes: [&mut [u8]; 4],
) -> [usize; 4] {
    assert_eq!(vals.len(), syms.len());
    let mut bits = _mm256_setzero_si256();
    let mut buf = _mm256_setzero_si256();
    let end = vals.len() / 8 * 8;
    // SAFETY: Each iteration reads eight values and writes eight symbols; caller provides sufficient lane capacity.
    unsafe {
        for base in (0..end).step_by(8) {
            let values = _mm512_loadu_si512(vals.as_ptr().add(base).cast());
            let symbols = _mm512_sub_epi64(_mm512_set1_epi64(64), _mm512_lzcnt_epi64(values));
            _mm_storel_epi64(
                syms.as_mut_ptr().add(base).cast(),
                _mm512_cvtepi64_epi8(symbols),
            );
            let ebits = _mm512_maskz_sub_epi64(
                _mm512_cmpneq_epi64_mask(symbols, _mm512_setzero_si512()),
                symbols,
                _mm512_set1_epi64(1),
            );
            let delta =
                _mm512_andnot_si512(_mm512_sllv_epi64(_mm512_set1_epi64(-1), ebits), values);
            write_pair(
                _mm512_castsi512_si256(delta),
                _mm512_castsi512_si256(ebits),
                _mm512_extracti64x4_epi64::<1>(delta),
                _mm512_extracti64x4_epi64::<1>(ebits),
                &mut bits,
                &mut buf,
                &mut lanes,
            );
        }
        finish(
            vals,
            syms,
            end,
            transmute::<__m256i, [usize; 4]>(bits),
            transmute::<__m256i, [u64; 4]>(buf),
            &mut lanes,
        )
    }
}

#[inline]
fn finish(
    vals: &[u64],
    syms: &mut [u8],
    start: usize,
    mut bits: [usize; 4],
    mut buf: [u64; 4],
    lanes: &mut [&mut [u8]; 4],
) -> [usize; 4] {
    let quad_end = vals.len() / 4 * 4;
    for i in start..vals.len() {
        // The format assigns the final incomplete quad entirely to lane zero.
        let lane = if i < quad_end { i % 4 } else { 0 };
        let sym = pow2_sym(vals[i]);
        syms[i] = sym;
        let eb = usize::from(sym.saturating_sub(1));
        let delta = vals[i] & !(!0u64 << eb);
        let shift = bits[lane] & 7;
        let word = buf[lane] | (delta << shift);
        lanes[lane][bits[lane] / 8..][..8].copy_from_slice(&word.to_le_bytes());
        buf[lane] = word >> ((shift + eb) & !7);
        bits[lane] += eb;
    }
    bits
}

#[cfg(test)]
mod tests {
    extern crate std;

    use alloc::vec;

    use super::pack_avx2;
    use super::pack_avx512;
    use crate::pack::pack_4way_from_ordered;
    use crate::pow2::POW2_EBITS;
    use crate::pow2::POW2_LOWERS;

    type PackKernel = unsafe fn(&[u64], &mut [u8], [&mut [u8]; 4]) -> [usize; 4];

    fn check_kernel(kernel: PackKernel) {
        let mut vals = vec![0, 1];
        for bit in 1..29 {
            vals.extend_from_slice(&[(1 << bit) - 1, 1 << bit, (1 << bit) + 1, 0, 1]);
        }
        vals.extend((0..256).map(|i| (i * 67_108_859u64) & ((1 << 29) - 1)));
        for len in 0..=vals.len() {
            let input = &vals[..len];
            // Explicit-bin packing is an independent scalar implementation of the same format.
            let (expected_syms, offsets, raw) =
                pack_4way_from_ordered(input, &POW2_LOWERS[..30], &POW2_EBITS[..30], len.max(1));
            let capacity = (len.div_ceil(4) * 28).div_ceil(8) + 16;
            // Dirty scratch also checks that the kernel fully overwrites each output byte.
            let mut lanes = [
                vec![0xff; capacity],
                vec![0xff; capacity],
                vec![0xff; capacity],
                vec![0xff; capacity],
            ];
            let mut syms = vec![0xff; len];
            let [l0, l1, l2, l3] = &mut lanes;
            // SAFETY: The test checks CPU features before calling this helper. Inputs are
            // below 2^29 and every lane includes worst-case capacity and 16 bytes of slack.
            let bits = unsafe { kernel(input, &mut syms, [l0, l1, l2, l3]) };
            assert_eq!(syms, expected_syms, "length {len}");
            if len == 0 {
                assert_eq!(bits, [0; 4]);
                continue;
            }
            for lane in 0..4 {
                let offset = |i| {
                    u32::from_le_bytes(offsets[i * 4..][..4].try_into().expect("offset")) as usize
                };
                let start = offset(lane);
                let end = offset(lane + 1);
                assert_eq!(bits[lane].div_ceil(8), end - start);
                assert_eq!(
                    &lanes[lane][..end - start],
                    &raw[start..end],
                    "length {len}, lane {lane}"
                );
            }
        }
    }

    #[test]
    fn avx2_matches_scalar_stream() {
        if std::arch::is_x86_feature_detected!("avx2") {
            check_kernel(pack_avx2);
        }
    }

    #[test]
    fn avx512_matches_scalar_stream() {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512cd")
        {
            check_kernel(pack_avx512);
        }
    }
}
