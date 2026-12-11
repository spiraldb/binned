// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! `x86_64` 4-way interleaved unpackers.
//!
//! Keeps bit extraction in GPRs to avoid GPR→SIMD cross-domain packing overhead, computes bit
//! masks in registers via `!(!0u64 << eb)` (zero `luts.mask` loads for `eb <= 57`), pre-XORs
//! `luts.lo` for `i64` (`(lo + r) ^ sign == (lo ^ sign) + r`), and uses register-resident SIMD
//! table lookups (`vpermb` on AVX-512VBMI, `pshufb` on AVX2) for `luts.eb` when symbols fit.

#![expect(
    clippy::inline_always,
    reason = "inner-loop x86_64 unpack helpers must inline into the block loop to avoid spills"
)]
#![expect(
    clippy::cast_ptr_alignment,
    reason = "all u32/u64/u128/SIMD pointer casts use unaligned loads/stores"
)]

use core::arch::x86_64::_mm_cvtsi128_si64;
use core::arch::x86_64::_mm_extract_epi64;
use core::arch::x86_64::_mm_loadu_si128;
use core::arch::x86_64::_mm_set1_epi8;
use core::arch::x86_64::_mm_shuffle_epi8;
use core::arch::x86_64::_mm_testz_si128;
use core::arch::x86_64::_mm512_castsi512_si128;
use core::arch::x86_64::_mm512_extracti32x4_epi32;
use core::arch::x86_64::_mm512_loadu_si512;
use core::arch::x86_64::_mm512_permutexvar_epi8;
use core::arch::x86_64::_mm512_set1_epi8;
use core::arch::x86_64::_mm512_test_epi8_mask;

use crate::float::ordered_quant_to_f64;
use crate::float::ordered_to_f64_tz0;
use crate::pack::DecodeLuts;

/// Output store strategy for a decoded quad `(u0, u1, u2, u3)`.
trait QuadStore {
    unsafe fn store_quad(&self, dst: *mut u64, u0: u64, u1: u64, u2: u64, u3: u64);
    fn transform_scalar(&self, u: u64) -> u64;
}

/// Direct `u64` store (also used for `i64` with pre-XORed `lo` table).
struct StoreIdentity;

impl QuadStore for StoreIdentity {
    #[inline(always)]
    unsafe fn store_quad(&self, dst: *mut u64, u0: u64, u1: u64, u2: u64, u3: u64) {
        // SAFETY: Caller guarantees `dst` has >= 4 writable elements.
        unsafe {
            *dst = u0;
            *dst.add(1) = u1;
            *dst.add(2) = u2;
            *dst.add(3) = u3;
        }
    }

    #[inline(always)]
    fn transform_scalar(&self, u: u64) -> u64 {
        u
    }
}

/// Scalar GPR `f64` (`tz == 0`) inverse bijection (avoids GPR→SIMD cross-domain moves).
struct StoreF64Tz0;

impl QuadStore for StoreF64Tz0 {
    #[inline(always)]
    unsafe fn store_quad(&self, dst: *mut u64, u0: u64, u1: u64, u2: u64, u3: u64) {
        // SAFETY: Caller guarantees `dst` has >= 4 writable elements.
        unsafe {
            *dst = ordered_to_f64_tz0(u0).to_bits();
            *dst.add(1) = ordered_to_f64_tz0(u1).to_bits();
            *dst.add(2) = ordered_to_f64_tz0(u2).to_bits();
            *dst.add(3) = ordered_to_f64_tz0(u3).to_bits();
        }
    }

    #[inline(always)]
    fn transform_scalar(&self, u: u64) -> u64 {
        ordered_to_f64_tz0(u).to_bits()
    }
}

/// Scalar GPR `f64` (`tz > 0`) inverse bijection.
struct StoreF64Quant {
    tz: u8,
    width_mask: u64,
    top_bit: u64,
}

impl QuadStore for StoreF64Quant {
    #[inline(always)]
    unsafe fn store_quad(&self, dst: *mut u64, u0: u64, u1: u64, u2: u64, u3: u64) {
        // SAFETY: Caller guarantees `dst` has >= 4 writable elements.
        unsafe {
            *dst = ordered_quant_to_f64(u0, self.tz, self.width_mask, self.top_bit).to_bits();
            *dst.add(1) =
                ordered_quant_to_f64(u1, self.tz, self.width_mask, self.top_bit).to_bits();
            *dst.add(2) =
                ordered_quant_to_f64(u2, self.tz, self.width_mask, self.top_bit).to_bits();
            *dst.add(3) =
                ordered_quant_to_f64(u3, self.tz, self.width_mask, self.top_bit).to_bits();
        }
    }

    #[inline(always)]
    fn transform_scalar(&self, u: u64) -> u64 {
        ordered_quant_to_f64(u, self.tz, self.width_mask, self.top_bit).to_bits()
    }
}

/// Unpacks one quad (4 elements) from preloaded `s_word` and `eb_word` (`eb <= 57`, 64-bit reads).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn unpack_quad_u64_preloaded<const SHIFT: u32, S: QuadStore>(
    s_word: u64,
    eb_word: u64,
    raw_ptr: *const u8,
    lo_ptr: *const u64,
    dst_ptr: *mut u64,
    bo0: &mut usize,
    bo1: &mut usize,
    bo2: &mut usize,
    bo3: &mut usize,
    store: &S,
) {
    // SAFETY: Caller guarantees `raw_ptr` has >= 16B slack, `lo_ptr` has 256 entries,
    // `dst_ptr` has >= 4 writable elements, and all `eb <= 57`.
    unsafe {
        let s0 = ((s_word >> SHIFT) & 0xff) as usize;
        let s1 = ((s_word >> (SHIFT + 8)) & 0xff) as usize;
        let s2 = ((s_word >> (SHIFT + 16)) & 0xff) as usize;
        let s3 = ((s_word >> (SHIFT + 24)) & 0xff) as usize;

        let eb0 = ((eb_word >> SHIFT) & 0xff) as usize;
        let eb1 = ((eb_word >> (SHIFT + 8)) & 0xff) as usize;
        let eb2 = ((eb_word >> (SHIFT + 16)) & 0xff) as usize;
        let eb3 = ((eb_word >> (SHIFT + 24)) & 0xff) as usize;

        let b0 = *bo0;
        let b1 = *bo1;
        let b2 = *bo2;
        let b3 = *bo3;
        *bo0 = b0 + eb0;
        *bo1 = b1 + eb1;
        *bo2 = b2 + eb2;
        *bo3 = b3 + eb3;

        let w0 = raw_ptr.add(b0 >> 3).cast::<u64>().read_unaligned();
        let w1 = raw_ptr.add(b1 >> 3).cast::<u64>().read_unaligned();
        let w2 = raw_ptr.add(b2 >> 3).cast::<u64>().read_unaligned();
        let w3 = raw_ptr.add(b3 >> 3).cast::<u64>().read_unaligned();

        let r0 = (w0 >> (b0 & 7)) & !(!0u64 << eb0);
        let r1 = (w1 >> (b1 & 7)) & !(!0u64 << eb1);
        let r2 = (w2 >> (b2 & 7)) & !(!0u64 << eb2);
        let r3 = (w3 >> (b3 & 7)) & !(!0u64 << eb3);

        let u0 = (*lo_ptr.add(s0)).wrapping_add(r0);
        let u1 = (*lo_ptr.add(s1)).wrapping_add(r1);
        let u2 = (*lo_ptr.add(s2)).wrapping_add(r2);
        let u3 = (*lo_ptr.add(s3)).wrapping_add(r3);

        store.store_quad(dst_ptr, u0, u1, u2, u3);
    }
}

/// Unpacks one quad (4 elements) loading `eb` from `eb_ptr` with in-register mask (`eb <= 57`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn unpack_quad_u64_gpr<S: QuadStore>(
    syms_ptr: *const u8,
    raw_ptr: *const u8,
    lo_ptr: *const u64,
    eb_ptr: *const u8,
    dst_ptr: *mut u64,
    bo0: &mut usize,
    bo1: &mut usize,
    bo2: &mut usize,
    bo3: &mut usize,
    store: &S,
) {
    // SAFETY: Caller guarantees `syms_ptr` has >= 4 bytes, `raw_ptr` has >= 16B slack,
    // `lo_ptr`/`eb_ptr` have 256 entries, `dst_ptr` has >= 4 elements, and all `eb <= 57`.
    unsafe {
        let s_word = syms_ptr.cast::<u32>().read_unaligned();
        let s0 = (s_word & 0xff) as usize;
        let s1 = ((s_word >> 8) & 0xff) as usize;
        let s2 = ((s_word >> 16) & 0xff) as usize;
        let s3 = ((s_word >> 24) & 0xff) as usize;

        let eb0 = usize::from(*eb_ptr.add(s0));
        let eb1 = usize::from(*eb_ptr.add(s1));
        let eb2 = usize::from(*eb_ptr.add(s2));
        let eb3 = usize::from(*eb_ptr.add(s3));

        let b0 = *bo0;
        let b1 = *bo1;
        let b2 = *bo2;
        let b3 = *bo3;
        *bo0 = b0 + eb0;
        *bo1 = b1 + eb1;
        *bo2 = b2 + eb2;
        *bo3 = b3 + eb3;

        let w0 = raw_ptr.add(b0 >> 3).cast::<u64>().read_unaligned();
        let w1 = raw_ptr.add(b1 >> 3).cast::<u64>().read_unaligned();
        let w2 = raw_ptr.add(b2 >> 3).cast::<u64>().read_unaligned();
        let w3 = raw_ptr.add(b3 >> 3).cast::<u64>().read_unaligned();

        let r0 = (w0 >> (b0 & 7)) & !(!0u64 << eb0);
        let r1 = (w1 >> (b1 & 7)) & !(!0u64 << eb1);
        let r2 = (w2 >> (b2 & 7)) & !(!0u64 << eb2);
        let r3 = (w3 >> (b3 & 7)) & !(!0u64 << eb3);

        let u0 = (*lo_ptr.add(s0)).wrapping_add(r0);
        let u1 = (*lo_ptr.add(s1)).wrapping_add(r1);
        let u2 = (*lo_ptr.add(s2)).wrapping_add(r2);
        let u3 = (*lo_ptr.add(s3)).wrapping_add(r3);

        store.store_quad(dst_ptr, u0, u1, u2, u3);
    }
}

/// Unpacks tail elements (`start..blen`) for `eb <= 57`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn unpack_tail_u64<S: QuadStore>(
    syms: &[u8],
    start: usize,
    raw_ptr: *const u8,
    lo_ptr: *const u64,
    eb_ptr: *const u8,
    dst_ptr: *mut u64,
    bo0: &mut usize,
    bo1: &mut usize,
    bo2: &mut usize,
    bo3: &mut usize,
    store: &S,
) {
    let blen = syms.len();
    let syms_ptr = syms.as_ptr();
    let mut base = start;
    // SAFETY: Caller guarantees buffer bounds, 16B slack, and `eb <= 57`.
    unsafe {
        while base + 4 <= blen {
            unpack_quad_u64_gpr(
                syms_ptr.add(base),
                raw_ptr,
                lo_ptr,
                eb_ptr,
                dst_ptr.add(base),
                bo0,
                bo1,
                bo2,
                bo3,
                store,
            );
            base += 4;
        }
        while base < blen {
            let s = usize::from(*syms_ptr.add(base));
            let eb = usize::from(*eb_ptr.add(s));
            let b = *bo0;
            *bo0 = b + eb;
            let w = raw_ptr.add(b >> 3).cast::<u64>().read_unaligned();
            let r = (w >> (b & 7)) & !(!0u64 << eb);
            let u = (*lo_ptr.add(s)).wrapping_add(r);
            *dst_ptr.add(base) = store.transform_scalar(u);
            base += 1;
        }
    }
}

/// AVX-512VBMI 64-wide `vpermb` `eb` lookup + GPR 4-way bit extraction (`1 <= max_ebits <= 57`).
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi")]
#[allow(clippy::too_many_arguments)]
unsafe fn unpack_block_avx512vbmi<S: QuadStore>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    lo_ptr: *const u64,
    luts: &DecodeLuts,
    dst_ptr: *mut u64,
    store: &S,
) {
    let blen = syms.len();
    let syms_ptr = syms.as_ptr();
    let raw_ptr = raw_bits.as_ptr();
    let eb_ptr = luts.eb.as_ptr();
    let (mut bo0, mut bo1, mut bo2, mut bo3) = (
        lane_byte_offs[0] * 8,
        lane_byte_offs[1] * 8,
        lane_byte_offs[2] * 8,
        lane_byte_offs[3] * 8,
    );

    let chunks64 = blen / 64;
    let mut base = 0usize;

    // SAFETY: AVX-512F/BW/VBMI are enabled; caller upholds unpack preconditions.
    unsafe {
        if chunks64 > 0 {
            let eb_tbl = _mm512_loadu_si512(eb_ptr.cast());
            let hi2_mask = _mm512_set1_epi8(0xc0u8 as i8);
            for _ in 0..chunks64 {
                let s64 = _mm512_loadu_si512(syms_ptr.add(base).cast());
                if _mm512_test_epi8_mask(s64, hi2_mask) == 0 {
                    // All 64 symbols are in 0..64, so `vpermb` looks up all 64 `eb` values
                    // in a single instruction with zero `luts.eb` memory loads.
                    let eb64 = _mm512_permutexvar_epi8(s64, eb_tbl);

                    macro_rules! unpack_lane16 {
                        ($s128:expr, $eb128:expr, $off:expr) => {{
                            let s_lo = _mm_cvtsi128_si64($s128) as u64;
                            let s_hi = _mm_extract_epi64::<1>($s128) as u64;
                            let eb_lo = _mm_cvtsi128_si64($eb128) as u64;
                            let eb_hi = _mm_extract_epi64::<1>($eb128) as u64;
                            unpack_quad_u64_preloaded::<0, _>(
                                s_lo,
                                eb_lo,
                                raw_ptr,
                                lo_ptr,
                                dst_ptr.add(base + $off),
                                &mut bo0,
                                &mut bo1,
                                &mut bo2,
                                &mut bo3,
                                store,
                            );
                            unpack_quad_u64_preloaded::<32, _>(
                                s_lo,
                                eb_lo,
                                raw_ptr,
                                lo_ptr,
                                dst_ptr.add(base + $off + 4),
                                &mut bo0,
                                &mut bo1,
                                &mut bo2,
                                &mut bo3,
                                store,
                            );
                            unpack_quad_u64_preloaded::<0, _>(
                                s_hi,
                                eb_hi,
                                raw_ptr,
                                lo_ptr,
                                dst_ptr.add(base + $off + 8),
                                &mut bo0,
                                &mut bo1,
                                &mut bo2,
                                &mut bo3,
                                store,
                            );
                            unpack_quad_u64_preloaded::<32, _>(
                                s_hi,
                                eb_hi,
                                raw_ptr,
                                lo_ptr,
                                dst_ptr.add(base + $off + 12),
                                &mut bo0,
                                &mut bo1,
                                &mut bo2,
                                &mut bo3,
                                store,
                            );
                        }};
                    }

                    unpack_lane16!(_mm512_castsi512_si128(s64), _mm512_castsi512_si128(eb64), 0);
                    unpack_lane16!(
                        _mm512_extracti32x4_epi32::<1>(s64),
                        _mm512_extracti32x4_epi32::<1>(eb64),
                        16
                    );
                    unpack_lane16!(
                        _mm512_extracti32x4_epi32::<2>(s64),
                        _mm512_extracti32x4_epi32::<2>(eb64),
                        32
                    );
                    unpack_lane16!(
                        _mm512_extracti32x4_epi32::<3>(s64),
                        _mm512_extracti32x4_epi32::<3>(eb64),
                        48
                    );
                } else {
                    for q in 0..16 {
                        let off = base + q * 4;
                        unpack_quad_u64_gpr(
                            syms_ptr.add(off),
                            raw_ptr,
                            lo_ptr,
                            eb_ptr,
                            dst_ptr.add(off),
                            &mut bo0,
                            &mut bo1,
                            &mut bo2,
                            &mut bo3,
                            store,
                        );
                    }
                }
                base += 64;
            }
        }
        unpack_tail_u64(
            syms, base, raw_ptr, lo_ptr, eb_ptr, dst_ptr, &mut bo0, &mut bo1, &mut bo2, &mut bo3,
            store,
        );
    }
}

/// AVX2 16-wide `pshufb` `eb` lookup (for symbols in `0..16`) + GPR 4-way bit extraction
/// (`1 <= max_ebits <= 57`).
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn unpack_block_avx2<S: QuadStore>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    lo_ptr: *const u64,
    luts: &DecodeLuts,
    dst_ptr: *mut u64,
    store: &S,
) {
    let blen = syms.len();
    let syms_ptr = syms.as_ptr();
    let raw_ptr = raw_bits.as_ptr();
    let eb_ptr = luts.eb.as_ptr();
    let (mut bo0, mut bo1, mut bo2, mut bo3) = (
        lane_byte_offs[0] * 8,
        lane_byte_offs[1] * 8,
        lane_byte_offs[2] * 8,
        lane_byte_offs[3] * 8,
    );

    let chunks16 = blen / 16;
    let mut base = 0usize;

    // SAFETY: AVX2 (which implies SSSE3 + SSE4.1) is enabled; caller upholds unpack preconditions.
    unsafe {
        if chunks16 > 0 {
            let eb_tbl16 = _mm_loadu_si128(eb_ptr.cast());
            let hi4_mask = _mm_set1_epi8(0xf0u8 as i8);
            for _ in 0..chunks16 {
                let s16 = _mm_loadu_si128(syms_ptr.add(base).cast());
                if _mm_testz_si128(s16, hi4_mask) != 0 {
                    // All 16 symbols are in 0..16, so `pshufb` looks up all 16 `eb` values
                    // in a single instruction with zero `luts.eb` memory loads.
                    let eb16 = _mm_shuffle_epi8(eb_tbl16, s16);
                    let s_lo = _mm_cvtsi128_si64(s16) as u64;
                    let s_hi = _mm_extract_epi64::<1>(s16) as u64;
                    let eb_lo = _mm_cvtsi128_si64(eb16) as u64;
                    let eb_hi = _mm_extract_epi64::<1>(eb16) as u64;

                    unpack_quad_u64_preloaded::<0, _>(
                        s_lo,
                        eb_lo,
                        raw_ptr,
                        lo_ptr,
                        dst_ptr.add(base),
                        &mut bo0,
                        &mut bo1,
                        &mut bo2,
                        &mut bo3,
                        store,
                    );
                    unpack_quad_u64_preloaded::<32, _>(
                        s_lo,
                        eb_lo,
                        raw_ptr,
                        lo_ptr,
                        dst_ptr.add(base + 4),
                        &mut bo0,
                        &mut bo1,
                        &mut bo2,
                        &mut bo3,
                        store,
                    );
                    unpack_quad_u64_preloaded::<0, _>(
                        s_hi,
                        eb_hi,
                        raw_ptr,
                        lo_ptr,
                        dst_ptr.add(base + 8),
                        &mut bo0,
                        &mut bo1,
                        &mut bo2,
                        &mut bo3,
                        store,
                    );
                    unpack_quad_u64_preloaded::<32, _>(
                        s_hi,
                        eb_hi,
                        raw_ptr,
                        lo_ptr,
                        dst_ptr.add(base + 12),
                        &mut bo0,
                        &mut bo1,
                        &mut bo2,
                        &mut bo3,
                        store,
                    );
                } else {
                    for q in 0..4 {
                        let off = base + q * 4;
                        unpack_quad_u64_gpr(
                            syms_ptr.add(off),
                            raw_ptr,
                            lo_ptr,
                            eb_ptr,
                            dst_ptr.add(off),
                            &mut bo0,
                            &mut bo1,
                            &mut bo2,
                            &mut bo3,
                            store,
                        );
                    }
                }
                base += 16;
            }
        }
        unpack_tail_u64(
            syms, base, raw_ptr, lo_ptr, eb_ptr, dst_ptr, &mut bo0, &mut bo1, &mut bo2, &mut bo3,
            store,
        );
    }
}

/// Pre-XORs `luts.lo` with `1u64 << 63` once per block so `i64` decode uses `StoreIdentity`.
#[inline]
fn prexor_lo_i64(lo: &[u64; 256]) -> [u64; 256] {
    let mut out = [0u64; 256];
    for i in 0..256 {
        out[i] = lo[i] ^ (1u64 << 63);
    }
    out
}

/// AVX-512VBMI 4-way unpack into `u64` for `1 <= max_ebits <= 57`.
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi")]
pub(crate) unsafe fn unpack_block_4way_u64_avx512vbmi(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    dst: &mut [u64],
) {
    // SAFETY: Caller upholds unpack preconditions and AVX-512F/BW/VBMI are enabled.
    unsafe {
        unpack_block_avx512vbmi(
            syms,
            lane_byte_offs,
            raw_bits,
            luts.lo.as_ptr(),
            luts,
            dst.as_mut_ptr(),
            &StoreIdentity,
        );
    }
}

/// AVX-512VBMI 4-way unpack directly into `i64` for `1 <= max_ebits <= 57`.
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi")]
pub(crate) unsafe fn unpack_block_4way_i64_avx512vbmi(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    dst: &mut [i64],
) {
    let lo_xor = prexor_lo_i64(&luts.lo);
    // SAFETY: Caller upholds unpack preconditions and AVX-512F/BW/VBMI are enabled.
    unsafe {
        unpack_block_avx512vbmi(
            syms,
            lane_byte_offs,
            raw_bits,
            lo_xor.as_ptr(),
            luts,
            dst.as_mut_ptr().cast::<u64>(),
            &StoreIdentity,
        );
    }
}

/// AVX-512VBMI 4-way unpack directly into `f64` for `1 <= max_ebits <= 57`.
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi")]
pub(crate) unsafe fn unpack_block_4way_f64_avx512vbmi(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    tz: u8,
    dst: &mut [f64],
) {
    // SAFETY: Caller upholds unpack preconditions and AVX-512F/BW/VBMI are enabled.
    unsafe {
        if tz == 0 {
            unpack_block_avx512vbmi(
                syms,
                lane_byte_offs,
                raw_bits,
                luts.lo.as_ptr(),
                luts,
                dst.as_mut_ptr().cast::<u64>(),
                &StoreF64Tz0,
            );
        } else {
            let store = StoreF64Quant {
                tz,
                width_mask: u64::MAX >> tz,
                top_bit: 1u64 << (63 - tz),
            };
            unpack_block_avx512vbmi(
                syms,
                lane_byte_offs,
                raw_bits,
                luts.lo.as_ptr(),
                luts,
                dst.as_mut_ptr().cast::<u64>(),
                &store,
            );
        }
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
    // SAFETY: Caller upholds unpack preconditions and AVX2 is enabled.
    unsafe {
        unpack_block_avx2(
            syms,
            lane_byte_offs,
            raw_bits,
            luts.lo.as_ptr(),
            luts,
            dst.as_mut_ptr(),
            &StoreIdentity,
        );
    }
}

/// AVX2 4-way unpack directly into `i64` for `1 <= max_ebits <= 57`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn unpack_block_4way_i64_avx2(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    dst: &mut [i64],
) {
    let lo_xor = prexor_lo_i64(&luts.lo);
    // SAFETY: Caller upholds unpack preconditions and AVX2 is enabled.
    unsafe {
        unpack_block_avx2(
            syms,
            lane_byte_offs,
            raw_bits,
            lo_xor.as_ptr(),
            luts,
            dst.as_mut_ptr().cast::<u64>(),
            &StoreIdentity,
        );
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
    // SAFETY: Caller upholds unpack preconditions and AVX2 is enabled.
    unsafe {
        if tz == 0 {
            unpack_block_avx2(
                syms,
                lane_byte_offs,
                raw_bits,
                luts.lo.as_ptr(),
                luts,
                dst.as_mut_ptr().cast::<u64>(),
                &StoreF64Tz0,
            );
        } else {
            let store = StoreF64Quant {
                tz,
                width_mask: u64::MAX >> tz,
                top_bit: 1u64 << (63 - tz),
            };
            unpack_block_avx2(
                syms,
                lane_byte_offs,
                raw_bits,
                luts.lo.as_ptr(),
                luts,
                dst.as_mut_ptr().cast::<u64>(),
                &store,
            );
        }
    }
}
