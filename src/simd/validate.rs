// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! SIMD-accelerated single-pass block validation scanners.
//!
//! Computes the four interleaved lane bit totals, the maximum bin ID, and the maximum remainder
//! width in one pass over a block's `bin_ids`. CPU dispatch is resolved once per column in
//! [`BlockScanner`] so small-block columns pay zero per-block feature detection overhead.

use crate::format::TableKind;

type ScanFn = fn(&[u8], &[u8; 256], usize) -> ([u64; 4], u8, u8);

/// Resolved SIMD scanner for a column's bin table.
#[derive(Clone, Copy)]
pub(crate) struct BlockScanner {
    scan_fn: ScanFn,
}

impl BlockScanner {
    /// Selects the fastest available SIMD scanner for `table` and `bins` (`1..=256`).
    #[inline]
    pub(crate) fn new(table: TableKind, bins: usize) -> Self {
        let scan_fn: ScanFn = match table {
            TableKind::Pow2 => {
                #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
                {
                    neon::scan_pow2_wrap
                }
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                {
                    if super::has_avx512_bw() {
                        avx512::scan_pow2_wrap
                    } else if super::has_avx2() {
                        avx2::scan_pow2_wrap
                    } else {
                        scan_pow2_scalar
                    }
                }
                #[cfg(not(any(
                    all(target_arch = "aarch64", target_feature = "neon", not(miri)),
                    all(target_arch = "x86_64", not(miri))
                )))]
                {
                    scan_pow2_scalar
                }
            }
            TableKind::Explicit => {
                let _ = bins;
                #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
                {
                    neon::scan_table_wrap
                }
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                {
                    if super::has_avx512_vbmi() {
                        avx512::scan_table_vbmi_wrap
                    } else if super::has_avx512_bw() && bins <= 64 {
                        avx512::scan_table_bw_wrap
                    } else if super::has_avx2() {
                        avx2::scan_table_wrap
                    } else {
                        scan_table_scalar
                    }
                }
                #[cfg(not(any(
                    all(target_arch = "aarch64", target_feature = "neon", not(miri)),
                    all(target_arch = "x86_64", not(miri))
                )))]
                {
                    scan_table_scalar
                }
            }
        };
        Self { scan_fn }
    }

    /// Scans one block, returning `(lane_bits, max_symbol, max_ebits)`.
    #[inline]
    pub(crate) fn scan(self, ids: &[u8], eb: &[u8; 256], bins: usize) -> ([u64; 4], u8, u8) {
        (self.scan_fn)(ids, eb, bins)
    }
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
fn scan_pow2_scalar(ids: &[u8], _eb: &[u8; 256], _bins: usize) -> ([u64; 4], u8, u8) {
    scan_scalar(ids, |id| id.saturating_sub(1))
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
fn scan_table_scalar(ids: &[u8], eb: &[u8; 256], _bins: usize) -> ([u64; 4], u8, u8) {
    scan_scalar(ids, |id| eb[usize::from(id)])
}

#[inline]
fn scan_scalar(ids: &[u8], width: impl Fn(u8) -> u8) -> ([u64; 4], u8, u8) {
    let (quads, tail) = ids.as_chunks::<4>();
    let mut bits = [0u64; 4];
    let mut max_sym = 0u8;
    let mut max_w = 0u8;
    for quad in quads {
        for lane in 0..4 {
            let id = quad[lane];
            let w = width(id);
            max_sym = max_sym.max(id);
            max_w = max_w.max(w);
            bits[lane] += u64::from(w);
        }
    }
    for &id in tail {
        let w = width(id);
        max_sym = max_sym.max(id);
        max_w = max_w.max(w);
        bits[0] += u64::from(w);
    }
    (bits, max_sym, max_w)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
mod neon {
    use core::arch::aarch64::uint8x16_t;
    use core::arch::aarch64::vaddlvq_u16;
    use core::arch::aarch64::vdupq_n_u8;
    use core::arch::aarch64::vdupq_n_u16;
    use core::arch::aarch64::vld1q_u8;
    use core::arch::aarch64::vld1q_u8_x2;
    use core::arch::aarch64::vld1q_u8_x4;
    use core::arch::aarch64::vld4q_u8;
    use core::arch::aarch64::vmaxq_u8;
    use core::arch::aarch64::vmaxvq_u8;
    use core::arch::aarch64::vorrq_u8;
    use core::arch::aarch64::vpadalq_u8;
    use core::arch::aarch64::vqsubq_u8;
    use core::arch::aarch64::vqtbl1q_u8;
    use core::arch::aarch64::vqtbl2q_u8;
    use core::arch::aarch64::vqtbl4q_u8;
    use core::arch::aarch64::vsubq_u8;

    use super::scan_scalar;

    // Each `u16` lane holds up to 65,535; summing 2 arbitrary bytes adds at most 510 per step, so
    // flush into `u64` every 128 chunks (8,192 rows) to guarantee no overflow even on invalid IDs.
    const FLUSH_CHUNKS: usize = 128;

    pub(super) fn scan_pow2_wrap(ids: &[u8], _eb: &[u8; 256], _bins: usize) -> ([u64; 4], u8, u8) {
        // SAFETY: NEON is baseline on this target.
        let (bits, max_sym) = unsafe { scan_pow2(ids) };
        (bits, max_sym, max_sym.saturating_sub(1))
    }

    pub(super) fn scan_table_wrap(ids: &[u8], eb: &[u8; 256], bins: usize) -> ([u64; 4], u8, u8) {
        // SAFETY: NEON is baseline on this target and `eb` has 256 bytes.
        unsafe { scan_table(ids, eb, bins) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn sum_lanes_64<const TRACK_WIDTH: bool>(
        ids: &[u8],
        mut map_lane: impl FnMut(uint8x16_t) -> uint8x16_t,
        scalar_width: impl Fn(u8) -> u8,
    ) -> ([u64; 4], u8, u8) {
        let (chunks, rest) = ids.as_chunks::<64>();
        let mut totals = [0u64; 4];
        // SAFETY: NEON is enabled; each chunk has 64 bytes.
        let (mut max_sym, mut max_w) = unsafe {
            let mut sym_hi_a = vdupq_n_u8(0);
            let mut sym_hi_b = vdupq_n_u8(0);
            let mut width_hi_a = vdupq_n_u8(0);
            let mut width_hi_b = vdupq_n_u8(0);
            for batch in chunks.chunks(FLUSH_CHUNKS) {
                let mut acc = [vdupq_n_u16(0); 4];
                for chunk in batch {
                    let lanes = vld4q_u8(chunk.as_ptr());
                    sym_hi_a = vmaxq_u8(sym_hi_a, vmaxq_u8(lanes.0, lanes.1));
                    sym_hi_b = vmaxq_u8(sym_hi_b, vmaxq_u8(lanes.2, lanes.3));
                    let w0 = map_lane(lanes.0);
                    let w1 = map_lane(lanes.1);
                    let w2 = map_lane(lanes.2);
                    let w3 = map_lane(lanes.3);
                    if TRACK_WIDTH {
                        width_hi_a = vmaxq_u8(width_hi_a, vmaxq_u8(w0, w1));
                        width_hi_b = vmaxq_u8(width_hi_b, vmaxq_u8(w2, w3));
                    }
                    acc[0] = vpadalq_u8(acc[0], w0);
                    acc[1] = vpadalq_u8(acc[1], w1);
                    acc[2] = vpadalq_u8(acc[2], w2);
                    acc[3] = vpadalq_u8(acc[3], w3);
                }
                for lane in 0..4 {
                    totals[lane] += u64::from(vaddlvq_u16(acc[lane]));
                }
            }
            let ms = vmaxvq_u8(vmaxq_u8(sym_hi_a, sym_hi_b));
            let mw = if TRACK_WIDTH {
                vmaxvq_u8(vmaxq_u8(width_hi_a, width_hi_b))
            } else {
                0
            };
            (ms, mw)
        };
        if !rest.is_empty() {
            let (tail, tail_s, tail_w) = scan_scalar(rest, scalar_width);
            max_sym = max_sym.max(tail_s);
            if TRACK_WIDTH {
                max_w = max_w.max(tail_w);
            }
            for lane in 0..4 {
                totals[lane] += tail[lane];
            }
        }
        (totals, max_sym, max_w)
    }

    #[target_feature(enable = "neon")]
    unsafe fn scan_pow2(ids: &[u8]) -> ([u64; 4], u8) {
        let ones = vdupq_n_u8(1);
        // SAFETY: NEON is enabled.
        let (bits, max_sym, _) = unsafe {
            sum_lanes_64::<false>(ids, |v| vqsubq_u8(v, ones), |id| id.saturating_sub(1))
        };
        (bits, max_sym)
    }

    #[target_feature(enable = "neon")]
    unsafe fn scan_table(ids: &[u8], eb: &[u8; 256], bins: usize) -> ([u64; 4], u8, u8) {
        let p = eb.as_ptr();
        // SAFETY: `eb` has 256 readable bytes.
        unsafe {
            if bins <= 16 {
                let t = vld1q_u8(p);
                sum_lanes_64::<true>(ids, |v| vqtbl1q_u8(t, v), |id| eb[usize::from(id)])
            } else if bins <= 32 {
                let t = vld1q_u8_x2(p);
                sum_lanes_64::<true>(ids, |v| vqtbl2q_u8(t, v), |id| eb[usize::from(id)])
            } else if bins <= 64 {
                let t = vld1q_u8_x4(p);
                sum_lanes_64::<true>(ids, |v| vqtbl4q_u8(t, v), |id| eb[usize::from(id)])
            } else if bins <= 128 {
                let t0 = vld1q_u8_x4(p);
                let t1 = vld1q_u8_x4(p.add(64));
                let c64 = vdupq_n_u8(64);
                sum_lanes_64::<true>(
                    ids,
                    |v| vorrq_u8(vqtbl4q_u8(t0, v), vqtbl4q_u8(t1, vsubq_u8(v, c64))),
                    |id| eb[usize::from(id)],
                )
            } else {
                let t0 = vld1q_u8_x4(p);
                let t1 = vld1q_u8_x4(p.add(64));
                let t2 = vld1q_u8_x4(p.add(128));
                let t3 = vld1q_u8_x4(p.add(192));
                let c64 = vdupq_n_u8(64);
                let c128 = vdupq_n_u8(128);
                let c192 = vdupq_n_u8(192);
                sum_lanes_64::<true>(
                    ids,
                    |v| {
                        vorrq_u8(
                            vorrq_u8(vqtbl4q_u8(t0, v), vqtbl4q_u8(t1, vsubq_u8(v, c64))),
                            vorrq_u8(
                                vqtbl4q_u8(t2, vsubq_u8(v, c128)),
                                vqtbl4q_u8(t3, vsubq_u8(v, c192)),
                            ),
                        )
                    },
                    |id| eb[usize::from(id)],
                )
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx512 {
    use core::arch::x86_64::__m512i;
    use core::arch::x86_64::_mm_loadu_si128;
    use core::arch::x86_64::_mm_setr_epi8;
    use core::arch::x86_64::_mm256_max_epu8;
    use core::arch::x86_64::_mm512_add_epi32;
    use core::arch::x86_64::_mm512_broadcast_i32x4;
    use core::arch::x86_64::_mm512_castsi512_si256;
    use core::arch::x86_64::_mm512_extracti64x4_epi64;
    use core::arch::x86_64::_mm512_loadu_si512;
    use core::arch::x86_64::_mm512_madd_epi16;
    use core::arch::x86_64::_mm512_maddubs_epi16;
    use core::arch::x86_64::_mm512_mask_blend_epi8;
    use core::arch::x86_64::_mm512_max_epu8;
    use core::arch::x86_64::_mm512_movepi8_mask;
    use core::arch::x86_64::_mm512_permutex2var_epi8;
    use core::arch::x86_64::_mm512_permutexvar_epi8;
    use core::arch::x86_64::_mm512_set1_epi8;
    use core::arch::x86_64::_mm512_set1_epi16;
    use core::arch::x86_64::_mm512_setzero_si512;
    use core::arch::x86_64::_mm512_shuffle_epi8;
    use core::arch::x86_64::_mm512_slli_epi16;
    use core::arch::x86_64::_mm512_storeu_si512;
    use core::arch::x86_64::_mm512_subs_epu8;

    use super::avx2::hmax_u8_avx2;
    use super::scan_scalar;

    const FLUSH_CHUNKS: usize = 65_536;

    pub(super) fn scan_pow2_wrap(ids: &[u8], _eb: &[u8; 256], _bins: usize) -> ([u64; 4], u8, u8) {
        // SAFETY: Caller verified AVX-512 F + BW in `BlockScanner::new`.
        let (bits, max_sym) = unsafe { scan_pow2(ids) };
        (bits, max_sym, max_sym.saturating_sub(1))
    }

    pub(super) fn scan_table_vbmi_wrap(
        ids: &[u8],
        eb: &[u8; 256],
        bins: usize,
    ) -> ([u64; 4], u8, u8) {
        // SAFETY: Caller verified AVX-512 F + BW + VBMI in `BlockScanner::new`.
        unsafe { scan_table_vbmi(ids, eb, bins) }
    }

    pub(super) fn scan_table_bw_wrap(
        ids: &[u8],
        eb: &[u8; 256],
        bins: usize,
    ) -> ([u64; 4], u8, u8) {
        // SAFETY: Caller verified AVX-512 F + BW and `bins <= 64` in `BlockScanner::new`.
        unsafe { scan_table_bw(ids, eb, bins) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn hmax_u8_avx512(v: __m512i) -> u8 {
        let lo = _mm512_castsi512_si256(v);
        let hi = _mm512_extracti64x4_epi64::<1>(v);
        // SAFETY: AVX-512F implies AVX2.
        unsafe { hmax_u8_avx2(_mm256_max_epu8(lo, hi)) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn sum_lanes_64<const TRACK_WIDTH: bool>(
        ids: &[u8],
        mut map_chunk: impl FnMut(__m512i) -> __m512i,
        scalar_width: impl Fn(u8) -> u8,
    ) -> ([u64; 4], u8, u8) {
        let (chunks, rest) = ids.as_chunks::<64>();
        let mut totals = [0u64; 4];
        // SAFETY: AVX-512 F and BW are enabled; each chunk has 64 bytes.
        let (mut max_sym, mut max_w) = unsafe {
            let lane_shuf = _mm512_broadcast_i32x4(_mm_setr_epi8(
                0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
            ));
            let ones_u8 = _mm512_set1_epi8(1);
            let ones_i16 = _mm512_set1_epi16(1);
            let mut sym_hi_v = _mm512_setzero_si512();
            let mut width_hi_v = _mm512_setzero_si512();
            for batch in chunks.chunks(FLUSH_CHUNKS) {
                let mut acc = _mm512_setzero_si512();
                for chunk in batch {
                    let v = _mm512_loadu_si512(chunk.as_ptr().cast());
                    sym_hi_v = _mm512_max_epu8(sym_hi_v, v);
                    let w = map_chunk(v);
                    if TRACK_WIDTH {
                        width_hi_v = _mm512_max_epu8(width_hi_v, w);
                    }
                    let deint = _mm512_shuffle_epi8(w, lane_shuf);
                    let pairs = _mm512_maddubs_epi16(deint, ones_u8);
                    let sums = _mm512_madd_epi16(pairs, ones_i16);
                    acc = _mm512_add_epi32(acc, sums);
                }
                let mut out = [0u32; 16];
                _mm512_storeu_si512(out.as_mut_ptr().cast(), acc);
                for lane in 0..4 {
                    totals[lane] += u64::from(out[lane])
                        + u64::from(out[lane + 4])
                        + u64::from(out[lane + 8])
                        + u64::from(out[lane + 12]);
                }
            }
            let ms = hmax_u8_avx512(sym_hi_v);
            let mw = if TRACK_WIDTH {
                hmax_u8_avx512(width_hi_v)
            } else {
                0
            };
            (ms, mw)
        };
        if !rest.is_empty() {
            let (tail, tail_s, tail_w) = scan_scalar(rest, scalar_width);
            max_sym = max_sym.max(tail_s);
            if TRACK_WIDTH {
                max_w = max_w.max(tail_w);
            }
            for lane in 0..4 {
                totals[lane] += tail[lane];
            }
        }
        (totals, max_sym, max_w)
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn scan_pow2(ids: &[u8]) -> ([u64; 4], u8) {
        let ones = _mm512_set1_epi8(1);
        // SAFETY: AVX-512 F and BW are enabled.
        let (bits, max_sym, _) = unsafe {
            sum_lanes_64::<false>(
                ids,
                |v| _mm512_subs_epu8(v, ones),
                |id| id.saturating_sub(1),
            )
        };
        (bits, max_sym)
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn scan_table_bw(ids: &[u8], eb: &[u8; 256], bins: usize) -> ([u64; 4], u8, u8) {
        let p = eb.as_ptr();
        // SAFETY: AVX-512 F and BW are enabled and `eb` has 256 bytes.
        unsafe {
            let t0 = _mm512_broadcast_i32x4(_mm_loadu_si128(p.cast()));
            if bins <= 16 {
                sum_lanes_64::<true>(
                    ids,
                    |v| _mm512_shuffle_epi8(t0, v),
                    |id| eb[usize::from(id)],
                )
            } else if bins <= 32 {
                let t1 = _mm512_broadcast_i32x4(_mm_loadu_si128(p.add(16).cast()));
                sum_lanes_64::<true>(
                    ids,
                    |v| {
                        let lo = _mm512_shuffle_epi8(t0, v);
                        let hi = _mm512_shuffle_epi8(t1, v);
                        _mm512_mask_blend_epi8(
                            _mm512_movepi8_mask(_mm512_slli_epi16::<3>(v)),
                            lo,
                            hi,
                        )
                    },
                    |id| eb[usize::from(id)],
                )
            } else {
                let t1 = _mm512_broadcast_i32x4(_mm_loadu_si128(p.add(16).cast()));
                let t2 = _mm512_broadcast_i32x4(_mm_loadu_si128(p.add(32).cast()));
                let t3 = _mm512_broadcast_i32x4(_mm_loadu_si128(p.add(48).cast()));
                sum_lanes_64::<true>(
                    ids,
                    |v| {
                        let m4 = _mm512_movepi8_mask(_mm512_slli_epi16::<3>(v));
                        let m5 = _mm512_movepi8_mask(_mm512_slli_epi16::<2>(v));
                        let v01 = _mm512_mask_blend_epi8(
                            m4,
                            _mm512_shuffle_epi8(t0, v),
                            _mm512_shuffle_epi8(t1, v),
                        );
                        let v23 = _mm512_mask_blend_epi8(
                            m4,
                            _mm512_shuffle_epi8(t2, v),
                            _mm512_shuffle_epi8(t3, v),
                        );
                        _mm512_mask_blend_epi8(m5, v01, v23)
                    },
                    |id| eb[usize::from(id)],
                )
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    unsafe fn scan_table_vbmi(ids: &[u8], eb: &[u8; 256], bins: usize) -> ([u64; 4], u8, u8) {
        let p = eb.as_ptr();
        // SAFETY: AVX-512 F, BW, and VBMI are enabled and `eb` has 256 bytes.
        unsafe {
            let t0 = _mm512_loadu_si512(p.cast());
            if bins <= 64 {
                sum_lanes_64::<true>(
                    ids,
                    |v| _mm512_permutexvar_epi8(v, t0),
                    |id| eb[usize::from(id)],
                )
            } else if bins <= 128 {
                let t1 = _mm512_loadu_si512(p.add(64).cast());
                sum_lanes_64::<true>(
                    ids,
                    |v| _mm512_permutex2var_epi8(t0, v, t1),
                    |id| eb[usize::from(id)],
                )
            } else {
                let t1 = _mm512_loadu_si512(p.add(64).cast());
                let t2 = _mm512_loadu_si512(p.add(128).cast());
                let t3 = _mm512_loadu_si512(p.add(192).cast());
                sum_lanes_64::<true>(
                    ids,
                    |v| {
                        let low = _mm512_permutex2var_epi8(t0, v, t1);
                        let high = _mm512_permutex2var_epi8(t2, v, t3);
                        _mm512_mask_blend_epi8(_mm512_movepi8_mask(v), low, high)
                    },
                    |id| eb[usize::from(id)],
                )
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx2 {
    use core::arch::x86_64::__m256i;
    use core::arch::x86_64::_mm_cvtsi128_si32;
    use core::arch::x86_64::_mm_loadu_si128;
    use core::arch::x86_64::_mm_max_epu8;
    use core::arch::x86_64::_mm_srli_si128;
    use core::arch::x86_64::_mm256_add_epi32;
    use core::arch::x86_64::_mm256_and_si256;
    use core::arch::x86_64::_mm256_blendv_epi8;
    use core::arch::x86_64::_mm256_broadcastsi128_si256;
    use core::arch::x86_64::_mm256_castsi256_si128;
    use core::arch::x86_64::_mm256_extracti128_si256;
    use core::arch::x86_64::_mm256_loadu_si256;
    use core::arch::x86_64::_mm256_madd_epi16;
    use core::arch::x86_64::_mm256_maddubs_epi16;
    use core::arch::x86_64::_mm256_max_epu8;
    use core::arch::x86_64::_mm256_set1_epi8;
    use core::arch::x86_64::_mm256_set1_epi16;
    use core::arch::x86_64::_mm256_setr_epi8;
    use core::arch::x86_64::_mm256_setzero_si256;
    use core::arch::x86_64::_mm256_shuffle_epi8;
    use core::arch::x86_64::_mm256_slli_epi16;
    use core::arch::x86_64::_mm256_storeu_si256;
    use core::arch::x86_64::_mm256_subs_epu8;

    use super::scan_scalar;

    const FLUSH_CHUNKS: usize = 65_536;

    pub(super) fn scan_pow2_wrap(ids: &[u8], _eb: &[u8; 256], _bins: usize) -> ([u64; 4], u8, u8) {
        // SAFETY: Caller verified AVX2 in `BlockScanner::new`.
        let (bits, max_sym) = unsafe { scan_pow2(ids) };
        (bits, max_sym, max_sym.saturating_sub(1))
    }

    pub(super) fn scan_table_wrap(ids: &[u8], eb: &[u8; 256], bins: usize) -> ([u64; 4], u8, u8) {
        // SAFETY: Caller verified AVX2 in `BlockScanner::new` and `eb` has 256 bytes.
        unsafe { scan_table(ids, eb, bins) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn hmax_u8_avx2(v: __m256i) -> u8 {
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256::<1>(v);
        let m = _mm_max_epu8(lo, hi);
        let m = _mm_max_epu8(m, _mm_srli_si128::<8>(m));
        let m = _mm_max_epu8(m, _mm_srli_si128::<4>(m));
        let m = _mm_max_epu8(m, _mm_srli_si128::<2>(m));
        let m = _mm_max_epu8(m, _mm_srli_si128::<1>(m));
        _mm_cvtsi128_si32(m) as u8
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn lookup_64(t: &[__m256i; 4], v: __m256i, bit4: __m256i, bit5: __m256i) -> __m256i {
        let v01 = _mm256_blendv_epi8(
            _mm256_shuffle_epi8(t[0], v),
            _mm256_shuffle_epi8(t[1], v),
            bit4,
        );
        let v23 = _mm256_blendv_epi8(
            _mm256_shuffle_epi8(t[2], v),
            _mm256_shuffle_epi8(t[3], v),
            bit4,
        );
        _mm256_blendv_epi8(v01, v23, bit5)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sum_lanes_32<const TRACK_WIDTH: bool>(
        ids: &[u8],
        mut map_chunk: impl FnMut(__m256i) -> __m256i,
        scalar_width: impl Fn(u8) -> u8,
    ) -> ([u64; 4], u8, u8) {
        let (chunks, rest) = ids.as_chunks::<32>();
        let mut totals = [0u64; 4];
        // SAFETY: AVX2 is enabled; each chunk is 32 bytes.
        let (mut max_sym, mut max_w) = unsafe {
            let lane_shuf = _mm256_setr_epi8(
                0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, // low 128b
                0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, // high 128b
            );
            let ones_u8 = _mm256_set1_epi8(1);
            let ones_i16 = _mm256_set1_epi16(1);
            let mut sym_hi_v = _mm256_setzero_si256();
            let mut width_hi_v = _mm256_setzero_si256();
            for batch in chunks.chunks(FLUSH_CHUNKS) {
                let mut acc = _mm256_setzero_si256();
                for chunk in batch {
                    let v = _mm256_loadu_si256(chunk.as_ptr().cast());
                    sym_hi_v = _mm256_max_epu8(sym_hi_v, v);
                    let w = map_chunk(v);
                    if TRACK_WIDTH {
                        width_hi_v = _mm256_max_epu8(width_hi_v, w);
                    }
                    let deint = _mm256_shuffle_epi8(w, lane_shuf);
                    let pairs = _mm256_maddubs_epi16(deint, ones_u8);
                    let sums = _mm256_madd_epi16(pairs, ones_i16);
                    acc = _mm256_add_epi32(acc, sums);
                }
                let mut out = [0u32; 8];
                _mm256_storeu_si256(out.as_mut_ptr().cast(), acc);
                for lane in 0..4 {
                    totals[lane] += u64::from(out[lane]) + u64::from(out[lane + 4]);
                }
            }
            let ms = hmax_u8_avx2(sym_hi_v);
            let mw = if TRACK_WIDTH {
                hmax_u8_avx2(width_hi_v)
            } else {
                0
            };
            (ms, mw)
        };
        if !rest.is_empty() {
            let (tail, tail_s, tail_w) = scan_scalar(rest, scalar_width);
            max_sym = max_sym.max(tail_s);
            if TRACK_WIDTH {
                max_w = max_w.max(tail_w);
            }
            for lane in 0..4 {
                totals[lane] += tail[lane];
            }
        }
        (totals, max_sym, max_w)
    }

    #[target_feature(enable = "avx2")]
    unsafe fn scan_pow2(ids: &[u8]) -> ([u64; 4], u8) {
        let ones = _mm256_set1_epi8(1);
        // SAFETY: AVX2 is enabled.
        let (bits, max_sym, _) = unsafe {
            sum_lanes_32::<false>(
                ids,
                |v| _mm256_subs_epu8(v, ones),
                |id| id.saturating_sub(1),
            )
        };
        (bits, max_sym)
    }

    #[target_feature(enable = "avx2")]
    unsafe fn scan_table(ids: &[u8], eb: &[u8; 256], bins: usize) -> ([u64; 4], u8, u8) {
        let p = eb.as_ptr();
        // SAFETY: AVX2 is enabled and `eb` has 256 bytes.
        unsafe {
            let load4 = |off: usize| -> [__m256i; 4] {
                core::array::from_fn(|k| {
                    _mm256_broadcastsi128_si256(_mm_loadu_si128(p.add(off + 16 * k).cast()))
                })
            };
            let t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(p.cast()));
            if bins <= 16 {
                sum_lanes_32::<true>(
                    ids,
                    |v| _mm256_shuffle_epi8(t0, v),
                    |id| eb[usize::from(id)],
                )
            } else if bins <= 32 {
                let t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(p.add(16).cast()));
                sum_lanes_32::<true>(
                    ids,
                    |v| {
                        let lo = _mm256_shuffle_epi8(t0, v);
                        let hi = _mm256_shuffle_epi8(t1, v);
                        _mm256_blendv_epi8(lo, hi, _mm256_slli_epi16::<3>(v))
                    },
                    |id| eb[usize::from(id)],
                )
            } else if bins <= 64 {
                let q0 = load4(0);
                sum_lanes_32::<true>(
                    ids,
                    |v| lookup_64(&q0, v, _mm256_slli_epi16::<3>(v), _mm256_slli_epi16::<2>(v)),
                    |id| eb[usize::from(id)],
                )
            } else if bins <= 128 {
                let q0 = load4(0);
                let q1 = load4(64);
                sum_lanes_32::<true>(
                    ids,
                    |v| {
                        let b4 = _mm256_slli_epi16::<3>(v);
                        let b5 = _mm256_slli_epi16::<2>(v);
                        let b6 = _mm256_slli_epi16::<1>(v);
                        _mm256_blendv_epi8(lookup_64(&q0, v, b4, b5), lookup_64(&q1, v, b4, b5), b6)
                    },
                    |id| eb[usize::from(id)],
                )
            } else {
                let q0 = load4(0);
                let q1 = load4(64);
                let q2 = load4(128);
                let q3 = load4(192);
                let mask7f = _mm256_set1_epi8(0x7f);
                sum_lanes_32::<true>(
                    ids,
                    |v| {
                        // Clear bit 7 so `vpshufb` does not zero lanes for IDs `>= 128`, then
                        // use bit 7 of original `v` to pick between low and high 128-entry halves.
                        let idx = _mm256_and_si256(v, mask7f);
                        let b4 = _mm256_slli_epi16::<3>(idx);
                        let b5 = _mm256_slli_epi16::<2>(idx);
                        let b6 = _mm256_slli_epi16::<1>(idx);
                        let lo128 = _mm256_blendv_epi8(
                            lookup_64(&q0, idx, b4, b5),
                            lookup_64(&q1, idx, b4, b5),
                            b6,
                        );
                        let hi128 = _mm256_blendv_epi8(
                            lookup_64(&q2, idx, b4, b5),
                            lookup_64(&q3, idx, b4, b5),
                            b6,
                        );
                        _mm256_blendv_epi8(lo128, hi128, v)
                    },
                    |id| eb[usize::from(id)],
                )
            }
        }
    }
}
