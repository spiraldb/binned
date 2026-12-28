// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! SIMD-accelerated single-pass block validation scanners.
//!
//! Computes the four interleaved lane bit totals, the maximum bin ID, and the maximum remainder
//! width in one pass over a block's `bin_ids`.

/// Scans a `Pow2` block, returning `(lane_bits, max_symbol, max_ebits)`.
#[inline]
pub(crate) fn scan_block_pow2(ids: &[u8]) -> ([u64; 4], u8, u8) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        // SAFETY: NEON is baseline on this target.
        let (bits, max_sym) = unsafe { neon::scan_pow2(ids) };
        (bits, max_sym, max_sym.saturating_sub(1))
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if has_avx512_vbmi() {
            // SAFETY: AVX-512 F, BW, and VBMI were checked.
            let (bits, max_sym) = unsafe { avx512_vbmi::scan_pow2(ids) };
            return (bits, max_sym, max_sym.saturating_sub(1));
        }
        if super::has_avx2() {
            // SAFETY: AVX2 was checked.
            let (bits, max_sym) = unsafe { avx2::scan_pow2(ids) };
            return (bits, max_sym, max_sym.saturating_sub(1));
        }
        let (bits, max_sym, max_w) = scan_scalar(ids, |id| id.saturating_sub(1));
        (bits, max_sym, max_w)
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon", not(miri)),
        all(target_arch = "x86_64", not(miri))
    )))]
    {
        scan_scalar(ids, |id| id.saturating_sub(1))
    }
}

/// Scans an explicit-table block, returning `(lane_bits, max_symbol, max_ebits)`.
///
/// `eb` is a 256-entry zero-padded table of per-bin bit widths and `bins` is `1..=256`.
/// Callers must verify `max_symbol < bins` before trusting `lane_bits` or `max_ebits`.
#[inline]
pub(crate) fn scan_block_table(ids: &[u8], eb: &[u8; 256], bins: usize) -> ([u64; 4], u8, u8) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        // SAFETY: NEON is baseline on this target and `eb` has 256 entries.
        unsafe { neon::scan_table(ids, eb, bins) }
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if has_avx512_vbmi() {
            // SAFETY: AVX-512 F, BW, and VBMI were checked and `eb` has 256 entries.
            return unsafe { avx512_vbmi::scan_table(ids, eb, bins) };
        }
        if bins <= 64 && super::has_avx2() {
            // SAFETY: AVX2 was checked and `eb` has 256 entries.
            return unsafe { avx2::scan_table(ids, eb, bins) };
        }
        scan_scalar(ids, |id| eb[usize::from(id)])
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon", not(miri)),
        all(target_arch = "x86_64", not(miri))
    )))]
    {
        let _ = bins;
        scan_scalar(ids, |id| eb[usize::from(id)])
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
fn has_avx512_vbmi() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vbmi")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vbmi"
        ))
    }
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
    pub(super) unsafe fn scan_pow2(ids: &[u8]) -> ([u64; 4], u8) {
        let ones = vdupq_n_u8(1);
        // SAFETY: NEON is enabled.
        let (bits, max_sym, _) = unsafe {
            sum_lanes_64::<false>(ids, |v| vqsubq_u8(v, ones), |id| id.saturating_sub(1))
        };
        (bits, max_sym)
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn scan_table(ids: &[u8], eb: &[u8; 256], bins: usize) -> ([u64; 4], u8, u8) {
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
mod avx512_vbmi {
    use core::arch::x86_64::__m512i;
    use core::arch::x86_64::_mm_setr_epi8;
    use core::arch::x86_64::_mm512_add_epi32;
    use core::arch::x86_64::_mm512_broadcast_i32x4;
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
    use core::arch::x86_64::_mm512_storeu_si512;
    use core::arch::x86_64::_mm512_subs_epu8;

    use super::scan_scalar;

    const FLUSH_CHUNKS: usize = 65_536;

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    unsafe fn sum_lanes_64<const TRACK_WIDTH: bool>(
        ids: &[u8],
        mut map_chunk: impl FnMut(__m512i) -> __m512i,
        scalar_width: impl Fn(u8) -> u8,
    ) -> ([u64; 4], u8, u8) {
        let (chunks, rest) = ids.as_chunks::<64>();
        let mut totals = [0u64; 4];
        // SAFETY: AVX-512 F, BW, and VBMI are enabled; each chunk has 64 bytes.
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
            let mut max_buf = [0u8; 64];
            _mm512_storeu_si512(max_buf.as_mut_ptr().cast(), sym_hi_v);
            let ms = max_buf.into_iter().fold(0u8, u8::max);
            let mw = if TRACK_WIDTH {
                _mm512_storeu_si512(max_buf.as_mut_ptr().cast(), width_hi_v);
                max_buf.into_iter().fold(0u8, u8::max)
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

    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    pub(super) unsafe fn scan_pow2(ids: &[u8]) -> ([u64; 4], u8) {
        let ones = _mm512_set1_epi8(1);
        // SAFETY: AVX-512 F, BW, and VBMI are enabled.
        let (bits, max_sym, _) = unsafe {
            sum_lanes_64::<false>(
                ids,
                |v| _mm512_subs_epu8(v, ones),
                |id| id.saturating_sub(1),
            )
        };
        (bits, max_sym)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    pub(super) unsafe fn scan_table(ids: &[u8], eb: &[u8; 256], bins: usize) -> ([u64; 4], u8, u8) {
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
    use core::arch::x86_64::_mm_loadu_si128;
    use core::arch::x86_64::_mm256_add_epi32;
    use core::arch::x86_64::_mm256_blendv_epi8;
    use core::arch::x86_64::_mm256_broadcastsi128_si256;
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
            let mut max_buf = [0u8; 32];
            _mm256_storeu_si256(max_buf.as_mut_ptr().cast(), sym_hi_v);
            let ms = max_buf.into_iter().fold(0u8, u8::max);
            let mw = if TRACK_WIDTH {
                _mm256_storeu_si256(max_buf.as_mut_ptr().cast(), width_hi_v);
                max_buf.into_iter().fold(0u8, u8::max)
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
    pub(super) unsafe fn scan_pow2(ids: &[u8]) -> ([u64; 4], u8) {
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
    pub(super) unsafe fn scan_table(ids: &[u8], eb: &[u8; 256], bins: usize) -> ([u64; 4], u8, u8) {
        let p = eb.as_ptr();
        // SAFETY: AVX2 is enabled and `eb` has 256 bytes.
        unsafe {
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
            } else {
                let t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(p.add(16).cast()));
                let t2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(p.add(32).cast()));
                let t3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(p.add(48).cast()));
                sum_lanes_32::<true>(
                    ids,
                    |v| {
                        let bit4 = _mm256_slli_epi16::<3>(v);
                        let bit5 = _mm256_slli_epi16::<2>(v);
                        let v01 = _mm256_blendv_epi8(
                            _mm256_shuffle_epi8(t0, v),
                            _mm256_shuffle_epi8(t1, v),
                            bit4,
                        );
                        let v23 = _mm256_blendv_epi8(
                            _mm256_shuffle_epi8(t2, v),
                            _mm256_shuffle_epi8(t3, v),
                            bit4,
                        );
                        _mm256_blendv_epi8(v01, v23, bit5)
                    },
                    |id| eb[usize::from(id)],
                )
            }
        }
    }
}
