// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Expand zero-width dictionaries with register permutations on x86-64.

use core::arch::x86_64::_mm_loadl_epi64;
use core::arch::x86_64::_mm_loadu_si128;
use core::arch::x86_64::_mm256_blendv_epi8;
use core::arch::x86_64::_mm256_broadcastsi128_si256;
use core::arch::x86_64::_mm256_cvtepu8_epi32;
use core::arch::x86_64::_mm256_loadu_si256;
use core::arch::x86_64::_mm256_permute2x128_si256;
use core::arch::x86_64::_mm256_permute4x64_epi64;
use core::arch::x86_64::_mm256_permutevar8x32_epi32;
use core::arch::x86_64::_mm256_shuffle_epi8;
use core::arch::x86_64::_mm256_slli_epi16;
use core::arch::x86_64::_mm256_storeu_si256;
use core::arch::x86_64::_mm256_unpackhi_epi8;
use core::arch::x86_64::_mm256_unpackhi_epi16;
use core::arch::x86_64::_mm256_unpackhi_epi32;
use core::arch::x86_64::_mm256_unpacklo_epi8;
use core::arch::x86_64::_mm256_unpacklo_epi16;
use core::arch::x86_64::_mm256_unpacklo_epi32;
use core::arch::x86_64::_mm512_cvtepu8_epi32;
use core::arch::x86_64::_mm512_cvtepu8_epi64;
use core::arch::x86_64::_mm512_loadu_si512;
use core::arch::x86_64::_mm512_mask_blend_epi8;
use core::arch::x86_64::_mm512_movepi8_mask;
use core::arch::x86_64::_mm512_permutex2var_epi8;
use core::arch::x86_64::_mm512_permutex2var_epi32;
use core::arch::x86_64::_mm512_permutex2var_epi64;
use core::arch::x86_64::_mm512_permutexvar_epi8;
use core::arch::x86_64::_mm512_storeu_si512;
use core::arch::x86_64::_mm512_unpackhi_epi8;
use core::arch::x86_64::_mm512_unpacklo_epi8;

use crate::pack::DecodeLuts;
use crate::pack::decode::ids_below;

/// Caller guarantees one writable 64-bit output slot per ID.
#[inline]
pub(super) unsafe fn try_expand(
    ids: &[u8],
    luts: &DecodeLuts,
    dst: *mut u64,
    convert: impl Fn(u64) -> u64,
) -> bool {
    if ids.len() < 256 {
        return false;
    }
    let wide = super::has_avx512f();
    let limit = if wide { 16 } else { 8 };
    // Avoid a full scan for large dictionaries. A probe alone cannot
    // guarantee that every ID fits the register table.
    if !(wide || super::has_avx2()) || !ids_below(ids, limit) {
        return false;
    }
    let (chunks, tail) = ids.as_chunks::<8>();
    // SAFETY: Feature checks passed. Each chunk has eight IDs and eight
    // output slots. All IDs fit the chosen table, including the tail.
    unsafe {
        if wide {
            let table = core::array::from_fn(|i| convert(luts.lo[i]));
            expand_avx512(chunks, dst, &table);
        } else {
            let table = core::array::from_fn(|i| convert(luts.lo[i]));
            expand_avx2(chunks, dst, &table);
        }
        for (i, &id) in tail.iter().enumerate() {
            dst.add(chunks.len() * 8 + i)
                .write(convert(luts.lo[usize::from(id)]));
        }
    }
    true
}

/// Expands a zero-width dictionary into 32-bit slots (`u32`, `i32`, or `f32` bits).
///
/// # Safety
///
/// Caller guarantees one writable 32-bit output slot per ID.
#[inline]
pub(super) unsafe fn try_expand_u32(
    ids: &[u8],
    luts: &DecodeLuts,
    dst: *mut u32,
    convert: impl Fn(u64) -> u32,
) -> bool {
    if ids.len() < 64 {
        return false;
    }
    let max_id = ids.iter().copied().fold(0u8, u8::max);
    let bins = usize::from(max_id) + 1;
    // SAFETY: Feature checks pass before calling each target-feature helper; every ID is `< bins`.
    unsafe {
        if super::has_avx512f() && bins <= 32 {
            let mut table = [0u32; 32];
            for (k, slot) in table.iter_mut().enumerate().take(bins) {
                *slot = convert(luts.lo[k]);
            }
            expand_u32_avx512f(ids, dst, &table);
            return true;
        }
        if super::has_avx2() {
            if bins <= 8 {
                let mut table = [0u32; 8];
                for (k, slot) in table.iter_mut().enumerate().take(bins) {
                    *slot = convert(luts.lo[k]);
                }
                expand_u32_avx2_8(ids, dst, &table);
                return true;
            }
            if bins <= 32 {
                let mut planes = [[0u8; 32]; 4];
                for k in 0..bins {
                    let bytes = convert(luts.lo[k]).to_le_bytes();
                    for p in 0..4 {
                        planes[p][k] = bytes[p];
                    }
                }
                if bins <= 16 {
                    expand_u32_avx2_bytes::<false>(ids, dst, &planes);
                } else {
                    expand_u32_avx2_bytes::<true>(ids, dst, &planes);
                }
                return true;
            }
        }
    }
    false
}

/// Expands a zero-width dictionary into 16-bit slots (`u16` or `i16` bits).
///
/// # Safety
///
/// Caller guarantees one writable 16-bit output slot per ID.
#[inline]
pub(super) unsafe fn try_expand_u16(
    ids: &[u8],
    luts: &DecodeLuts,
    dst: *mut u16,
    convert: impl Fn(u64) -> u16,
) -> bool {
    if ids.len() < 64 {
        return false;
    }
    let max_id = ids.iter().copied().fold(0u8, u8::max);
    let bins = usize::from(max_id) + 1;
    // SAFETY: Feature checks pass before calling each target-feature helper; every ID is `< bins`.
    unsafe {
        if super::has_avx512_vbmi() {
            let mut planes = [[0u8; 256]; 2];
            for k in 0..bins {
                [planes[0][k], planes[1][k]] = convert(luts.lo[k]).to_le_bytes();
            }
            if bins <= 64 {
                expand_u16_avx512_vbmi::<0>(ids, dst, &planes);
            } else if bins <= 128 {
                expand_u16_avx512_vbmi::<1>(ids, dst, &planes);
            } else {
                expand_u16_avx512_vbmi::<2>(ids, dst, &planes);
            }
            return true;
        }
        if super::has_avx2() && bins <= 32 {
            let mut planes = [[0u8; 32]; 2];
            for k in 0..bins {
                [planes[0][k], planes[1][k]] = convert(luts.lo[k]).to_le_bytes();
            }
            if bins <= 16 {
                expand_u16_avx2_bytes::<false>(ids, dst, &planes);
            } else {
                expand_u16_avx2_bytes::<true>(ids, dst, &planes);
            }
            return true;
        }
    }
    false
}

#[target_feature(enable = "avx2")]
unsafe fn expand_avx2(chunks: &[[u8; 8]], dst: *mut u64, table: &[u64; 8]) {
    // VPERMD looks up eight dwords at a time. Keep the halves of all
    // eight values in two registers and interleave after both lookups.
    let low = table.map(|v| v as u32);
    let high = table.map(|v| (v >> 32) as u32);
    // SAFETY: Both tables have 32 bytes. Each full chunk has eight
    // readable bytes and 64 bytes of writable output.
    unsafe {
        let lo = _mm256_loadu_si256(low.as_ptr().cast());
        let hi = _mm256_loadu_si256(high.as_ptr().cast());
        for (i, chunk) in chunks.iter().enumerate() {
            let ids = _mm256_cvtepu8_epi32(_mm_loadl_epi64(chunk.as_ptr().cast()));
            // Lane-local unpacks need pairs in order 0,2,1,3.
            let ids = _mm256_permute4x64_epi64::<0xd8>(ids);
            let l = _mm256_permutevar8x32_epi32(lo, ids);
            let h = _mm256_permutevar8x32_epi32(hi, ids);
            _mm256_storeu_si256(dst.add(8 * i).cast(), _mm256_unpacklo_epi32(l, h));
            _mm256_storeu_si256(dst.add(8 * i + 4).cast(), _mm256_unpackhi_epi32(l, h));
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn expand_avx512(chunks: &[[u8; 8]], dst: *mut u64, table: &[u64; 16]) {
    // SAFETY: Table has two full registers. Each chunk has eight
    // readable bytes and 64 bytes of writable output.
    unsafe {
        let a = _mm512_loadu_si512(table.as_ptr().cast());
        let b = _mm512_loadu_si512(table.as_ptr().add(8).cast());
        for (i, chunk) in chunks.iter().enumerate() {
            let ids = _mm512_cvtepu8_epi64(_mm_loadl_epi64(chunk.as_ptr().cast()));
            _mm512_storeu_si512(dst.add(8 * i).cast(), _mm512_permutex2var_epi64(a, ids, b));
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn expand_u32_avx512f(ids: &[u8], dst: *mut u32, table: &[u32; 32]) {
    let (chunks, tail) = ids.as_chunks::<16>();
    // SAFETY: Table has 32 entries (2 zmm registers) and every ID is `< 32`.
    unsafe {
        let a = _mm512_loadu_si512(table.as_ptr().cast());
        let b = _mm512_loadu_si512(table.as_ptr().add(16).cast());
        for (i, chunk) in chunks.iter().enumerate() {
            let idx = _mm512_cvtepu8_epi32(_mm_loadu_si128(chunk.as_ptr().cast()));
            _mm512_storeu_si512(dst.add(16 * i).cast(), _mm512_permutex2var_epi32(a, idx, b));
        }
        let base = chunks.len() * 16;
        for (i, &id) in tail.iter().enumerate() {
            dst.add(base + i).write(table[usize::from(id)]);
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn expand_u32_avx2_8(ids: &[u8], dst: *mut u32, table: &[u32; 8]) {
    let (chunks, tail) = ids.as_chunks::<8>();
    // SAFETY: Table has 8 entries and every ID is `< 8`.
    unsafe {
        let lut = _mm256_loadu_si256(table.as_ptr().cast());
        for (i, chunk) in chunks.iter().enumerate() {
            let idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64(chunk.as_ptr().cast()));
            _mm256_storeu_si256(dst.add(8 * i).cast(), _mm256_permutevar8x32_epi32(lut, idx));
        }
        let base = chunks.len() * 8;
        for (i, &id) in tail.iter().enumerate() {
            dst.add(base + i).write(table[usize::from(id)]);
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn expand_u32_avx2_bytes<const BINS32: bool>(
    ids: &[u8],
    dst: *mut u32,
    planes: &[[u8; 32]; 4],
) {
    let (chunks, tail) = ids.as_chunks::<16>();
    // SAFETY: Each plane has 32 bytes and every ID fits the selected table size.
    unsafe {
        let t_lo = core::array::from_fn::<_, 4, _>(|p| {
            _mm256_broadcastsi128_si256(_mm_loadu_si128(planes[p].as_ptr().cast()))
        });
        let t_hi = core::array::from_fn::<_, 4, _>(|p| {
            _mm256_broadcastsi128_si256(_mm_loadu_si128(planes[p].as_ptr().add(16).cast()))
        });
        for (i, chunk) in chunks.iter().enumerate() {
            let v = _mm256_broadcastsi128_si256(_mm_loadu_si128(chunk.as_ptr().cast()));
            let bit4 = _mm256_slli_epi16::<3>(v);
            let b = core::array::from_fn::<_, 4, _>(|p| {
                let lo = _mm256_shuffle_epi8(t_lo[p], v);
                if BINS32 {
                    _mm256_blendv_epi8(lo, _mm256_shuffle_epi8(t_hi[p], v), bit4)
                } else {
                    lo
                }
            });
            let lo01 = _mm256_permute2x128_si256::<0x20>(
                _mm256_unpacklo_epi8(b[0], b[1]),
                _mm256_unpackhi_epi8(b[0], b[1]),
            );
            let hi23 = _mm256_permute2x128_si256::<0x20>(
                _mm256_unpacklo_epi8(b[2], b[3]),
                _mm256_unpackhi_epi8(b[2], b[3]),
            );
            let a = _mm256_unpacklo_epi16(lo01, hi23);
            let c = _mm256_unpackhi_epi16(lo01, hi23);
            _mm256_storeu_si256(
                dst.add(16 * i).cast(),
                _mm256_permute2x128_si256::<0x20>(a, c),
            );
            _mm256_storeu_si256(
                dst.add(16 * i + 8).cast(),
                _mm256_permute2x128_si256::<0x31>(a, c),
            );
        }
        let base = chunks.len() * 16;
        for (i, &id) in tail.iter().enumerate() {
            let k = usize::from(id);
            dst.add(base + i).write(u32::from_le_bytes([
                planes[0][k],
                planes[1][k],
                planes[2][k],
                planes[3][k],
            ]));
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
unsafe fn expand_u16_avx512_vbmi<const TIER: u8>(
    ids: &[u8],
    dst: *mut u16,
    planes: &[[u8; 256]; 2],
) {
    let (chunks, tail) = ids.as_chunks::<64>();
    // SAFETY: Each plane has 256 bytes and every ID fits `TIER`.
    unsafe {
        let load_plane = |p: &[u8; 256]| {
            core::array::from_fn::<_, 4, _>(|k| _mm512_loadu_si512(p.as_ptr().add(64 * k).cast()))
        };
        let p0 = load_plane(&planes[0]);
        let p1 = load_plane(&planes[1]);
        // Match `avx512_vbmi::LOWER_ORDER`: each 128-bit lane `q` holds rows `8*q..8*q+8` in its
        // low 8 bytes and `32+8*q..40+8*q` in its high 8 bytes so `vpunpck{l,h}bw` yields rows
        // `0..32` and `32..64` directly in row order.
        let order_bytes: [u8; 64] = core::array::from_fn(|k| {
            let (q, j) = (k / 16, k % 16);
            if j < 8 {
                (8 * q + j) as u8
            } else {
                (32 + 8 * q + j - 8) as u8
            }
        });
        let order = _mm512_loadu_si512(order_bytes.as_ptr().cast());
        let lookup = |t: &[_; 4], v| match TIER {
            0 => _mm512_permutexvar_epi8(v, t[0]),
            1 => _mm512_permutex2var_epi8(t[0], v, t[1]),
            _ => {
                let lo = _mm512_permutex2var_epi8(t[0], v, t[1]);
                let hi = _mm512_permutex2var_epi8(t[2], v, t[3]);
                _mm512_mask_blend_epi8(_mm512_movepi8_mask(v), lo, hi)
            }
        };
        for (i, chunk) in chunks.iter().enumerate() {
            let v = _mm512_permutexvar_epi8(order, _mm512_loadu_si512(chunk.as_ptr().cast()));
            let lo = lookup(&p0, v);
            let hi = lookup(&p1, v);
            _mm512_storeu_si512(dst.add(64 * i).cast(), _mm512_unpacklo_epi8(lo, hi));
            _mm512_storeu_si512(dst.add(64 * i + 32).cast(), _mm512_unpackhi_epi8(lo, hi));
        }
        let base = chunks.len() * 64;
        for (i, &id) in tail.iter().enumerate() {
            let k = usize::from(id);
            dst.add(base + i)
                .write(u16::from_le_bytes([planes[0][k], planes[1][k]]));
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn expand_u16_avx2_bytes<const BINS32: bool>(
    ids: &[u8],
    dst: *mut u16,
    planes: &[[u8; 32]; 2],
) {
    let (chunks, tail) = ids.as_chunks::<16>();
    // SAFETY: Each plane has 32 bytes and every ID fits the selected table size.
    unsafe {
        let p0_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(planes[0].as_ptr().cast()));
        let p0_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(planes[0].as_ptr().add(16).cast()));
        let p1_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(planes[1].as_ptr().cast()));
        let p1_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(planes[1].as_ptr().add(16).cast()));
        for (i, chunk) in chunks.iter().enumerate() {
            let v = _mm256_broadcastsi128_si256(_mm_loadu_si128(chunk.as_ptr().cast()));
            let bit4 = _mm256_slli_epi16::<3>(v);
            let mut b0 = _mm256_shuffle_epi8(p0_lo, v);
            let mut b1 = _mm256_shuffle_epi8(p1_lo, v);
            if BINS32 {
                b0 = _mm256_blendv_epi8(b0, _mm256_shuffle_epi8(p0_hi, v), bit4);
                b1 = _mm256_blendv_epi8(b1, _mm256_shuffle_epi8(p1_hi, v), bit4);
            }
            let out = _mm256_permute2x128_si256::<0x20>(
                _mm256_unpacklo_epi8(b0, b1),
                _mm256_unpackhi_epi8(b0, b1),
            );
            _mm256_storeu_si256(dst.add(16 * i).cast(), out);
        }
        let base = chunks.len() * 16;
        for (i, &id) in tail.iter().enumerate() {
            let k = usize::from(id);
            dst.add(base + i)
                .write(u16::from_le_bytes([planes[0][k], planes[1][k]]));
        }
    }
}
