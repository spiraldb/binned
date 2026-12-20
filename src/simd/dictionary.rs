// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Expand zero-width dictionaries with register permutations on x86-64.

use core::arch::x86_64::_mm_loadl_epi64;
use core::arch::x86_64::_mm256_cvtepu8_epi32;
use core::arch::x86_64::_mm256_loadu_si256;
use core::arch::x86_64::_mm256_permute4x64_epi64;
use core::arch::x86_64::_mm256_permutevar8x32_epi32;
use core::arch::x86_64::_mm256_storeu_si256;
use core::arch::x86_64::_mm256_unpackhi_epi32;
use core::arch::x86_64::_mm256_unpacklo_epi32;
use core::arch::x86_64::_mm512_cvtepu8_epi64;
use core::arch::x86_64::_mm512_loadu_si512;
use core::arch::x86_64::_mm512_permutex2var_epi64;
use core::arch::x86_64::_mm512_storeu_si512;

use crate::pack::DecodeLuts;
use crate::pack::decode::ids_below;

/// Caller guarantees one writable 64-bit output slot per ID.
// Out of line, so the BMI2 reader in the same dispatcher keeps its layout: inlined, it measured
// 2-4% slower on x86-64-v3.
#[inline(never)]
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
