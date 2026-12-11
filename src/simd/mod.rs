// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! ISA-specific SIMD kernels for 4-way interleaved packing and unpacking.

use crate::pack::DecodeLuts;

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
mod neon;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod pow2;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod x86;

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
fn has_avx512vbmi() -> bool {
    #[cfg(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi"
    ))]
    {
        true
    }
    #[cfg(all(
        not(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vbmi"
        )),
        feature = "std"
    ))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vbmi")
    }
    #[cfg(all(
        not(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vbmi"
        )),
        not(feature = "std")
    ))]
    {
        false
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
fn has_avx2() -> bool {
    #[cfg(target_feature = "avx2")]
    {
        true
    }
    #[cfg(all(not(target_feature = "avx2"), feature = "std"))]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(all(not(target_feature = "avx2"), not(feature = "std")))]
    {
        false
    }
}

/// Packs narrow Pow2 blocks with SIMD, preserving the scalar stream layout.
///
/// # Safety
///
/// `max_ebits` bounds every value's remainder width. Each lane needs capacity for
/// `ceil(vals.len() / 4) * max_ebits` bits plus 16 bytes of trailing slack.
#[inline]
pub(crate) unsafe fn try_pack_pow2(
    vals: &[u64],
    syms: &mut [u8],
    max_ebits: u8,
    lanes: [&mut [u8]; 4],
) -> Option<[usize; 4]> {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if max_ebits <= 28 && vals.len() >= 8 && has_avx2() {
        #[cfg(target_feature = "avx512cd")]
        let has_cd = true;
        #[cfg(all(not(target_feature = "avx512cd"), feature = "std"))]
        let has_cd = std::arch::is_x86_feature_detected!("avx512cd");
        #[cfg(all(not(target_feature = "avx512cd"), not(feature = "std")))]
        let has_cd = false;

        if has_avx512f() && has_cd {
            // SAFETY: Required CPU features were checked. Caller guarantees lane capacity.
            return Some(unsafe { pow2::pack_avx512(vals, syms, lanes) });
        }
        // SAFETY: AVX2 was checked. Caller guarantees lane capacity.
        return Some(unsafe { pow2::pack_avx2(vals, syms, lanes) });
    }
    let _ = (vals, syms, max_ebits, lanes);
    None
}

/// Dispatches to an ISA-specific SIMD 4-way `u64` unpacker if available. Returns `true` if handled.
///
/// # Safety
///
/// Same preconditions as [`crate::pack::unpack_block_4way_u64`].
#[inline]
pub(crate) unsafe fn try_unpack_4way_u64(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: &mut [u64],
) -> bool {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        // SAFETY: Target has NEON and caller upholds unpack preconditions.
        unsafe {
            neon::unpack_block_4way_u64_neon(syms, lane_byte_offs, raw_bits, luts, max_ebits, dst);
        }
        return true;
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if (1..=57).contains(&max_ebits) {
            if has_avx512vbmi() {
                // SAFETY: Runtime/compile-time AVX-512VBMI check passed; caller upholds unpack preconditions.
                unsafe {
                    x86::unpack_block_4way_u64_avx512vbmi(
                        syms,
                        lane_byte_offs,
                        raw_bits,
                        luts,
                        dst,
                    );
                }
                return true;
            }
            if has_avx2() {
                // SAFETY: Runtime/compile-time AVX2 check passed; caller upholds unpack preconditions.
                unsafe {
                    x86::unpack_block_4way_u64_avx2(syms, lane_byte_offs, raw_bits, luts, dst);
                }
                return true;
            }
        }
    }
    #[allow(unreachable_code)]
    {
        let _ = (syms, lane_byte_offs, raw_bits, luts, max_ebits, dst);
        false
    }
}

/// Dispatches to an ISA-specific SIMD 4-way `i64` unpacker if available. Returns `true` if handled.
///
/// # Safety
///
/// Same preconditions as [`crate::pack::unpack_block_4way_i64`].
#[inline]
pub(crate) unsafe fn try_unpack_4way_i64(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: &mut [i64],
) -> bool {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        // SAFETY: Target has NEON and caller upholds unpack preconditions.
        unsafe {
            neon::unpack_block_4way_i64_neon(syms, lane_byte_offs, raw_bits, luts, max_ebits, dst);
        }
        return true;
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if (1..=57).contains(&max_ebits) {
            if has_avx512vbmi() {
                // SAFETY: Runtime/compile-time AVX-512VBMI check passed; caller upholds unpack preconditions.
                unsafe {
                    x86::unpack_block_4way_i64_avx512vbmi(
                        syms,
                        lane_byte_offs,
                        raw_bits,
                        luts,
                        dst,
                    );
                }
                return true;
            }
            if has_avx2() {
                // SAFETY: Runtime/compile-time AVX2 check passed; caller upholds unpack preconditions.
                unsafe {
                    x86::unpack_block_4way_i64_avx2(syms, lane_byte_offs, raw_bits, luts, dst);
                }
                return true;
            }
        }
    }
    #[allow(unreachable_code)]
    {
        let _ = (syms, lane_byte_offs, raw_bits, luts, max_ebits, dst);
        false
    }
}

/// Dispatches to an ISA-specific SIMD 4-way `f64` unpacker if available. Returns `true` if handled.
///
/// # Safety
///
/// Same preconditions as [`crate::pack::unpack_block_4way_f64`].
#[inline]
pub(crate) unsafe fn try_unpack_4way_f64(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    tz: u8,
    dst: &mut [f64],
) -> bool {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        // SAFETY: Target has NEON and caller upholds unpack preconditions.
        unsafe {
            neon::unpack_block_4way_f64_neon(
                syms,
                lane_byte_offs,
                raw_bits,
                luts,
                max_ebits,
                tz,
                dst,
            );
        }
        return true;
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if (1..=57).contains(&max_ebits) {
            if has_avx512vbmi() {
                // SAFETY: Runtime/compile-time AVX-512VBMI check passed; caller upholds unpack preconditions.
                unsafe {
                    x86::unpack_block_4way_f64_avx512vbmi(
                        syms,
                        lane_byte_offs,
                        raw_bits,
                        luts,
                        tz,
                        dst,
                    );
                }
                return true;
            }
            if has_avx2() {
                // SAFETY: Runtime/compile-time AVX2 check passed; caller upholds unpack preconditions.
                unsafe {
                    x86::unpack_block_4way_f64_avx2(syms, lane_byte_offs, raw_bits, luts, tz, dst);
                }
                return true;
            }
        }
    }
    #[allow(unreachable_code)]
    {
        let _ = (syms, lane_byte_offs, raw_bits, luts, max_ebits, tz, dst);
        false
    }
}
