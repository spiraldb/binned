// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! ISA-specific SIMD kernels for 4-way interleaved packing and unpacking.
//!
//! On x86-64, BMI2 extracts integer remainders and wide unshifted float
//! remainders. AVX2 and AVX-512 also vectorize the float conversion when
//! each remainder fits in a single unaligned word. Zero-width dictionaries
//! of at most eight (AVX2) or sixteen (AVX-512F) entries use permutations.

use crate::pack::DecodeLuts;
#[cfg(all(target_arch = "x86_64", not(miri)))]
use crate::pack::decode::MAX_SINGLE_WORD_BITS;

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little",
    not(miri)
))]
mod arm_encode;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx2;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx512;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod bmi2;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod dictionary;
#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
mod neon;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod pow2;

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
fn has_avx512f() -> bool {
    #[cfg(target_feature = "avx512f")]
    {
        true
    }
    #[cfg(all(not(target_feature = "avx512f"), feature = "std"))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
    }
    #[cfg(all(not(target_feature = "avx512f"), not(feature = "std")))]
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

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
fn has_bmi2() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_x86_feature_detected!("bmi2")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "bmi2")
    }
}

/// Packs narrow Pow2 blocks with SIMD, preserving the scalar stream layout.
///
/// # Safety
///
/// `max_ebits` bounds every remainder width and `syms.len() == vals.len()`.
/// Each lane has space for `vals.len() / 4 + vals.len() % 4` remainders at that
/// width, plus 16 bytes of trailing slack.
#[inline]
pub(crate) unsafe fn try_pack_pow2(
    vals: &[u64],
    syms: &mut [u8],
    max_ebits: u8,
    lanes: [&mut [u8]; 4],
) -> Option<[usize; 4]> {
    if max_ebits > 28 {
        return None;
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if vals.len() >= 8 && has_avx2() {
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
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little",
        not(miri)
    ))]
    if vals.len() >= 64 {
        let lanes = lanes.map(<[u8]>::as_mut_ptr);
        let has_sve = {
            #[cfg(feature = "std")]
            {
                std::arch::is_aarch64_feature_detected!("sve")
            }
            #[cfg(not(feature = "std"))]
            {
                cfg!(target_feature = "sve")
            }
        };
        // SAFETY: Feature checks passed and the caller upholds the buffer bounds.
        return Some(unsafe {
            if has_sve {
                arm_encode::pack_sve(vals, syms, lanes)
            } else {
                arm_encode::pack_neon(vals, syms, lanes)
            }
        });
    }
    let _ = (vals, syms, lanes);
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
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if max_ebits == 0 {
        // SAFETY: The caller supplies one 64-bit slot per ID and all bit patterns are valid.
        return unsafe {
            dictionary::try_expand(syms, luts, dst.as_mut_ptr().cast(), core::convert::identity)
        };
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_bmi2() {
        // SAFETY: BMI2 was checked and the caller upholds the block bounds.
        unsafe {
            bmi2::unpack(
                syms,
                lane_byte_offs,
                raw_bits,
                luts,
                max_ebits,
                dst,
                u64::wrapping_add,
            );
        }
        return true;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        // Remainder decoding needs a full NEON chunk. The zero-width
        // dictionary loop can still expand four or eight IDs at a time.
        if syms.len() < 16 && max_ebits != 0 {
            return false;
        }
        // SAFETY: Target has NEON and caller upholds unpack preconditions.
        unsafe {
            neon::unpack_block_4way_u64_neon(syms, lane_byte_offs, raw_bits, luts, max_ebits, dst);
        }
        return true;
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
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if max_ebits == 0 {
        // SAFETY: The caller supplies one 64-bit slot per ID and all bit patterns are valid.
        return unsafe {
            dictionary::try_expand(syms, luts, dst.as_mut_ptr().cast(), |u| u ^ (1 << 63))
        };
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if has_bmi2() {
        // SAFETY: BMI2 was checked and the caller upholds the block bounds.
        unsafe {
            bmi2::unpack(
                syms,
                lane_byte_offs,
                raw_bits,
                luts,
                max_ebits,
                dst,
                |base, extra| (base ^ (1u64 << 63)).wrapping_add(extra) as i64,
            );
        }
        return true;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        // For short signed blocks the scalar reader can flip the sign bit
        // per result more cheaply than NEON can bias all 256 table entries.
        if syms.len() <= 128 {
            return false;
        }
        // SAFETY: Target has NEON and caller upholds unpack preconditions.
        unsafe {
            neon::unpack_block_4way_i64_neon(syms, lane_byte_offs, raw_bits, luts, max_ebits, dst);
        }
        return true;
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
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if max_ebits == 0 {
        // SAFETY: The caller supplies one 64-bit slot per ID and all bit patterns are valid.
        return unsafe {
            dictionary::try_expand(syms, luts, dst.as_mut_ptr().cast(), |u| {
                crate::float::ordered_quant_to_f64(u, tz, u64::MAX >> tz, 1 << (63 - tz)).to_bits()
            })
        };
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if max_ebits > MAX_SINGLE_WORD_BITS && tz == 0 && has_bmi2() {
        // SAFETY: BMI2 was checked and the caller upholds the block bounds.
        unsafe {
            bmi2::unpack_wide_f64(syms, lane_byte_offs, raw_bits, luts, dst);
        }
        return true;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        // Remainder decoding needs a full NEON chunk. The zero-width
        // dictionary loop can still expand four or eight IDs at a time.
        if syms.len() < 16 && max_ebits != 0 {
            return false;
        }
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
        if (1..=MAX_SINGLE_WORD_BITS).contains(&max_ebits) {
            if has_avx512f() {
                // SAFETY: Runtime/compile-time AVX-512F check passed; caller upholds unpack preconditions.
                unsafe {
                    avx512::unpack_block_4way_f64_avx512(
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
                    avx2::unpack_block_4way_f64_avx2(syms, lane_byte_offs, raw_bits, luts, tz, dst);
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

#[cfg(test)]
mod tests {
    use super::try_pack_pow2;

    #[test]
    fn scalar_fallback_leaves_buffers_untouched() {
        for (len, width) in [(7, 28), (64, 29)] {
            let mut ids = [0xff; 64];
            let mut lanes = [[0xaa; 80]; 4];
            // SAFETY: All values have zero width and the buffers also fit the given bound.
            let packed = unsafe {
                try_pack_pow2(
                    &[0; 64][..len],
                    &mut ids[..len],
                    width,
                    lanes.each_mut().map(<[u8; 80]>::as_mut_slice),
                )
            };
            assert_eq!(packed, None);
            assert_eq!(ids, [0xff; 64]);
            assert_eq!(lanes, [[0xaa; 80]; 4]);
        }
    }
}
