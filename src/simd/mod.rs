// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! ISA-specific SIMD kernels for 4-way interleaved packing and unpacking.
//!
//! On x86-64, AVX-512 with VBMI2 unpacks `u64` and `i64` remainders of up to
//! 57 bits, AVX2 does so for Pow2 tables and up to 8 bins, and BMI2 extracts
//! the rest, the `u32` and `u16` outputs, and wide unshifted float remainders.
//! On aarch64, NEON decodes `u32` and `u16` blocks into a `u64` buffer first. AVX2 and
//! AVX-512 also vectorize the float conversion when each remainder fits in a
//! single unaligned word.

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
mod avx2_unpack;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx512;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx512_vbmi;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod bmi2;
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

/// AVX-512 F, BW, VBMI and VBMI2 with BMI2, for the integer unpackers.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
fn has_avx512_vbmi2() -> bool {
    #[cfg(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "avx512vbmi2",
        target_feature = "bmi2"
    ))]
    {
        true
    }
    #[cfg(all(
        not(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vbmi",
            target_feature = "avx512vbmi2",
            target_feature = "bmi2"
        )),
        feature = "std"
    ))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vbmi")
            && std::arch::is_x86_feature_detected!("avx512vbmi2")
            && std::arch::is_x86_feature_detected!("bmi2")
    }
    #[cfg(all(
        not(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vbmi",
            target_feature = "avx512vbmi2",
            target_feature = "bmi2"
        )),
        not(feature = "std")
    ))]
    {
        false
    }
}

/// The part of a block's bin table that its IDs can reach.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TableShape {
    /// One more than the block's largest ID.
    pub(crate) bins: usize,
    /// Whether those entries match the implicit Pow2 table, so they can be computed.
    pub(crate) pow2: bool,
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
impl TableShape {
    /// Vector kernels look entries up by the low bits of an ID, so they size their tables by
    /// the IDs present, not by the table.
    #[inline]
    pub(crate) fn of(syms: &[u8], luts: &DecodeLuts) -> Self {
        let bins = usize::from(syms.iter().fold(0, |a, &b| a.max(b))) + 1;
        let pow2 = bins <= crate::POW2_LOWERS.len()
            && luts.lo[..bins] == crate::POW2_LOWERS[..bins]
            && luts.eb[..bins] == crate::POW2_EBITS[..bins];
        Self { bins, pow2 }
    }
}

/// The 64-row chunks of the vector unpackers need at least one chunk to pay off.
#[cfg(all(target_arch = "x86_64", not(miri)))]
const MIN_VECTOR_ROWS: usize = 64;

/// Whether the first chunk's 32-byte windows can fit. Blocks whose lanes are empty or nearly
/// so sit at the end of `raw_bits`, and the scalar reader is faster for them.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
fn has_window_room(lane_byte_offs: [usize; 4], raw_bits: &[u8]) -> bool {
    lane_byte_offs.into_iter().max().unwrap_or(0) + 32 <= raw_bits.len()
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

/// Unpacks `u64` values, or `i64` bit patterns when `SIGNED`, with AVX-512 or AVX2 when the CPU
/// and the block allow it. Returns `true` if handled.
///
/// # Safety
///
/// Same preconditions as [`crate::pack::unpack_block_4way_u64`].
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
unsafe fn try_vector_u64<const SIGNED: bool>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: &mut [u64],
) -> bool {
    if !(1..=MAX_SINGLE_WORD_BITS).contains(&max_ebits)
        || syms.len() < MIN_VECTOR_ROWS
        || !has_window_room(lane_byte_offs, raw_bits)
    {
        return false;
    }
    if has_avx512_vbmi2() {
        let shape = TableShape::of(syms, luts);
        // SAFETY: The CPU features were checked, every width is at most `max_ebits`, and the
        // caller upholds the block bounds.
        unsafe {
            avx512_vbmi::unpack_u64::<SIGNED>(syms, lane_byte_offs, raw_bits, luts, shape, dst);
        }
        return true;
    }
    // The AVX2 kernel keeps byte addresses in 32-bit lanes. It takes small and Pow2 tables, so
    // skip the scan of the IDs when the table is clearly neither.
    if raw_bits.len() < 1 << 31 && avx2_unpack::may_support(luts) && has_avx2() && has_bmi2() {
        let shape = TableShape::of(syms, luts);
        if avx2_unpack::supports(shape) {
            // SAFETY: As above, and the kernel takes this table.
            unsafe {
                avx2_unpack::unpack_u64::<SIGNED>(syms, lane_byte_offs, raw_bits, luts, shape, dst);
            }
            return true;
        }
    }
    false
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
    // SAFETY: The caller upholds the block bounds.
    if unsafe { try_vector_u64::<false>(syms, lane_byte_offs, raw_bits, luts, max_ebits, dst) } {
        return true;
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if max_ebits > 0 && has_bmi2() {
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

/// Dispatches to an ISA-specific 4-way `u32` unpacker if available. Returns `true` if handled.
///
/// # Safety
///
/// Same preconditions as [`crate::pack::unpack_block_4way_u32`].
#[inline]
pub(crate) unsafe fn try_unpack_4way_u32(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: &mut [u32],
) -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if max_ebits > 0 && has_bmi2() {
        // SAFETY: BMI2 was checked and the caller upholds the block bounds.
        unsafe {
            bmi2::unpack(
                syms,
                lane_byte_offs,
                raw_bits,
                luts,
                max_ebits,
                dst,
                |base, extra| base.wrapping_add(extra) as u32,
            );
        }
        return true;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        // The NEON reader into a scratch buffer beats the portable one.
        let mut wide = alloc::vec![0u64; dst.len()];
        // SAFETY: Target has NEON and caller upholds unpack preconditions.
        unsafe {
            neon::unpack_block_4way_u64_neon(
                syms,
                lane_byte_offs,
                raw_bits,
                luts,
                max_ebits,
                &mut wide,
            );
        }
        for (out, value) in dst.iter_mut().zip(wide) {
            *out = value as u32;
        }
        return true;
    }
    #[allow(unreachable_code)]
    {
        let _ = (syms, lane_byte_offs, raw_bits, luts, max_ebits, dst);
        false
    }
}

/// Dispatches to an ISA-specific 4-way `u16` unpacker if available. Returns `true` if handled.
///
/// # Safety
///
/// Same preconditions as [`crate::pack::unpack_block_4way_u16`].
#[inline]
pub(crate) unsafe fn try_unpack_4way_u16(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: &mut [u16],
) -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if max_ebits > 0 && has_bmi2() {
        // SAFETY: BMI2 was checked and the caller upholds the block bounds.
        unsafe {
            bmi2::unpack(
                syms,
                lane_byte_offs,
                raw_bits,
                luts,
                max_ebits,
                dst,
                |base, extra| base.wrapping_add(extra) as u16,
            );
        }
        return true;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        // The NEON reader into a scratch buffer beats the portable one.
        let mut wide = alloc::vec![0u64; dst.len()];
        // SAFETY: Target has NEON and caller upholds unpack preconditions.
        unsafe {
            neon::unpack_block_4way_u64_neon(
                syms,
                lane_byte_offs,
                raw_bits,
                luts,
                max_ebits,
                &mut wide,
            );
        }
        for (out, value) in dst.iter_mut().zip(wide) {
            *out = value as u16;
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
    {
        // SAFETY: `i64` and `u64` have the same layout.
        let bits = unsafe { core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast(), dst.len()) };
        // SAFETY: The caller upholds the block bounds.
        if unsafe { try_vector_u64::<true>(syms, lane_byte_offs, raw_bits, luts, max_ebits, bits) }
        {
            return true;
        }
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if max_ebits > 0 && has_bmi2() {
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
    if max_ebits > MAX_SINGLE_WORD_BITS && tz == 0 && has_bmi2() {
        // SAFETY: BMI2 was checked and the caller upholds the block bounds.
        unsafe {
            bmi2::unpack_wide_f64(syms, lane_byte_offs, raw_bits, luts, dst);
        }
        return true;
    }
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
mod tests;

#[cfg(test)]
mod pack_tests {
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
