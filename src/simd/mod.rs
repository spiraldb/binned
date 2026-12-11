// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! ISA-specific SIMD kernels for 4-way interleaved unpacking (`1 <= max_ebits <= 57`).

use crate::pack::DecodeLuts;

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
mod neon;

/// Dispatches to an ISA-specific SIMD 4-way `u64` unpacker if available. Returns `true` if handled.
///
/// # Safety
///
/// Same preconditions as [`crate::pack::unpack_block_4way_u64`], plus `1 <= max_ebits <= 57`.
#[inline]
pub(crate) unsafe fn try_unpack_4way_u64(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    dst: &mut [u64],
) -> bool {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        // SAFETY: Target has NEON and caller upholds unpack preconditions.
        unsafe {
            neon::unpack_block_4way_u64_neon(syms, lane_byte_offs, raw_bits, luts, dst);
        }
        true
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
    {
        let _ = (syms, lane_byte_offs, raw_bits, luts, dst);
        false
    }
}

/// Dispatches to an ISA-specific SIMD 4-way `i64` unpacker if available. Returns `true` if handled.
///
/// # Safety
///
/// Same preconditions as [`crate::pack::unpack_block_4way_i64`], plus `1 <= max_ebits <= 57`.
#[inline]
pub(crate) unsafe fn try_unpack_4way_i64(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    dst: &mut [i64],
) -> bool {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        // SAFETY: Target has NEON and caller upholds unpack preconditions.
        unsafe {
            neon::unpack_block_4way_i64_neon(syms, lane_byte_offs, raw_bits, luts, dst);
        }
        true
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
    {
        let _ = (syms, lane_byte_offs, raw_bits, luts, dst);
        false
    }
}

/// Dispatches to an ISA-specific SIMD 4-way `f64` unpacker if available. Returns `true` if handled.
///
/// # Safety
///
/// Same preconditions as [`crate::pack::unpack_block_4way_f64`], plus `1 <= max_ebits <= 57`.
#[inline]
pub(crate) unsafe fn try_unpack_4way_f64(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    tz: u8,
    dst: &mut [f64],
) -> bool {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        // SAFETY: Target has NEON and caller upholds unpack preconditions.
        unsafe {
            neon::unpack_block_4way_f64_neon(syms, lane_byte_offs, raw_bits, luts, tz, dst);
        }
        true
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
    {
        let _ = (syms, lane_byte_offs, raw_bits, luts, tz, dst);
        false
    }
}
