// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Order-preserving IEEE-754 float-to-unsigned bijections with `FloatQuant` trailing-zero shift.

/// Maximum valid `FloatQuant` trailing-zero shift (`tz`) for `f64` (52 mantissa bits).
pub const MAX_TZ_F64: u8 = 52;
/// Maximum valid `FloatQuant` trailing-zero shift (`tz`) for `f32` (23 mantissa bits).
pub const MAX_TZ_F32: u8 = 23;
/// Maximum valid `FloatQuant` trailing-zero shift (`tz`) for `f16` (10 mantissa bits).
pub const MAX_TZ_F16: u8 = 10;

/// Order-preserving bijection from `f64` to `u64` with `tz = 0`.
#[inline]
#[must_use]
pub fn f64_to_ordered_tz0(x: f64) -> u64 {
    let b = x.to_bits();
    let mask = ((b as i64) >> 63) as u64 | (1u64 << 63);
    b ^ mask
}

/// Inverse of [`f64_to_ordered_tz0`].
#[inline]
#[must_use]
pub fn ordered_to_f64_tz0(u: u64) -> f64 {
    let mask = (((u ^ (1u64 << 63)) as i64) >> 63) as u64 | (1u64 << 63);
    f64::from_bits(u ^ mask)
}

/// Order-preserving bijection from `f64` to quantized `u64` with trailing-zero shift `tz`.
#[inline]
#[must_use]
pub fn f64_to_ordered_quant(x: f64, tz: u8, width_mask: u64, top_bit: u64) -> u64 {
    let b = x.to_bits();
    let shifted = b >> tz;
    let mask = if (b as i64) < 0 { width_mask } else { top_bit };
    shifted ^ mask
}

/// Inverse of [`f64_to_ordered_quant`].
#[inline]
#[must_use]
pub fn ordered_quant_to_f64(q: u64, tz: u8, width_mask: u64, top_bit: u64) -> f64 {
    let mask = if (q & top_bit) == 0 {
        width_mask
    } else {
        top_bit
    };
    f64::from_bits((q ^ mask) << tz)
}

/// Order-preserving bijection from `f32` to quantized `u64` with trailing-zero shift `tz`.
#[inline]
#[must_use]
pub fn f32_to_ordered_quant(x: f32, tz: u8, width_mask: u32, top_bit: u32) -> u64 {
    let b = x.to_bits();
    let shifted = b >> tz;
    let mask = if (b as i32) < 0 { width_mask } else { top_bit };
    u64::from(shifted ^ mask)
}

/// Inverse of [`f32_to_ordered_quant`].
#[inline]
#[must_use]
pub fn ordered_quant_to_f32(q: u64, tz: u8, width_mask: u32, top_bit: u32) -> f32 {
    let q32 = q as u32;
    let mask = if (q32 & top_bit) == 0 {
        width_mask
    } else {
        top_bit
    };
    f32::from_bits((q32 ^ mask) << tz)
}

/// Order-preserving bijection from IEEE-754 binary16 bits (`u16`) to quantized `u64`.
#[inline]
#[must_use]
pub fn f16_bits_to_ordered_quant(b: u16, tz: u8, width_mask: u16, top_bit: u16) -> u64 {
    let shifted = b >> tz;
    let mask = if (b as i16) < 0 { width_mask } else { top_bit };
    u64::from(shifted ^ mask)
}

/// Inverse of [`f16_bits_to_ordered_quant`], returning IEEE-754 binary16 bits (`u16`).
#[inline]
#[must_use]
pub fn ordered_quant_to_f16_bits(q: u64, tz: u8, width_mask: u16, top_bit: u16) -> u16 {
    let q16 = q as u16;
    let mask = if (q16 & top_bit) == 0 {
        width_mask
    } else {
        top_bit
    };
    (q16 ^ mask) << tz
}

/// Computes the common trailing zero mantissa bit count (`0..=52`) across all `f64` values.
#[must_use]
pub fn detect_f64_tz(vals: &[f64]) -> u8 {
    let mut or_bits = 0u64;
    for &x in vals {
        or_bits |= x.to_bits();
    }
    if or_bits == 0 {
        0
    } else {
        (or_bits.trailing_zeros() as u8).min(MAX_TZ_F64)
    }
}

/// Computes the common trailing zero mantissa bit count (`0..=23`) across all `f32` values.
#[must_use]
pub fn detect_f32_tz(vals: &[f32]) -> u8 {
    let mut or_bits = 0u32;
    for &x in vals {
        or_bits |= x.to_bits();
    }
    if or_bits == 0 {
        0
    } else {
        (or_bits.trailing_zeros() as u8).min(MAX_TZ_F32)
    }
}

/// Computes the common trailing zero mantissa bit count (`0..=10`) across all binary16 bit patterns.
#[must_use]
pub fn detect_f16_bits_tz(vals: &[u16]) -> u8 {
    let mut or_bits = 0u16;
    for &b in vals {
        or_bits |= b;
    }
    if or_bits == 0 {
        0
    } else {
        (or_bits.trailing_zeros() as u8).min(MAX_TZ_F16)
    }
}
