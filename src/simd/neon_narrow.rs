// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Pure-NEON 16-row SIMD/LUT unpackers for `u16`/`i16`, `u32`/`i32`, `f32`, `u64`/`i64`, and `f64`.
//!
//! Keeps the four lane windows, bit sub-offsets, and lower-bound byte planes in NEON registers so
//! the inner 16-row loop performs zero scalar `raw_bits` loads, zero scalar `lo[]` loads, and zero
//! GPR-to-NEON crossings for narrow remainders (`<= 25` bits).

use core::arch::aarch64::int16x8_t;
use core::arch::aarch64::int32x4_t;
use core::arch::aarch64::uint8x16_t;
use core::arch::aarch64::uint8x16x2_t;
use core::arch::aarch64::uint8x16x4_t;
use core::arch::aarch64::uint16x8_t;
use core::arch::aarch64::uint32x4_t;
use core::arch::aarch64::uint64x2_t;
use core::arch::aarch64::vaddq_u8;
use core::arch::aarch64::vaddq_u16;
use core::arch::aarch64::vaddq_u32;
use core::arch::aarch64::vaddw_high_u32;
use core::arch::aarch64::vaddw_u32;
use core::arch::aarch64::vandq_u8;
use core::arch::aarch64::vbslq_u32;
use core::arch::aarch64::vbslq_u64;
use core::arch::aarch64::vcltzq_s32;
use core::arch::aarch64::vcltzq_s64;
use core::arch::aarch64::vcombine_u8;
use core::arch::aarch64::vdupq_laneq_u32;
use core::arch::aarch64::vdupq_n_s16;
use core::arch::aarch64::vdupq_n_s32;
use core::arch::aarch64::vdupq_n_s64;
use core::arch::aarch64::vdupq_n_u8;
use core::arch::aarch64::vdupq_n_u16;
use core::arch::aarch64::vdupq_n_u32;
use core::arch::aarch64::vdupq_n_u64;
use core::arch::aarch64::veorq_u16;
use core::arch::aarch64::veorq_u32;
use core::arch::aarch64::veorq_u64;
use core::arch::aarch64::vextq_u8;
use core::arch::aarch64::vget_low_u8;
use core::arch::aarch64::vget_low_u16;
use core::arch::aarch64::vget_low_u32;
use core::arch::aarch64::vgetq_lane_u32;
use core::arch::aarch64::vld1_u8;
use core::arch::aarch64::vld1q_u8;
use core::arch::aarch64::vld1q_u8_x2;
use core::arch::aarch64::vld1q_u8_x4;
use core::arch::aarch64::vmaxvq_u8;
use core::arch::aarch64::vmovl_high_u8;
use core::arch::aarch64::vmovl_high_u16;
use core::arch::aarch64::vmovl_high_u32;
use core::arch::aarch64::vmovl_u8;
use core::arch::aarch64::vmovl_u16;
use core::arch::aarch64::vmovl_u32;
use core::arch::aarch64::vqsubq_u8;
use core::arch::aarch64::vqtbl1q_u8;
use core::arch::aarch64::vqtbl2q_u8;
use core::arch::aarch64::vqtbl4q_u8;
use core::arch::aarch64::vreinterpretq_s16_u8;
use core::arch::aarch64::vreinterpretq_s16_u16;
use core::arch::aarch64::vreinterpretq_s32_u8;
use core::arch::aarch64::vreinterpretq_s32_u32;
use core::arch::aarch64::vreinterpretq_s64_u64;
use core::arch::aarch64::vreinterpretq_u8_u16;
use core::arch::aarch64::vreinterpretq_u8_u32;
use core::arch::aarch64::vreinterpretq_u16_u8;
use core::arch::aarch64::vreinterpretq_u32_u8;
use core::arch::aarch64::vreinterpretq_u64_u32;
use core::arch::aarch64::vshlq_u16;
use core::arch::aarch64::vshlq_u32;
use core::arch::aarch64::vshlq_u64;
use core::arch::aarch64::vshrq_n_u8;
use core::arch::aarch64::vst1q_u16;
use core::arch::aarch64::vst1q_u32;
use core::arch::aarch64::vst1q_u64;
use core::arch::aarch64::vsubq_s16;
use core::arch::aarch64::vsubq_s32;
use core::arch::aarch64::vsubq_u8;
use core::arch::aarch64::vtstq_u32;
use core::arch::aarch64::vtstq_u64;
use core::arch::aarch64::vuzp1q_u16;
use core::arch::aarch64::vzip1q_u8;
use core::arch::aarch64::vzip1q_u16;
use core::arch::aarch64::vzip1q_u32;
use core::arch::aarch64::vzip2q_u8;
use core::arch::aarch64::vzip2q_u16;
use core::arch::aarch64::vzip2q_u32;

use super::Narrow;
use super::TableShape;
use crate::float::ordered_quant_to_f32;
use crate::float::ordered_quant_to_f64;
use crate::float::ordered_to_f64_tz0;
use crate::pack::DecodeLuts;
use crate::pack::decode::MAX_U32_BITS;
use crate::pack::decode::prefer_singleton_loop;
use crate::pack::decode::unpack_fixed;

/// Maximum remainder width that fits in an unaligned 2-byte (`u16`) load (`16 - 7`).
const MAX_U16_BITS: u8 = 9;

/// Width/LUT lookup strategy for `Pow2` or explicit tables of `<= 64` bins.
const W_POW2: u8 = 0;
const W_16: u8 = 1;
const W_32: u8 = 2;
const W_64: u8 = 3;

/// Byte table holding up to 64 entries in NEON registers.
#[derive(Clone, Copy)]
struct ByteLut64(uint8x16x4_t);

impl ByteLut64 {
    #[inline(always)]
    #[expect(clippy::inline_always, reason = "keep tables in NEON registers")]
    unsafe fn load<const MODE: u8>(bytes: &[u8; 64]) -> Self {
        let p = bytes.as_ptr();
        // SAFETY: `bytes` has 64 readable bytes.
        unsafe {
            match MODE {
                W_16 => {
                    let v = vld1q_u8(p);
                    Self(uint8x16x4_t(v, v, v, v))
                }
                W_32 => {
                    let v = vld1q_u8_x2(p);
                    Self(uint8x16x4_t(v.0, v.1, v.0, v.1))
                }
                _ => Self(vld1q_u8_x4(p)),
            }
        }
    }

    #[inline(always)]
    #[expect(clippy::inline_always, reason = "keep lookup in hot loop")]
    unsafe fn get<const MODE: u8>(self, idx: uint8x16_t) -> uint8x16_t {
        // SAFETY: NEON is enabled by caller.
        unsafe {
            match MODE {
                W_POW2 => vqsubq_u8(idx, vdupq_n_u8(1)),
                W_16 => vqtbl1q_u8(self.0.0, idx),
                W_32 => vqtbl2q_u8(uint8x16x2_t(self.0.0, self.0.1), idx),
                _ => vqtbl4q_u8(self.0, idx),
            }
        }
    }
}

/// Computes the 16 per-row in-window bit positions for four quads while keeping the sub-byte
/// starting offset in NEON (no GPR-to-NEON round-trip).
#[inline(always)]
#[expect(clippy::inline_always, reason = "inline into 16-row inner loop")]
unsafe fn quad_positions(
    eb16: uint8x16_t,
    sub_bit: &mut uint8x16_t,
    bits: &mut [usize; 4],
) -> uint8x16_t {
    // SAFETY: NEON is enabled by caller.
    unsafe {
        let zero = vdupq_n_u8(0);
        let pairs = vaddq_u8(eb16, vextq_u8::<12>(zero, eb16));
        let sums = vaddq_u8(pairs, vextq_u8::<8>(zero, pairs));
        let positions = vaddq_u8(*sub_bit, vextq_u8::<12>(zero, sums));
        let sums32 = vreinterpretq_u32_u8(sums);
        let total_rep = vreinterpretq_u8_u32(vdupq_laneq_u32::<3>(sums32));
        *sub_bit = vandq_u8(vaddq_u8(*sub_bit, total_rep), vdupq_n_u8(7));
        let advance = vgetq_lane_u32::<3>(sums32).to_le_bytes();
        bits[0] += usize::from(advance[0]);
        bits[1] += usize::from(advance[1]);
        bits[2] += usize::from(advance[2]);
        bits[3] += usize::from(advance[3]);
        positions
    }
}

/// Replicates each of the 16 bytes of `v` four times into four `uint8x16_t` vectors.
#[inline(always)]
#[expect(clippy::inline_always, reason = "inline into 16-row inner loop")]
unsafe fn splat_bytes_x4(v: uint8x16_t) -> [uint8x16_t; 4] {
    // SAFETY: NEON is enabled by caller.
    unsafe {
        let lo = vreinterpretq_u16_u8(vzip1q_u8(v, v));
        let hi = vreinterpretq_u16_u8(vzip2q_u8(v, v));
        [
            vreinterpretq_u8_u16(vzip1q_u16(lo, lo)),
            vreinterpretq_u8_u16(vzip2q_u16(lo, lo)),
            vreinterpretq_u8_u16(vzip1q_u16(hi, hi)),
            vreinterpretq_u8_u16(vzip2q_u16(hi, hi)),
        ]
    }
}

/// Extracts 16 remainders of width `<= 25` into four `uint32x4_t` vectors using `vqtbl4q_u8` and
/// `vzip` (no pattern loads or splat `tbl`s).
#[inline(always)]
#[expect(clippy::inline_always, reason = "inline into 16-row inner loop")]
unsafe fn extract_u32x16(
    eb16: uint8x16_t,
    sub_bit: &mut uint8x16_t,
    bits: &mut [usize; 4],
    raw: *const u8,
) -> [uint32x4_t; 4] {
    // SAFETY: Caller guarantees 16 bytes of slack after the last lane and `eb <= 25`.
    unsafe {
        let windows = uint8x16x4_t(
            vld1q_u8(raw.add(bits[0] >> 3)),
            vld1q_u8(raw.add(bits[1] >> 3)),
            vld1q_u8(raw.add(bits[2] >> 3)),
            vld1q_u8(raw.add(bits[3] >> 3)),
        );
        let positions = quad_positions(eb16, sub_bit, bits);
        let lanes = vdupq_n_u32(u32::from_le_bytes([0, 16, 32, 48]));
        let indices = vaddq_u8(vshrq_n_u8::<3>(positions), vreinterpretq_u8_u32(lanes));
        let byte_steps = vreinterpretq_u8_u32(vdupq_n_u32(u32::from_le_bytes([0, 1, 2, 3])));

        let right = vsubq_u8(eb16, vdupq_n_u8(32));
        let left = vsubq_u8(
            vsubq_u8(vdupq_n_u8(32), eb16),
            vandq_u8(positions, vdupq_n_u8(7)),
        );

        let idx4 = splat_bytes_x4(indices);
        // `USHL` on 32-bit lanes reads only the signed low byte of each lane.
        let left4 = splat_bytes_x4(left);
        let right4 = splat_bytes_x4(right);

        let extract = |q: usize| {
            let off = vaddq_u8(idx4[q], byte_steps);
            let words = vreinterpretq_u32_u8(vqtbl4q_u8(windows, off));
            vshlq_u32(
                vshlq_u32(words, vreinterpretq_s32_u8(left4[q])),
                vreinterpretq_s32_u8(right4[q]),
            )
        };
        [extract(0), extract(1), extract(2), extract(3)]
    }
}

/// Extracts 16 remainders of width `<= 9` into two `uint16x8_t` vectors using two 2-register
/// `vqtbl2q_u8` lookups (each lane needs at most 6 bytes of window).
#[inline(always)]
#[expect(clippy::inline_always, reason = "inline into 16-row inner loop")]
unsafe fn extract_u16x16_narrow(
    eb16: uint8x16_t,
    sub_bit: &mut uint8x16_t,
    bits: &mut [usize; 4],
    raw: *const u8,
) -> [uint16x8_t; 2] {
    // SAFETY: Caller guarantees 16 bytes of slack after the last lane and `eb <= 9`.
    unsafe {
        let w01 = vcombine_u8(
            vld1_u8(raw.add(bits[0] >> 3)),
            vld1_u8(raw.add(bits[1] >> 3)),
        );
        let w23 = vcombine_u8(
            vld1_u8(raw.add(bits[2] >> 3)),
            vld1_u8(raw.add(bits[3] >> 3)),
        );
        let windows = uint8x16x2_t(w01, w23);
        let positions = quad_positions(eb16, sub_bit, bits);
        let lanes = vdupq_n_u32(u32::from_le_bytes([0, 8, 16, 24]));
        let indices = vaddq_u8(vshrq_n_u8::<3>(positions), vreinterpretq_u8_u32(lanes));
        let byte_steps = vreinterpretq_u8_u16(vdupq_n_u16(u16::from_le_bytes([0, 1])));

        let right = vsubq_u8(eb16, vdupq_n_u8(16));
        let left = vsubq_u8(
            vsubq_u8(vdupq_n_u8(16), eb16),
            vandq_u8(positions, vdupq_n_u8(7)),
        );

        let off0 = vaddq_u8(vzip1q_u8(indices, indices), byte_steps);
        let off1 = vaddq_u8(vzip2q_u8(indices, indices), byte_steps);
        let l0 = vreinterpretq_s16_u8(vzip1q_u8(left, left));
        let l1 = vreinterpretq_s16_u8(vzip2q_u8(left, left));
        let r0 = vreinterpretq_s16_u8(vzip1q_u8(right, right));
        let r1 = vreinterpretq_s16_u8(vzip2q_u8(right, right));

        [
            vshlq_u16(
                vshlq_u16(vreinterpretq_u16_u8(vqtbl2q_u8(windows, off0)), l0),
                r0,
            ),
            vshlq_u16(
                vshlq_u16(vreinterpretq_u16_u8(vqtbl2q_u8(windows, off1)), l1),
                r1,
            ),
        ]
    }
}

/// Computes `16` `u16` lower bounds from `s16` in NEON registers.
#[inline(always)]
#[expect(clippy::inline_always, reason = "inline into 16-row inner loop")]
unsafe fn lookup_lo_u16<const MODE: u8>(
    s16: uint8x16_t,
    lo_planes: [ByteLut64; 2],
    unit_u16: uint16x8_t,
    bias_s16: int16x8_t,
) -> [uint16x8_t; 2] {
    // SAFETY: NEON is enabled by caller.
    unsafe {
        if MODE == W_POW2 {
            let s0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(s16)));
            let s1 = vreinterpretq_s16_u16(vmovl_high_u8(s16));
            [
                vshlq_u16(unit_u16, vsubq_s16(s0, bias_s16)),
                vshlq_u16(unit_u16, vsubq_s16(s1, bias_s16)),
            ]
        } else {
            let b0 = lo_planes[0].get::<MODE>(s16);
            let b1 = lo_planes[1].get::<MODE>(s16);
            [
                vreinterpretq_u16_u8(vzip1q_u8(b0, b1)),
                vreinterpretq_u16_u8(vzip2q_u8(b0, b1)),
            ]
        }
    }
}

/// Computes `16` `u32` Pow2 lower bounds from `s16` in NEON registers.
#[inline(always)]
#[expect(clippy::inline_always, reason = "inline into 16-row inner loop")]
unsafe fn pow2_lo_u32(
    s16: uint8x16_t,
    unit_u32: uint32x4_t,
    bias_s32: int32x4_t,
) -> [uint32x4_t; 4] {
    // SAFETY: NEON is enabled by caller.
    unsafe {
        let w0 = vmovl_u8(vget_low_u8(s16));
        let w1 = vmovl_high_u8(s16);
        let s0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(w0)));
        let s1 = vreinterpretq_s32_u32(vmovl_high_u16(w0));
        let s2 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(w1)));
        let s3 = vreinterpretq_s32_u32(vmovl_high_u16(w1));
        [
            vshlq_u32(unit_u32, vsubq_s32(s0, bias_s32)),
            vshlq_u32(unit_u32, vsubq_s32(s1, bias_s32)),
            vshlq_u32(unit_u32, vsubq_s32(s2, bias_s32)),
            vshlq_u32(unit_u32, vsubq_s32(s3, bias_s32)),
        ]
    }
}

/// Computes `16` `u32` lower bounds from `s16` in NEON registers.
#[inline(always)]
#[expect(clippy::inline_always, reason = "inline into 16-row inner loop")]
unsafe fn lookup_lo_u32<const MODE: u8>(
    s16: uint8x16_t,
    lo_planes: [ByteLut64; 4],
    unit_u32: uint32x4_t,
    bias_s32: int32x4_t,
) -> [uint32x4_t; 4] {
    // SAFETY: NEON is enabled by caller.
    unsafe {
        if MODE == W_POW2 {
            pow2_lo_u32(s16, unit_u32, bias_s32)
        } else {
            let b0 = lo_planes[0].get::<MODE>(s16);
            let b1 = lo_planes[1].get::<MODE>(s16);
            let b2 = lo_planes[2].get::<MODE>(s16);
            let b3 = lo_planes[3].get::<MODE>(s16);
            let lo01 = vreinterpretq_u16_u8(vzip1q_u8(b0, b1));
            let hi01 = vreinterpretq_u16_u8(vzip2q_u8(b0, b1));
            let lo23 = vreinterpretq_u16_u8(vzip1q_u8(b2, b3));
            let hi23 = vreinterpretq_u16_u8(vzip2q_u8(b2, b3));
            [
                vreinterpretq_u32_u8(vreinterpretq_u8_u16(vzip1q_u16(lo01, lo23))),
                vreinterpretq_u32_u8(vreinterpretq_u8_u16(vzip2q_u16(lo01, lo23))),
                vreinterpretq_u32_u8(vreinterpretq_u8_u16(vzip1q_u16(hi01, hi23))),
                vreinterpretq_u32_u8(vreinterpretq_u8_u16(vzip2q_u16(hi01, hi23))),
            ]
        }
    }
}

/// Computes `16` `u64` lower bounds from `s16` in NEON registers using 8 byte planes (`<= 32` bins).
#[inline(always)]
#[expect(clippy::inline_always, reason = "inline into 16-row inner loop")]
unsafe fn lookup_lo_u64<const MODE: u8>(
    s16: uint8x16_t,
    lo_planes: [ByteLut64; 8],
) -> [uint64x2_t; 8] {
    // SAFETY: NEON is enabled by caller.
    unsafe {
        let low32 = lookup_lo_u32::<MODE>(
            s16,
            [lo_planes[0], lo_planes[1], lo_planes[2], lo_planes[3]],
            vdupq_n_u32(1),
            vdupq_n_s32(1),
        );
        let high32 = lookup_lo_u32::<MODE>(
            s16,
            [lo_planes[4], lo_planes[5], lo_planes[6], lo_planes[7]],
            vdupq_n_u32(1),
            vdupq_n_s32(1),
        );
        [
            vreinterpretq_u64_u32(vzip1q_u32(low32[0], high32[0])),
            vreinterpretq_u64_u32(vzip2q_u32(low32[0], high32[0])),
            vreinterpretq_u64_u32(vzip1q_u32(low32[1], high32[1])),
            vreinterpretq_u64_u32(vzip2q_u32(low32[1], high32[1])),
            vreinterpretq_u64_u32(vzip1q_u32(low32[2], high32[2])),
            vreinterpretq_u64_u32(vzip2q_u32(low32[2], high32[2])),
            vreinterpretq_u64_u32(vzip1q_u32(low32[3], high32[3])),
            vreinterpretq_u64_u32(vzip2q_u32(low32[3], high32[3])),
        ]
    }
}

/// Tries to unpack a `u16`/`i16` block in pure NEON (`max_ebits <= 16` and `Pow2` or `<= 64` bins).
#[target_feature(enable = "neon")]
pub(super) unsafe fn try_unpack_u16_neon<T: Narrow>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: &mut [T],
) -> bool {
    if syms.len() < 16 || max_ebits > 16 {
        return false;
    }
    let shape = TableShape::of(syms, luts);
    if !shape.pow2 && shape.bins > 64 {
        return false;
    }
    // SAFETY: Caller guarantees `T` is `u16` or `i16`.
    let out = unsafe { core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u16>(), dst.len()) };
    let signed = T::SIGN != 0;
    // SAFETY: `shape` verified that every ID in `syms` fits the chosen table mode.
    unsafe {
        if max_ebits == 0 {
            if shape.bins <= 16 {
                unpack_u16_dict::<W_16>(syms, luts, signed, out);
            } else if shape.bins <= 32 {
                unpack_u16_dict::<W_32>(syms, luts, signed, out);
            } else {
                unpack_u16_dict::<W_64>(syms, luts, signed, out);
            }
            return true;
        }
        let narrow9 = max_ebits <= MAX_U16_BITS;
        match (shape.pow2, shape.bins, narrow9, signed) {
            (true, _, true, false) => {
                unpack_u16_loop::<W_POW2, true, false>(syms, lane_byte_offs, raw_bits, luts, out);
            }
            (true, _, true, true) => {
                unpack_u16_loop::<W_POW2, true, true>(syms, lane_byte_offs, raw_bits, luts, out);
            }
            (true, _, false, false) => {
                unpack_u16_loop::<W_POW2, false, false>(syms, lane_byte_offs, raw_bits, luts, out);
            }
            (true, _, false, true) => {
                unpack_u16_loop::<W_POW2, false, true>(syms, lane_byte_offs, raw_bits, luts, out);
            }
            (false, ..=16, true, false) => {
                unpack_u16_loop::<W_16, true, false>(syms, lane_byte_offs, raw_bits, luts, out);
            }
            (false, ..=16, true, true) => {
                unpack_u16_loop::<W_16, true, true>(syms, lane_byte_offs, raw_bits, luts, out);
            }
            (false, ..=16, false, false) => {
                unpack_u16_loop::<W_16, false, false>(syms, lane_byte_offs, raw_bits, luts, out);
            }
            (false, ..=16, false, true) => {
                unpack_u16_loop::<W_16, false, true>(syms, lane_byte_offs, raw_bits, luts, out);
            }
            (false, ..=32, true, false) => {
                unpack_u16_loop::<W_32, true, false>(syms, lane_byte_offs, raw_bits, luts, out);
            }
            (false, ..=32, true, true) => {
                unpack_u16_loop::<W_32, true, true>(syms, lane_byte_offs, raw_bits, luts, out);
            }
            (false, ..=32, false, false) => {
                unpack_u16_loop::<W_32, false, false>(syms, lane_byte_offs, raw_bits, luts, out);
            }
            (false, ..=32, false, true) => {
                unpack_u16_loop::<W_32, false, true>(syms, lane_byte_offs, raw_bits, luts, out);
            }
            (false, _, true, false) => {
                unpack_u16_loop::<W_64, true, false>(syms, lane_byte_offs, raw_bits, luts, out);
            }
            (false, _, true, true) => {
                unpack_u16_loop::<W_64, true, true>(syms, lane_byte_offs, raw_bits, luts, out);
            }
            (false, _, false, false) => {
                unpack_u16_loop::<W_64, false, false>(syms, lane_byte_offs, raw_bits, luts, out);
            }
            (false, _, false, true) => {
                unpack_u16_loop::<W_64, false, true>(syms, lane_byte_offs, raw_bits, luts, out);
            }
        }
    }
    true
}

#[target_feature(enable = "neon")]
unsafe fn unpack_u16_dict<const MODE: u8>(
    syms: &[u8],
    luts: &DecodeLuts,
    signed: bool,
    dst: &mut [u16],
) {
    let sign_u16: u16 = if signed { 1 << 15 } else { 0 };
    let mut b0 = [0u8; 64];
    let mut b1 = [0u8; 64];
    for k in 0..64 {
        let [lo, hi] = ((luts.lo[k] as u16) ^ sign_u16).to_le_bytes();
        b0[k] = lo;
        b1[k] = hi;
    }
    // SAFETY: All IDs fit `MODE` and `dst.len() == syms.len()`.
    unsafe {
        let p0 = ByteLut64::load::<MODE>(&b0);
        let p1 = ByteLut64::load::<MODE>(&b1);
        let (chunks, tail) = syms.as_chunks::<16>();
        let mut out = dst.as_mut_ptr();
        for chunk in chunks {
            let s16 = vld1q_u8(chunk.as_ptr());
            let l0 = p0.get::<MODE>(s16);
            let l1 = p1.get::<MODE>(s16);
            vst1q_u16(out, vreinterpretq_u16_u8(vzip1q_u8(l0, l1)));
            vst1q_u16(out.add(8), vreinterpretq_u16_u8(vzip2q_u8(l0, l1)));
            out = out.add(16);
        }
        for (i, &id) in tail.iter().enumerate() {
            *out.add(i) = (luts.lo[usize::from(id)] as u16) ^ sign_u16;
        }
    }
}

#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn unpack_u16_loop<const MODE: u8, const NARROW9: bool, const SIGNED: bool>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    dst: &mut [u16],
) {
    let sign_u16: u16 = if SIGNED { 1 << 15 } else { 0 };
    let mut eb_arr = [0u8; 64];
    let mut b0 = [0u8; 64];
    let mut b1 = [0u8; 64];
    if MODE != W_POW2 {
        eb_arr.copy_from_slice(&luts.eb[..64]);
        for k in 0..64 {
            let [lo, hi] = ((luts.lo[k] as u16) ^ sign_u16).to_le_bytes();
            b0[k] = lo;
            b1[k] = hi;
        }
    }
    let sign_v = vdupq_n_u16(sign_u16);
    let unit_u16 = vdupq_n_u16(1);
    let bias_s16 = vdupq_n_s16(1);
    // SAFETY: Every ID fits `MODE`, `raw_bits` has 16 bytes slack, and `dst.len() == syms.len()`.
    unsafe {
        let eb_lut = ByteLut64::load::<MODE>(&eb_arr);
        let lo_planes = [ByteLut64::load::<MODE>(&b0), ByteLut64::load::<MODE>(&b1)];
        let sparse = prefer_singleton_loop(syms, &luts.eb);
        let mut bits = lane_byte_offs.map(|o| o * 8);
        let mut sub_bit = vdupq_n_u8(0);
        let raw = raw_bits.as_ptr();
        let (chunks, tail) = syms.as_chunks::<16>();
        let mut out = dst.as_mut_ptr();
        for chunk in chunks {
            let s16 = vld1q_u8(chunk.as_ptr());
            let eb16 = eb_lut.get::<MODE>(s16);
            if sparse && vmaxvq_u8(eb16) == 0 {
                let [mut v0, mut v1] = lookup_lo_u16::<MODE>(s16, lo_planes, unit_u16, bias_s16);
                if MODE == W_POW2 && SIGNED {
                    v0 = veorq_u16(v0, sign_v);
                    v1 = veorq_u16(v1, sign_v);
                }
                vst1q_u16(out, v0);
                vst1q_u16(out.add(8), v1);
                out = out.add(16);
                continue;
            }
            let deltas = if NARROW9 {
                extract_u16x16_narrow(eb16, &mut sub_bit, &mut bits, raw)
            } else {
                let d32 = extract_u32x16(eb16, &mut sub_bit, &mut bits, raw);
                [
                    vuzp1q_u16(
                        vreinterpretq_u16_u8(vreinterpretq_u8_u32(d32[0])),
                        vreinterpretq_u16_u8(vreinterpretq_u8_u32(d32[1])),
                    ),
                    vuzp1q_u16(
                        vreinterpretq_u16_u8(vreinterpretq_u8_u32(d32[2])),
                        vreinterpretq_u16_u8(vreinterpretq_u8_u32(d32[3])),
                    ),
                ]
            };
            let lo = lookup_lo_u16::<MODE>(s16, lo_planes, unit_u16, bias_s16);
            let mut v0 = vaddq_u16(lo[0], deltas[0]);
            let mut v1 = vaddq_u16(lo[1], deltas[1]);
            if MODE == W_POW2 && SIGNED {
                v0 = veorq_u16(v0, sign_v);
                v1 = veorq_u16(v1, sign_v);
            }
            vst1q_u16(out, v0);
            vst1q_u16(out.add(8), v1);
            out = out.add(16);
        }
        let rest = core::slice::from_raw_parts_mut(out, tail.len());
        unpack_fixed::<false, _>(tail, &mut bits, raw_bits, &luts.eb, rest, |i, word| {
            (luts.lo[i].wrapping_add(word & luts.mask[i]) as u16) ^ sign_u16
        });
    }
}

/// Tries to unpack a `u32`/`i32` block in pure NEON (`max_ebits <= 25` and `Pow2` or `<= 64` bins).
#[target_feature(enable = "neon")]
pub(super) unsafe fn try_unpack_u32_neon<T: Narrow>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: &mut [T],
) -> bool {
    if syms.len() < 16 || max_ebits > MAX_U32_BITS {
        return false;
    }
    let shape = TableShape::of(syms, luts);
    if !shape.pow2 && shape.bins > 64 {
        return false;
    }
    // SAFETY: Caller guarantees `T` is `u32` or `i32`.
    let out = unsafe { core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u32>(), dst.len()) };
    let signed = T::SIGN != 0;
    // SAFETY: `shape` verified that every ID in `syms` fits the chosen table mode.
    unsafe {
        if max_ebits == 0 {
            if shape.bins <= 16 {
                unpack_u32_dict::<W_16>(syms, luts, signed, out);
            } else if shape.bins <= 32 {
                unpack_u32_dict::<W_32>(syms, luts, signed, out);
            } else {
                unpack_u32_dict::<W_64>(syms, luts, signed, out);
            }
            return true;
        }
        match (shape.pow2, shape.bins, signed) {
            (true, _, false) => {
                unpack_u32_loop::<W_POW2, false>(syms, lane_byte_offs, raw_bits, luts, out);
            }
            (true, _, true) => {
                unpack_u32_loop::<W_POW2, true>(syms, lane_byte_offs, raw_bits, luts, out);
            }
            (false, ..=16, false) => {
                unpack_u32_loop::<W_16, false>(syms, lane_byte_offs, raw_bits, luts, out);
            }
            (false, ..=16, true) => {
                unpack_u32_loop::<W_16, true>(syms, lane_byte_offs, raw_bits, luts, out);
            }
            (false, ..=32, false) => {
                unpack_u32_loop::<W_32, false>(syms, lane_byte_offs, raw_bits, luts, out);
            }
            (false, ..=32, true) => {
                unpack_u32_loop::<W_32, true>(syms, lane_byte_offs, raw_bits, luts, out);
            }
            (false, _, false) => {
                unpack_u32_loop::<W_64, false>(syms, lane_byte_offs, raw_bits, luts, out);
            }
            (false, _, true) => {
                unpack_u32_loop::<W_64, true>(syms, lane_byte_offs, raw_bits, luts, out);
            }
        }
    }
    true
}

#[target_feature(enable = "neon")]
unsafe fn unpack_u32_dict<const MODE: u8>(
    syms: &[u8],
    luts: &DecodeLuts,
    signed: bool,
    dst: &mut [u32],
) {
    let sign_u32: u32 = if signed { 1 << 31 } else { 0 };
    let mut planes = [[0u8; 64]; 4];
    for k in 0..64 {
        let bytes = ((luts.lo[k] as u32) ^ sign_u32).to_le_bytes();
        for p in 0..4 {
            planes[p][k] = bytes[p];
        }
    }
    // SAFETY: All IDs fit `MODE` and `dst.len() == syms.len()`.
    unsafe {
        let lo_planes = [
            ByteLut64::load::<MODE>(&planes[0]),
            ByteLut64::load::<MODE>(&planes[1]),
            ByteLut64::load::<MODE>(&planes[2]),
            ByteLut64::load::<MODE>(&planes[3]),
        ];
        let unit_u32 = vdupq_n_u32(1);
        let bias_s32 = vdupq_n_s32(1);
        let (chunks, tail) = syms.as_chunks::<16>();
        let mut out = dst.as_mut_ptr();
        for chunk in chunks {
            let s16 = vld1q_u8(chunk.as_ptr());
            let v = lookup_lo_u32::<MODE>(s16, lo_planes, unit_u32, bias_s32);
            vst1q_u32(out, v[0]);
            vst1q_u32(out.add(4), v[1]);
            vst1q_u32(out.add(8), v[2]);
            vst1q_u32(out.add(12), v[3]);
            out = out.add(16);
        }
        for (i, &id) in tail.iter().enumerate() {
            *out.add(i) = (luts.lo[usize::from(id)] as u32) ^ sign_u32;
        }
    }
}

#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn unpack_u32_loop<const MODE: u8, const SIGNED: bool>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    dst: &mut [u32],
) {
    let sign_u32: u32 = if SIGNED { 1 << 31 } else { 0 };
    let mut eb_arr = [0u8; 64];
    let mut planes = [[0u8; 64]; 4];
    if MODE != W_POW2 {
        eb_arr.copy_from_slice(&luts.eb[..64]);
        for k in 0..64 {
            let bytes = ((luts.lo[k] as u32) ^ sign_u32).to_le_bytes();
            for p in 0..4 {
                planes[p][k] = bytes[p];
            }
        }
    }
    let sign_v = vdupq_n_u32(sign_u32);
    let unit_u32 = vdupq_n_u32(1);
    let bias_s32 = vdupq_n_s32(1);
    // SAFETY: Every ID fits `MODE`, `raw_bits` has 16 bytes slack, and `dst.len() == syms.len()`.
    unsafe {
        let eb_lut = ByteLut64::load::<MODE>(&eb_arr);
        let lo_planes = [
            ByteLut64::load::<MODE>(&planes[0]),
            ByteLut64::load::<MODE>(&planes[1]),
            ByteLut64::load::<MODE>(&planes[2]),
            ByteLut64::load::<MODE>(&planes[3]),
        ];
        let sparse = prefer_singleton_loop(syms, &luts.eb);
        let mut bits = lane_byte_offs.map(|o| o * 8);
        let mut sub_bit = vdupq_n_u8(0);
        let raw = raw_bits.as_ptr();
        let (chunks, tail) = syms.as_chunks::<16>();
        let mut out = dst.as_mut_ptr();
        for chunk in chunks {
            let s16 = vld1q_u8(chunk.as_ptr());
            let eb16 = eb_lut.get::<MODE>(s16);
            let vals = if sparse && vmaxvq_u8(eb16) == 0 {
                lookup_lo_u32::<MODE>(s16, lo_planes, unit_u32, bias_s32)
            } else {
                let deltas = extract_u32x16(eb16, &mut sub_bit, &mut bits, raw);
                let lo = lookup_lo_u32::<MODE>(s16, lo_planes, unit_u32, bias_s32);
                [
                    vaddq_u32(lo[0], deltas[0]),
                    vaddq_u32(lo[1], deltas[1]),
                    vaddq_u32(lo[2], deltas[2]),
                    vaddq_u32(lo[3], deltas[3]),
                ]
            };
            for (q, mut v) in vals.into_iter().enumerate() {
                if MODE == W_POW2 && SIGNED {
                    v = veorq_u32(v, sign_v);
                }
                vst1q_u32(out.add(q * 4), v);
            }
            out = out.add(16);
        }
        let rest = core::slice::from_raw_parts_mut(out, tail.len());
        unpack_fixed::<false, _>(tail, &mut bits, raw_bits, &luts.eb, rest, |i, word| {
            (luts.lo[i].wrapping_add(word & luts.mask[i]) as u32) ^ sign_u32
        });
    }
}

/// Tries to unpack a `u64`/`i64` block with `1 <= max_ebits <= 25` in pure NEON (`Pow2` or
/// explicit `<= 32` bins).
#[target_feature(enable = "neon")]
pub(super) unsafe fn try_unpack_u64_neon<const SIGNED: bool>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: &mut [u64],
) -> bool {
    if syms.len() < 16 || !(1..=MAX_U32_BITS).contains(&max_ebits) {
        return false;
    }
    let shape = TableShape::of(syms, luts);
    if shape.pow2 && shape.bins <= usize::from(MAX_U32_BITS) + 2 {
        // SAFETY: Every Pow2 ID `<= 26` yields `lo + delta < 2^26`, fitting in `u32`.
        unsafe {
            unpack_u64_pow2_loop::<SIGNED>(syms, lane_byte_offs, raw_bits, luts, dst);
        }
        return true;
    }
    if shape.bins <= 32 {
        // SAFETY: Every ID in `syms` is `< shape.bins <= 32`.
        unsafe {
            if shape.bins <= 16 {
                unpack_u64_explicit_loop::<W_16, SIGNED>(syms, lane_byte_offs, raw_bits, luts, dst);
            } else {
                unpack_u64_explicit_loop::<W_32, SIGNED>(syms, lane_byte_offs, raw_bits, luts, dst);
            }
        }
        return true;
    }
    false
}

#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn unpack_u64_pow2_loop<const SIGNED: bool>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    dst: &mut [u64],
) {
    let unit_u32 = vdupq_n_u32(1);
    let bias_s32 = vdupq_n_s32(1);
    let ones_u8 = vdupq_n_u8(1);
    let sign_v = vdupq_n_u64(if SIGNED { 1u64 << 63 } else { 0 });
    // SAFETY: Caller guarantees Pow2 IDs `<= 26`, 16 bytes slack, and `dst.len() == syms.len()`.
    unsafe {
        let sparse = prefer_singleton_loop(syms, &luts.eb);
        let mut bits = lane_byte_offs.map(|o| o * 8);
        let mut sub_bit = vdupq_n_u8(0);
        let raw = raw_bits.as_ptr();
        let (chunks, tail) = syms.as_chunks::<16>();
        let mut out = dst.as_mut_ptr();
        for chunk in chunks {
            let s16 = vld1q_u8(chunk.as_ptr());
            let eb16 = vqsubq_u8(s16, ones_u8);
            let vals = if sparse && vmaxvq_u8(eb16) == 0 {
                pow2_lo_u32(s16, unit_u32, bias_s32)
            } else {
                let deltas = extract_u32x16(eb16, &mut sub_bit, &mut bits, raw);
                let lo = pow2_lo_u32(s16, unit_u32, bias_s32);
                [
                    vaddq_u32(lo[0], deltas[0]),
                    vaddq_u32(lo[1], deltas[1]),
                    vaddq_u32(lo[2], deltas[2]),
                    vaddq_u32(lo[3], deltas[3]),
                ]
            };
            for (q, v32) in vals.into_iter().enumerate() {
                let mut lo64 = vmovl_u32(vget_low_u32(v32));
                let mut hi64 = vmovl_high_u32(v32);
                if SIGNED {
                    lo64 = veorq_u64(lo64, sign_v);
                    hi64 = veorq_u64(hi64, sign_v);
                }
                vst1q_u64(out.add(q * 4), lo64);
                vst1q_u64(out.add(q * 4 + 2), hi64);
            }
            out = out.add(16);
        }
        let rest = core::slice::from_raw_parts_mut(out, tail.len());
        let sign = if SIGNED { 1u64 << 63 } else { 0 };
        unpack_fixed::<false, _>(tail, &mut bits, raw_bits, &luts.eb, rest, |i, word| {
            luts.lo[i].wrapping_add(word & luts.mask[i]) ^ sign
        });
    }
}

#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn unpack_u64_explicit_loop<const MODE: u8, const SIGNED: bool>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    dst: &mut [u64],
) {
    let sign_u64: u64 = if SIGNED { 1u64 << 63 } else { 0 };
    let mut eb_arr = [0u8; 64];
    let mut planes = [[0u8; 64]; 8];
    let limit = if MODE == W_16 { 16 } else { 32 };
    eb_arr[..limit].copy_from_slice(&luts.eb[..limit]);
    for k in 0..limit {
        let bytes = (luts.lo[k] ^ sign_u64).to_le_bytes();
        for p in 0..8 {
            planes[p][k] = bytes[p];
        }
    }
    // SAFETY: Every ID fits `MODE`, `raw_bits` has 16 bytes slack, and `dst.len() == syms.len()`.
    unsafe {
        let eb_lut = ByteLut64::load::<MODE>(&eb_arr);
        let lo_planes = [
            ByteLut64::load::<MODE>(&planes[0]),
            ByteLut64::load::<MODE>(&planes[1]),
            ByteLut64::load::<MODE>(&planes[2]),
            ByteLut64::load::<MODE>(&planes[3]),
            ByteLut64::load::<MODE>(&planes[4]),
            ByteLut64::load::<MODE>(&planes[5]),
            ByteLut64::load::<MODE>(&planes[6]),
            ByteLut64::load::<MODE>(&planes[7]),
        ];
        let sparse = prefer_singleton_loop(syms, &luts.eb);
        let mut bits = lane_byte_offs.map(|o| o * 8);
        let mut sub_bit = vdupq_n_u8(0);
        let raw = raw_bits.as_ptr();
        let (chunks, tail) = syms.as_chunks::<16>();
        let mut out = dst.as_mut_ptr();
        for chunk in chunks {
            let s16 = vld1q_u8(chunk.as_ptr());
            let eb16 = eb_lut.get::<MODE>(s16);
            if sparse && vmaxvq_u8(eb16) == 0 {
                let lo = lookup_lo_u64::<MODE>(s16, lo_planes);
                for (q, v) in lo.into_iter().enumerate() {
                    vst1q_u64(out.add(q * 2), v);
                }
            } else {
                let deltas = extract_u32x16(eb16, &mut sub_bit, &mut bits, raw);
                let lo = lookup_lo_u64::<MODE>(s16, lo_planes);
                for q in 0..4 {
                    vst1q_u64(
                        out.add(q * 4),
                        vaddw_u32(lo[q * 2], vget_low_u32(deltas[q])),
                    );
                    vst1q_u64(out.add(q * 4 + 2), vaddw_high_u32(lo[q * 2 + 1], deltas[q]));
                }
            }
            out = out.add(16);
        }
        let rest = core::slice::from_raw_parts_mut(out, tail.len());
        unpack_fixed::<false, _>(tail, &mut bits, raw_bits, &luts.eb, rest, |i, word| {
            luts.lo[i].wrapping_add(word & luts.mask[i]) ^ sign_u64
        });
    }
}

/// Tries to unpack an `f64` block with `1 <= max_ebits <= 25` and `<= 32` bins in pure NEON.
#[target_feature(enable = "neon")]
pub(super) unsafe fn try_unpack_f64_narrow_neon(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    tz: u8,
    dst: &mut [f64],
) -> bool {
    if syms.len() < 16 || !(1..=MAX_U32_BITS).contains(&max_ebits) {
        return false;
    }
    let shape = TableShape::of(syms, luts);
    if shape.bins > 32 {
        return false;
    }
    // SAFETY: `f64` and `u64` have identical layout.
    let out = unsafe { core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u64>(), dst.len()) };
    // SAFETY: Every ID in `syms` is `< shape.bins <= 32`.
    unsafe {
        match (shape.bins <= 16, tz == 0) {
            (true, true) => {
                unpack_f64_loop::<W_16, true>(syms, lane_byte_offs, raw_bits, luts, tz, out);
            }
            (true, false) => {
                unpack_f64_loop::<W_16, false>(syms, lane_byte_offs, raw_bits, luts, tz, out);
            }
            (false, true) => {
                unpack_f64_loop::<W_32, true>(syms, lane_byte_offs, raw_bits, luts, tz, out);
            }
            (false, false) => {
                unpack_f64_loop::<W_32, false>(syms, lane_byte_offs, raw_bits, luts, tz, out);
            }
        }
    }
    true
}

#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn unpack_f64_loop<const MODE: u8, const TZ0: bool>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    tz: u8,
    dst: &mut [u64],
) {
    let mut eb_arr = [0u8; 64];
    let mut planes = [[0u8; 64]; 8];
    let limit = if MODE == W_16 { 16 } else { 32 };
    eb_arr[..limit].copy_from_slice(&luts.eb[..limit]);
    for k in 0..limit {
        let bytes = luts.lo[k].to_le_bytes();
        for p in 0..8 {
            planes[p][k] = bytes[p];
        }
    }
    let wm = u64::MAX >> tz;
    let tb = 1u64 << (63 - tz);
    let wm_v = vdupq_n_u64(wm);
    let tb_v = vdupq_n_u64(tb);
    let shift_v = vdupq_n_s64(i64::from(tz));
    let sign_v = vdupq_n_u64(1u64 << 63);
    let all_ones = vdupq_n_u64(u64::MAX);
    // SAFETY: Every ID fits `MODE`, `raw_bits` has 16 bytes slack, and `dst.len() == syms.len()`.
    unsafe {
        let eb_lut = ByteLut64::load::<MODE>(&eb_arr);
        let lo_planes = [
            ByteLut64::load::<MODE>(&planes[0]),
            ByteLut64::load::<MODE>(&planes[1]),
            ByteLut64::load::<MODE>(&planes[2]),
            ByteLut64::load::<MODE>(&planes[3]),
            ByteLut64::load::<MODE>(&planes[4]),
            ByteLut64::load::<MODE>(&planes[5]),
            ByteLut64::load::<MODE>(&planes[6]),
            ByteLut64::load::<MODE>(&planes[7]),
        ];
        let sparse = prefer_singleton_loop(syms, &luts.eb);
        let mut bits = lane_byte_offs.map(|o| o * 8);
        let mut sub_bit = vdupq_n_u8(0);
        let raw = raw_bits.as_ptr();
        let (chunks, tail) = syms.as_chunks::<16>();
        let mut out = dst.as_mut_ptr();
        for chunk in chunks {
            let s16 = vld1q_u8(chunk.as_ptr());
            let eb16 = eb_lut.get::<MODE>(s16);
            let ordered = if sparse && vmaxvq_u8(eb16) == 0 {
                lookup_lo_u64::<MODE>(s16, lo_planes)
            } else {
                let deltas = extract_u32x16(eb16, &mut sub_bit, &mut bits, raw);
                let lo = lookup_lo_u64::<MODE>(s16, lo_planes);
                [
                    vaddw_u32(lo[0], vget_low_u32(deltas[0])),
                    vaddw_high_u32(lo[1], deltas[0]),
                    vaddw_u32(lo[2], vget_low_u32(deltas[1])),
                    vaddw_high_u32(lo[3], deltas[1]),
                    vaddw_u32(lo[4], vget_low_u32(deltas[2])),
                    vaddw_high_u32(lo[5], deltas[2]),
                    vaddw_u32(lo[6], vget_low_u32(deltas[3])),
                    vaddw_high_u32(lo[7], deltas[3]),
                ]
            };
            for (h, v) in ordered.into_iter().enumerate() {
                let bits_out = if TZ0 {
                    let positive = vcltzq_s64(vreinterpretq_s64_u64(v));
                    let mask = vbslq_u64(positive, sign_v, all_ones);
                    veorq_u64(v, mask)
                } else {
                    let mask = vbslq_u64(vtstq_u64(v, tb_v), tb_v, wm_v);
                    vshlq_u64(veorq_u64(v, mask), shift_v)
                };
                vst1q_u64(out.add(h * 2), bits_out);
            }
            out = out.add(16);
        }
        let rest = core::slice::from_raw_parts_mut(out, tail.len());
        unpack_fixed::<false, _>(tail, &mut bits, raw_bits, &luts.eb, rest, |i, word| {
            let u = luts.lo[i].wrapping_add(word & luts.mask[i]);
            if TZ0 {
                ordered_to_f64_tz0(u).to_bits()
            } else {
                ordered_quant_to_f64(u, tz, wm, tb).to_bits()
            }
        });
    }
}

/// Tries to unpack an `f32` block in pure NEON (`max_ebits <= 25` and `<= 64` bins).
#[target_feature(enable = "neon")]
pub(super) unsafe fn try_unpack_f32_neon(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    tz: u8,
    dst: &mut [f32],
) -> bool {
    if syms.len() < 16 || max_ebits > MAX_U32_BITS {
        return false;
    }
    let shape = TableShape::of(syms, luts);
    if shape.bins > 64 {
        return false;
    }
    // SAFETY: `f32` and `u32` have identical layout.
    let out = unsafe { core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u32>(), dst.len()) };
    // SAFETY: Every ID in `syms` is `< shape.bins <= 64`.
    unsafe {
        if max_ebits == 0 {
            let wm = u32::MAX >> tz;
            let tb = 1u32 << (31 - tz);
            let mut planes = [[0u8; 64]; 4];
            for k in 0..shape.bins {
                let bytes = ordered_quant_to_f32(luts.lo[k], tz, wm, tb)
                    .to_bits()
                    .to_le_bytes();
                for p in 0..4 {
                    planes[p][k] = bytes[p];
                }
            }
            if shape.bins <= 16 {
                unpack_f32_dict::<W_16>(syms, &planes, luts, tz, out);
            } else if shape.bins <= 32 {
                unpack_f32_dict::<W_32>(syms, &planes, luts, tz, out);
            } else {
                unpack_f32_dict::<W_64>(syms, &planes, luts, tz, out);
            }
            return true;
        }
        match (shape.bins, tz == 0) {
            (..=16, true) => {
                unpack_f32_loop::<W_16, true>(syms, lane_byte_offs, raw_bits, luts, tz, out);
            }
            (..=16, false) => {
                unpack_f32_loop::<W_16, false>(syms, lane_byte_offs, raw_bits, luts, tz, out);
            }
            (..=32, true) => {
                unpack_f32_loop::<W_32, true>(syms, lane_byte_offs, raw_bits, luts, tz, out);
            }
            (..=32, false) => {
                unpack_f32_loop::<W_32, false>(syms, lane_byte_offs, raw_bits, luts, tz, out);
            }
            (_, true) => {
                unpack_f32_loop::<W_64, true>(syms, lane_byte_offs, raw_bits, luts, tz, out);
            }
            (_, false) => {
                unpack_f32_loop::<W_64, false>(syms, lane_byte_offs, raw_bits, luts, tz, out);
            }
        }
    }
    true
}

#[target_feature(enable = "neon")]
unsafe fn unpack_f32_dict<const MODE: u8>(
    syms: &[u8],
    planes: &[[u8; 64]; 4],
    luts: &DecodeLuts,
    tz: u8,
    dst: &mut [u32],
) {
    let wm = u32::MAX >> tz;
    let tb = 1u32 << (31 - tz);
    // SAFETY: All IDs fit `MODE` and `dst.len() == syms.len()`.
    unsafe {
        let lo_planes = [
            ByteLut64::load::<MODE>(&planes[0]),
            ByteLut64::load::<MODE>(&planes[1]),
            ByteLut64::load::<MODE>(&planes[2]),
            ByteLut64::load::<MODE>(&planes[3]),
        ];
        let unit_u32 = vdupq_n_u32(1);
        let bias_s32 = vdupq_n_s32(1);
        let (chunks, tail) = syms.as_chunks::<16>();
        let mut out = dst.as_mut_ptr();
        for chunk in chunks {
            let s16 = vld1q_u8(chunk.as_ptr());
            let v = lookup_lo_u32::<MODE>(s16, lo_planes, unit_u32, bias_s32);
            vst1q_u32(out, v[0]);
            vst1q_u32(out.add(4), v[1]);
            vst1q_u32(out.add(8), v[2]);
            vst1q_u32(out.add(12), v[3]);
            out = out.add(16);
        }
        for (i, &id) in tail.iter().enumerate() {
            *out.add(i) = ordered_quant_to_f32(luts.lo[usize::from(id)], tz, wm, tb).to_bits();
        }
    }
}

#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn unpack_f32_loop<const MODE: u8, const TZ0: bool>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    tz: u8,
    dst: &mut [u32],
) {
    let mut eb_arr = [0u8; 64];
    let mut planes = [[0u8; 64]; 4];
    eb_arr.copy_from_slice(&luts.eb[..64]);
    for k in 0..64 {
        let bytes = (luts.lo[k] as u32).to_le_bytes();
        for p in 0..4 {
            planes[p][k] = bytes[p];
        }
    }
    let wm = u32::MAX >> tz;
    let tb = 1u32 << (31 - tz);
    let wm_v = vdupq_n_u32(wm);
    let tb_v = vdupq_n_u32(tb);
    let shift_v = vdupq_n_s32(i32::from(tz));
    let sign_v = vdupq_n_u32(1u32 << 31);
    let all_ones = vdupq_n_u32(u32::MAX);
    let unit_u32 = vdupq_n_u32(1);
    let bias_s32 = vdupq_n_s32(1);
    // SAFETY: Every ID fits `MODE`, `raw_bits` has 16 bytes slack, and `dst.len() == syms.len()`.
    unsafe {
        let eb_lut = ByteLut64::load::<MODE>(&eb_arr);
        let lo_planes = [
            ByteLut64::load::<MODE>(&planes[0]),
            ByteLut64::load::<MODE>(&planes[1]),
            ByteLut64::load::<MODE>(&planes[2]),
            ByteLut64::load::<MODE>(&planes[3]),
        ];
        let sparse = prefer_singleton_loop(syms, &luts.eb);
        let mut bits = lane_byte_offs.map(|o| o * 8);
        let mut sub_bit = vdupq_n_u8(0);
        let raw = raw_bits.as_ptr();
        let (chunks, tail) = syms.as_chunks::<16>();
        let mut out = dst.as_mut_ptr();
        for chunk in chunks {
            let s16 = vld1q_u8(chunk.as_ptr());
            let eb16 = eb_lut.get::<MODE>(s16);
            let ordered = if sparse && vmaxvq_u8(eb16) == 0 {
                lookup_lo_u32::<MODE>(s16, lo_planes, unit_u32, bias_s32)
            } else {
                let deltas = extract_u32x16(eb16, &mut sub_bit, &mut bits, raw);
                let lo = lookup_lo_u32::<MODE>(s16, lo_planes, unit_u32, bias_s32);
                [
                    vaddq_u32(lo[0], deltas[0]),
                    vaddq_u32(lo[1], deltas[1]),
                    vaddq_u32(lo[2], deltas[2]),
                    vaddq_u32(lo[3], deltas[3]),
                ]
            };
            for (q, v) in ordered.into_iter().enumerate() {
                let f32_bits = if TZ0 {
                    let positive = vcltzq_s32(vreinterpretq_s32_u32(v));
                    let mask = vbslq_u32(positive, sign_v, all_ones);
                    veorq_u32(v, mask)
                } else {
                    let mask = vbslq_u32(vtstq_u32(v, tb_v), tb_v, wm_v);
                    vshlq_u32(veorq_u32(v, mask), shift_v)
                };
                vst1q_u32(out.add(q * 4), f32_bits);
            }
            out = out.add(16);
        }
        let rest = core::slice::from_raw_parts_mut(out, tail.len());
        unpack_fixed::<false, _>(tail, &mut bits, raw_bits, &luts.eb, rest, |i, word| {
            ordered_quant_to_f32(luts.lo[i].wrapping_add(word & luts.mask[i]), tz, wm, tb).to_bits()
        });
    }
}
