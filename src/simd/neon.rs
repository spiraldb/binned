// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! `aarch64` NEON-accelerated 4-way interleaved unpackers.
//!
//! Uses NEON `vld1q_u8` + `vqtbl4q_u8` to batch-load 16 symbols and look up all 16 per-bin bit
//! widths (`eb`) in registers with zero `luts.eb` memory loads, computes bit masks in registers via
//! `!(!0u64 << eb)` (zero `luts.mask` loads for `eb <= 57`), pre-XORs `luts.lo` for `i64`
//! (`(lo + r) ^ sign == (lo ^ sign) + r`), offloads `f64` bijection to NEON pipes, and dynamically
//! fast-paths `max_ebits > 57` blocks whenever a 16-element chunk has `vmaxvq_u8(eb16) <= 57`.

#![expect(
    clippy::inline_always,
    reason = "inner-loop NEON unpack helpers must inline into the block loop to avoid spills"
)]

use core::arch::aarch64::int64x2_t;
use core::arch::aarch64::uint8x16_t;
use core::arch::aarch64::uint8x16x4_t;
use core::arch::aarch64::uint64x2_t;
use core::arch::aarch64::vandq_u8;
use core::arch::aarch64::vbslq_u64;
use core::arch::aarch64::vcgtq_u8;
use core::arch::aarch64::vcleq_u8;
use core::arch::aarch64::vcombine_u64;
use core::arch::aarch64::vcreate_u64;
use core::arch::aarch64::vdupq_n_s64;
use core::arch::aarch64::vdupq_n_u8;
use core::arch::aarch64::vdupq_n_u64;
use core::arch::aarch64::veorq_u64;
use core::arch::aarch64::vgetq_lane_u64;
use core::arch::aarch64::vld1q_u8;
use core::arch::aarch64::vld1q_u8_x4;
use core::arch::aarch64::vld1q_u64;
use core::arch::aarch64::vmaxvq_u8;
use core::arch::aarch64::vmaxvq_u32;
use core::arch::aarch64::vorrq_u8;
use core::arch::aarch64::vqtbl4q_u8;
use core::arch::aarch64::vreinterpretq_u32_u8;
use core::arch::aarch64::vreinterpretq_u64_u8;
use core::arch::aarch64::vshlq_u64;
use core::arch::aarch64::vst1q_u64;
use core::arch::aarch64::vsubq_u8;
use core::arch::aarch64::vtstq_u64;

use crate::float::ordered_quant_to_f64;
use crate::float::ordered_to_f64_tz0;
use crate::pack::DecodeLuts;

/// Output store strategy for a decoded quad `(u0, u1, u2, u3)`.
trait QuadStore {
    unsafe fn store_quad(&self, dst: *mut u64, u0: u64, u1: u64, u2: u64, u3: u64);
    fn transform_scalar(&self, u: u64) -> u64;
}

/// Direct `u64` store (also used for `i64` with pre-XORed `lo` table).
struct StoreIdentity;

impl QuadStore for StoreIdentity {
    #[inline(always)]
    unsafe fn store_quad(&self, dst: *mut u64, u0: u64, u1: u64, u2: u64, u3: u64) {
        // SAFETY: Caller guarantees `dst` has >= 4 writable elements.
        unsafe {
            *dst = u0;
            *dst.add(1) = u1;
            *dst.add(2) = u2;
            *dst.add(3) = u3;
        }
    }

    #[inline(always)]
    fn transform_scalar(&self, u: u64) -> u64 {
        u
    }
}

/// Scalar GPR `f64` (`tz == 0`) inverse bijection (avoids GPR->SIMD cross-domain moves).
struct StoreF64Tz0;

impl QuadStore for StoreF64Tz0 {
    #[inline(always)]
    unsafe fn store_quad(&self, dst: *mut u64, u0: u64, u1: u64, u2: u64, u3: u64) {
        // SAFETY: Caller guarantees `dst` has >= 4 writable elements.
        unsafe {
            *dst = ordered_to_f64_tz0(u0).to_bits();
            *dst.add(1) = ordered_to_f64_tz0(u1).to_bits();
            *dst.add(2) = ordered_to_f64_tz0(u2).to_bits();
            *dst.add(3) = ordered_to_f64_tz0(u3).to_bits();
        }
    }

    #[inline(always)]
    fn transform_scalar(&self, u: u64) -> u64 {
        ordered_to_f64_tz0(u).to_bits()
    }
}

/// NEON `f64` (`tz > 0`) inverse bijection.
struct StoreF64Quant {
    wm_v: uint64x2_t,
    tb_v: uint64x2_t,
    shift_v: int64x2_t,
    tz: u8,
    width_mask: u64,
    top_bit: u64,
}

impl QuadStore for StoreF64Quant {
    #[inline(always)]
    unsafe fn store_quad(&self, dst: *mut u64, u0: u64, u1: u64, u2: u64, u3: u64) {
        // SAFETY: Caller guarantees `dst` has >= 4 writable elements and NEON is enabled.
        unsafe {
            let v01 = vcombine_u64(vcreate_u64(u0), vcreate_u64(u1));
            let v23 = vcombine_u64(vcreate_u64(u2), vcreate_u64(u3));
            let m01 = vbslq_u64(vtstq_u64(v01, self.tb_v), self.tb_v, self.wm_v);
            let m23 = vbslq_u64(vtstq_u64(v23, self.tb_v), self.tb_v, self.wm_v);
            vst1q_u64(dst, vshlq_u64(veorq_u64(v01, m01), self.shift_v));
            vst1q_u64(dst.add(2), vshlq_u64(veorq_u64(v23, m23), self.shift_v));
        }
    }

    #[inline(always)]
    fn transform_scalar(&self, u: u64) -> u64 {
        ordered_quant_to_f64(u, self.tz, self.width_mask, self.top_bit).to_bits()
    }
}

/// Returns `true` if no entry in `eb[64..256]` is in `1..=max_ebits`, allowing a single
/// `vqtbl4q_u8` lookup over `eb[0..64]` for all symbols that can legally appear in the block.
#[inline(always)]
unsafe fn eb_tail_is_zero(eb: &[u8; 256], max_ebits: u8) -> bool {
    // SAFETY: `eb` has 256 bytes, so reads at offsets 64..256 are in bounds.
    unsafe {
        let p = eb.as_ptr();
        let max_v = vdupq_n_u8(max_ebits);
        let zero = vdupq_n_u8(0);
        let mut acc = zero;
        let mut off = 64usize;
        while off < 256 {
            let v = vld1q_u8(p.add(off));
            let active = vandq_u8(vcgtq_u8(v, zero), vcleq_u8(v, max_v));
            acc = vorrq_u8(acc, active);
            off += 16;
        }
        vmaxvq_u32(vreinterpretq_u32_u8(acc)) == 0
    }
}

/// Unpacks one quad (4 elements) using 64-bit unaligned reads and in-register mask (`eb <= 57`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn unpack_quad_u64<const SHIFT: u32, S: QuadStore>(
    s_word: u64,
    eb_word: u64,
    raw_ptr: *const u8,
    lo_ptr: *const u64,
    dst_ptr: *mut u64,
    bo0: &mut usize,
    bo1: &mut usize,
    bo2: &mut usize,
    bo3: &mut usize,
    store: &S,
) {
    // SAFETY: Caller guarantees `raw_ptr` has >= 16B slack, `lo_ptr` has 256 entries,
    // `dst_ptr` has >= 4 writable elements, and all `eb <= 57`.
    unsafe {
        let s0 = ((s_word >> SHIFT) & 0xff) as usize;
        let s1 = ((s_word >> (SHIFT + 8)) & 0xff) as usize;
        let s2 = ((s_word >> (SHIFT + 16)) & 0xff) as usize;
        let s3 = ((s_word >> (SHIFT + 24)) & 0xff) as usize;

        let eb0 = ((eb_word >> SHIFT) & 0xff) as usize;
        let eb1 = ((eb_word >> (SHIFT + 8)) & 0xff) as usize;
        let eb2 = ((eb_word >> (SHIFT + 16)) & 0xff) as usize;
        let eb3 = ((eb_word >> (SHIFT + 24)) & 0xff) as usize;

        let b0 = *bo0;
        let b1 = *bo1;
        let b2 = *bo2;
        let b3 = *bo3;
        *bo0 = b0 + eb0;
        *bo1 = b1 + eb1;
        *bo2 = b2 + eb2;
        *bo3 = b3 + eb3;

        let w0 = raw_ptr.add(b0 >> 3).cast::<u64>().read_unaligned();
        let w1 = raw_ptr.add(b1 >> 3).cast::<u64>().read_unaligned();
        let w2 = raw_ptr.add(b2 >> 3).cast::<u64>().read_unaligned();
        let w3 = raw_ptr.add(b3 >> 3).cast::<u64>().read_unaligned();

        let r0 = (w0 >> (b0 & 7)) & !(!0u64 << eb0);
        let r1 = (w1 >> (b1 & 7)) & !(!0u64 << eb1);
        let r2 = (w2 >> (b2 & 7)) & !(!0u64 << eb2);
        let r3 = (w3 >> (b3 & 7)) & !(!0u64 << eb3);

        let u0 = (*lo_ptr.add(s0)).wrapping_add(r0);
        let u1 = (*lo_ptr.add(s1)).wrapping_add(r1);
        let u2 = (*lo_ptr.add(s2)).wrapping_add(r2);
        let u3 = (*lo_ptr.add(s3)).wrapping_add(r3);

        store.store_quad(dst_ptr, u0, u1, u2, u3);
    }
}

/// Unpacks one quad (4 elements) using 128-bit unaligned reads and `luts.mask` (handles `eb <= 64`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn unpack_quad_u128<const SHIFT: u32, S: QuadStore>(
    s_word: u64,
    eb_word: u64,
    raw_ptr: *const u8,
    lo_ptr: *const u64,
    mask_ptr: *const u64,
    dst_ptr: *mut u64,
    bo0: &mut usize,
    bo1: &mut usize,
    bo2: &mut usize,
    bo3: &mut usize,
    store: &S,
) {
    // SAFETY: Caller guarantees `raw_ptr` has >= 16B slack, `lo_ptr`/`mask_ptr` have 256 entries,
    // and `dst_ptr` has >= 4 writable elements.
    unsafe {
        let s0 = ((s_word >> SHIFT) & 0xff) as usize;
        let s1 = ((s_word >> (SHIFT + 8)) & 0xff) as usize;
        let s2 = ((s_word >> (SHIFT + 16)) & 0xff) as usize;
        let s3 = ((s_word >> (SHIFT + 24)) & 0xff) as usize;

        let eb0 = ((eb_word >> SHIFT) & 0xff) as usize;
        let eb1 = ((eb_word >> (SHIFT + 8)) & 0xff) as usize;
        let eb2 = ((eb_word >> (SHIFT + 16)) & 0xff) as usize;
        let eb3 = ((eb_word >> (SHIFT + 24)) & 0xff) as usize;

        let b0 = *bo0;
        let b1 = *bo1;
        let b2 = *bo2;
        let b3 = *bo3;
        *bo0 = b0 + eb0;
        *bo1 = b1 + eb1;
        *bo2 = b2 + eb2;
        *bo3 = b3 + eb3;

        let w0 = raw_ptr.add(b0 >> 3).cast::<u128>().read_unaligned();
        let w1 = raw_ptr.add(b1 >> 3).cast::<u128>().read_unaligned();
        let w2 = raw_ptr.add(b2 >> 3).cast::<u128>().read_unaligned();
        let w3 = raw_ptr.add(b3 >> 3).cast::<u128>().read_unaligned();

        let r0 = ((w0 >> (b0 & 7)) as u64) & *mask_ptr.add(s0);
        let r1 = ((w1 >> (b1 & 7)) as u64) & *mask_ptr.add(s1);
        let r2 = ((w2 >> (b2 & 7)) as u64) & *mask_ptr.add(s2);
        let r3 = ((w3 >> (b3 & 7)) as u64) & *mask_ptr.add(s3);

        let u0 = (*lo_ptr.add(s0)).wrapping_add(r0);
        let u1 = (*lo_ptr.add(s1)).wrapping_add(r1);
        let u2 = (*lo_ptr.add(s2)).wrapping_add(r2);
        let u3 = (*lo_ptr.add(s3)).wrapping_add(r3);

        store.store_quad(dst_ptr, u0, u1, u2, u3);
    }
}

/// Unpacks 16 elements (4 quads) given preloaded `s16` and `eb16`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn unpack_chunk16<const CHECK_WIDE: bool, const ZERO_CHUNKS: bool, S: QuadStore>(
    s16: uint8x16_t,
    eb16: uint8x16_t,
    raw_ptr: *const u8,
    lo_ptr: *const u64,
    mask_ptr: *const u64,
    dst_ptr: *mut u64,
    bo0: &mut usize,
    bo1: &mut usize,
    bo2: &mut usize,
    bo3: &mut usize,
    store: &S,
) {
    // SAFETY: Caller guarantees buffer bounds and slack.
    unsafe {
        let s_lo = vgetq_lane_u64::<0>(vreinterpretq_u64_u8(s16));
        let s_hi = vgetq_lane_u64::<1>(vreinterpretq_u64_u8(s16));
        let eb_lo = vgetq_lane_u64::<0>(vreinterpretq_u64_u8(eb16));
        let eb_hi = vgetq_lane_u64::<1>(vreinterpretq_u64_u8(eb16));

        // No lane consumes bits when all 16 symbols are singleton bins.
        if ZERO_CHUNKS && vmaxvq_u8(eb16) == 0 {
            for (word, base) in [(s_lo, 0usize), (s_hi, 8)] {
                let a = *lo_ptr.add((word & 255) as usize);
                let b = *lo_ptr.add(((word >> 8) & 255) as usize);
                let c = *lo_ptr.add(((word >> 16) & 255) as usize);
                let d = *lo_ptr.add(((word >> 24) & 255) as usize);
                store.store_quad(dst_ptr.add(base), a, b, c, d);
                let a = *lo_ptr.add(((word >> 32) & 255) as usize);
                let b = *lo_ptr.add(((word >> 40) & 255) as usize);
                let c = *lo_ptr.add(((word >> 48) & 255) as usize);
                let d = *lo_ptr.add(((word >> 56) & 255) as usize);
                store.store_quad(dst_ptr.add(base + 4), a, b, c, d);
            }
            return;
        }

        if !CHECK_WIDE || vmaxvq_u8(eb16) <= 57 {
            unpack_quad_u64::<0, _>(
                s_lo, eb_lo, raw_ptr, lo_ptr, dst_ptr, bo0, bo1, bo2, bo3, store,
            );
            unpack_quad_u64::<32, _>(
                s_lo,
                eb_lo,
                raw_ptr,
                lo_ptr,
                dst_ptr.add(4),
                bo0,
                bo1,
                bo2,
                bo3,
                store,
            );
            unpack_quad_u64::<0, _>(
                s_hi,
                eb_hi,
                raw_ptr,
                lo_ptr,
                dst_ptr.add(8),
                bo0,
                bo1,
                bo2,
                bo3,
                store,
            );
            unpack_quad_u64::<32, _>(
                s_hi,
                eb_hi,
                raw_ptr,
                lo_ptr,
                dst_ptr.add(12),
                bo0,
                bo1,
                bo2,
                bo3,
                store,
            );
        } else {
            unpack_quad_u128::<0, _>(
                s_lo, eb_lo, raw_ptr, lo_ptr, mask_ptr, dst_ptr, bo0, bo1, bo2, bo3, store,
            );
            unpack_quad_u128::<32, _>(
                s_lo,
                eb_lo,
                raw_ptr,
                lo_ptr,
                mask_ptr,
                dst_ptr.add(4),
                bo0,
                bo1,
                bo2,
                bo3,
                store,
            );
            unpack_quad_u128::<0, _>(
                s_hi,
                eb_hi,
                raw_ptr,
                lo_ptr,
                mask_ptr,
                dst_ptr.add(8),
                bo0,
                bo1,
                bo2,
                bo3,
                store,
            );
            unpack_quad_u128::<32, _>(
                s_hi,
                eb_hi,
                raw_ptr,
                lo_ptr,
                mask_ptr,
                dst_ptr.add(12),
                bo0,
                bo1,
                bo2,
                bo3,
                store,
            );
        }
    }
}

/// Core 4-way NEON-accelerated block unpacker parameterized by `CHECK_WIDE` (`max_ebits > 57`)
/// and `QuadStore`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn unpack_block_integer<const CHECK_WIDE: bool, S: QuadStore>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    lo_ptr: *const u64,
    luts: &DecodeLuts,
    max_ebits: u8,
    dst_ptr: *mut u64,
    store: &S,
) {
    // Probe a few aligned chunks before choosing the loop. Dense blocks retain the
    // original loop without an extra branch per chunk. This is only a performance
    // hint: the sparse loop still checks every chunk before skipping remainder reads.
    let sparse = syms.len() >= 128 && {
        let last = syms.len() - 16;
        [0, (last / 3) & !15, (2 * last / 3) & !15, last & !15]
            .iter()
            .filter(|&&at| {
                syms[at..at + 16]
                    .iter()
                    .all(|&s| luts.eb[usize::from(s)] == 0)
            })
            .count()
            >= 2
    };
    // SAFETY: Both variants use the same caller-provided buffers and lookup tables.
    unsafe {
        if sparse {
            unpack_integer_loop::<CHECK_WIDE, true, _>(
                syms,
                lane_byte_offs,
                raw_bits,
                lo_ptr,
                luts,
                max_ebits,
                dst_ptr,
                store,
            );
        } else {
            unpack_integer_loop::<CHECK_WIDE, false, _>(
                syms,
                lane_byte_offs,
                raw_bits,
                lo_ptr,
                luts,
                max_ebits,
                dst_ptr,
                store,
            );
        }
    }
}

// Keep the two integer loops separate to preserve dense-loop code generation.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn unpack_integer_loop<const CHECK_WIDE: bool, const ZERO_CHUNKS: bool, S: QuadStore>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    lo_ptr: *const u64,
    luts: &DecodeLuts,
    max_ebits: u8,
    dst_ptr: *mut u64,
    store: &S,
) {
    // SAFETY: The caller upholds the same unpack preconditions.
    unsafe {
        unpack_block_core::<CHECK_WIDE, ZERO_CHUNKS, _>(
            syms,
            lane_byte_offs,
            raw_bits,
            lo_ptr,
            luts,
            max_ebits,
            dst_ptr,
            store,
        );
    }
}

/// Block loop specialized for wide remainders and runs of singleton bins.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn unpack_block_core<const CHECK_WIDE: bool, const ZERO_CHUNKS: bool, S: QuadStore>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    lo_ptr: *const u64,
    luts: &DecodeLuts,
    max_ebits: u8,
    dst_ptr: *mut u64,
    store: &S,
) {
    let blen = syms.len();
    let syms_ptr = syms.as_ptr();
    let raw_ptr = raw_bits.as_ptr();
    let mask_ptr = luts.mask.as_ptr();
    let (mut bo0, mut bo1, mut bo2, mut bo3) = (
        lane_byte_offs[0] * 8,
        lane_byte_offs[1] * 8,
        lane_byte_offs[2] * 8,
        lane_byte_offs[3] * 8,
    );

    let chunks16 = blen / 16;
    let mut base = 0usize;

    // SAFETY: Caller guarantees `dst_ptr` has `blen` elements and `raw_bits` has >= 16B slack.
    unsafe {
        if chunks16 > 0 {
            if eb_tail_is_zero(&luts.eb, max_ebits) {
                let eb_tbl: uint8x16x4_t = vld1q_u8_x4(luts.eb.as_ptr());
                for _ in 0..chunks16 {
                    let s16 = vld1q_u8(syms_ptr.add(base));
                    let eb16 = vqtbl4q_u8(eb_tbl, s16);
                    unpack_chunk16::<CHECK_WIDE, ZERO_CHUNKS, _>(
                        s16,
                        eb16,
                        raw_ptr,
                        lo_ptr,
                        mask_ptr,
                        dst_ptr.add(base),
                        &mut bo0,
                        &mut bo1,
                        &mut bo2,
                        &mut bo3,
                        store,
                    );
                    base += 16;
                }
            } else {
                let eb_ptr = luts.eb.as_ptr();
                let t0 = vld1q_u8_x4(eb_ptr);
                let t1 = vld1q_u8_x4(eb_ptr.add(64));
                let t2 = vld1q_u8_x4(eb_ptr.add(128));
                let t3 = vld1q_u8_x4(eb_ptr.add(192));
                let c64 = vdupq_n_u8(64);
                let c128 = vdupq_n_u8(128);
                let c192 = vdupq_n_u8(192);
                for _ in 0..chunks16 {
                    let s16 = vld1q_u8(syms_ptr.add(base));
                    let eb16 = vorrq_u8(
                        vorrq_u8(vqtbl4q_u8(t0, s16), vqtbl4q_u8(t1, vsubq_u8(s16, c64))),
                        vorrq_u8(
                            vqtbl4q_u8(t2, vsubq_u8(s16, c128)),
                            vqtbl4q_u8(t3, vsubq_u8(s16, c192)),
                        ),
                    );
                    unpack_chunk16::<CHECK_WIDE, ZERO_CHUNKS, _>(
                        s16,
                        eb16,
                        raw_ptr,
                        lo_ptr,
                        mask_ptr,
                        dst_ptr.add(base),
                        &mut bo0,
                        &mut bo1,
                        &mut bo2,
                        &mut bo3,
                        store,
                    );
                    base += 16;
                }
            }
        }

        // Remaining full quads (0..3).
        let quad_end = blen & !3;
        while base < quad_end {
            let s0 = usize::from(*syms_ptr.add(base));
            let s1 = usize::from(*syms_ptr.add(base + 1));
            let s2 = usize::from(*syms_ptr.add(base + 2));
            let s3 = usize::from(*syms_ptr.add(base + 3));
            if CHECK_WIDE {
                let w0 = raw_ptr.add(bo0 >> 3).cast::<u128>().read_unaligned();
                let w1 = raw_ptr.add(bo1 >> 3).cast::<u128>().read_unaligned();
                let w2 = raw_ptr.add(bo2 >> 3).cast::<u128>().read_unaligned();
                let w3 = raw_ptr.add(bo3 >> 3).cast::<u128>().read_unaligned();
                let u0 =
                    (*lo_ptr.add(s0)).wrapping_add(((w0 >> (bo0 & 7)) as u64) & *mask_ptr.add(s0));
                let u1 =
                    (*lo_ptr.add(s1)).wrapping_add(((w1 >> (bo1 & 7)) as u64) & *mask_ptr.add(s1));
                let u2 =
                    (*lo_ptr.add(s2)).wrapping_add(((w2 >> (bo2 & 7)) as u64) & *mask_ptr.add(s2));
                let u3 =
                    (*lo_ptr.add(s3)).wrapping_add(((w3 >> (bo3 & 7)) as u64) & *mask_ptr.add(s3));
                bo0 += usize::from(*luts.eb.get_unchecked(s0));
                bo1 += usize::from(*luts.eb.get_unchecked(s1));
                bo2 += usize::from(*luts.eb.get_unchecked(s2));
                bo3 += usize::from(*luts.eb.get_unchecked(s3));
                store.store_quad(dst_ptr.add(base), u0, u1, u2, u3);
            } else {
                let w0 = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                let w1 = raw_ptr.add(bo1 >> 3).cast::<u64>().read_unaligned();
                let w2 = raw_ptr.add(bo2 >> 3).cast::<u64>().read_unaligned();
                let w3 = raw_ptr.add(bo3 >> 3).cast::<u64>().read_unaligned();
                let eb0 = usize::from(*luts.eb.get_unchecked(s0));
                let eb1 = usize::from(*luts.eb.get_unchecked(s1));
                let eb2 = usize::from(*luts.eb.get_unchecked(s2));
                let eb3 = usize::from(*luts.eb.get_unchecked(s3));
                let u0 = (*lo_ptr.add(s0)).wrapping_add((w0 >> (bo0 & 7)) & !(!0u64 << eb0));
                let u1 = (*lo_ptr.add(s1)).wrapping_add((w1 >> (bo1 & 7)) & !(!0u64 << eb1));
                let u2 = (*lo_ptr.add(s2)).wrapping_add((w2 >> (bo2 & 7)) & !(!0u64 << eb2));
                let u3 = (*lo_ptr.add(s3)).wrapping_add((w3 >> (bo3 & 7)) & !(!0u64 << eb3));
                bo0 += eb0;
                bo1 += eb1;
                bo2 += eb2;
                bo3 += eb3;
                store.store_quad(dst_ptr.add(base), u0, u1, u2, u3);
            }
            base += 4;
        }

        // Trailing 0..3 elements on lane 0.
        for i in quad_end..blen {
            let s = usize::from(*syms_ptr.add(i));
            let u = if CHECK_WIDE {
                let w = raw_ptr.add(bo0 >> 3).cast::<u128>().read_unaligned();
                let r = ((w >> (bo0 & 7)) as u64) & *mask_ptr.add(s);
                bo0 += usize::from(*luts.eb.get_unchecked(s));
                (*lo_ptr.add(s)).wrapping_add(r)
            } else {
                let w = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                let eb = usize::from(*luts.eb.get_unchecked(s));
                let r = (w >> (bo0 & 7)) & !(!0u64 << eb);
                bo0 += eb;
                (*lo_ptr.add(s)).wrapping_add(r)
            };
            *dst_ptr.add(i) = store.transform_scalar(u);
        }
    }
}

/// Fast `max_ebits == 0` unpacker (8-way unrolled, batch-loaded `syms`, NEON store).
#[inline(always)]
unsafe fn unpack_zero_ebits<S: QuadStore>(
    syms: &[u8],
    lo_ptr: *const u64,
    dst_ptr: *mut u64,
    store: &S,
) {
    let blen = syms.len();
    let syms_ptr = syms.as_ptr();
    let chunks8 = blen / 8;
    let mut base = 0usize;

    // SAFETY: Caller guarantees `dst_ptr` has `blen` writable elements.
    unsafe {
        for _ in 0..chunks8 {
            let sw = syms_ptr.add(base).cast::<u64>().read_unaligned();
            let u0 = *lo_ptr.add((sw & 0xff) as usize);
            let u1 = *lo_ptr.add(((sw >> 8) & 0xff) as usize);
            let u2 = *lo_ptr.add(((sw >> 16) & 0xff) as usize);
            let u3 = *lo_ptr.add(((sw >> 24) & 0xff) as usize);
            let u4 = *lo_ptr.add(((sw >> 32) & 0xff) as usize);
            let u5 = *lo_ptr.add(((sw >> 40) & 0xff) as usize);
            let u6 = *lo_ptr.add(((sw >> 48) & 0xff) as usize);
            let u7 = *lo_ptr.add(((sw >> 56) & 0xff) as usize);
            store.store_quad(dst_ptr.add(base), u0, u1, u2, u3);
            store.store_quad(dst_ptr.add(base + 4), u4, u5, u6, u7);
            base += 8;
        }
        for i in base..blen {
            let u = *lo_ptr.add(usize::from(*syms_ptr.add(i)));
            *dst_ptr.add(i) = store.transform_scalar(u);
        }
    }
}

/// NEON-accelerated 4-way unpack into `u64` for all `max_ebits` (`0..=64`).
#[target_feature(enable = "neon")]
pub(crate) unsafe fn unpack_block_4way_u64_neon(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: &mut [u64],
) {
    let store = StoreIdentity;
    // SAFETY: Caller upholds `unpack_block_4way_u64` preconditions.
    unsafe {
        if max_ebits == 0 {
            unpack_zero_ebits(syms, luts.lo.as_ptr(), dst.as_mut_ptr(), &store);
        } else if max_ebits <= 57 {
            unpack_block_integer::<false, _>(
                syms,
                lane_byte_offs,
                raw_bits,
                luts.lo.as_ptr(),
                luts,
                max_ebits,
                dst.as_mut_ptr(),
                &store,
            );
        } else {
            unpack_block_integer::<true, _>(
                syms,
                lane_byte_offs,
                raw_bits,
                luts.lo.as_ptr(),
                luts,
                max_ebits,
                dst.as_mut_ptr(),
                &store,
            );
        }
    }
}

/// NEON-accelerated 4-way unpack directly into `i64` (unbiasing `^ (1 << 63)`) for all `max_ebits`.
///
/// Exploits the modular identity `(lo + r) ^ (1 << 63) == (lo ^ (1 << 63)) + r` (since flipping
/// bit 63 is addition by `2^63` mod `2^64`) to pre-XOR `luts.lo` once per block in NEON and
/// eliminate all per-element XORs from the hot loop.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn unpack_block_4way_i64_neon(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: &mut [i64],
) {
    let mut lo_xored = [0u64; 256];
    // SAFETY: `luts.lo` and `lo_xored` both have 256 `u64` elements.
    unsafe {
        let sign = vdupq_n_u64(1u64 << 63);
        let src = luts.lo.as_ptr();
        let out = lo_xored.as_mut_ptr();
        let mut i = 0usize;
        while i < 256 {
            let v0 = veorq_u64(vld1q_u64(src.add(i)), sign);
            let v1 = veorq_u64(vld1q_u64(src.add(i + 2)), sign);
            let v2 = veorq_u64(vld1q_u64(src.add(i + 4)), sign);
            let v3 = veorq_u64(vld1q_u64(src.add(i + 6)), sign);
            vst1q_u64(out.add(i), v0);
            vst1q_u64(out.add(i + 2), v1);
            vst1q_u64(out.add(i + 4), v2);
            vst1q_u64(out.add(i + 6), v3);
            i += 8;
        }
    }

    let dst_ptr = dst.as_mut_ptr().cast::<u64>();
    let store = StoreIdentity;
    // SAFETY: Caller upholds `unpack_block_4way_i64` preconditions; `i64` and `u64` have identical layout.
    unsafe {
        if max_ebits == 0 {
            unpack_zero_ebits(syms, lo_xored.as_ptr(), dst_ptr, &store);
        } else if max_ebits <= 57 {
            unpack_block_integer::<false, _>(
                syms,
                lane_byte_offs,
                raw_bits,
                lo_xored.as_ptr(),
                luts,
                max_ebits,
                dst_ptr,
                &store,
            );
        } else {
            unpack_block_integer::<true, _>(
                syms,
                lane_byte_offs,
                raw_bits,
                lo_xored.as_ptr(),
                luts,
                max_ebits,
                dst_ptr,
                &store,
            );
        }
    }
}

/// NEON-accelerated 4-way unpack directly into `f64` for all `max_ebits` and `tz`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn unpack_block_4way_f64_neon(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    tz: u8,
    dst: &mut [f64],
) {
    let dst_ptr = dst.as_mut_ptr().cast::<u64>();
    // SAFETY: Caller upholds `unpack_block_4way_f64` preconditions; `f64` and `u64` have identical layout.
    unsafe {
        if tz == 0 {
            let store = StoreF64Tz0;
            if max_ebits == 0 {
                unpack_zero_ebits(syms, luts.lo.as_ptr(), dst_ptr, &store);
            } else if max_ebits <= 57 {
                unpack_block_core::<false, false, _>(
                    syms,
                    lane_byte_offs,
                    raw_bits,
                    luts.lo.as_ptr(),
                    luts,
                    max_ebits,
                    dst_ptr,
                    &store,
                );
            } else {
                unpack_block_core::<true, false, _>(
                    syms,
                    lane_byte_offs,
                    raw_bits,
                    luts.lo.as_ptr(),
                    luts,
                    max_ebits,
                    dst_ptr,
                    &store,
                );
            }
        } else {
            let width_mask = u64::MAX >> tz;
            let top_bit = 1u64 << (63 - tz);
            let store = StoreF64Quant {
                wm_v: vdupq_n_u64(width_mask),
                tb_v: vdupq_n_u64(top_bit),
                shift_v: vdupq_n_s64(i64::from(tz)),
                tz,
                width_mask,
                top_bit,
            };
            if max_ebits == 0 {
                unpack_zero_ebits(syms, luts.lo.as_ptr(), dst_ptr, &store);
            } else if max_ebits <= 57 {
                unpack_block_core::<false, false, _>(
                    syms,
                    lane_byte_offs,
                    raw_bits,
                    luts.lo.as_ptr(),
                    luts,
                    max_ebits,
                    dst_ptr,
                    &store,
                );
            } else {
                unpack_block_core::<true, false, _>(
                    syms,
                    lane_byte_offs,
                    raw_bits,
                    luts.lo.as_ptr(),
                    luts,
                    max_ebits,
                    dst_ptr,
                    &store,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::*;
    use crate::pack::pack_4way_from_ordered;
    use crate::pack::read_lane_offsets;

    #[test]
    fn singleton_chunks_preserve_lanes_and_output_transforms() {
        for tz in [0, 7, 32, 63] {
            for bits in [1, 8, 28, 57, 58, 63, 64] {
                if bits > 64 - tz {
                    continue;
                }
                for len in [0, 15, 127, 128, 129, 8192, 8203] {
                    for pattern in 0..6 {
                        let singleton = u64::MAX >> tz;
                        let mask = u64::MAX >> (64 - bits);
                        let values: Vec<_> = (0..len)
                            .map(|i| {
                                // The last two patterns deliberately make the four probes
                                // unrepresentative of the rest of an 8192-value block.
                                let probe = [0, 170, 340, 511].contains(&(i / 16));
                                let zero = match pattern {
                                    0 => true,
                                    1 => i % 64 < 48,
                                    2 => i < len / 2,
                                    3 => i % 16 != 15,
                                    4 => probe,
                                    _ => !probe,
                                };
                                if zero {
                                    singleton
                                } else {
                                    ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) & mask)
                                        .min(singleton - 1)
                                }
                            })
                            .collect();
                        for high_ids in [false, true] {
                            check_singleton_chunks(&values, bits, tz, high_ids);
                        }
                    }
                }
            }
        }
    }

    fn check_singleton_chunks(values: &[u64], bits: u8, tz: u8, high_ids: bool) {
        const CANARY: u64 = 0x1234_5678_9abc_def0;
        let len = values.len();
        let singleton = u64::MAX >> tz;
        let (mut syms, offsets, raw) =
            pack_4way_from_ordered(values, &[0, singleton], &[bits, 0], len.max(1));
        let offs = if len == 0 {
            [0; 4]
        } else {
            read_lane_offsets(&offsets, 0)
        };
        let mut luts = DecodeLuts::from_slices(&[0, singleton], &[bits, 0]);
        if high_ids {
            // Exercise the four-table lookup as well as its low-symbol shortcut.
            luts.eb[200] = bits;
            luts.mask[200] = luts.mask[0];
            luts.eb[0] = 0;
            luts.lo[17] = singleton;
            for s in &mut syms {
                *s = if *s == 0 { 200 } else { 17 };
            }
        }
        let mut out = vec![CANARY; len + 2];
        let mut signed = vec![CANARY as i64; len + 2];
        let mut floats = vec![f64::from_bits(CANARY); len + 2];
        // SAFETY: The packer supplies valid symbols, lane offsets, and padded raw
        // storage; each destination has exactly the symbol count. NEON is baseline
        // on the aarch64 targets that compile this module.
        unsafe {
            unpack_block_4way_u64_neon(&syms, offs, &raw, &luts, bits, &mut out[1..=len]);
            unpack_block_4way_i64_neon(&syms, offs, &raw, &luts, bits, &mut signed[1..=len]);
            unpack_block_4way_f64_neon(&syms, offs, &raw, &luts, bits, tz, &mut floats[1..=len]);
        }
        assert_eq!(&out[1..=len], values);
        for (i, &value) in values.iter().enumerate() {
            assert_eq!(signed[i + 1], (value ^ (1 << 63)) as i64);
            let expected = ordered_quant_to_f64(value, tz, singleton, 1 << (63 - tz));
            assert_eq!(floats[i + 1].to_bits(), expected.to_bits());
        }
        for i in [0, len + 1] {
            assert_eq!(out[i], CANARY);
            assert_eq!(signed[i] as u64, CANARY);
            assert_eq!(floats[i].to_bits(), CANARY);
        }
    }
}
