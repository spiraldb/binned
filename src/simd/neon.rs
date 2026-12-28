// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! `aarch64` NEON-accelerated 4-way interleaved unpackers.
//!
//! NEON table lookups expand 16 symbol widths at a time. Narrow fields
//! use a second set of lookups to gather four quads of packed remainders.
//! Larger fields use unaligned words. Mixed-width blocks check each
//! chunk for fields wider than 57 bits. Blocks with frequent wide fields
//! use 128-bit reads throughout. For equal widths the four lane cursors
//! coincide. Small zero-width dictionaries fit in four vector registers.

use core::arch::aarch64::int64x2_t;
use core::arch::aarch64::uint8x16_t;
use core::arch::aarch64::uint8x16x4_t;
use core::arch::aarch64::uint64x2_t;
use core::arch::aarch64::vaddq_u8;
use core::arch::aarch64::vaddq_u64;
use core::arch::aarch64::vaddw_high_u32;
use core::arch::aarch64::vaddw_u32;
use core::arch::aarch64::vandq_u8;
use core::arch::aarch64::vandq_u64;
use core::arch::aarch64::vbslq_u64;
use core::arch::aarch64::vcgtq_u8;
use core::arch::aarch64::vcleq_u8;
use core::arch::aarch64::vcltzq_s64;
use core::arch::aarch64::vcombine_u64;
use core::arch::aarch64::vcreate_u64;
use core::arch::aarch64::vdupq_n_s64;
use core::arch::aarch64::vdupq_n_u8;
use core::arch::aarch64::vdupq_n_u32;
use core::arch::aarch64::vdupq_n_u64;
use core::arch::aarch64::veorq_u64;
use core::arch::aarch64::vextq_u8;
use core::arch::aarch64::vget_low_u32;
use core::arch::aarch64::vgetq_lane_u32;
use core::arch::aarch64::vgetq_lane_u64;
use core::arch::aarch64::vld1q_u8;
use core::arch::aarch64::vld1q_u8_x2;
use core::arch::aarch64::vld1q_u8_x4;
use core::arch::aarch64::vld1q_u64;
use core::arch::aarch64::vmaxvq_u8;
use core::arch::aarch64::vmaxvq_u32;
use core::arch::aarch64::vorrq_u8;
use core::arch::aarch64::vqtbl1q_u8;
use core::arch::aarch64::vqtbl2q_u8;
use core::arch::aarch64::vqtbl4q_u8;
use core::arch::aarch64::vreinterpretq_s32_u8;
use core::arch::aarch64::vreinterpretq_s64_u64;
use core::arch::aarch64::vreinterpretq_u8_u32;
use core::arch::aarch64::vreinterpretq_u32_u8;
use core::arch::aarch64::vreinterpretq_u64_u8;
use core::arch::aarch64::vshlq_u32;
use core::arch::aarch64::vshlq_u64;
use core::arch::aarch64::vshrq_n_u8;
use core::arch::aarch64::vst1q_u64;
use core::arch::aarch64::vsubq_u8;
use core::arch::aarch64::vtstq_u64;

use super::Narrow;
use crate::float::ordered_quant_to_f64;
use crate::float::ordered_to_f64_tz0;
use crate::pack::DecodeLuts;
use crate::pack::decode::MAX_SINGLE_WORD_BITS;
use crate::pack::decode::MAX_U32_BITS;
use crate::pack::decode::ids_below;
use crate::pack::decode::prefer_singleton_loop;
use crate::pack::decode::prefer_wide_loop;
use crate::pack::decode::uniform_width;
use crate::pack::decode::unpack_fixed;

/// Output store strategy for a decoded quad `(u0, u1, u2, u3)`.
trait QuadStore {
    const FLOAT: bool = true;
    const GATHER: bool = true;

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "inline into the block loop to avoid spills"
    )]
    unsafe fn transform_pair(&self, ordered: uint64x2_t) -> uint64x2_t {
        ordered
    }

    /// The output row type. Only stores with `FLOAT` or `GATHER` set write
    /// vectors, and those output `u64` bit patterns.
    type Out;

    unsafe fn store_quad(&self, dst: *mut Self::Out, u0: u64, u1: u64, u2: u64, u3: u64);
    fn transform_scalar(&self, u: u64) -> Self::Out;

    /// The output bits of `u`, for the stores that output `u64` words.
    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "inline into the block loop to avoid spills"
    )]
    fn transform_bits(&self, u: u64) -> u64 {
        u
    }
}

/// The output as `u64` words, for the vector stores that only `FLOAT` and
/// `GATHER` stores reach. Those output `u64` bit patterns.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "inline into the block loop to avoid spills"
)]
fn as_words<S: QuadStore>(dst: *mut S::Out) -> *mut u64 {
    debug_assert!((S::FLOAT || S::GATHER) && size_of::<S::Out>() == 8);
    dst.cast()
}

/// Direct `u64` store (also used for `i64` with pre-XORed `lo` table).
struct StoreIdentity;

impl QuadStore for StoreIdentity {
    type Out = u64;

    const FLOAT: bool = false;
    // Integer blocks measured 10-17% slower through the gather than through the
    // mixed-width loop on Graviton.
    const GATHER: bool = false;
    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "inline into the block loop to avoid spills"
    )]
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
    #[expect(
        clippy::inline_always,
        reason = "inline into the block loop to avoid spills"
    )]
    fn transform_scalar(&self, u: u64) -> u64 {
        u
    }
}

/// Truncation to a narrow output, whose sign the caller flipped in the bounds.
struct StoreNarrow<T>(core::marker::PhantomData<T>);

impl<T: Narrow> QuadStore for StoreNarrow<T> {
    type Out = T;
    const FLOAT: bool = false;
    const GATHER: bool = false;

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "inline into the block loop to avoid spills"
    )]
    unsafe fn store_quad(&self, dst: *mut T, u0: u64, u1: u64, u2: u64, u3: u64) {
        // SAFETY: Caller guarantees `dst` has >= 4 writable elements.
        unsafe {
            *dst = T::truncate(u0);
            *dst.add(1) = T::truncate(u1);
            *dst.add(2) = T::truncate(u2);
            *dst.add(3) = T::truncate(u3);
        }
    }

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "inline into the block loop to avoid spills"
    )]
    fn transform_scalar(&self, u: u64) -> T {
        T::truncate(u)
    }
}

/// Inverse ordering for unshifted floats.
struct StoreF64Tz0;

impl QuadStore for StoreF64Tz0 {
    type Out = u64;

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "inline into the block loop to avoid spills"
    )]
    unsafe fn transform_pair(&self, ordered: uint64x2_t) -> uint64x2_t {
        // SAFETY: NEON is enabled. Ordered positives have their sign
        // bit flipped. Ordered negatives have all their bits flipped.
        unsafe {
            let positive = vcltzq_s64(vreinterpretq_s64_u64(ordered));
            let mask = vbslq_u64(positive, vdupq_n_u64(1 << 63), vdupq_n_u64(u64::MAX));
            veorq_u64(ordered, mask)
        }
    }

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "inline into the block loop to avoid spills"
    )]
    unsafe fn store_quad(&self, dst: *mut u64, u0: u64, u1: u64, u2: u64, u3: u64) {
        // SAFETY: Caller guarantees `dst` has >= 4 writable elements.
        unsafe {
            *dst = self.transform_bits(u0);
            *dst.add(1) = self.transform_bits(u1);
            *dst.add(2) = self.transform_bits(u2);
            *dst.add(3) = self.transform_bits(u3);
        }
    }

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "inline into the block loop to avoid spills"
    )]
    fn transform_scalar(&self, u: u64) -> u64 {
        self.transform_bits(u)
    }

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "inline into the block loop to avoid spills"
    )]
    fn transform_bits(&self, u: u64) -> u64 {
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
    type Out = u64;

    // The extra mask and shift leave too few free vector registers for the gather.
    const GATHER: bool = false;

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "inline into the block loop to avoid spills"
    )]
    unsafe fn transform_pair(&self, ordered: uint64x2_t) -> uint64x2_t {
        // SAFETY: NEON is enabled.
        unsafe {
            let mask = vbslq_u64(vtstq_u64(ordered, self.tb_v), self.tb_v, self.wm_v);
            vshlq_u64(veorq_u64(ordered, mask), self.shift_v)
        }
    }

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "inline into the block loop to avoid spills"
    )]
    unsafe fn store_quad(&self, dst: *mut u64, u0: u64, u1: u64, u2: u64, u3: u64) {
        // SAFETY: Caller guarantees `dst` has >= 4 writable elements and NEON is enabled.
        unsafe {
            let v01 = vcombine_u64(vcreate_u64(u0), vcreate_u64(u1));
            let v23 = vcombine_u64(vcreate_u64(u2), vcreate_u64(u3));
            vst1q_u64(dst, self.transform_pair(v01));
            vst1q_u64(dst.add(2), self.transform_pair(v23));
        }
    }

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "inline into the block loop to avoid spills"
    )]
    fn transform_scalar(&self, u: u64) -> u64 {
        self.transform_bits(u)
    }

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "inline into the block loop to avoid spills"
    )]
    fn transform_bits(&self, u: u64) -> u64 {
        ordered_quant_to_f64(u, self.tz, self.width_mask, self.top_bit).to_bits()
    }
}

/// Returns `true` if no entry in `eb[64..256]` is in `1..=max_ebits`, allowing a single
/// `vqtbl4q_u8` lookup over `eb[0..64]` for all symbols that can legally appear in the block.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "inline into the block loop to avoid spills"
)]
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
#[expect(
    clippy::inline_always,
    reason = "inline into the block loop to avoid spills"
)]
unsafe fn unpack_quad_u64<const SHIFT: u32, S: QuadStore>(
    s_word: u64,
    eb_word: u64,
    raw_ptr: *const u8,
    lo_ptr: *const u64,
    dst_ptr: *mut S::Out,
    bits: &mut [usize; 4],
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

        let [b0, b1, b2, b3] = *bits;
        *bits = [b0 + eb0, b1 + eb1, b2 + eb2, b3 + eb3];

        let w0 = raw_ptr.add(b0 >> 3).cast::<u64>().read_unaligned();
        let w1 = raw_ptr.add(b1 >> 3).cast::<u64>().read_unaligned();
        let w2 = raw_ptr.add(b2 >> 3).cast::<u64>().read_unaligned();
        let w3 = raw_ptr.add(b3 >> 3).cast::<u64>().read_unaligned();

        let r0 = (w0 >> (b0 & 7)) & !(!0u64 << eb0);
        let r1 = (w1 >> (b1 & 7)) & !(!0u64 << eb1);
        let r2 = (w2 >> (b2 & 7)) & !(!0u64 << eb2);
        let r3 = (w3 >> (b3 & 7)) & !(!0u64 << eb3);

        // Integers gain nothing from the vector add below, and the singleton
        // branch already consumes vector registers, so they stay on scalar
        // registers.
        if !S::FLOAT {
            let u0 = (*lo_ptr.add(s0)).wrapping_add(r0);
            let u1 = (*lo_ptr.add(s1)).wrapping_add(r1);
            let u2 = (*lo_ptr.add(s2)).wrapping_add(r2);
            let u3 = (*lo_ptr.add(s3)).wrapping_add(r3);
            store.store_quad(dst_ptr, u0, u1, u2, u3);
            return;
        }
        // Do the final addition and output conversion on the vector units,
        // independent of the shifts and masks in the integer registers.
        let lo = [s0, s1, s2, s3].map(|id| *lo_ptr.add(id));
        let delta = [r0, r1, r2, r3];
        for i in [0, 2] {
            let base = vcombine_u64(vcreate_u64(lo[i]), vcreate_u64(lo[i + 1]));
            let extra = vcombine_u64(vcreate_u64(delta[i]), vcreate_u64(delta[i + 1]));
            let ordered = vaddq_u64(base, extra);
            vst1q_u64(as_words::<S>(dst_ptr).add(i), store.transform_pair(ordered));
        }
    }
}

/// Unpacks one quad (4 elements) using 128-bit unaligned reads and `luts.mask` (handles `eb <= 64`).
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "inline into the block loop to avoid spills"
)]
unsafe fn unpack_quad_u128<const SHIFT: u32, S: QuadStore>(
    s_word: u64,
    raw_ptr: *const u8,
    lo_ptr: *const u64,
    luts: &DecodeLuts,
    dst_ptr: *mut S::Out,
    bits: &mut [usize; 4],
    store: &S,
) {
    // SAFETY: Caller guarantees `raw_ptr` has >= 16B slack, `lo_ptr` has 256 entries,
    // and `dst_ptr` has >= 4 writable elements.
    unsafe {
        let s0 = ((s_word >> SHIFT) & 0xff) as usize;
        let s1 = ((s_word >> (SHIFT + 8)) & 0xff) as usize;
        let s2 = ((s_word >> (SHIFT + 16)) & 0xff) as usize;
        let s3 = ((s_word >> (SHIFT + 24)) & 0xff) as usize;

        // Look widths up here so the compiler can keep the common
        // single-word path's extracted widths out of the wide branch.
        let [eb0, eb1, eb2, eb3] = [s0, s1, s2, s3].map(|id| usize::from(luts.eb[id]));

        let [b0, b1, b2, b3] = *bits;
        *bits = [b0 + eb0, b1 + eb1, b2 + eb2, b3 + eb3];

        let w0 = raw_ptr.add(b0 >> 3).cast::<u128>().read_unaligned();
        let w1 = raw_ptr.add(b1 >> 3).cast::<u128>().read_unaligned();
        let w2 = raw_ptr.add(b2 >> 3).cast::<u128>().read_unaligned();
        let w3 = raw_ptr.add(b3 >> 3).cast::<u128>().read_unaligned();

        let r0 = ((w0 >> (b0 & 7)) as u64) & luts.mask[s0];
        let r1 = ((w1 >> (b1 & 7)) as u64) & luts.mask[s1];
        let r2 = ((w2 >> (b2 & 7)) as u64) & luts.mask[s2];
        let r3 = ((w3 >> (b3 & 7)) as u64) & luts.mask[s3];

        let u0 = (*lo_ptr.add(s0)).wrapping_add(r0);
        let u1 = (*lo_ptr.add(s1)).wrapping_add(r1);
        let u2 = (*lo_ptr.add(s2)).wrapping_add(r2);
        let u3 = (*lo_ptr.add(s3)).wrapping_add(r3);

        store.store_quad(dst_ptr, u0, u1, u2, u3);
    }
}

/// Decode four quads at once. The four 16-byte windows form one 64-byte
/// lookup table. Each TBL picks four unaligned little-endian u32s from it.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "inline into the block loop to avoid spills"
)]
unsafe fn unpack_u32x16<S: QuadStore>(
    store: &S,
    symbols: [u64; 2],
    widths: uint8x16_t,
    bits: &mut [usize; 4],
    raw: *const u8,
    lo: *const u64,
    dst: *mut S::Out,
) {
    // SAFETY: Each cursor is within its lane or just past its last field.
    // Even an empty lane has 16 readable bytes at that position. The caller
    // supplies all 256 lower bounds, 16 output slots, and widths <= 25.
    unsafe {
        let windows = uint8x16x4_t(
            vld1q_u8(raw.add(bits[0] >> 3)),
            vld1q_u8(raw.add(bits[1] >> 3)),
            vld1q_u8(raw.add(bits[2] >> 3)),
            vld1q_u8(raw.add(bits[3] >> 3)),
        );

        // Prefix sums with stride four, independently for each lane. Each
        // total fits in one byte (4 * 25). Include the old sub-byte cursor
        // in the start positions, but not in the distance to advance.
        let zero = vdupq_n_u8(0);
        let pairs = vaddq_u8(widths, vextq_u8::<12>(zero, widths));
        let sums = vaddq_u8(pairs, vextq_u8::<8>(zero, pairs));
        let starts = u32::from_le_bytes(bits.map(|b| (b & 7) as u8));
        let positions = vaddq_u8(
            vreinterpretq_u8_u32(vdupq_n_u32(starts)),
            vextq_u8::<12>(zero, sums),
        );
        let advance = vgetq_lane_u32::<3>(vreinterpretq_u32_u8(sums)).to_le_bytes();
        for lane in 0..4 {
            bits[lane] += usize::from(advance[lane]);
        }

        // The fourth field starts at most 7 + 3 * 25 = 82 bits in,
        // so even the last u32 stays within its own 16-byte window.
        let lanes = vdupq_n_u32(u32::from_le_bytes([0, 16, 32, 48]));
        let indices = vaddq_u8(vshrq_n_u8::<3>(positions), vreinterpretq_u8_u32(lanes));
        let byte_offsets = vdupq_n_u32(u32::from_le_bytes([0, 1, 2, 3]));

        // USHL uses the signed low byte of each count. Shift unwanted high
        // bits out, then shift back logically. A width of zero shifts the
        // whole word out. The left count is nonnegative since 25 + 7 <= 32.
        let right = vsubq_u8(widths, vdupq_n_u8(32));
        let left = vsubq_u8(vsubq_u8(zero, right), vandq_u8(positions, vdupq_n_u8(7)));
        for q in 0..4 {
            // Replicate each byte of this quad four times.
            let pattern: [u8; 16] = core::array::from_fn(|i| (4 * q + i / 4) as u8);
            let repeat = vld1q_u8(pattern.as_ptr());
            let offsets = vaddq_u8(
                vqtbl1q_u8(indices, repeat),
                vreinterpretq_u8_u32(byte_offsets),
            );
            let words = vreinterpretq_u32_u8(vqtbl4q_u8(windows, offsets));
            let l = vreinterpretq_s32_u8(vqtbl1q_u8(left, repeat));
            let r = vreinterpretq_s32_u8(vqtbl1q_u8(right, repeat));
            let deltas = vshlq_u32(vshlq_u32(words, l), r);

            let ids = symbols[q / 2] >> (32 * (q % 2));
            let lower = |lane: usize| vcreate_u64(*lo.add(usize::from((ids >> (8 * lane)) as u8)));
            let first = vcombine_u64(lower(0), lower(1));
            let last = vcombine_u64(lower(2), lower(3));
            vst1q_u64(
                as_words::<S>(dst).add(q * 4),
                store.transform_pair(vaddw_u32(first, vget_low_u32(deltas))),
            );
            vst1q_u64(
                as_words::<S>(dst).add(q * 4 + 2),
                store.transform_pair(vaddw_high_u32(last, deltas)),
            );
        }
    }
}

/// Unpacks 16 elements (4 quads) given preloaded `s16` and `eb16`.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "inline into the block loop to avoid spills"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "bundling the block state could spill it"
)]
unsafe fn unpack_chunk16<
    const CHECK_WIDE: bool,
    const ZERO_CHUNKS: bool,
    const NARROW: bool,
    S: QuadStore,
>(
    s16: uint8x16_t,
    eb16: uint8x16_t,
    raw_ptr: *const u8,
    lo_ptr: *const u64,
    luts: &DecodeLuts,
    dst_ptr: *mut S::Out,
    bits: &mut [usize; 4],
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
            store_singletons(s_lo, lo_ptr, dst_ptr, store);
            store_singletons(s_hi, lo_ptr, dst_ptr.add(8), store);
            return;
        }

        if NARROW {
            unpack_u32x16(store, [s_lo, s_hi], eb16, bits, raw_ptr, lo_ptr, dst_ptr);
            return;
        }

        if !CHECK_WIDE || vmaxvq_u8(eb16) <= MAX_SINGLE_WORD_BITS {
            unpack_quad_u64::<0, _>(s_lo, eb_lo, raw_ptr, lo_ptr, dst_ptr, bits, store);
            unpack_quad_u64::<32, _>(s_lo, eb_lo, raw_ptr, lo_ptr, dst_ptr.add(4), bits, store);
            unpack_quad_u64::<0, _>(s_hi, eb_hi, raw_ptr, lo_ptr, dst_ptr.add(8), bits, store);
            unpack_quad_u64::<32, _>(s_hi, eb_hi, raw_ptr, lo_ptr, dst_ptr.add(12), bits, store);
        } else {
            unpack_quad_u128::<0, _>(s_lo, raw_ptr, lo_ptr, luts, dst_ptr, bits, store);
            unpack_quad_u128::<32, _>(s_lo, raw_ptr, lo_ptr, luts, dst_ptr.add(4), bits, store);
            unpack_quad_u128::<0, _>(s_hi, raw_ptr, lo_ptr, luts, dst_ptr.add(8), bits, store);
            unpack_quad_u128::<32, _>(s_hi, raw_ptr, lo_ptr, luts, dst_ptr.add(12), bits, store);
        }
    }
}

#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "inline into the block loop to avoid spills"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "bundling the block state could spill it"
)]
unsafe fn unpack_integer<S: QuadStore>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    lo: &[u64; 256],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: *mut S::Out,
    store: &S,
) {
    // SAFETY: Both variants use the caller's buffers and a full lookup table.
    unsafe {
        if max_ebits != 0 && prefer_singleton_loop(syms, &luts.eb) {
            unpack_block::<true, _>(
                syms,
                lane_byte_offs,
                raw_bits,
                lo,
                luts,
                max_ebits,
                dst,
                store,
            );
        } else {
            unpack_block::<false, _>(
                syms,
                lane_byte_offs,
                raw_bits,
                lo,
                luts,
                max_ebits,
                dst,
                store,
            );
        }
    }
}

#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "inline into the block loop to avoid spills"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "bundling the block state could spill it"
)]
unsafe fn unpack_block<const ZERO_CHUNKS: bool, S: QuadStore>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    lo: &[u64; 256],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: *mut S::Out,
    store: &S,
) {
    // SAFETY: The caller guarantees valid lanes, padding and one output per symbol.
    unsafe {
        if max_ebits == 0 {
            // Integer dictionaries measured slower through the permutation than the
            // singleton loop on Graviton.
            if S::FLOAT && cfg!(target_endian = "little") && ids_below(syms, 8) {
                expand_eight_bins(syms, lo, as_words::<S>(dst), store);
            } else if S::FLOAT && syms.len() >= 1024 {
                expand_transformed(syms, lo, as_words::<S>(dst), store);
            } else {
                unpack_zero_ebits(syms, lo.as_ptr(), dst, store);
            }
        } else if S::FLOAT && uniform_width(syms, &luts.eb, max_ebits, true) {
            unpack_uniform(syms, lane_byte_offs, raw_bits, lo, max_ebits, dst, store);
        } else if S::GATHER
            && cfg!(target_endian = "little")
            && max_ebits <= MAX_U32_BITS
            && syms.len() >= 16
        {
            unpack_block_core::<false, ZERO_CHUNKS, true, _>(
                syms,
                lane_byte_offs,
                raw_bits,
                lo.as_ptr(),
                luts,
                max_ebits,
                dst,
                store,
            );
        } else if max_ebits <= MAX_SINGLE_WORD_BITS {
            unpack_block_core::<false, ZERO_CHUNKS, false, _>(
                syms,
                lane_byte_offs,
                raw_bits,
                lo.as_ptr(),
                luts,
                max_ebits,
                dst,
                store,
            );
        } else if !ZERO_CHUNKS && prefer_wide_loop(syms, &luts.eb) {
            unpack_wide(syms, lane_byte_offs, raw_bits, lo, luts, dst, store);
        } else {
            unpack_block_core::<true, ZERO_CHUNKS, false, _>(
                syms,
                lane_byte_offs,
                raw_bits,
                lo.as_ptr(),
                luts,
                max_ebits,
                dst,
                store,
            );
        }
    }
}

// Once wide fields dominate, a direct loop can skip both the width
// tables and the per-chunk maximum checks. Keep this separate from the
// mixed-width loop to avoid spills on the common single-word path.
#[inline(never)]
unsafe fn unpack_wide<S: QuadStore>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    lo: &[u64; 256],
    luts: &DecodeLuts,
    dst: *mut S::Out,
    store: &S,
) {
    let mut bits = lane_byte_offs.map(|off| off * 8);
    let raw = raw_bits.as_ptr();
    let (groups, tail) = syms.as_chunks::<8>();
    // SAFETY: The caller supplies one slot per ID, padded lanes and a full LUT.
    unsafe {
        let mut out = dst;
        for ids in groups {
            let sw = u64::from_le_bytes(*ids);
            unpack_quad_u128::<0, _>(sw, raw, lo.as_ptr(), luts, out, &mut bits, store);
            unpack_quad_u128::<32, _>(sw, raw, lo.as_ptr(), luts, out.add(4), &mut bits, store);
            out = out.add(8);
        }
        let rest = core::slice::from_raw_parts_mut(out, tail.len());
        unpack_fixed::<true, _>(tail, &mut bits, raw_bits, &luts.eb, rest, |i, word| {
            store.transform_scalar(lo[i].wrapping_add(word & luts.mask[i]))
        });
    }
}

// Keep the different widths in separate loops so their lookup tables and
// shift constants do not compete for registers.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "bundling the block state could spill it"
)]
unsafe fn unpack_block_core<
    const CHECK_WIDE: bool,
    const ZERO_CHUNKS: bool,
    const NARROW: bool,
    S: QuadStore,
>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    lo_ptr: *const u64,
    luts: &DecodeLuts,
    max_ebits: u8,
    dst_ptr: *mut S::Out,
    store: &S,
) {
    let blen = syms.len();
    let syms_ptr = syms.as_ptr();
    let raw_ptr = raw_bits.as_ptr();
    let mut bits = lane_byte_offs.map(|off| off * 8);
    let chunks16 = blen / 16;
    let mut base = 0usize;

    // SAFETY: Caller guarantees `dst_ptr` has `blen` elements and `raw_bits` has >= 16B slack.
    unsafe {
        if chunks16 > 0 {
            let mut unpack = |base, s16, eb16| {
                unpack_chunk16::<CHECK_WIDE, ZERO_CHUNKS, NARROW, _>(
                    s16,
                    eb16,
                    raw_ptr,
                    lo_ptr,
                    luts,
                    dst_ptr.add(base),
                    &mut bits,
                    store,
                );
            };
            // When all nonzero widths are in the first 32 entries,
            // TBL2 leaves more registers for the narrow gather. Higher IDs
            // select zero, which is their actual width.
            if NARROW && syms.len() >= 256 && luts.eb[32..].iter().copied().max() == Some(0) {
                let eb_tbl = vld1q_u8_x2(luts.eb.as_ptr());
                for _ in 0..chunks16 {
                    let s16 = vld1q_u8(syms_ptr.add(base));
                    let eb16 = vqtbl2q_u8(eb_tbl, s16);
                    unpack(base, s16, eb16);
                    base += 16;
                }
            } else if eb_tail_is_zero(&luts.eb, max_ebits)
                // A column can have rare high IDs that do not occur in this
                // block. Check the first eight IDs before scanning a long block.
                || (NARROW && ids_below(syms, 64))
            {
                let eb_tbl: uint8x16x4_t = vld1q_u8_x4(luts.eb.as_ptr());
                for _ in 0..chunks16 {
                    let s16 = vld1q_u8(syms_ptr.add(base));
                    let eb16 = vqtbl4q_u8(eb_tbl, s16);
                    unpack(base, s16, eb16);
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
                    unpack(base, s16, eb16);
                    base += 16;
                }
            }
        }

        // Finish the remaining 0..15 symbols from the same lane cursors.
        let tail = &syms[base..];
        let out = core::slice::from_raw_parts_mut(dst_ptr.add(base), tail.len());
        unpack_fixed::<CHECK_WIDE, _>(tail, &mut bits, raw_bits, &luts.eb, out, |i, word| {
            store.transform_scalar((*lo_ptr.add(i)).wrapping_add(word & luts.mask[i]))
        });
    }
}

/// Expand eight zero-width symbols without touching the lane cursors.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "inline into the block loop to avoid spills"
)]
unsafe fn store_singletons<S: QuadStore>(
    symbols: u64,
    lo: *const u64,
    dst: *mut S::Out,
    store: &S,
) {
    // SAFETY: Each byte indexes a 256-entry table and the caller provides eight slots.
    unsafe {
        let [v0, v1, v2, v3, v4, v5, v6, v7] =
            symbols.to_le_bytes().map(|s| *lo.add(usize::from(s)));
        store.store_quad(dst, v0, v1, v2, v3);
        store.store_quad(dst.add(4), v4, v5, v6, v7);
    }
}

// Each quad uses the same shift in all four lanes. Float output can
// share that shift across two words and fuse the inverse transform.
// Scalar loads and shifts work better for untransformed integers, so
// only float stores get here.
#[inline(never)]
unsafe fn unpack_uniform<S: QuadStore>(
    syms: &[u8],
    offsets: [usize; 4],
    raw: &[u8],
    lo: &[u64; 256],
    eb: u8,
    dst: *mut S::Out,
    store: &S,
) {
    let width = usize::from(eb);
    let mask = (1u64 << width) - 1;
    let (quads, tail) = syms.as_chunks::<4>();
    let mut bit = 0;
    // SAFETY: All fields have width eb in 1..=57 and each lane has
    // 16 readable padding bytes. The tail is packed entirely in lane 0.
    // The caller provides one writable output per ID.
    unsafe {
        let lanes = offsets.map(|off| raw.as_ptr().add(off));
        for (q, ids) in quads.iter().enumerate() {
            let p = dst.add(4 * q);
            let read = |lane: usize| {
                u64::from_le(lanes[lane].add(bit >> 3).cast::<u64>().read_unaligned())
            };
            let base = |i: usize| lo[usize::from(ids[i])];
            let shift = vdupq_n_s64(-((bit & 7) as i64));
            for i in [0, 2] {
                let lower = vcombine_u64(vcreate_u64(base(i)), vcreate_u64(base(i + 1)));
                let words = vcombine_u64(vcreate_u64(read(i)), vcreate_u64(read(i + 1)));
                let extra = vandq_u64(vshlq_u64(words, shift), vdupq_n_u64(mask));
                vst1q_u64(
                    as_words::<S>(p).add(i),
                    store.transform_pair(vaddq_u64(lower, extra)),
                );
            }
            bit += width;
        }
        let out = dst.add(quads.len() * 4);
        for (i, &id) in tail.iter().enumerate() {
            let word = u64::from_le(lanes[0].add(bit >> 3).cast::<u64>().read_unaligned());
            let u = lo[usize::from(id)].wrapping_add((word >> (bit & 7)) & mask);
            *out.add(i) = store.transform_scalar(u);
            bit += width;
        }
    }
}

#[inline(never)]
unsafe fn expand_eight_bins<S: QuadStore>(syms: &[u8], lo: &[u64; 256], dst: *mut u64, store: &S) {
    use core::arch::aarch64::{
        uint16x8x4_t, vdupq_n_u16, vld4q_u16, vreinterpretq_u8_u16, vreinterpretq_u16_u8,
        vshlq_n_u8, vst4q_u16, vzip1q_u8, vzip2q_u8,
    };
    // SAFETY: All IDs are below eight. Each 16-ID chunk has 16
    // writable words. The deinterleaving load reads exactly eight u64s.
    unsafe {
        let data: [u64; 8] = core::array::from_fn(|i| store.transform_bits(lo[i]));
        let (chunks, tail) = syms.as_chunks::<16>();
        let mut p = dst;

        // Split the dictionary into four registers, one per 16-bit
        // part. TBL1 selects eight parts and ST4 reassembles the words.
        let a = vld4q_u16(data.as_ptr().cast());
        for c in chunks {
            let ids = vshlq_n_u8::<1>(vld1q_u8(c.as_ptr()));
            for h in 0..2 {
                // Expand each ID to byte indices [2*id, 2*id+1].
                let ix = vaddq_u8(
                    if h == 0 {
                        vzip1q_u8(ids, ids)
                    } else {
                        vzip2q_u8(ids, ids)
                    },
                    vreinterpretq_u8_u16(vdupq_n_u16(u16::from_le_bytes([0, 1]))),
                );
                let part = |x| vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(x), ix));
                vst4q_u16(
                    p.add(h * 8).cast(),
                    uint16x8x4_t(part(a.0), part(a.1), part(a.2), part(a.3)),
                );
            }

            p = p.add(16);
        }
        for (i, &s) in tail.iter().enumerate() {
            *p.add(i) = data[usize::from(s)];
        }
    }
}

#[inline(never)]
unsafe fn expand_transformed<S: QuadStore>(syms: &[u8], lo: &[u64; 256], dst: *mut u64, store: &S) {
    let table: [u64; 256] = core::array::from_fn(|i| store.transform_bits(lo[i]));
    // SAFETY: The transformed table retains all 256 entries and the
    // caller supplies one slot per symbol. No remainder reads are needed.
    unsafe { unpack_zero_ebits(syms, table.as_ptr(), dst, &StoreIdentity) }
}

/// Fast `max_ebits == 0` unpacker (8-way unrolled, batch-loaded `syms`).
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "inline into the block loop to avoid spills"
)]
unsafe fn unpack_zero_ebits<S: QuadStore>(
    syms: &[u8],
    lo_ptr: *const u64,
    dst_ptr: *mut S::Out,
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
            store_singletons(u64::from_le(sw), lo_ptr, dst_ptr.add(base), store);
            base += 8;
        }
        if blen - base >= 4 {
            // Cover the last four to seven IDs with two quads. Overlapping
            // slots get the same value because these bins have no remainder.
            let expand = |at| {
                let ids = syms_ptr.add(at).cast::<[u8; 4]>().read();
                let [a, b, c, d] = ids.map(|id| *lo_ptr.add(usize::from(id)));
                store.store_quad(dst_ptr.add(at), a, b, c, d);
            };
            expand(base);
            if blen - base != 4 {
                expand(blen - 4);
            }
            return;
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
    #[cfg(target_endian = "little")]
    // SAFETY: The caller supplies one slot per symbol and valid padded lanes.
    if unsafe {
        super::neon_narrow::try_unpack_u64_neon::<false>(
            syms,
            lane_byte_offs,
            raw_bits,
            luts,
            max_ebits,
            dst,
        )
    } {
        return;
    }
    // SAFETY: The caller supplies one slot per symbol and valid padded lanes.
    unsafe {
        unpack_integer(
            syms,
            lane_byte_offs,
            raw_bits,
            &luts.lo,
            luts,
            max_ebits,
            dst.as_mut_ptr(),
            &StoreIdentity,
        );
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
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `i64` and `u64` have identical layouts.
        let words =
            unsafe { core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u64>(), dst.len()) };
        // SAFETY: The caller supplies one slot per symbol and valid padded lanes.
        if unsafe {
            super::neon_narrow::try_unpack_u64_neon::<true>(
                syms,
                lane_byte_offs,
                raw_bits,
                luts,
                max_ebits,
                words,
            )
        } {
            return;
        }
    }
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
    // SAFETY: The same lane bounds apply and i64 and u64 have identical layouts.
    unsafe {
        unpack_integer(
            syms,
            lane_byte_offs,
            raw_bits,
            &lo_xored,
            luts,
            max_ebits,
            dst_ptr,
            &StoreIdentity,
        );
    }
}

/// NEON-accelerated 4-way unpack directly into a narrow output for all `max_ebits`. Signed
/// outputs flip a copy of the bounds, as [`unpack_block_4way_i64_neon`] does.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn unpack_block_4way_narrow_neon<T: Narrow>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: &mut [T],
) {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: The caller supplies one slot per symbol and valid padded lanes.
        let handled = unsafe {
            match size_of::<T>() {
                2 => super::neon_narrow::try_unpack_u16_neon(
                    syms,
                    lane_byte_offs,
                    raw_bits,
                    luts,
                    max_ebits,
                    dst,
                ),
                4 => super::neon_narrow::try_unpack_u32_neon(
                    syms,
                    lane_byte_offs,
                    raw_bits,
                    luts,
                    max_ebits,
                    dst,
                ),
                _ => false,
            }
        };
        if handled {
            return;
        }
    }
    let flipped;
    let lo = if T::SIGN == 0 {
        &luts.lo
    } else {
        flipped = luts.lo.map(|lower| lower ^ T::SIGN);
        &flipped
    };
    let store = StoreNarrow::<T>(core::marker::PhantomData);
    // SAFETY: The caller supplies one slot per symbol and valid padded lanes.
    unsafe {
        unpack_integer(
            syms,
            lane_byte_offs,
            raw_bits,
            lo,
            luts,
            max_ebits,
            dst.as_mut_ptr(),
            &store,
        );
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
    #[cfg(target_endian = "little")]
    // SAFETY: The caller supplies one slot per symbol and valid padded lanes.
    if unsafe {
        super::neon_narrow::try_unpack_f64_narrow_neon(
            syms,
            lane_byte_offs,
            raw_bits,
            luts,
            max_ebits,
            tz,
            dst,
        )
    } {
        return;
    }
    let dst_ptr = dst.as_mut_ptr().cast::<u64>();
    // SAFETY: Caller upholds `unpack_block_4way_f64` preconditions; `f64` and `u64` have identical layout.
    unsafe {
        if tz == 0 {
            let store = StoreF64Tz0;
            unpack_block::<false, _>(
                syms,
                lane_byte_offs,
                raw_bits,
                &luts.lo,
                luts,
                max_ebits,
                dst_ptr,
                &store,
            );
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
            unpack_block::<false, _>(
                syms,
                lane_byte_offs,
                raw_bits,
                &luts.lo,
                luts,
                max_ebits,
                dst_ptr,
                &store,
            );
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
    fn narrow_tables_handle_rare_high_ids() {
        let mut luts = DecodeLuts::from_slices(&[0, 8], &[3, 2]);
        for high in [31, 32, 63, 64, 255] {
            luts.lo[high] = 8;
            luts.eb[high] = 2;
            luts.mask[high] = 3;
            for len in [255, 256, 257, 8195] {
                for at in [0, 16, len - 4, len - 1, len] {
                    let values: Vec<_> = (0..len)
                        .map(|i| if i == at { 11 } else { i as u64 & 7 })
                        .collect();
                    let (mut ids, offsets, raw) =
                        pack_4way_from_ordered(&values, &[0, 8], &[3, 2], len);
                    if at < len {
                        ids[at] = high as u8;
                    }
                    let mut out = vec![0; len];
                    // SAFETY: The packer supplies padded lanes. The remapped
                    // symbol has the same width and lower bound as ID 1.
                    unsafe {
                        unpack_block_4way_u64_neon(
                            &ids,
                            read_lane_offsets(&offsets, 0),
                            &raw,
                            &luts,
                            3,
                            &mut out,
                        );
                    }
                    assert_eq!(out, values);
                }
            }
        }
    }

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
