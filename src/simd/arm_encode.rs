// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Narrow `Pow2` packing: classify four values with CLZ, then pack two quads
//! into four independent 64-bit bit buffers.

#![expect(clippy::inline_always, reason = "keep SIMD bit buffers in registers")]

use core::arch::aarch64::uint32x4_t;
use core::arch::aarch64::uint64x2_t;
use core::arch::aarch64::vaddq_u64;
use core::arch::aarch64::vandq_u64;
use core::arch::aarch64::vbicq_u32;
use core::arch::aarch64::vbicq_u64;
use core::arch::aarch64::vclzq_u32;
use core::arch::aarch64::vcombine_u16;
use core::arch::aarch64::vdupq_n_u32;
use core::arch::aarch64::vdupq_n_u64;
use core::arch::aarch64::vget_low_u32;
use core::arch::aarch64::vgetq_lane_u64;
use core::arch::aarch64::vld1q_u64;
use core::arch::aarch64::vld2q_u32;
use core::arch::aarch64::vmovl_high_u32;
use core::arch::aarch64::vmovl_u32;
use core::arch::aarch64::vmovn_u16;
use core::arch::aarch64::vmovn_u32;
use core::arch::aarch64::vnegq_s64;
use core::arch::aarch64::vorrq_u64;
use core::arch::aarch64::vqsubq_u32;
use core::arch::aarch64::vreinterpretq_s32_u32;
use core::arch::aarch64::vreinterpretq_s64_u64;
use core::arch::aarch64::vshlq_u32;
use core::arch::aarch64::vshlq_u64;
use core::arch::aarch64::vshrq_n_u64;
use core::arch::aarch64::vst1_u8;
use core::arch::aarch64::vsubq_u32;

/// Classifies four values known to fit in 29 bits, returning symbols,
/// remainder widths, and remainders.
#[inline(always)]
unsafe fn classify(ptr: *const u64) -> (uint32x4_t, uint32x4_t, uint32x4_t) {
    // SAFETY: Caller guarantees four readable values, all less than 2^29.
    // On little-endian targets, LD2 selects the low u32 from each u64.
    unsafe {
        let v = vld2q_u32(ptr.cast::<u32>()).0;
        let syms = vsubq_u32(vdupq_n_u32(32), vclzq_u32(v));
        let eb = vqsubq_u32(syms, vdupq_n_u32(1));
        let delta = vbicq_u32(v, vshlq_u32(vdupq_n_u32(1), vreinterpretq_s32_u32(eb)));
        (syms, eb, delta)
    }
}

#[inline(always)]
unsafe fn pack_pair<const SVE: bool>(
    a: uint64x2_t,
    b: uint64x2_t,
    ea: uint64x2_t,
    eb: uint64x2_t,
    offsets: &mut uint64x2_t,
    buffer: &mut uint64x2_t,
    lanes: [*mut u8; 2],
) {
    // SAFETY: Caller guarantees lane capacity including 16 bytes of slack.
    // Each width is <=28, so shift + ea + eb <=63. SVE is enabled when SVE=true.
    unsafe {
        let shift = vandq_u64(*offsets, vdupq_n_u64(7));
        let word = vorrq_u64(
            *buffer,
            vorrq_u64(
                vshlq_u64(a, vreinterpretq_s64_u64(shift)),
                vshlq_u64(b, vreinterpretq_s64_u64(vaddq_u64(shift, ea))),
            ),
        );
        if SVE {
            // Only the first two 64-bit lanes are active, at every SVE vector
            // length. Lane buffers are disjoint, so scatter addresses cannot alias.
            let addresses = vaddq_u64(
                vshrq_n_u64::<3>(*offsets),
                vld1q_u64([lanes[0] as u64, lanes[1] as u64].as_ptr()),
            );
            core::arch::asm!(
                "ptrue p0.d, vl2",
                "st1d {{z0.d}}, p0, [z1.d]",
                in("v0") word, in("v1") addresses, out("p0") _,
                options(nostack, preserves_flags),
            );
        } else {
            lanes[0]
                .add((vgetq_lane_u64::<0>(*offsets) >> 3) as usize)
                .cast::<u64>()
                .write_unaligned(vgetq_lane_u64::<0>(word));
            lanes[1]
                .add((vgetq_lane_u64::<1>(*offsets) >> 3) as usize)
                .cast::<u64>()
                .write_unaligned(vgetq_lane_u64::<1>(word));
        }
        let total = vaddq_u64(ea, eb);
        let consumed = vbicq_u64(vaddq_u64(shift, total), vdupq_n_u64(7));
        *buffer = vshlq_u64(word, vnegq_s64(vreinterpretq_s64_u64(consumed)));
        *offsets = vaddq_u64(*offsets, total);
    }
}

/// Caller upholds `try_pack_pow2_narrow`'s safety contract.
#[inline(always)]
unsafe fn pack_pow2_narrow<const SVE: bool>(
    vals: &[u64],
    syms: &mut [u8],
    lanes: [*mut u8; 4],
) -> [usize; 4] {
    // SAFETY: Every vector load covers eight values in the current block;
    // stores stay within the caller-provided symbols and padded lane buffers.
    unsafe {
        let mut offsets01 = vdupq_n_u64(0);
        let mut offsets23 = vdupq_n_u64(0);
        let mut buffer01 = vdupq_n_u64(0);
        let mut buffer23 = vdupq_n_u64(0);
        let end = vals.len() / 8 * 8;
        for base in (0..end).step_by(8) {
            let (sa, ea, a) = classify(vals.as_ptr().add(base));
            let (sb, eb, b) = classify(vals.as_ptr().add(base + 4));
            vst1_u8(
                syms.as_mut_ptr().add(base),
                vmovn_u16(vcombine_u16(vmovn_u32(sa), vmovn_u32(sb))),
            );
            pack_pair::<SVE>(
                vmovl_u32(vget_low_u32(a)),
                vmovl_u32(vget_low_u32(b)),
                vmovl_u32(vget_low_u32(ea)),
                vmovl_u32(vget_low_u32(eb)),
                &mut offsets01,
                &mut buffer01,
                [lanes[0], lanes[1]],
            );
            pack_pair::<SVE>(
                vmovl_high_u32(a),
                vmovl_high_u32(b),
                vmovl_high_u32(ea),
                vmovl_high_u32(eb),
                &mut offsets23,
                &mut buffer23,
                [lanes[2], lanes[3]],
            );
        }
        let mut offsets = [
            vgetq_lane_u64::<0>(offsets01) as usize,
            vgetq_lane_u64::<1>(offsets01) as usize,
            vgetq_lane_u64::<0>(offsets23) as usize,
            vgetq_lane_u64::<1>(offsets23) as usize,
        ];
        let mut buffers = [
            vgetq_lane_u64::<0>(buffer01),
            vgetq_lane_u64::<1>(buffer01),
            vgetq_lane_u64::<0>(buffer23),
            vgetq_lane_u64::<1>(buffer23),
        ];
        let quad_end = vals.len() / 4 * 4;
        for i in end..vals.len() {
            let lane = if i < quad_end { i % 4 } else { 0 };
            let v = vals[i];
            let sym = crate::pow2::pow2_sym(v);
            syms[i] = sym;
            let eb = usize::from(sym.saturating_sub(1));
            let delta = v & !(1 << eb);
            let shift = offsets[lane] & 7;
            let word = buffers[lane] | (delta << shift);
            lanes[lane]
                .add(offsets[lane] >> 3)
                .cast::<u64>()
                .write_unaligned(word);
            buffers[lane] = word >> ((shift + eb) & !7);
            offsets[lane] += eb;
        }
        offsets
    }
}

#[target_feature(enable = "sve")]
pub(super) unsafe fn pack_sve(vals: &[u64], syms: &mut [u8], lanes: [*mut u8; 4]) -> [usize; 4] {
    // SAFETY: The caller supplies valid narrow inputs and padded buffers; SVE is enabled.
    unsafe { pack_pow2_narrow::<true>(vals, syms, lanes) }
}
#[target_feature(enable = "neon")]
pub(super) unsafe fn pack_neon(vals: &[u64], syms: &mut [u8], lanes: [*mut u8; 4]) -> [usize; 4] {
    // SAFETY: The caller supplies valid narrow inputs and padded buffers; NEON is enabled.
    unsafe { pack_pow2_narrow::<false>(vals, syms, lanes) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    type Kernel = unsafe fn(&[u64], &mut [u8], [*mut u8; 4]) -> [usize; 4];

    fn check_kernel(kernel: Kernel) {
        for len in 0..40 {
            for width in 1..=28 {
                let vals: Vec<_> = (0..len)
                    .map(|i| match i % 4 {
                        0 => 0,
                        1 => 1,
                        2 => (1 << width) - 1,
                        _ => (1 << (width + 1)) - 1,
                    })
                    .collect();
                let mut expected: [Vec<u8>; 4] = core::array::from_fn(|_| Vec::new());
                let mut bits = [0usize; 4];
                for (i, &v) in vals.iter().enumerate() {
                    let lane = if i < len / 4 * 4 { i % 4 } else { 0 };
                    for bit in 0..crate::pow2::pow2_sym(v).saturating_sub(1) {
                        if bits[lane] % 8 == 0 {
                            expected[lane].push(0);
                        }
                        expected[lane][bits[lane] / 8] |=
                            (((v >> bit) & 1) as u8) << (bits[lane] % 8);
                        bits[lane] += 1;
                    }
                }
                // Deliberately unaligned and dirty outputs. Only the payload
                // and its documented slack may be overwritten.
                let mut lanes: [Vec<u8>; 4] =
                    core::array::from_fn(|i| vec![0xa5; 3 + expected[i].len() + 16 + 3]);
                let ptrs = lanes.each_mut().map(|lane| lane[3..].as_mut_ptr());
                let mut symbols = vec![0xa5; len + 6];
                // SAFETY: Values fit in 29 bits; symbols and all four disjoint
                // lanes have sufficient writable space and 16 bytes of slack.
                let actual_bits = unsafe { kernel(&vals, &mut symbols[3..3 + len], ptrs) };
                assert_eq!(actual_bits, bits);
                assert_eq!(&symbols[..3], &[0xa5; 3]);
                assert_eq!(&symbols[3 + len..], &[0xa5; 3]);
                for (i, &v) in vals.iter().enumerate() {
                    assert_eq!(symbols[3 + i], crate::pow2::pow2_sym(v));
                }
                for i in 0..4 {
                    assert_eq!(&lanes[i][3..3 + expected[i].len()], &expected[i]);
                    assert_eq!(&lanes[i][..3], &[0xa5; 3]);
                    assert_eq!(&lanes[i][lanes[i].len() - 3..], &[0xa5; 3]);
                }
            }
        }
    }

    #[test]
    fn neon_preserves_stream_and_bounds() {
        check_kernel(pack_neon);
    }

    #[test]
    fn sve_preserves_stream_and_bounds() {
        #[cfg(feature = "std")]
        if std::arch::is_aarch64_feature_detected!("sve") {
            check_kernel(pack_sve);
        }
        #[cfg(all(not(feature = "std"), target_feature = "sve"))]
        check_kernel(pack_sve);
    }
}
