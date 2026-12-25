// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Prepare input columns, learn explicit bins and assemble encoded output.

use alloc::vec;
use alloc::vec::Vec;

use crate::EncodedBinned;
use crate::TableKind;
use crate::dp::learn_bins_dp;
use crate::float::detect_f32_tz;
use crate::float::detect_f64_tz;
use crate::float::f32_to_ordered_quant;
use crate::float::f64_to_ordered_quant;
use crate::float::f64_to_ordered_tz0;
use crate::pack::pack_4way_from_ordered;
use crate::pack::pack_4way_streaming;
use crate::pow2::encode_pow2_u64;

fn encode_learned<T: Copy>(
    vals: &[T],
    tz: u8,
    ordered: impl Fn(T) -> u64,
    pack: impl FnOnce(&[u64], &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>),
) -> EncodedBinned {
    let n = vals.len();
    let (lowers, ebits) = if n == 0 {
        (vec![0], vec![0])
    } else {
        let mut min = u64::MAX;
        let mut max = 0;
        for &value in vals {
            let q = ordered(value);
            min = min.min(q);
            max = max.max(q);
        }
        // Keep the floor stride, since rounding up changes the learned bins.
        let stride = (n / 16_384).max(1);
        let mut sample: Vec<_> = vals.iter().step_by(stride).copied().map(ordered).collect();
        learn_bins_dp(&mut sample, n, min, max)
    };
    let max_ebits = ebits.iter().copied().max().unwrap_or(0);
    let (bin_ids, raw_lane_offsets, raw_bits) = pack(&lowers, &ebits);
    EncodedBinned {
        bin_ids,
        raw_lane_offsets,
        raw_bits,
        tz,
        lowers,
        ebits,
        max_ebits,
        table: TableKind::Explicit,
    }
}

fn encode_streamed<T: Copy>(
    vals: &[T],
    block_size: usize,
    tz: u8,
    ordered: impl Fn(T) -> u64 + Copy,
) -> EncodedBinned {
    encode_learned(vals, tz, ordered, |lowers, ebits| {
        pack_4way_streaming(vals.len(), lowers, ebits, block_size, |start, dst| {
            let block = &vals[start..start + dst.len()];
            for (d, &x) in dst.iter_mut().zip(block) {
                *d = ordered(x);
            }
        })
    })
}

/// Encodes `f64` values with `FloatQuant` trailing-zero shift + DP-learned bins + 4-way packing.
///
/// # Panics
///
/// Panics if the remainder bits need more than `u32::MAX` bytes, the format's limit per column.
#[must_use]
pub fn encode_f64_learned(vals: &[f64], block_size: usize) -> EncodedBinned {
    let tz = detect_f64_tz(vals);
    if tz == 0 {
        return encode_streamed(vals, block_size, 0, f64_to_ordered_tz0);
    }
    let width_mask = u64::MAX >> tz;
    let top_bit = 1u64 << (63 - tz);
    encode_streamed(vals, block_size, tz, |x| {
        f64_to_ordered_quant(x, tz, width_mask, top_bit)
    })
}

/// Encodes `f32` values with `FloatQuant` trailing-zero shift + DP-learned bins + 4-way packing.
///
/// # Panics
///
/// Panics if the remainder bits need more than `u32::MAX` bytes, the format's limit per column.
#[must_use]
pub fn encode_f32_learned(vals: &[f32], block_size: usize) -> EncodedBinned {
    let tz = detect_f32_tz(vals);
    let width_mask = u32::MAX >> tz;
    let top_bit = 1u32 << (31 - tz);
    encode_streamed(vals, block_size, tz, |x| {
        f32_to_ordered_quant(x, tz, width_mask, top_bit)
    })
}

/// Encodes `u64` values via DP-learned explicit bins + 4-way packing.
///
/// # Panics
///
/// Panics if the remainder bits need more than `u32::MAX` bytes, the format's limit per column.
#[must_use]
pub fn encode_u64_learned(vals: &[u64], block_size: usize) -> EncodedBinned {
    encode_learned(vals, 0, core::convert::identity, |lowers, ebits| {
        pack_4way_from_ordered(vals, lowers, ebits, block_size)
    })
}

/// Encodes `i64` values via order-preserving `x ^ (1 << 63)` + DP-learned bins + 4-way packing.
///
/// # Panics
///
/// Panics if the remainder bits need more than `u32::MAX` bytes, the format's limit per column.
#[must_use]
pub fn encode_i64_learned(vals: &[i64], block_size: usize) -> EncodedBinned {
    encode_streamed(vals, block_size, 0, |x| (x as u64) ^ (1u64 << 63))
}

/// Encodes non-negative `u64` values via the implicit `Pow2` bin table (`0, 1, 2..3, 4..7, ...`).
///
/// # Panics
///
/// Panics if the remainder bits need more than `u32::MAX` bytes, the format's limit per column.
#[must_use]
pub fn encode_u64_pow2(vals: &[u64], block_size: usize) -> EncodedBinned {
    let (bin_ids, raw_lane_offsets, raw_bits, max_ebits) = encode_pow2_u64(vals, block_size);
    EncodedBinned {
        bin_ids,
        raw_lane_offsets,
        raw_bits,
        tz: 0,
        lowers: Vec::new(),
        ebits: Vec::new(),
        max_ebits,
        table: TableKind::Pow2,
    }
}
