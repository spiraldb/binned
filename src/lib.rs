// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Unified **Pow2** and **DP-learned** binned numeric compression with 4-way interleaved
//! branchless bitpacking.
//!
//! `binned` is `no_std` + `alloc` compatible (enable the `std` feature for `f64::log2` in the DP
//! cost function). It decomposes numeric columns into per-row `u8` bin IDs (ready for any byte
//! entropy coder such as `pivco`, rANS, or Zstd) plus 4-way interleaved per-block remainder bits.

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;

pub mod dp;
pub mod float;
pub mod pack;
pub mod pow2;
mod simd;

pub use dp::find_bin_256;
pub use dp::learn_bins_dp;
pub use float::MAX_TZ_F16;
pub use float::MAX_TZ_F32;
pub use float::MAX_TZ_F64;
pub use float::detect_f16_bits_tz;
pub use float::detect_f32_tz;
pub use float::detect_f64_tz;
pub use float::f16_bits_to_ordered_quant;
pub use float::f32_to_ordered_quant;
pub use float::f64_to_ordered_quant;
pub use float::f64_to_ordered_tz0;
pub use float::ordered_quant_to_f16_bits;
pub use float::ordered_quant_to_f32;
pub use float::ordered_quant_to_f64;
pub use float::ordered_to_f64_tz0;
pub use pack::DecodeLuts;
pub use pack::pack_4way_from_ordered;
pub use pack::pack_4way_streaming;
pub use pack::read_lane_offsets;
pub use pack::unpack_block_4way_f64;
pub use pack::unpack_block_4way_i64;
pub use pack::unpack_block_4way_u64;
pub use pow2::POW2_EBITS;
pub use pow2::POW2_LOWERS;
pub use pow2::encode_pow2_u64;
pub use pow2::pow2_sym;

/// Default rows per independently decodable block (`8,192`).
pub const DEFAULT_BLOCK_SIZE: usize = 8192;

/// Encoded output of a binned column before entropy-coding `bin_ids`.
#[derive(Clone, PartialEq, Eq)]
pub struct EncodedBinned {
    /// Per-row `u8` bin IDs (`0..lowers.len()` or `0..=64` for `Pow2`).
    pub bin_ids: Vec<u8>,
    /// Little-endian `u32` 4-lane byte offsets (`4 * num_blocks + 1` entries, empty if `max_ebits == 0`).
    pub raw_lane_offsets: Vec<u8>,
    /// 4-way interleaved LSB-packed remainder bits with 16 bytes trailing slack (empty if `max_ebits == 0`).
    pub raw_bits: Vec<u8>,
    /// `FloatQuant` trailing-zero shift (`0` for integers).
    pub tz: u8,
    /// Sorted bin lower bounds (empty when `pow2_table == true`).
    pub lowers: Vec<u64>,
    /// Per-bin extra bit widths (empty when `pow2_table == true`).
    pub ebits: Vec<u8>,
    /// Maximum extra bit width across all bins (`0..=64`).
    pub max_ebits: u8,
    /// `true` when encoded with the implicit `Pow2` bin table (`POW2_LOWERS` / `POW2_EBITS`).
    pub pow2_table: bool,
}

/// Strategy selected for encoding an integer column.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BinnedIntStrategy {
    /// Implicit power-of-2 bins anchored at `0` (0 table bytes in metadata; non-negative values).
    Pow2,
    /// Sampled DP-learned contiguous variable-width bins (supports negative values and clusters).
    Explicit,
}

/// Encodes `f64` values with `FloatQuant` trailing-zero shift + DP-learned bins + 4-way packing.
#[must_use]
pub fn encode_f64_learned(vals: &[f64], block_size: usize) -> EncodedBinned {
    let n = vals.len();
    if n == 0 {
        return EncodedBinned {
            bin_ids: Vec::new(),
            raw_lane_offsets: Vec::new(),
            raw_bits: Vec::new(),
            tz: 0,
            lowers: vec![0],
            ebits: vec![0],
            max_ebits: 0,
            pow2_table: false,
        };
    }
    let tz = detect_f64_tz(vals);
    let width_mask = u64::MAX >> tz;
    let top_bit = 1u64 << (63 - tz);
    let mut global_min = u64::MAX;
    let mut global_max = 0u64;
    if tz == 0 {
        for &x in vals {
            let q = f64_to_ordered_tz0(x);
            global_min = global_min.min(q);
            global_max = global_max.max(q);
        }
    } else {
        for &x in vals {
            let q = f64_to_ordered_quant(x, tz, width_mask, top_bit);
            global_min = global_min.min(q);
            global_max = global_max.max(q);
        }
    }
    let sample_cap = 16_384usize.min(n);
    let step = (n / sample_cap).max(1);
    let mut sample = Vec::with_capacity(sample_cap + 1);
    let mut i = 0;
    while i < n {
        let q = if tz == 0 {
            f64_to_ordered_tz0(vals[i])
        } else {
            f64_to_ordered_quant(vals[i], tz, width_mask, top_bit)
        };
        sample.push(q);
        i += step;
    }
    let (lowers, ebits) = learn_bins_dp(&mut sample, n, global_min, global_max);
    let max_ebits = ebits.iter().copied().max().unwrap_or(0);
    let (bin_ids, raw_lane_offsets, raw_bits) =
        pack_4way_streaming(n, &lowers, &ebits, block_size, |start, dst| {
            let blen = dst.len();
            if tz == 0 {
                for (d, &x) in dst.iter_mut().zip(&vals[start..start + blen]) {
                    *d = f64_to_ordered_tz0(x);
                }
            } else {
                for (d, &x) in dst.iter_mut().zip(&vals[start..start + blen]) {
                    *d = f64_to_ordered_quant(x, tz, width_mask, top_bit);
                }
            }
        });
    EncodedBinned {
        bin_ids,
        raw_lane_offsets,
        raw_bits,
        tz,
        lowers,
        ebits,
        max_ebits,
        pow2_table: false,
    }
}

/// Encodes `f32` values with `FloatQuant` trailing-zero shift + DP-learned bins + 4-way packing.
#[must_use]
pub fn encode_f32_learned(vals: &[f32], block_size: usize) -> EncodedBinned {
    let n = vals.len();
    if n == 0 {
        return EncodedBinned {
            bin_ids: Vec::new(),
            raw_lane_offsets: Vec::new(),
            raw_bits: Vec::new(),
            tz: 0,
            lowers: vec![0],
            ebits: vec![0],
            max_ebits: 0,
            pow2_table: false,
        };
    }
    let tz = detect_f32_tz(vals);
    let width_mask = u32::MAX >> tz;
    let top_bit = 1u32 << (31 - tz);
    let mut global_min = u64::MAX;
    let mut global_max = 0u64;
    for &x in vals {
        let q = f32_to_ordered_quant(x, tz, width_mask, top_bit);
        global_min = global_min.min(q);
        global_max = global_max.max(q);
    }
    let sample_cap = 16_384usize.min(n);
    let step = (n / sample_cap).max(1);
    let mut sample = Vec::with_capacity(sample_cap + 1);
    let mut i = 0;
    while i < n {
        sample.push(f32_to_ordered_quant(vals[i], tz, width_mask, top_bit));
        i += step;
    }
    let (lowers, ebits) = learn_bins_dp(&mut sample, n, global_min, global_max);
    let max_ebits = ebits.iter().copied().max().unwrap_or(0);
    let (bin_ids, raw_lane_offsets, raw_bits) =
        pack_4way_streaming(n, &lowers, &ebits, block_size, |start, dst| {
            let blen = dst.len();
            for (d, &x) in dst.iter_mut().zip(&vals[start..start + blen]) {
                *d = f32_to_ordered_quant(x, tz, width_mask, top_bit);
            }
        });
    EncodedBinned {
        bin_ids,
        raw_lane_offsets,
        raw_bits,
        tz,
        lowers,
        ebits,
        max_ebits,
        pow2_table: false,
    }
}

/// Encodes `u64` values via DP-learned explicit bins + 4-way packing.
#[must_use]
pub fn encode_u64_learned(vals: &[u64], block_size: usize) -> EncodedBinned {
    let n = vals.len();
    if n == 0 {
        return EncodedBinned {
            bin_ids: Vec::new(),
            raw_lane_offsets: Vec::new(),
            raw_bits: Vec::new(),
            tz: 0,
            lowers: vec![0],
            ebits: vec![0],
            max_ebits: 0,
            pow2_table: false,
        };
    }
    let mut global_min = u64::MAX;
    let mut global_max = 0u64;
    for &q in vals {
        global_min = global_min.min(q);
        global_max = global_max.max(q);
    }
    let sample_cap = 16_384usize.min(n);
    let step = (n / sample_cap).max(1);
    let mut sample = Vec::with_capacity(sample_cap + 1);
    let mut i = 0;
    while i < n {
        sample.push(vals[i]);
        i += step;
    }
    let (lowers, ebits) = learn_bins_dp(&mut sample, n, global_min, global_max);
    let max_ebits = ebits.iter().copied().max().unwrap_or(0);
    let (bin_ids, raw_lane_offsets, raw_bits) =
        pack_4way_from_ordered(vals, &lowers, &ebits, block_size);
    EncodedBinned {
        bin_ids,
        raw_lane_offsets,
        raw_bits,
        tz: 0,
        lowers,
        ebits,
        max_ebits,
        pow2_table: false,
    }
}

/// Encodes `i64` values via order-preserving `x ^ (1 << 63)` + DP-learned bins + 4-way packing.
#[must_use]
pub fn encode_i64_learned(vals: &[i64], block_size: usize) -> EncodedBinned {
    let n = vals.len();
    if n == 0 {
        return EncodedBinned {
            bin_ids: Vec::new(),
            raw_lane_offsets: Vec::new(),
            raw_bits: Vec::new(),
            tz: 0,
            lowers: vec![0],
            ebits: vec![0],
            max_ebits: 0,
            pow2_table: false,
        };
    }
    let mut global_min = u64::MAX;
    let mut global_max = 0u64;
    for &x in vals {
        let q = (x as u64) ^ (1u64 << 63);
        global_min = global_min.min(q);
        global_max = global_max.max(q);
    }
    let sample_cap = 16_384usize.min(n);
    let step = (n / sample_cap).max(1);
    let mut sample = Vec::with_capacity(sample_cap + 1);
    let mut i = 0;
    while i < n {
        sample.push((vals[i] as u64) ^ (1u64 << 63));
        i += step;
    }
    let (lowers, ebits) = learn_bins_dp(&mut sample, n, global_min, global_max);
    let max_ebits = ebits.iter().copied().max().unwrap_or(0);
    let (bin_ids, raw_lane_offsets, raw_bits) =
        pack_4way_streaming(n, &lowers, &ebits, block_size, |start, dst| {
            let blen = dst.len();
            for (d, &x) in dst.iter_mut().zip(&vals[start..start + blen]) {
                *d = (x as u64) ^ (1u64 << 63);
            }
        });
    EncodedBinned {
        bin_ids,
        raw_lane_offsets,
        raw_bits,
        tz: 0,
        lowers,
        ebits,
        max_ebits,
        pow2_table: false,
    }
}

/// Encodes non-negative `u64` values via the implicit `Pow2` bin table (`0, 1, 2..3, 4..7, ...`).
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
        pow2_table: true,
    }
}

/// Computes the Shannon entropy of a 256-symbol histogram in total bits across `sample_len` symbols.
#[must_use]
pub fn shannon_entropy_bits(counts: &[u64; 256], sample_len: usize) -> f64 {
    if sample_len == 0 {
        return 0.0;
    }
    let n = sample_len as f64;
    let log2_n = dp::log2_f64(n);
    let mut bits = 0.0;
    for &c in counts {
        if c > 0 {
            let cf = c as f64;
            bits += cf * (log2_n - dp::log2_f64(cf));
        }
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_all_u64(enc: &EncodedBinned, block_size: usize) -> Vec<u64> {
        let luts = if enc.pow2_table {
            DecodeLuts::from_slices(&POW2_LOWERS, &POW2_EBITS)
        } else {
            DecodeLuts::from_slices(&enc.lowers, &enc.ebits)
        };
        let mut out = vec![0u64; enc.bin_ids.len()];
        for (b, (syms, dst)) in enc
            .bin_ids
            .chunks(block_size)
            .zip(out.chunks_mut(block_size))
            .enumerate()
        {
            let offs = if enc.max_ebits == 0 {
                [0; 4]
            } else {
                read_lane_offsets(&enc.raw_lane_offsets, b)
            };
            // SAFETY: `encode_*` appends 16 bytes of trailing slack to `raw_bits`.
            unsafe {
                unpack_block_4way_u64(syms, offs, &enc.raw_bits, &luts, enc.max_ebits, dst);
            }
        }
        out
    }

    #[test]
    fn roundtrip_u64_pow2_and_explicit() {
        let vals: Vec<u64> = (0..10_000)
            .map(|i| match i % 5 {
                0..=2 => 0,
                3 => i as u64 % 16,
                _ => 1_000_000 + (i as u64 * 17),
            })
            .collect();
        let pow2 = encode_u64_pow2(&vals, DEFAULT_BLOCK_SIZE);
        assert!(pow2.pow2_table);
        assert_eq!(pow2.lowers, [] as [u64; 0]);
        assert_eq!(decode_all_u64(&pow2, DEFAULT_BLOCK_SIZE), vals);

        let exp = encode_u64_learned(&vals, DEFAULT_BLOCK_SIZE);
        assert!(!exp.pow2_table);
        assert_eq!(decode_all_u64(&exp, DEFAULT_BLOCK_SIZE), vals);
    }

    #[test]
    fn roundtrip_i64_and_f64_with_specials() {
        let i64_vals: Vec<i64> = (0..9_000)
            .map(|i| match i % 4 {
                0 => i64::MIN,
                1 => -500 + i64::from(i % 32),
                2 => 0,
                _ => i64::MAX,
            })
            .collect();
        let enc_i = encode_i64_learned(&i64_vals, DEFAULT_BLOCK_SIZE);
        let luts_i = DecodeLuts::from_slices(&enc_i.lowers, &enc_i.ebits);
        let mut dec_i = vec![0i64; i64_vals.len()];
        for (b, (syms, dst)) in enc_i
            .bin_ids
            .chunks(DEFAULT_BLOCK_SIZE)
            .zip(dec_i.chunks_mut(DEFAULT_BLOCK_SIZE))
            .enumerate()
        {
            let offs = if enc_i.max_ebits == 0 {
                [0; 4]
            } else {
                read_lane_offsets(&enc_i.raw_lane_offsets, b)
            };
            // SAFETY: `encode_i64_learned` appends 16B slack.
            unsafe {
                unpack_block_4way_i64(syms, offs, &enc_i.raw_bits, &luts_i, enc_i.max_ebits, dst);
            }
        }
        assert_eq!(dec_i, i64_vals);

        let f64_vals: Vec<f64> = (0..9_000)
            .map(|i| match i % 7 {
                0 => 0.0,
                1 => -0.0,
                2 => f64::INFINITY,
                3 => f64::NEG_INFINITY,
                4 => f64::NAN,
                _ => f64::from(i) * 0.25 - 100.0,
            })
            .collect();
        let enc_f = encode_f64_learned(&f64_vals, DEFAULT_BLOCK_SIZE);
        let luts_f = DecodeLuts::from_slices(&enc_f.lowers, &enc_f.ebits);
        let mut dec_f = vec![0.0f64; f64_vals.len()];
        for (b, (syms, dst)) in enc_f
            .bin_ids
            .chunks(DEFAULT_BLOCK_SIZE)
            .zip(dec_f.chunks_mut(DEFAULT_BLOCK_SIZE))
            .enumerate()
        {
            let offs = if enc_f.max_ebits == 0 {
                [0; 4]
            } else {
                read_lane_offsets(&enc_f.raw_lane_offsets, b)
            };
            // SAFETY: `encode_f64_learned` appends 16B slack.
            unsafe {
                unpack_block_4way_f64(
                    syms,
                    offs,
                    &enc_f.raw_bits,
                    &luts_f,
                    enc_f.max_ebits,
                    enc_f.tz,
                    dst,
                );
            }
        }
        for (a, b) in dec_f.iter().zip(&f64_vals) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
