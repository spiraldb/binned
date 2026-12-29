// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Unified **Pow2** and **DP-learned** binned numeric compression with 4-way interleaved
//! branchless bitpacking.
//!
//! `binned` is `no_std` + `alloc` compatible (enable the `std` feature for runtime SIMD detection
//! and `f64::log2` in the DP cost function). It decomposes numeric columns into per-row `u8` bin
//! IDs (ready for any byte entropy coder such as rANS or Zstd) plus 4-way interleaved per-block
//! remainder bits.

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

// Compile and run the README's examples as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

use alloc::vec::Vec;

pub mod dp;
mod encode;
pub mod float;
pub mod format;
pub mod pack;
pub mod pow2;
mod simd;
mod stats;

pub use dp::find_bin_256;
pub use dp::learn_bins_dp;
pub use encode::encode_f32_learned;
pub use encode::encode_f64_learned;
pub use encode::encode_i64_learned;
pub use encode::encode_u64_learned;
pub use encode::encode_u64_pow2;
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
pub use format::BinnedParts;
pub use format::FORMAT_VERSION;
pub use format::FormatError;
pub use format::Layout;
pub use format::TableKind;
pub use format::Validated;
pub use format::ValueType;
pub use pack::DecodeLuts;
pub use pack::pack_4way_from_ordered;
pub use pack::pack_4way_streaming;
pub use pack::read_lane_offsets;
pub use pack::unpack_block_4way_f32;
pub use pack::unpack_block_4way_f64;
pub use pack::unpack_block_4way_i16;
pub use pack::unpack_block_4way_i32;
pub use pack::unpack_block_4way_i64;
pub use pack::unpack_block_4way_u16;
pub use pack::unpack_block_4way_u32;
pub use pack::unpack_block_4way_u64;
pub use pow2::POW2_EBITS;
pub use pow2::POW2_LOWERS;
pub use pow2::encode_pow2_u64;
pub use pow2::pow2_sym;
pub use stats::BinStats;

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
    /// Sorted bin lower bounds (empty for [`TableKind::Pow2`]).
    pub lowers: Vec<u64>,
    /// Per-bin extra bit widths (empty for [`TableKind::Pow2`]).
    pub ebits: Vec<u8>,
    /// Maximum extra bit width across all bins (`0..=64`).
    pub max_ebits: u8,
    /// Bin table kind: the implicit `Pow2` table (`POW2_LOWERS` / `POW2_EBITS`) or `lowers` / `ebits`.
    pub table: TableKind,
}

impl EncodedBinned {
    /// Borrows this column as format v1 parts, given the metadata the encoder does not record.
    #[must_use]
    pub fn parts(&self, value_type: ValueType, block_size: u32) -> BinnedParts<'_> {
        BinnedParts {
            value_type,
            table: self.table,
            layout: Layout::Interleaved4,
            block_size,
            tz: self.tz,
            features: 0,
            lowers: &self.lowers,
            ebits: &self.ebits,
            bin_ids: &self.bin_ids,
            raw_lane_offsets: &self.raw_lane_offsets,
            raw_bits: &self.raw_bits,
        }
    }
}

/// Strategy selected for encoding an integer column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinnedIntStrategy {
    /// Implicit power-of-2 bins anchored at `0` (0 table bytes in metadata; non-negative values).
    Pow2,
    /// Sampled DP-learned contiguous variable-width bins (supports negative values and clusters).
    Explicit,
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
    use alloc::vec;

    use super::*;

    #[test]
    fn learned_columns_preserve_empty_metadata() {
        for enc in [
            encode_u64_learned(&[], 0),
            encode_i64_learned(&[], 0),
            encode_f32_learned(&[], 0),
            encode_f64_learned(&[], 0),
        ] {
            assert!(
                enc.bin_ids.is_empty()
                    && enc.raw_bits.is_empty()
                    && enc.raw_lane_offsets.is_empty()
            );
            assert_eq!(enc.lowers, [0]);
            assert_eq!(enc.ebits, [0]);
            assert_eq!(
                (enc.max_ebits, enc.tz, enc.table),
                (0, 0, TableKind::Explicit)
            );
        }
    }

    #[test]
    fn learned_sampling_keeps_the_floor_stride() {
        // A stride of one includes the odd rows, even just above the sample target.
        let mut values: Vec<_> = (0..16_385u64)
            .map(|i| if i % 2 == 0 { 0 } else { 17 })
            .collect();
        let enc = encode_u64_learned(&values, 127);
        let n = values.len();
        let bins = learn_bins_dp(&mut values, n, 0, 17);
        assert_eq!((enc.lowers, enc.ebits), bins);
    }

    /// Decodes `enc` block by block through one raw `unpack` entry point.
    ///
    /// `unpack` receives a block's bin IDs, lane offsets and lookup tables, and its output rows.
    fn decode_blocks<T: Copy + Default>(
        enc: &EncodedBinned,
        block_size: usize,
        unpack: impl Fn(&[u8], [usize; 4], &DecodeLuts, &mut [T]),
    ) -> Vec<T> {
        let luts = if enc.table == TableKind::Pow2 {
            DecodeLuts::from_slices(&POW2_LOWERS, &POW2_EBITS)
        } else {
            DecodeLuts::from_slices(&enc.lowers, &enc.ebits)
        };
        let mut out = vec![T::default(); enc.bin_ids.len()];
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
            unpack(syms, offs, &luts, dst);
        }
        out
    }

    fn decode_all_u64(enc: &EncodedBinned, block_size: usize) -> Vec<u64> {
        decode_blocks(enc, block_size, |syms, offs, luts, dst| {
            // SAFETY: `encode_*` appends 16 bytes of trailing slack to `raw_bits`.
            unsafe { unpack_block_4way_u64(syms, offs, &enc.raw_bits, luts, enc.max_ebits, dst) }
        })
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
        assert_eq!(pow2.table, TableKind::Pow2);
        assert_eq!(pow2.lowers, [] as [u64; 0]);
        assert_eq!(decode_all_u64(&pow2, DEFAULT_BLOCK_SIZE), vals);

        let exp = encode_u64_learned(&vals, DEFAULT_BLOCK_SIZE);
        assert_eq!(exp.table, TableKind::Explicit);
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
        let dec_i = decode_blocks(&enc_i, DEFAULT_BLOCK_SIZE, |syms, offs, luts, dst| {
            // SAFETY: `encode_i64_learned` appends 16B slack.
            unsafe {
                unpack_block_4way_i64(syms, offs, &enc_i.raw_bits, luts, enc_i.max_ebits, dst);
            }
        });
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
        let dec_f = decode_blocks(&enc_f, DEFAULT_BLOCK_SIZE, |syms, offs, luts, dst| {
            // SAFETY: `encode_f64_learned` appends 16B slack.
            unsafe {
                unpack_block_4way_f64(
                    syms,
                    offs,
                    &enc_f.raw_bits,
                    luts,
                    enc_f.max_ebits,
                    enc_f.tz,
                    dst,
                );
            }
        });
        assert_eq!(dec_f.len(), f64_vals.len());
        for (a, b) in dec_f.iter().zip(&f64_vals) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        let f32_vals: Vec<f32> = (0..9_000)
            .map(|i| match i % 7 {
                0 => 0.0,
                1 => -0.0,
                2 => f32::INFINITY,
                3 => f32::NEG_INFINITY,
                4 => f32::NAN,
                _ => (i as f32) * 0.25 - 100.0,
            })
            .collect();
        let enc_f32 = encode_f32_learned(&f32_vals, DEFAULT_BLOCK_SIZE);
        let dec_f32 = decode_blocks(&enc_f32, DEFAULT_BLOCK_SIZE, |syms, offs, luts, dst| {
            // SAFETY: `encode_f32_learned` appends 16B slack.
            unsafe {
                unpack_block_4way_f32(
                    syms,
                    offs,
                    &enc_f32.raw_bits,
                    luts,
                    enc_f32.max_ebits,
                    enc_f32.tz,
                    dst,
                );
            }
        });
        assert_eq!(dec_f32.len(), f32_vals.len());
        for (a, b) in dec_f32.iter().zip(&f32_vals) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
