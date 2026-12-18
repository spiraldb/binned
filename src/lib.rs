// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Unified **Pow2** and **DP-learned** binned numeric compression with 4-way interleaved
//! branchless bitpacking.
//!
//! `binned` is `no_std` + `alloc` compatible (enable the `std` feature for `f64::log2` in the DP
//! cost function). It decomposes numeric columns into per-row `u8` bin IDs (ready for any byte
//! entropy coder such as rANS or Zstd) plus 4-way interleaved per-block remainder bits.

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

use alloc::vec::Vec;

pub mod cost;
pub mod dp;
mod encode;
pub mod float;
pub mod pack;
pub mod pow2;
pub mod search;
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
            assert_eq!((enc.max_ebits, enc.tz, enc.pow2_table), (0, 0, false));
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
    fn search_trades_table_bytes_for_singleton_decode() {
        use crate::cost::DecodeModel;
        use crate::search::{Input, Search};
        let mut search = Search {
            model: DecodeModel::NEON,
            decodes: 0.,
            ns_per_byte: 1.,
        };
        let values: Vec<u64> = (0..100).collect();
        let size = search.encode(Input::U64(&values), 7);
        assert_ne!(size.max_ebits, 0);
        search.decodes = 100.;
        let speed = search.encode(Input::U64(&values), 7);
        assert_eq!(speed.max_ebits, 0);
        let priced = search.encode_with(Input::U64(&values), 7, |ids, m| {
            if m.table_bytes == 0 {
                ids.len() as f64
            } else {
                1e6
            }
        });
        assert!(priced.pow2_table);
        search.ns_per_byte = 0.;
        let mut called = false;
        let time_only = search.encode_with(Input::U64(&values), 7, |_, _| {
            called = true;
            0.
        });
        assert!(!called);
        assert_eq!(time_only.max_ebits, 0);
        for enc in [size, speed, priced, time_only] {
            assert_eq!(decode_all_u64(&enc, 7), values);
        }
    }

    #[test]
    fn search_can_trade_remainder_bits_for_one_shared_cursor() {
        use crate::cost::{DecodeModel, TERMS};
        use crate::search::{Input, Search};
        let search = Search {
            model: DecodeModel::M3_MAX,
            decodes: 1.,
            ns_per_byte: 1.,
        };
        let values: Vec<_> = (0..8195u64)
            .map(|i| {
                let noise = i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                if i % 2 == 0 {
                    noise & ((1 << 32) - 1)
                } else {
                    (1 << 47) + (noise & ((1 << 29) - 1))
                }
            })
            .collect();
        let index = TERMS
            .iter()
            .position(|&name| name == "uniform_int")
            .expect("uniform rate");
        let mut priced = Vec::new();
        let encoded = search.encode_with(Input::U64(&values), 8192, |ids, m| {
            if search.model.features(m)[index] > 0. {
                priced = ids.to_vec();
                0.
            } else {
                1e9
            }
        });
        assert_eq!(encoded.bin_ids, priced);
        assert!(encoded.ebits.len() > 1);
        assert!(encoded.ebits.iter().all(|&w| w == encoded.max_ebits));
        assert_eq!(decode_all_u64(&encoded, 8192), values);
    }

    #[test]
    fn search_prices_the_same_merged_ids_it_packs() {
        use crate::cost::DecodeModel;
        use crate::search::{Input, Search};
        let search = Search {
            model: DecodeModel::NEON,
            decodes: 0.,
            ns_per_byte: 1.,
        };
        let values: Vec<_> = (0..2048u64).map(|i| (i % 96) << 40).collect();
        let mut priced = Vec::new();
        let enc = search.encode_with(Input::U64(&values), 257, |ids, m| {
            if m.table_bytes == 64 * 9 {
                priced = ids.to_vec();
                0.
            } else {
                1e6
            }
        });
        assert_eq!(enc.lowers.len(), 64);
        assert_eq!(enc.bin_ids, priced);
        assert_eq!(decode_all_u64(&enc, 257), values);
    }

    #[test]
    fn search_preserves_typed_values_and_block_edges() {
        use crate::cost::DecodeModel;
        use crate::search::{Input, Search};
        let search = Search {
            model: DecodeModel::X86_V4,
            decodes: 1.,
            ns_per_byte: 1.5,
        };
        let signed = [i64::MIN, -1, 0, 2, i64::MAX];
        let single = [-0.0f32, 0.25, -1.0, f32::INFINITY, f32::NAN];
        let double = [
            -0.0f64,
            0.25,
            -1.0,
            f64::INFINITY,
            f64::from_bits(0x7ff8_0000_0000_0001),
        ];
        let many: Vec<u64> = (0..1025u64)
            .map(|x| x.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .collect();
        for block in [0, 1, 7, 128, DEFAULT_BLOCK_SIZE] {
            let decode = |input| {
                let enc = search.encode(input, block);
                assert!(!enc.pow2_table || matches!(input, Input::U64(_)));
                (decode_all_u64(&enc, block.max(1)), enc.tz)
            };
            assert_eq!(decode(Input::U64(&[])).0, [0u64; 0]);
            assert_eq!(decode(Input::U64(&many)).0, many);
            assert_eq!(
                decode(Input::I64(&signed)).0,
                signed.map(|v| (v as u64) ^ (1 << 63))
            );
            let (q, t) = decode(Input::F32(&single));
            for (x, v) in q.into_iter().zip(single) {
                assert_eq!(
                    ordered_quant_to_f32(x, t, u32::MAX >> t, 1 << (31 - t)).to_bits(),
                    v.to_bits()
                );
            }
            let (q, t) = decode(Input::F64(&double));
            for (x, v) in q.into_iter().zip(double) {
                assert_eq!(
                    ordered_quant_to_f64(x, t, u64::MAX >> t, 1 << (63 - t)).to_bits(),
                    v.to_bits()
                );
            }
        }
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
