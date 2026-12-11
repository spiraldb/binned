// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Unified **Pow2** and **DP-learned** binned numeric compression with 4-way interleaved
//! branchless bitpacking.
//!
//! `binned` is `no_std` + `alloc` compatible. It decomposes numeric columns into per-row `u8`
//! bin IDs (ready for any byte entropy coder such as `pivco`, rANS, or Zstd) plus 4-way
//! interleaved per-block remainder bits.

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

use alloc::vec::Vec;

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
    /// `true` when encoded with the implicit `Pow2` bin table (`0, 1, 2..3, 4..7, ...`).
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
