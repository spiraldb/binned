// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Format v1: metadata enums, structural validation and safe decoding.
//!
//! [`BinnedParts`] borrows the metadata and the three streams of one encoded column, as a host
//! container stores them. [`BinnedParts::validate`] checks every rule in `FORMAT.md` that can be
//! checked without decoding, and returns a [`Validated`] column that decodes without `unsafe`.
//! [`Validated::check_values`] decodes and checks the per-row rules as well.

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::float::MAX_TZ_F16;
use crate::float::MAX_TZ_F32;
use crate::float::MAX_TZ_F64;
use crate::float::ordered_quant_to_f16_bits;
use crate::pack::DecodeLuts;
use crate::pack::read_lane_offsets;
use crate::pack::unpack_block_4way_f32;
use crate::pack::unpack_block_4way_f64;
use crate::pack::unpack_block_4way_i64;
use crate::pack::unpack_block_4way_u64;
use crate::pow2::POW2_EBITS;
use crate::pow2::POW2_LOWERS;
use crate::simd::scan_block_pow2;
use crate::simd::scan_block_table;

/// The wire format version this crate reads and writes.
pub const FORMAT_VERSION: u32 = 1;

/// Feature bits defined by format v1. Readers reject any other bit.
pub const KNOWN_FEATURES: u64 = 0;

/// Zero bytes that follow the last lane in a non-empty `raw_bits`.
pub const RAW_BITS_SLACK: usize = 16;

/// Most bins an explicit table may hold.
pub const MAX_BINS: usize = 256;

/// Logical type of the encoded column. The discriminant is the value stored on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ValueType {
    /// `u8`.
    U8 = 0,
    /// `u16`.
    U16 = 1,
    /// `u32`.
    U32 = 2,
    /// `u64`.
    U64 = 3,
    /// `i8`.
    I8 = 4,
    /// `i16`.
    I16 = 5,
    /// `i32`.
    I32 = 6,
    /// `i64`.
    I64 = 7,
    /// IEEE-754 binary16, carried as its `u16` bit pattern.
    F16 = 8,
    /// IEEE-754 binary32.
    F32 = 9,
    /// IEEE-754 binary64.
    F64 = 10,
}

impl ValueType {
    /// Every value type, indexed by its wire discriminant.
    pub const ALL: [Self; 11] = [
        Self::U8,
        Self::U16,
        Self::U32,
        Self::U64,
        Self::I8,
        Self::I16,
        Self::I32,
        Self::I64,
        Self::F16,
        Self::F32,
        Self::F64,
    ];

    /// Width of one value in bits.
    #[must_use]
    pub const fn bit_width(self) -> u8 {
        match self {
            Self::U8 | Self::I8 => 8,
            Self::U16 | Self::I16 | Self::F16 => 16,
            Self::U32 | Self::I32 | Self::F32 => 32,
            Self::U64 | Self::I64 | Self::F64 => 64,
        }
    }

    /// `true` for `f16`, `f32` and `f64`.
    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::F32 | Self::F64)
    }

    /// `true` for `i8` to `i64`.
    #[must_use]
    pub const fn is_signed_int(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    /// Largest valid trailing-zero shift: the mantissa width for floats, `0` for integers.
    #[must_use]
    pub const fn max_tz(self) -> u8 {
        match self {
            Self::F16 => MAX_TZ_F16,
            Self::F32 => MAX_TZ_F32,
            Self::F64 => MAX_TZ_F64,
            _ => 0,
        }
    }

    /// Width in bits of the ordered value `q` after a shift of `tz`.
    #[must_use]
    pub const fn ordered_bits(self, tz: u8) -> u8 {
        self.bit_width().saturating_sub(tz)
    }

    /// Largest ordered value `q` this type can produce after a shift of `tz`.
    #[must_use]
    pub const fn max_ordered(self, tz: u8) -> u64 {
        match u64::MAX.checked_shr(64 - self.ordered_bits(tz) as u32) {
            Some(max) => max,
            None => 0,
        }
    }
}

impl fmt::Display for ValueType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::F64 => "f64",
        })
    }
}

impl TryFrom<u8> for ValueType {
    type Error = FormatError;

    fn try_from(value: u8) -> Result<Self, FormatError> {
        Self::ALL
            .get(usize::from(value))
            .copied()
            .ok_or(FormatError::UnknownValueType(value))
    }
}

/// How bin symbols map to ordered values. The discriminant is the value stored on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TableKind {
    /// The implicit 65-bin power-of-two table. The wire carries no `lowers` or `ebits`.
    Pow2 = 0,
    /// An explicit table of `1..=256` bins carried in `lowers` and `ebits`.
    Explicit = 1,
}

impl TryFrom<u8> for TableKind {
    type Error = FormatError;

    fn try_from(value: u8) -> Result<Self, FormatError> {
        match value {
            0 => Ok(Self::Pow2),
            1 => Ok(Self::Explicit),
            _ => Err(FormatError::UnknownTableKind(value)),
        }
    }
}

/// How remainders are laid out in `raw_bits`. The discriminant is the value stored on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Layout {
    /// Four interleaved LSB-first lanes per block, with `u32` lane offsets.
    Interleaved4 = 0,
}

impl TryFrom<u8> for Layout {
    type Error = FormatError;

    fn try_from(value: u8) -> Result<Self, FormatError> {
        match value {
            0 => Ok(Self::Interleaved4),
            _ => Err(FormatError::UnknownLayout(value)),
        }
    }
}

/// A rule in `FORMAT.md` that an encoded column breaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FormatError {
    /// The value type discriminant is not defined.
    UnknownValueType(u8),
    /// The table kind discriminant is not defined.
    UnknownTableKind(u8),
    /// The layout discriminant is not defined.
    UnknownLayout(u8),
    /// Feature bits that this reader does not know are set.
    UnknownFeatures(u64),
    /// `block_size` is zero or not a multiple of four.
    InvalidBlockSize(u32),
    /// `tz` is larger than the value type's mantissa width.
    InvalidTz {
        /// The column's value type.
        value_type: ValueType,
        /// The stored shift.
        tz: u8,
    },
    /// The `Pow2` table is used with a float type or a nonzero `tz`.
    Pow2NotAllowed(ValueType),
    /// The `Pow2` table is used with a non-empty `lowers` or `ebits`.
    Pow2TableNotEmpty,
    /// An explicit table has no bins.
    EmptyTable,
    /// An explicit table has more than [`MAX_BINS`] bins.
    TooManyBins(usize),
    /// `lowers` and `ebits` have different lengths.
    TableLengthMismatch {
        /// Length of `lowers`.
        lowers: usize,
        /// Length of `ebits`.
        ebits: usize,
    },
    /// `lowers[bin]` is not greater than `lowers[bin - 1]`.
    LowersNotIncreasing {
        /// The first bin out of order.
        bin: usize,
    },
    /// `ebits[bin]` is wider than the ordered values of the column.
    BinTooWide {
        /// The bin.
        bin: usize,
        /// Its width.
        ebits: u8,
    },
    /// `lowers[bin]` is larger than any ordered value of the column.
    LowerOutOfRange {
        /// The bin.
        bin: usize,
    },
    /// A row's bin ID is not in the table, or too large for the value type.
    SymbolOutOfRange {
        /// The row.
        row: usize,
        /// Its bin ID.
        symbol: u8,
    },
    /// Exactly one of `raw_lane_offsets` and `raw_bits` is empty, or they are present for an
    /// empty column.
    BuffersMismatch,
    /// The remainder buffers are empty, but a row's bin has remainder bits.
    MissingRemainders {
        /// The first such row.
        row: usize,
    },
    /// `raw_lane_offsets` has the wrong length for the number of blocks.
    LaneOffsetsLength {
        /// Required length in bytes.
        expected: usize,
        /// Stored length in bytes.
        actual: usize,
    },
    /// A lane does not start where the previous one ends, or its length does not match the
    /// widths of its rows.
    LaneOffset {
        /// The block.
        block: usize,
        /// The lane.
        lane: usize,
    },
    /// `raw_bits` is shorter than the last lane plus [`RAW_BITS_SLACK`].
    RawBitsTooShort {
        /// Required length in bytes.
        required: usize,
        /// Stored length in bytes.
        actual: usize,
    },
    /// The lanes end at a bit position that does not fit in this target's `usize`, which only
    /// happens on 32-bit targets, from 512 MiB. The column may be valid elsewhere.
    RawBitsTooLong {
        /// End of the last lane in bytes.
        end: u32,
    },
    /// A decoded row lies outside its bin or outside the value type.
    ValueOutOfRange {
        /// The first such row.
        row: usize,
    },
    /// A typed decoder was called for a column of another type.
    WrongValueType(ValueType),
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UnknownValueType(v) => write!(f, "unknown value type {v}"),
            Self::UnknownTableKind(v) => write!(f, "unknown table kind {v}"),
            Self::UnknownLayout(v) => write!(f, "unknown layout {v}"),
            Self::UnknownFeatures(bits) => write!(f, "unknown feature bits {bits:#x}"),
            Self::InvalidBlockSize(size) => {
                write!(f, "block size {size} is not a positive multiple of 4")
            }
            Self::InvalidTz { value_type, tz } => {
                write!(f, "tz {tz} is too large for {value_type}")
            }
            Self::Pow2NotAllowed(value_type) => {
                write!(
                    f,
                    "the Pow2 table needs an integer type and tz 0, not {value_type}"
                )
            }
            Self::Pow2TableNotEmpty => write!(f, "the Pow2 table must not carry lowers or ebits"),
            Self::EmptyTable => write!(f, "an explicit table needs at least one bin"),
            Self::TooManyBins(n) => write!(f, "{n} bins exceed the limit of {MAX_BINS}"),
            Self::TableLengthMismatch { lowers, ebits } => {
                write!(f, "{lowers} lowers but {ebits} ebits")
            }
            Self::LowersNotIncreasing { bin } => write!(f, "lowers[{bin}] is not increasing"),
            Self::BinTooWide { bin, ebits } => write!(f, "ebits[{bin}] = {ebits} is too wide"),
            Self::LowerOutOfRange { bin } => write!(f, "lowers[{bin}] is out of range"),
            Self::SymbolOutOfRange { row, symbol } => {
                write!(f, "row {row} has bin ID {symbol} outside the table")
            }
            Self::BuffersMismatch => {
                write!(
                    f,
                    "raw_lane_offsets and raw_bits must be both empty or both present"
                )
            }
            Self::MissingRemainders { row } => {
                write!(f, "row {row} needs remainder bits but raw_bits is empty")
            }
            Self::LaneOffsetsLength { expected, actual } => {
                write!(
                    f,
                    "raw_lane_offsets has {actual} bytes, expected {expected}"
                )
            }
            Self::LaneOffset { block, lane } => {
                write!(
                    f,
                    "lane {lane} of block {block} has the wrong offset or length"
                )
            }
            Self::RawBitsTooShort { required, actual } => {
                write!(f, "raw_bits has {actual} bytes, needs {required}")
            }
            Self::RawBitsTooLong { end } => {
                write!(f, "raw_bits has {end} lane bytes, too many for this target")
            }
            Self::ValueOutOfRange { row } => write!(f, "row {row} decodes outside its bin"),
            Self::WrongValueType(value_type) => {
                write!(f, "the column holds {value_type}")
            }
        }
    }
}

impl core::error::Error for FormatError {}

/// Borrowed metadata and streams of one encoded column, as a host container stores them.
///
/// `bin_ids` holds one ID per row, starting at the first row of block `0`.
#[derive(Debug, Clone, Copy)]
pub struct BinnedParts<'a> {
    /// Logical type of the column.
    pub value_type: ValueType,
    /// Bin table kind.
    pub table: TableKind,
    /// Remainder layout.
    pub layout: Layout,
    /// Rows per block: a positive multiple of four.
    pub block_size: u32,
    /// `FloatQuant` trailing-zero shift (`0` for integers).
    pub tz: u8,
    /// Feature bits. Format v1 defines none.
    pub features: u64,
    /// Explicit bin lower bounds (empty for `Pow2`).
    pub lowers: &'a [u64],
    /// Explicit bin widths (empty for `Pow2`).
    pub ebits: &'a [u8],
    /// One bin ID per row.
    pub bin_ids: &'a [u8],
    /// Little-endian `u32` lane offsets.
    pub raw_lane_offsets: &'a [u8],
    /// Interleaved remainder bits followed by [`RAW_BITS_SLACK`] bytes.
    pub raw_bits: &'a [u8],
}

impl<'a> BinnedParts<'a> {
    /// Checks every rule of format v1 that holds without decoding remainders.
    ///
    /// This reads every bin ID once. On success the column decodes without `unsafe`.
    ///
    /// # Errors
    ///
    /// Returns the first rule that the column breaks.
    pub fn validate(&self) -> Result<Validated<'a>, FormatError> {
        let unknown = self.features & !KNOWN_FEATURES;
        if unknown != 0 {
            return Err(FormatError::UnknownFeatures(unknown));
        }
        let Layout::Interleaved4 = self.layout;
        if self.block_size == 0 || !self.block_size.is_multiple_of(4) {
            return Err(FormatError::InvalidBlockSize(self.block_size));
        }
        let value_type = self.value_type;
        if self.tz > value_type.max_tz() {
            return Err(FormatError::InvalidTz {
                value_type,
                tz: self.tz,
            });
        }
        let (lowers, ebits, max_symbol): (&[u64], &[u8], u8) = match self.table {
            TableKind::Pow2 => {
                if value_type.is_float() || self.tz != 0 {
                    return Err(FormatError::Pow2NotAllowed(value_type));
                }
                if !self.lowers.is_empty() || !self.ebits.is_empty() {
                    return Err(FormatError::Pow2TableNotEmpty);
                }
                // Bin `w` ends at `2^w - 1`; non-negative signed values end at `2^(w-1) - 1`.
                let width = value_type.bit_width();
                let max_symbol = width - u8::from(value_type.is_signed_int());
                (&POW2_LOWERS, &POW2_EBITS, max_symbol)
            }
            TableKind::Explicit => {
                self.check_explicit_table()?;
                (self.lowers, self.ebits, (self.lowers.len() - 1) as u8)
            }
        };

        let n = self.bin_ids.len();
        let has_buffers = !self.raw_lane_offsets.is_empty() || !self.raw_bits.is_empty();
        if has_buffers && (n == 0 || self.raw_lane_offsets.is_empty() || self.raw_bits.is_empty()) {
            return Err(FormatError::BuffersMismatch);
        }
        let max_ebits = self.validate_streams(ebits, max_symbol, has_buffers)?;

        Ok(Validated {
            parts: *self,
            luts: DecodeLuts::from_slices(lowers, ebits),
            max_ebits,
            has_buffers,
        })
    }

    fn validate_streams(
        &self,
        ebits: &[u8],
        max_symbol: u8,
        has_buffers: bool,
    ) -> Result<u8, FormatError> {
        let check_symbol = |row: usize, symbol: u8| {
            if symbol > max_symbol {
                Err(FormatError::SymbolOutOfRange { row, symbol })
            } else {
                Ok(ebits[usize::from(symbol)])
            }
        };
        let mut eb_table = [0u8; 256];
        if self.table == TableKind::Explicit {
            eb_table[..ebits.len()].copy_from_slice(ebits);
        }
        let bin_count = usize::from(max_symbol) + 1;

        let mut max_ebits = 0;
        if has_buffers {
            let block = self.block_size as usize;
            let num_blocks = self.bin_ids.len().div_ceil(block);
            // Saturate, as no slice is `usize::MAX` bytes long.
            let expected = num_blocks.saturating_mul(16).saturating_add(4);
            if self.raw_lane_offsets.len() != expected {
                return Err(FormatError::LaneOffsetsLength {
                    expected,
                    actual: self.raw_lane_offsets.len(),
                });
            }
            let (offsets, _) = self.raw_lane_offsets.as_chunks::<4>();
            let lane_offset = |index: usize| u32::from_le_bytes(offsets[index]);
            let mut end = 0u32;
            for (b, syms) in self.bin_ids.chunks(block).enumerate() {
                let (lane_bits, block_max_sym, block_max_ebits) = match self.table {
                    TableKind::Pow2 => scan_block_pow2(syms),
                    TableKind::Explicit => scan_block_table(syms, &eb_table, bin_count),
                };
                if block_max_sym > max_symbol {
                    for (i, &symbol) in syms.iter().enumerate() {
                        check_symbol(b * block + i, symbol)?;
                    }
                }
                max_ebits = max_ebits.max(block_max_ebits);
                for (lane, bits_in_lane) in lane_bits.into_iter().enumerate() {
                    let start = lane_offset(4 * b + lane);
                    let next = lane_offset(4 * b + lane + 1);
                    let lane_end = u64::from(start) + bits_in_lane.div_ceil(8);
                    if start != end || u64::from(next) != lane_end {
                        return Err(FormatError::LaneOffset { block: b, lane });
                    }
                    end = next;
                }
            }
            let required = (end as usize).saturating_add(RAW_BITS_SLACK);
            if self.raw_bits.len() < required {
                return Err(FormatError::RawBitsTooShort {
                    required,
                    actual: self.raw_bits.len(),
                });
            }
            // The decoders address `raw_bits` with `usize` bit positions.
            if (end as usize).checked_mul(8).is_none() {
                return Err(FormatError::RawBitsTooLong { end });
            }
        } else {
            let (_, max_sym, block_max_ebits) = match self.table {
                TableKind::Pow2 => scan_block_pow2(self.bin_ids),
                TableKind::Explicit => scan_block_table(self.bin_ids, &eb_table, bin_count),
            };
            if max_sym > max_symbol || block_max_ebits != 0 {
                for (row, &symbol) in self.bin_ids.iter().enumerate() {
                    if check_symbol(row, symbol)? != 0 {
                        return Err(FormatError::MissingRemainders { row });
                    }
                }
            }
        }
        Ok(max_ebits)
    }

    fn check_explicit_table(&self) -> Result<(), FormatError> {
        let (lowers, ebits) = (self.lowers, self.ebits);
        if lowers.is_empty() {
            return Err(FormatError::EmptyTable);
        }
        if lowers.len() > MAX_BINS {
            return Err(FormatError::TooManyBins(lowers.len()));
        }
        if lowers.len() != ebits.len() {
            return Err(FormatError::TableLengthMismatch {
                lowers: lowers.len(),
                ebits: ebits.len(),
            });
        }
        let bits = self.value_type.ordered_bits(self.tz);
        let max = self.value_type.max_ordered(self.tz);
        for (bin, (&lower, &width)) in lowers.iter().zip(ebits).enumerate() {
            if width > bits {
                return Err(FormatError::BinTooWide { bin, ebits: width });
            }
            if lower > max {
                return Err(FormatError::LowerOutOfRange { bin });
            }
            if bin > 0 && lower <= lowers[bin - 1] {
                return Err(FormatError::LowersNotIncreasing { bin });
            }
        }
        Ok(())
    }
}

/// A column that passed [`BinnedParts::validate`] and decodes without `unsafe`.
pub struct Validated<'a> {
    parts: BinnedParts<'a>,
    luts: DecodeLuts,
    max_ebits: u8,
    has_buffers: bool,
}

fn sign_extend(x: u64, width: u8) -> i64 {
    let shift = 64 - u32::from(width);
    ((x << shift) as i64) >> shift
}

impl<'a> Validated<'a> {
    /// The validated parts.
    #[must_use]
    pub fn parts(&self) -> &BinnedParts<'a> {
        &self.parts
    }

    /// Number of rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.parts.bin_ids.len()
    }

    /// `true` when the column has no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.parts.bin_ids.is_empty()
    }

    /// Largest remainder width of any row.
    #[must_use]
    pub fn max_ebits(&self) -> u8 {
        self.max_ebits
    }

    /// Decodes every row to its ordered `u64` value `q = lowers[bin] + remainder`.
    ///
    /// The sum wraps on overflow; [`Validated::check_values`] rejects such rows.
    #[must_use]
    pub fn decode_ordered(&self) -> Vec<u64> {
        let parts = &self.parts;
        let mut out = vec![0u64; parts.bin_ids.len()];
        let block = parts.block_size as usize;
        for (b, (syms, dst)) in parts
            .bin_ids
            .chunks(block)
            .zip(out.chunks_mut(block))
            .enumerate()
        {
            let offsets = if self.has_buffers {
                read_lane_offsets(parts.raw_lane_offsets, b)
            } else {
                [0; 4]
            };
            // SAFETY: `validate` checked that every bin ID is in the table, that each lane's
            // offsets match the widths of its rows, and that `RAW_BITS_SLACK` bytes follow the
            // last lane. Without buffers every width, and so `max_ebits`, is zero.
            unsafe {
                unpack_block_4way_u64(
                    syms,
                    offsets,
                    parts.raw_bits,
                    &self.luts,
                    self.max_ebits,
                    dst,
                );
            }
        }
        out
    }

    /// Checks the per-row rules: each value lies in its bin without wrapping, below the next
    /// bin's lower bound, and within the value type.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueOutOfRange`] for the first row that breaks a rule.
    pub fn check_values(&self) -> Result<(), FormatError> {
        let parts = &self.parts;
        let max = parts.value_type.max_ordered(parts.tz);
        let explicit = parts.table == TableKind::Explicit;
        for (row, (q, &symbol)) in self
            .decode_ordered()
            .into_iter()
            .zip(parts.bin_ids)
            .enumerate()
        {
            let bin = usize::from(symbol);
            let below_next = !explicit || parts.lowers.get(bin + 1).is_none_or(|&next| q < next);
            if q < self.luts.lo[bin] || q > max || !below_next {
                return Err(FormatError::ValueOutOfRange { row });
            }
        }
        Ok(())
    }

    /// Decodes a `u8`, `u16`, `u32` or `u64` column.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::WrongValueType`] for any other value type.
    pub fn decode_u64(&self) -> Result<Vec<u64>, FormatError> {
        let value_type = self.parts.value_type;
        if value_type.is_float() || value_type.is_signed_int() {
            return Err(FormatError::WrongValueType(value_type));
        }
        Ok(self.decode_ordered())
    }

    /// Decodes an `i8`, `i16`, `i32` or `i64` column.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::WrongValueType`] for any other value type.
    pub fn decode_i64(&self) -> Result<Vec<i64>, FormatError> {
        let value_type = self.parts.value_type;
        if !value_type.is_signed_int() {
            return Err(FormatError::WrongValueType(value_type));
        }
        if value_type == ValueType::I64 && self.parts.table == TableKind::Explicit {
            let parts = &self.parts;
            let mut out = vec![0i64; parts.bin_ids.len()];
            let block = parts.block_size as usize;
            for (b, (syms, dst)) in parts
                .bin_ids
                .chunks(block)
                .zip(out.chunks_mut(block))
                .enumerate()
            {
                let offsets = if self.has_buffers {
                    read_lane_offsets(parts.raw_lane_offsets, b)
                } else {
                    [0; 4]
                };
                // SAFETY: `validate` verified bin IDs, lane offsets, and trailing slack.
                unsafe {
                    unpack_block_4way_i64(
                        syms,
                        offsets,
                        parts.raw_bits,
                        &self.luts,
                        self.max_ebits,
                        dst,
                    );
                }
            }
            return Ok(out);
        }
        let width = value_type.bit_width();
        // Explicit tables flip the sign bit; `Pow2` holds non-negative values unchanged.
        let flip = match self.parts.table {
            TableKind::Explicit => 1u64 << (width - 1),
            TableKind::Pow2 => 0,
        };
        Ok(self
            .decode_ordered()
            .into_iter()
            .map(|q| sign_extend(q ^ flip, width))
            .collect())
    }

    /// Decodes an `f64` column.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::WrongValueType`] for any other value type.
    pub fn decode_f64(&self) -> Result<Vec<f64>, FormatError> {
        if self.parts.value_type != ValueType::F64 {
            return Err(FormatError::WrongValueType(self.parts.value_type));
        }
        let parts = &self.parts;
        let mut out = vec![0.0f64; parts.bin_ids.len()];
        let block = parts.block_size as usize;
        for (b, (syms, dst)) in parts
            .bin_ids
            .chunks(block)
            .zip(out.chunks_mut(block))
            .enumerate()
        {
            let offsets = if self.has_buffers {
                read_lane_offsets(parts.raw_lane_offsets, b)
            } else {
                [0; 4]
            };
            // SAFETY: `validate` verified bin IDs, lane offsets, slack, and `tz <= 52`.
            unsafe {
                unpack_block_4way_f64(
                    syms,
                    offsets,
                    parts.raw_bits,
                    &self.luts,
                    self.max_ebits,
                    parts.tz,
                    dst,
                );
            }
        }
        Ok(out)
    }

    /// Decodes an `f32` column.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::WrongValueType`] for any other value type.
    pub fn decode_f32(&self) -> Result<Vec<f32>, FormatError> {
        if self.parts.value_type != ValueType::F32 {
            return Err(FormatError::WrongValueType(self.parts.value_type));
        }
        let parts = &self.parts;
        let mut out = vec![0.0f32; parts.bin_ids.len()];
        let block = parts.block_size as usize;
        for (b, (syms, dst)) in parts
            .bin_ids
            .chunks(block)
            .zip(out.chunks_mut(block))
            .enumerate()
        {
            let offsets = if self.has_buffers {
                read_lane_offsets(parts.raw_lane_offsets, b)
            } else {
                [0; 4]
            };
            // SAFETY: `validate` verified bin IDs, lane offsets, slack, and `tz <= 23`.
            unsafe {
                unpack_block_4way_f32(
                    syms,
                    offsets,
                    parts.raw_bits,
                    &self.luts,
                    self.max_ebits,
                    parts.tz,
                    dst,
                );
            }
        }
        Ok(out)
    }

    /// Decodes an `f16` column to its binary16 bit patterns.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::WrongValueType`] for any other value type.
    pub fn decode_f16_bits(&self) -> Result<Vec<u16>, FormatError> {
        if self.parts.value_type != ValueType::F16 {
            return Err(FormatError::WrongValueType(self.parts.value_type));
        }
        let tz = self.parts.tz;
        let (width_mask, top_bit) = (u16::MAX >> tz, 1u16 << (15 - tz));
        Ok(self
            .decode_ordered()
            .into_iter()
            .map(|q| ordered_quant_to_f16_bits(q, tz, width_mask, top_bit))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::*;
    use crate::encode_f64_learned;
    use crate::encode_i64_learned;
    use crate::encode_u64_learned;
    use crate::encode_u64_pow2;

    /// A valid empty `Pow2` column, as a base for struct updates.
    const EMPTY: BinnedParts<'static> = BinnedParts {
        value_type: ValueType::U64,
        table: TableKind::Pow2,
        layout: Layout::Interleaved4,
        block_size: 8,
        tz: 0,
        features: 0,
        lowers: &[],
        ebits: &[],
        bin_ids: &[],
        raw_lane_offsets: &[],
        raw_bits: &[],
    };

    /// Validates `parts` structurally and row by row.
    #[track_caller]
    fn validated(parts: BinnedParts<'_>) -> Validated<'_> {
        let col = parts.validate().unwrap();
        col.check_values().unwrap();
        col
    }

    #[track_caller]
    fn check_rejected(parts: BinnedParts<'_>, err: FormatError) {
        assert_eq!(parts.validate().err(), Some(err));
    }

    #[test]
    fn wire_discriminants_round_trip() {
        for (i, value_type) in ValueType::ALL.into_iter().enumerate() {
            assert_eq!(value_type as usize, i);
            assert_eq!(ValueType::try_from(i as u8), Ok(value_type));
        }
        assert_eq!(
            ValueType::try_from(11),
            Err(FormatError::UnknownValueType(11))
        );
        assert_eq!(TableKind::try_from(1), Ok(TableKind::Explicit));
        assert_eq!(
            TableKind::try_from(2),
            Err(FormatError::UnknownTableKind(2))
        );
        assert_eq!(Layout::try_from(1), Err(FormatError::UnknownLayout(1)));
    }

    #[test]
    fn encoders_produce_valid_columns() {
        let u: Vec<u64> = (0..1_000u64)
            .map(|i| (i * 7919) % 5000 + (i % 3) * (1 << 40))
            .collect();
        let i: Vec<i64> = u.iter().map(|&x| x as i64 - 2_500).collect();
        let f: Vec<f64> = u.iter().map(|&x| x as f64 * 0.25).collect();
        for block in [4, 8, 64] {
            let pow2 = encode_u64_pow2(&u, block);
            let col = validated(pow2.parts(ValueType::U64, block as u32));
            assert_eq!(col.decode_u64().unwrap(), u);

            let learned = encode_u64_learned(&u, block);
            let col = validated(learned.parts(ValueType::U64, block as u32));
            assert_eq!(col.decode_u64().unwrap(), u);

            let signed = encode_i64_learned(&i, block);
            let col = validated(signed.parts(ValueType::I64, block as u32));
            assert_eq!(col.decode_i64().unwrap(), i);

            let float = encode_f64_learned(&f, block);
            let col = validated(float.parts(ValueType::F64, block as u32));
            let bits: Vec<_> = col
                .decode_f64()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect();
            assert_eq!(bits, f.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            assert_eq!(
                col.decode_u64().map(|_| ()),
                Err(FormatError::WrongValueType(ValueType::F64))
            );
        }
    }

    #[test]
    fn rejects_bad_metadata() {
        assert!(EMPTY.validate().is_ok());
        check_rejected(
            BinnedParts {
                features: 2,
                ..EMPTY
            },
            FormatError::UnknownFeatures(2),
        );
        check_rejected(
            BinnedParts {
                block_size: 6,
                ..EMPTY
            },
            FormatError::InvalidBlockSize(6),
        );
        check_rejected(
            BinnedParts {
                block_size: 0,
                ..EMPTY
            },
            FormatError::InvalidBlockSize(0),
        );
        check_rejected(
            BinnedParts { tz: 1, ..EMPTY },
            FormatError::InvalidTz {
                value_type: ValueType::U64,
                tz: 1,
            },
        );
        check_rejected(
            BinnedParts {
                value_type: ValueType::F32,
                ..EMPTY
            },
            FormatError::Pow2NotAllowed(ValueType::F32),
        );
        check_rejected(
            BinnedParts {
                lowers: &[0],
                ..EMPTY
            },
            FormatError::Pow2TableNotEmpty,
        );
    }

    #[test]
    fn rejects_bad_explicit_tables() {
        let explicit = BinnedParts {
            table: TableKind::Explicit,
            lowers: &[0, 10],
            ebits: &[3, 2],
            ..EMPTY
        };
        assert!(explicit.validate().is_ok());
        check_rejected(
            BinnedParts {
                lowers: &[],
                ebits: &[],
                ..explicit
            },
            FormatError::EmptyTable,
        );
        check_rejected(
            BinnedParts {
                ebits: &[3],
                ..explicit
            },
            FormatError::TableLengthMismatch {
                lowers: 2,
                ebits: 1,
            },
        );
        check_rejected(
            BinnedParts {
                lowers: &[10, 10],
                ..explicit
            },
            FormatError::LowersNotIncreasing { bin: 1 },
        );
        check_rejected(
            BinnedParts {
                value_type: ValueType::U8,
                ebits: &[3, 9],
                ..explicit
            },
            FormatError::BinTooWide { bin: 1, ebits: 9 },
        );
        check_rejected(
            BinnedParts {
                value_type: ValueType::U8,
                lowers: &[0, 256],
                ..explicit
            },
            FormatError::LowerOutOfRange { bin: 1 },
        );
        let many = vec![0u8; 257];
        let lowers: Vec<u64> = (0..257).collect();
        check_rejected(
            BinnedParts {
                lowers: &lowers,
                ebits: &many,
                ..explicit
            },
            FormatError::TooManyBins(257),
        );
    }

    #[test]
    fn rejects_bad_streams() {
        let values = [13u64, 5, 8, 0, 3, 2, 6, 1, 1];
        let enc = encode_u64_pow2(&values, 8);
        let parts = enc.parts(ValueType::U64, 8);
        assert!(parts.validate().is_ok());

        let mut ids = enc.bin_ids.clone();
        ids[2] = 65;
        check_rejected(
            BinnedParts {
                bin_ids: &ids,
                ..parts
            },
            FormatError::SymbolOutOfRange { row: 2, symbol: 65 },
        );
        // Row 2 moves from a 3-bit bin to a 7-bit bin, so lane 2 needs another byte.
        ids[2] = 8;
        check_rejected(
            BinnedParts {
                bin_ids: &ids,
                ..parts
            },
            FormatError::LaneOffset { block: 0, lane: 2 },
        );
        check_rejected(
            BinnedParts {
                raw_bits: &[],
                ..parts
            },
            FormatError::BuffersMismatch,
        );
        check_rejected(
            BinnedParts {
                raw_lane_offsets: &enc.raw_lane_offsets[4..],
                ..parts
            },
            FormatError::LaneOffsetsLength {
                expected: 36,
                actual: 32,
            },
        );
        let short = &enc.raw_bits[..enc.raw_bits.len() - 1];
        assert!(matches!(
            BinnedParts {
                raw_bits: short,
                ..parts
            }
            .validate()
            .err(),
            Some(FormatError::RawBitsTooShort { .. })
        ));
        check_rejected(
            BinnedParts {
                raw_lane_offsets: &[],
                raw_bits: &[],
                ..parts
            },
            FormatError::MissingRemainders { row: 0 },
        );
    }

    #[test]
    fn check_values_rejects_rows_past_the_next_bin() {
        // Bin 0 is [0, 8) by width but [0, 5) by the next lower bound.
        let lowers = [0u64, 5];
        let ebits = [3u8, 0];
        let (ids, offsets, raw) =
            crate::pack::pack_4way_from_ordered(&[1, 5, 4, 0], &lowers, &ebits, 4);
        let parts = BinnedParts {
            table: TableKind::Explicit,
            block_size: 4,
            lowers: &lowers,
            ebits: &ebits,
            bin_ids: &ids,
            raw_lane_offsets: &offsets,
            raw_bits: &raw,
            ..EMPTY
        };
        validated(parts);
        // Row 2 holds 4 in bin 0. Move it to 6 by setting the high remainder bit.
        let mut raw = raw.clone();
        raw[usize::from(offsets[8])] |= 0b010;
        let col = BinnedParts {
            raw_bits: &raw,
            ..parts
        }
        .validate()
        .unwrap();
        assert_eq!(col.decode_ordered()[2], 6);
        assert_eq!(
            col.check_values(),
            Err(FormatError::ValueOutOfRange { row: 2 })
        );
    }
}
