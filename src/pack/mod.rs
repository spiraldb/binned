// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! 4-way interleaved branchless `raw_bits` packing and unpacking.

pub(crate) mod decode;
mod scalar;
mod writer;

pub use decode::DecodeLuts;
pub use decode::read_lane_offsets;
pub use decode::unpack_block_4way_f32;
pub use decode::unpack_block_4way_f64;
pub use decode::unpack_block_4way_i16;
pub use decode::unpack_block_4way_i32;
pub use decode::unpack_block_4way_i64;
pub use decode::unpack_block_4way_u16;
pub use decode::unpack_block_4way_u32;
pub use decode::unpack_block_4way_u64;
pub use scalar::pack_4way_from_ordered;
pub use scalar::pack_4way_streaming;
pub(crate) use scalar::write_bits_u128;
pub(crate) use writer::LaneWriter;

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::pack_4way_from_ordered;
    use super::pack_4way_streaming;
    use crate::pow2::POW2_EBITS;
    use crate::pow2::POW2_LOWERS;

    /// Packs `values` through the streaming entry point.
    pub(super) fn pack_streamed(
        values: &[u64],
        lowers: &[u64],
        widths: &[u8],
        block: usize,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        pack_4way_streaming(values.len(), lowers, widths, block, |i, dst| {
            dst.copy_from_slice(&values[i..i + dst.len()]);
        })
    }

    /// Values for bins starting at 0 and 1, with widths 0 and `width`. They
    /// include runs in the zero-width bin and both extremes of the wide one.
    pub(super) fn two_bin_values(len: u64, width: u8) -> Vec<u64> {
        let mask = u64::MAX >> (64 - width);
        (0..len)
            .map(|i| match i % 9 {
                0..=2 => 0,
                3 => mask,
                4 => mask.saturating_add(1),
                _ => i.wrapping_mul(0x9e37_79b9_7f4a_7c15) & mask,
            })
            .collect()
    }

    #[test]
    fn seven_rows_put_the_last_three_remainders_in_lane_zero() {
        let (ids, offsets, raw) =
            pack_4way_from_ordered(&[13, 5, 8, 0, 3, 2, 6], &POW2_LOWERS, &POW2_EBITS, 7);
        assert_eq!(ids, [4, 3, 4, 0, 2, 2, 3]);
        assert_eq!(offsets, [0u32, 1, 2, 3, 3].map(u32::to_le_bytes).concat());
        assert_eq!(&raw[..3], &[0x4d, 1, 0]);
        assert_eq!(&raw[3..], &[0; 16]);
    }

    #[test]
    fn streaming_matches_borrowed_at_lane_and_block_boundaries() {
        for width in [0, 1, 28, 56, 57, 63, 64] {
            let mask = u64::MAX.checked_shr(64 - width).unwrap_or(0);
            let values: Vec<_> = (0..35u64)
                .map(|i| {
                    if i < 8 {
                        mask
                    } else {
                        i.wrapping_mul(0x9e37_79b9) & mask
                    }
                })
                .collect();
            for len in [0, 1, 2, 3, 7, 8, 9, 10, 11, 15, 16, 17, 35] {
                let input = &values[..len];
                for block in [0, 4, 7, 8, 9, 16, 8192] {
                    let widths = [width as u8];
                    let expected = pack_4way_from_ordered(input, &[0], &widths, block);
                    let actual = pack_streamed(input, &[0], &widths, block);
                    assert_eq!(actual, expected, "width={width} len={len} block={block}");
                    if len == 0 || width == 0 {
                        assert!(actual.1.is_empty() && actual.2.is_empty());
                    }
                }
            }
        }
    }
}
