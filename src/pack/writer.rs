// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Scratch lanes, offsets and padding for both encoding strategies.

use alloc::vec;
use alloc::vec::Vec;

const SLACK: usize = 16;

/// The wire form of a lane boundary `at` bytes into `raw_bits`.
#[inline]
fn lane_offset(at: usize) -> [u8; 4] {
    u32::try_from(at)
        .expect("remainder bits exceed the format's limit of u32::MAX bytes per column")
        .to_le_bytes()
}

/// Reuses scratch space across blocks and writes the four lanes in wire order.
pub(crate) struct LaneWriter {
    lanes: [Vec<u8>; 4],
    dirty: [usize; 4],
    clear: bool,
    offsets: Vec<u8>,
    raw: Vec<u8>,
}

impl LaneWriter {
    pub(crate) fn new(n: usize, block_size: usize, max_ebits: u8) -> Self {
        let blocks = n.div_ceil(block_size);
        // Lane zero takes the whole tail. A shorter final block can need more
        // space than a full block, e.g. 7 values after a block of 8.
        let lane_len = |len: usize| len / 4 + len % 4;
        let capacity = lane_len(block_size.min(n)).max(lane_len(n % block_size));
        let width = usize::from(max_ebits);
        let bytes = (capacity * width).div_ceil(8) + SLACK;
        Self {
            lanes: core::array::from_fn(|_| vec![0; bytes]),
            dirty: [0; 4],
            // Wide writers that use `write_bits_u128` OR remainders into the scratch buffer.
            clear: max_ebits > 56,
            offsets: Vec::with_capacity((blocks * 4 + 1) * 4),
            raw: Vec::with_capacity((n * width).div_ceil(8) + blocks * 4 + SLACK),
        }
    }

    #[inline]
    pub(crate) fn lanes(&mut self) -> [&mut [u8]; 4] {
        if self.clear {
            for (lane, len) in self.lanes.iter_mut().zip(self.dirty) {
                lane[..len].fill(0);
            }
        }
        self.overwrite_lanes()
    }

    /// The caller overwrites every output byte, including partial bytes.
    #[inline]
    pub(crate) fn overwrite_lanes(&mut self) -> [&mut [u8]; 4] {
        self.lanes.each_mut().map(Vec::as_mut_slice)
    }

    #[inline]
    pub(crate) fn append(&mut self, bits: [usize; 4]) {
        for (i, count) in bits.into_iter().enumerate() {
            let bytes = count.div_ceil(8);
            self.offsets.extend_from_slice(&lane_offset(self.raw.len()));
            self.raw.extend_from_slice(&self.lanes[i][..bytes]);
            self.dirty[i] = bytes + SLACK;
        }
    }

    pub(crate) fn finish(mut self) -> (Vec<u8>, Vec<u8>) {
        self.offsets.extend_from_slice(&lane_offset(self.raw.len()));
        self.raw.resize(self.raw.len() + SLACK, 0);
        (self.offsets, self.raw)
    }
}

#[cfg(test)]
mod tests {
    use super::lane_offset;

    #[test]
    fn largest_lane_offset_is_u32_max() {
        assert_eq!(lane_offset(u32::MAX as usize), [0xff; 4]);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    #[should_panic(expected = "u32::MAX bytes")]
    fn lane_offsets_do_not_wrap() {
        let _ = lane_offset(1 << 32);
    }
}
