// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Scratch lanes, offsets and padding for both encoding strategies.

use alloc::vec;
use alloc::vec::Vec;

const SLACK: usize = 16;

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
            self.offsets
                .extend_from_slice(&(self.raw.len() as u32).to_le_bytes());
            self.raw.extend_from_slice(&self.lanes[i][..bytes]);
            self.dirty[i] = bytes + SLACK;
        }
    }

    pub(crate) fn finish(mut self) -> (Vec<u8>, Vec<u8>) {
        self.offsets
            .extend_from_slice(&(self.raw.len() as u32).to_le_bytes());
        self.raw.resize(self.raw.len() + SLACK, 0);
        (self.offsets, self.raw)
    }
}
