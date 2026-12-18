// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! One stream per nonzero width, in ascending order. Group lengths are
//! per-block u16 counts. A block offset indexes the first packed u64.

use binned::DecodeLuts;
use fastlanes::BitPacking;

use crate::grid::Case;

pub(super) struct ByWidth {
    widths: Vec<usize>,
    starts: Vec<u32>,
    counts: Vec<u16>,
    words: Vec<u64>,
}

impl ByWidth {
    pub(super) fn pack(c: &Case, lut: &DecodeLuts) -> Self {
        let peak = c.encoded.max_ebits;
        let widths: Vec<_> = (1..=peak)
            .filter(|w| lut.eb.contains(w))
            .map(usize::from)
            .collect();
        let mut starts = Vec::new();
        let mut counts = Vec::new();
        let mut words = Vec::new();
        if !widths.is_empty() {
            let mut buckets: [Vec<u64>; 65] = core::array::from_fn(|_| Vec::new());
            for (ids, values) in c
                .encoded
                .bin_ids
                .chunks(c.block)
                .zip(c.ordered.chunks(c.block))
            {
                starts.push(u32::try_from(words.len()).unwrap());
                for (&id, &value) in ids.iter().zip(values) {
                    let id = usize::from(id);
                    let w = usize::from(lut.eb[id]);
                    if w != 0 {
                        buckets[w].push(value - lut.lo[id]);
                    }
                }
                for &w in &widths {
                    let bucket = &mut buckets[w];
                    counts.push(u16::try_from(bucket.len()).unwrap());
                    let (groups, tail) = bucket.as_chunks::<1024>();
                    for group in groups {
                        let base = words.len();
                        words.resize(base + 16 * w, 0);
                        // SAFETY: 1024 values of width w in 1..=64, exactly 16*w words.
                        unsafe { u64::unchecked_pack(w, group, &mut words[base..]) };
                    }
                    let mut pending = 0_u128;
                    let mut bits = 0;
                    for &delta in tail {
                        pending |= u128::from(delta) << bits;
                        bits += w;
                        if bits >= 64 {
                            words.push(pending as u64);
                            pending >>= 64;
                            bits -= 64;
                        }
                    }
                    if bits != 0 {
                        words.push(pending as u64);
                    }
                    bucket.clear();
                }
            }
            starts.push(u32::try_from(words.len()).unwrap());
            // One readable word beyond the last packed tail for cross-word loads.
            words.push(0);
        }
        Self {
            widths,
            starts,
            counts,
            words,
        }
    }

    pub(super) fn bytes(&self) -> usize {
        // Width list derived from the shared bin table.
        self.starts.len() * 4 + self.counts.len() * 2 + self.words.len().saturating_sub(1) * 8
    }

    pub(super) fn decode(
        &self,
        c: &Case,
        lut: &DecodeLuts,
        scratch: &mut [u64],
        out: &mut [u64],
        convert: impl Fn(u64) -> u64,
    ) {
        if self.widths.is_empty() {
            for (&id, value) in c.encoded.bin_ids.iter().zip(out) {
                *value = convert(lut.lo[usize::from(id)]);
            }
            return;
        }
        let mut cursors = [0; 65];
        scratch[0] = 0;
        for (b, (ids, dst)) in c
            .encoded
            .bin_ids
            .chunks(c.block)
            .zip(out.chunks_mut(c.block))
            .enumerate()
        {
            let mut pos = self.starts[b] as usize;
            let mut end = 1;
            let counts = &self.counts[b * self.widths.len()..];
            for (&w, &count) in self.widths.iter().zip(counts) {
                cursors[w] = end;
                let start = end;
                end += usize::from(count);
                let (blocks, tail) = scratch[start..end].as_chunks_mut::<1024>();
                for block in blocks {
                    let packed = &self.words[pos..pos + 16 * w];
                    // SAFETY: w in 1..=64, packed has 16*w words and block has 1024 slots.
                    unsafe { u64::unchecked_unpack(w, packed, block) };
                    pos += 16 * w;
                }
                // Each tail field has a known position independent of the
                // previous value. Include the next word for straddling fields.
                let mask = u64::MAX >> (64 - w);
                let len = (tail.len() * w).div_ceil(64);
                let input = &self.words[pos..=pos + len];
                for (i, v) in tail.iter_mut().enumerate() {
                    let at = i * w;
                    let low = u128::from(input[at / 64]);
                    let high = u128::from(input[at / 64 + 1]);
                    *v = ((low | (high << 64)) >> (at % 64)) as u64 & mask;
                }
                pos += len;
            }
            debug_assert_eq!(self.starts[b + 1] as usize, pos);
            for (&id, v) in ids.iter().zip(dst) {
                let id = usize::from(id);
                let w = usize::from(lut.eb[id]);
                let delta = scratch[cursors[w]];
                cursors[w] += usize::from(w != 0);
                *v = convert(lut.lo[id].wrapping_add(delta));
            }
        }
    }
}
