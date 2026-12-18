// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Round-robin lanes. Keep the production tail convention for the four-lane control.

use binned::DecodeLuts;

use crate::grid::Case;

pub(super) struct Lanes<'a, const N: usize> {
    case: &'a Case,
    lut: &'a DecodeLuts,
    starts: Vec<u32>,
    data: Vec<u8>,
}

impl<'a, const N: usize> Lanes<'a, N> {
    pub(super) fn pack(c: &'a Case, lut: &'a DecodeLuts) -> Self {
        let mut starts = Vec::new();
        let mut data = Vec::new();
        if c.encoded.max_ebits != 0 {
            for (ids, values) in c
                .encoded
                .bin_ids
                .chunks(c.block)
                .zip(c.ordered.chunks(c.block))
            {
                let full = ids.len() / N * N;
                for lane in 0..N {
                    starts.push(u32::try_from(data.len()).unwrap());
                    let mut pending = 0_u128;
                    let mut bits = 0;
                    let tail = if lane == 0 {
                        full..ids.len()
                    } else {
                        full..full
                    };
                    for i in (lane..full).step_by(N).chain(tail) {
                        let id = usize::from(ids[i]);
                        let delta = values[i] - lut.lo[id];
                        assert!(delta <= lut.mask[id]);
                        pending |= u128::from(delta) << bits;
                        bits += lut.eb[id];
                        while bits >= 8 {
                            data.push(pending as u8);
                            pending >>= 8;
                            bits -= 8;
                        }
                    }
                    if bits != 0 {
                        data.push(pending as u8);
                    }
                }
            }
            starts.push(u32::try_from(data.len()).unwrap());
            data.resize(data.len() + 16, 0);
        }
        if N == 4 {
            assert_eq!(data, c.encoded.raw_bits);
            assert!(
                starts.iter().flat_map(|x| x.to_le_bytes()).eq(c
                    .encoded
                    .raw_lane_offsets
                    .iter()
                    .copied())
            );
        }
        Self {
            case: c,
            lut,
            starts,
            data,
        }
    }

    pub(super) fn bytes(&self) -> usize {
        self.starts.len() * 4 + self.data.len().saturating_sub(16)
    }

    pub(super) fn decode(&self, out: &mut [u64], convert: impl Fn(u64) -> u64 + Copy) {
        let c = self.case;
        let lut = self.lut;
        match c.encoded.max_ebits {
            0 => {
                for (&id, v) in c.encoded.bin_ids.iter().zip(out) {
                    *v = convert(lut.lo[usize::from(id)]);
                }
            }
            1..=57 => self.unpack::<false>(out, convert),
            _ => self.unpack::<true>(out, convert),
        }
    }

    fn unpack<const WIDE: bool>(&self, out: &mut [u64], convert: impl Fn(u64) -> u64 + Copy) {
        let c = self.case;
        let lut = self.lut;
        for ((ids, dst), starts) in c
            .encoded
            .bin_ids
            .chunks(c.block)
            .zip(out.chunks_mut(c.block))
            .zip(self.starts.as_chunks::<N>().0)
        {
            let mut bits: [usize; N] = core::array::from_fn(|i| starts[i] as usize * 8);
            let mut extract = |lane: usize, id: u8| {
                let id = usize::from(id);
                let at = bits[lane];
                bits[lane] += usize::from(lut.eb[id]);
                // SAFETY: Only called on this case's own packed lanes. Each pointer
                // starts within a lane or at its end and we append 16 readable bytes.
                let word = unsafe {
                    let p = self.data.as_ptr().add(at >> 3);
                    if WIDE {
                        (u128::from_le(p.cast::<u128>().read_unaligned()) >> (at & 7)) as u64
                    } else {
                        u64::from_le(p.cast::<u64>().read_unaligned()) >> (at & 7)
                    }
                };
                convert(lut.lo[id].wrapping_add(word & lut.mask[id]))
            };
            let (groups, tail) = ids.as_chunks::<N>();
            let (values, rest) = dst.as_chunks_mut::<N>();
            for (group, slots) in groups.iter().zip(values) {
                for i in 0..N {
                    slots[i] = extract(i, group[i]);
                }
            }
            for (&id, v) in tail.iter().zip(rest) {
                *v = extract(0, id);
            }
        }
    }
}
