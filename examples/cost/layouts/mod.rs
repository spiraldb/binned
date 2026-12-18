// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Experimental encodings. All decoders consume the same expanded IDs.
//! No new wire tags or public codec entry points.

mod lanes;
pub(super) mod tables;
mod widths;

use std::hint::black_box;
use std::time::Instant;

use binned::cost::Output;
use binned::{
    DEFAULT_BLOCK_SIZE, DecodeLuts, EncodedBinned, POW2_EBITS, POW2_LOWERS, ordered_quant_to_f64,
    pack_4way_from_ordered, read_lane_offsets, unpack_block_4way_f64, unpack_block_4way_i64,
    unpack_block_4way_u64,
};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};

use super::counters::counters;
use crate::grid::Case;
use lanes::Lanes;
use widths::ByWidth;

// Native four-lane reader, optionally followed by sparse full-value repairs.
// Each exception records its block-local u16 row and ordered u64 value.
struct Hybrid {
    offsets: Vec<u8>,
    raw: Vec<u8>,
    lut: DecodeLuts,
    peak: u8,
    patch_starts: Vec<u32>,
    patches: Vec<u8>,
}

impl Hybrid {
    fn pack(c: &Case, lowers: &[u64], widths: &[u8]) -> Self {
        let mut values = c.ordered.clone();
        let mut patches = Vec::new();
        let mut patch_starts = Vec::new();
        for (ids, block) in c
            .encoded
            .bin_ids
            .chunks(c.block)
            .zip(values.chunks_mut(c.block))
        {
            patch_starts.push(u32::try_from(patches.len()).unwrap());
            for (i, (&id, v)) in ids.iter().zip(block).enumerate() {
                let id = usize::from(id);
                if widths[id] > 57 {
                    patches.extend_from_slice(&u16::try_from(i).unwrap().to_le_bytes());
                    patches.extend_from_slice(&v.to_le_bytes());
                    *v = lowers[id];
                }
            }
        }
        patch_starts.push(u32::try_from(patches.len()).unwrap());
        let narrow: Vec<_> = widths.iter().map(|&w| if w > 57 { 0 } else { w }).collect();
        let peak = narrow.iter().copied().max().unwrap_or(0);
        let (ids, offsets, raw) = pack_4way_from_ordered(&values, lowers, &narrow, c.block);
        assert_eq!(ids, c.encoded.bin_ids);
        Self {
            offsets,
            raw,
            lut: DecodeLuts::from_slices(lowers, &narrow),
            peak,
            patch_starts,
            patches,
        }
    }

    fn bytes(&self) -> usize {
        self.offsets.len()
            + self.raw.len().saturating_sub(16)
            + 4 * self.patch_starts.len()
            + self.patches.len()
    }
}

fn native(
    c: &Case,
    lut: &DecodeLuts,
    hybrid: Option<&Hybrid>,
    peaks: Option<&[u8]>,
    out: &mut [u64],
) {
    let e = &c.encoded;
    debug_assert_eq!(out.len(), e.bin_ids.len());
    let (offsets, raw, table, peak) = match hybrid {
        Some(h) => (&h.offsets, &h.raw, &h.lut, h.peak),
        None => (&e.raw_lane_offsets, &e.raw_bits, lut, e.max_ebits),
    };
    for (b, (ids, dst)) in e
        .bin_ids
        .chunks(c.block)
        .zip(out.chunks_mut(c.block))
        .enumerate()
    {
        let peak = peaks.map_or(peak, |p| p[b]);
        let starts = if peak == 0 {
            [0; 4]
        } else {
            read_lane_offsets(offsets, b)
        };
        // SAFETY: Both streams are packed from these exact IDs, with 16 bytes
        // of slack for nonempty lanes. All three outputs have the same size
        // and alignment and accept all bit patterns. The borrow is exclusive.
        unsafe {
            match c.output {
                Output::U64 => unpack_block_4way_u64(ids, starts, raw, table, peak, dst),
                Output::I64 => unpack_block_4way_i64(
                    ids,
                    starts,
                    raw,
                    table,
                    peak,
                    core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast(), dst.len()),
                ),
                Output::F64 => unpack_block_4way_f64(
                    ids,
                    starts,
                    raw,
                    table,
                    peak,
                    e.tz,
                    core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast(), dst.len()),
                ),
            }
        }
        if let Some(h) = hybrid {
            let entries = &h.patches[h.patch_starts[b] as usize..h.patch_starts[b + 1] as usize];
            for patch in entries.as_chunks::<10>().0 {
                let row = u16::from_le_bytes(patch[..2].try_into().unwrap());
                let value = u64::from_le_bytes(patch[2..].try_into().unwrap());
                dst[usize::from(row)] = output_bits(c, value);
            }
        }
    }
}

fn output_bits(c: &Case, q: u64) -> u64 {
    let t = c.encoded.tz;
    match c.output {
        Output::U64 => q,
        Output::I64 => q ^ (1 << 63),
        Output::F64 => ordered_quant_to_f64(q, t, u64::MAX >> t, 1 << (63 - t)).to_bits(),
    }
}

fn median(samples: &mut [f64]) -> f64 {
    samples.sort_unstable_by(f64::total_cmp);
    let n = samples.len();
    f64::midpoint(samples[(n - 1) / 2], samples[n / 2])
}

#[derive(Default)]
struct Samples {
    ns: Vec<f64>,
    cycles: Vec<f64>,
    instructions: Vec<f64>,
}

impl Samples {
    fn record(&mut self, decode: &mut dyn FnMut(&mut [u64]), out: &mut [u64], eviction: &mut [u8]) {
        let reps = if eviction.is_empty() {
            decode(black_box(out));
            262_144_usize.div_ceil(out.len())
        } else {
            // Touch each line in a separate working set outside the timed section.
            for byte in eviction.iter_mut().step_by(64) {
                *byte = byte.wrapping_add(1);
            }
            black_box(eviction);
            1
        };
        let rows = (reps * out.len()) as f64;
        let before = counters();
        let start = Instant::now();
        for _ in 0..reps {
            decode(black_box(out));
            black_box(&*out);
        }
        let elapsed = start.elapsed();
        let after = counters();
        self.ns.push(elapsed.as_secs_f64() * 1e9 / rows);
        if let (Some([a, b]), Some([x, y])) = (before, after)
            && x > a
            && y > b
        {
            self.cycles.push((x - a) as f64 / rows);
            self.instructions.push((y - b) as f64 / rows);
        }
    }
}

pub(super) struct Experiment {
    pub rounds: usize,
    pub eviction: Vec<u8>,
}

pub(super) const HEADER: &str = "input\tbackend\trows\tblock\tmax_ebits\tlayout\tpatches\tid_bytes\tremainder_bytes\ttotal_bytes\tbpv\tevict_mib\tsamples\tns_per_row\tcycles_per_row\tinstructions_per_row";

impl Experiment {
    pub(super) fn report(&mut self, name: &str, c: &Case, id_bytes: usize) {
        let t = c.encoded.tz;
        match c.output {
            Output::U64 => self.compare(name, c, id_bytes, core::convert::identity),
            Output::I64 => self.compare(name, c, id_bytes, |q| q ^ (1 << 63)),
            Output::F64 => self.compare(name, c, id_bytes, |q| {
                ordered_quant_to_f64(q, t, u64::MAX >> t, 1 << (63 - t)).to_bits()
            }),
        }
    }

    fn compare(
        &mut self,
        name: &str,
        c: &Case,
        id_bytes: usize,
        convert: impl Fn(u64) -> u64 + Copy,
    ) {
        let e = &c.encoded;
        let (lo, eb) = if e.pow2_table {
            (&POW2_LOWERS[..], &POW2_EBITS[..])
        } else {
            (&e.lowers[..], &e.ebits[..])
        };
        let lut = DecodeLuts::from_slices(lo, eb);
        let control = Lanes::<4>::pack(c, &lut);
        let eight = Lanes::<8>::pack(c, &lut);
        let sixteen = Lanes::<16>::pack(c, &lut);
        let widths = ByWidth::pack(c, &lut);
        let mut scratch = vec![0; c.block + 1];
        // A one-byte per-block upper bound isolates the benefit of excluding
        // unused wide bins, without moving any remainder bits.
        let peaks: Vec<u8> = e
            .bin_ids
            .chunks(c.block)
            .map(|ids| {
                ids.iter()
                    .map(|&s| lut.eb[usize::from(s)])
                    .max()
                    .unwrap_or(0)
            })
            .collect();
        let hybrid = (e.max_ebits > 57).then(|| Hybrid::pack(c, lo, eb));
        let base = e.raw_lane_offsets.len() + e.raw_bits.len().saturating_sub(16);
        let sizes = [
            base,
            control.bytes(),
            eight.bytes(),
            sixteen.bytes(),
            widths.bytes(),
            hybrid.as_ref().map_or(base, Hybrid::bytes),
            base + peaks.len(),
        ];
        let names = [
            "native4", "control4", "lanes8", "lanes16", "widths", "hybrid57", "bounds4",
        ];
        let mut run = |index: usize, out: &mut [u64]| match index {
            0 => native(c, &lut, None, None, out),
            1 => control.decode(out, convert),
            2 => eight.decode(out, convert),
            3 => sixteen.decode(out, convert),
            4 => widths.decode(c, &lut, &mut scratch, out, convert),
            5 => native(c, &lut, hybrid.as_ref(), None, out),
            6 => native(c, &lut, None, Some(&peaks), out),
            _ => unreachable!(),
        };
        let n = c.ordered.len();
        assert_eq!(n, e.bin_ids.len());
        let mut out = vec![0; n];
        let mut stats: [Samples; 7] = core::array::from_fn(|_| Samples::default());
        for (i, layout) in names.iter().enumerate() {
            for (v, &q) in out.iter_mut().zip(&c.ordered) {
                *v = !output_bits(c, q);
            }
            run(i, &mut out);
            for (row, (&v, &q)) in out.iter().zip(&c.ordered).enumerate() {
                assert_eq!(v, output_bits(c, q), "{name} {layout} row {row}");
            }
        }
        let mut rng = StdRng::seed_from_u64(73);
        let mut order = [0, 1, 2, 3, 4, 5, 6];
        for _ in 0..self.rounds {
            order.shuffle(&mut rng);
            for &i in order.iter().chain(order.iter().rev()) {
                stats[i].record(&mut |dst| run(i, dst), &mut out, &mut self.eviction);
            }
        }
        for (i, s) in stats.iter_mut().enumerate() {
            if s.ns.is_empty() {
                continue;
            }
            let total = 16 + 9 * e.lowers.len() + id_bytes + sizes[i];
            let patches = if i == 5 {
                hybrid.as_ref().map_or(0, |h| h.patches.len() / 10)
            } else {
                0
            };
            let metric = |v: &mut [f64]| {
                if v.is_empty() {
                    String::from("NA")
                } else {
                    median(v).to_string()
                }
            };
            println!(
                "{name}\t{}\t{n}\t{}\t{}\t{}\t{patches}\t{id_bytes}\t{}\t{total}\t{}\t{}\t{}\t{}\t{}\t{}",
                crate::backend(),
                c.block,
                e.max_ebits,
                names[i],
                sizes[i],
                8. * total as f64 / n as f64,
                self.eviction.len() >> 20,
                s.ns.len(),
                median(&mut s.ns),
                metric(&mut s.cycles),
                metric(&mut s.instructions)
            );
        }
    }
}

// Keep ordinary values fixed and replace a nested subset with 63-bit
// remainders. Both patterns put the same number of exceptions in the column.
pub(super) fn exceptions(mut visit: impl FnMut(&str, &Case)) {
    let n = 32 * DEFAULT_BLOCK_SIZE;
    let mut rng = StdRng::seed_from_u64(42);
    let mut random: Vec<_> = (0..n).collect();
    random.shuffle(&mut rng);
    let clustered: Vec<_> = (0..n)
        .map(|i| (i % DEFAULT_BLOCK_SIZE) * 32 + i / DEFAULT_BLOCK_SIZE)
        .collect();
    let bits: Vec<u64> = (0..n).map(|_| rng.random()).collect();
    for (w, output) in [(16, Output::U64), (48, Output::F64)] {
        let mut lowers: Vec<u64> = (0..127).map(|i| i << w).collect();
        lowers.push(1 << 63);
        let mut ebits = vec![w; 127];
        ebits.push(63);
        for (pattern, ranks) in [("random", &random), ("clustered", &clustered)] {
            for per_block in [0, 1, 8, 32, 64, 128, 256, 512, 1024, 2048, 4096] {
                let ordered: Vec<_> = bits
                    .iter()
                    .zip(ranks)
                    .map(|(&v, &rank)| {
                        if rank < per_block * 32 {
                            v | (1 << 63)
                        } else {
                            v % (127_u64 << w)
                        }
                    })
                    .collect();
                let case = explicit(ordered, &lowers, &ebits, DEFAULT_BLOCK_SIZE, output, 0);
                visit(&format!("exceptions/{w}/{pattern}/{per_block}"), &case);
            }
        }
    }
}

fn explicit(
    ordered: Vec<u64>,
    lowers: &[u64],
    ebits: &[u8],
    block: usize,
    output: Output,
    tz: u8,
) -> Case {
    let (bin_ids, raw_lane_offsets, raw_bits) =
        pack_4way_from_ordered(&ordered, lowers, ebits, block);
    Case {
        ordered,
        block,
        output,
        encoded: EncodedBinned {
            bin_ids,
            raw_lane_offsets,
            raw_bits,
            lowers: lowers.to_vec(),
            ebits: ebits.to_vec(),
            max_ebits: ebits.iter().copied().max().unwrap(),
            pow2_table: false,
            tz,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verify(c: &Case) {
        // Zero timing rounds still validates every decoder and native byte identity.
        Experiment {
            rounds: 0,
            eviction: Vec::new(),
        }
        .report("test", c, 0);
    }

    #[test]
    fn all_widths_fastlanes_and_tails() {
        for w in 0..=64 {
            let mask = u64::MAX.checked_shr(64 - u32::from(w)).unwrap_or(0);
            let ordered = (0..2085_u64)
                .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15) & mask)
                .collect();
            verify(&explicit(ordered, &[0], &[w], 1031, Output::U64, 0));
        }
    }

    #[test]
    fn patch_positions_and_mixed_lanes() {
        for output in [Output::I64, Output::F64] {
            for block in [1, 3, 4, 7, 8, 15, 16, 17, 31, 128, 257, 8192] {
                let ordered = (0..413)
                    .map(|i| [0, 1, 2, 3, 7, 1 << 25, 1 << 59, (1 << 60) - 1, 1 << 60][i % 9])
                    .collect();
                let c = explicit(
                    ordered,
                    &[0, 1, 3, 1 << 25],
                    &[0, 1, 25, 60],
                    block,
                    output,
                    3,
                );
                let h = Hybrid::pack(&c, &c.encoded.lowers, &c.encoded.ebits);
                assert_eq!(
                    h.patches.len(),
                    10 * c.ordered.iter().filter(|&&x| x >= 1 << 25).count()
                );
                assert_eq!(h.peak, 25);
                verify(&c);
            }
        }
    }

    #[test]
    fn pow2_and_dictionary() {
        let ordered = vec![0, 1, 2, 7, 255, u64::MAX, 1 << 62, 0, 1, 1];
        let encoded = binned::encode_u64_pow2(&ordered, 7);
        verify(&Case {
            ordered,
            encoded,
            block: 7,
            output: Output::U64,
        });
        verify(&explicit(
            vec![100, 0, 0, 100, 0],
            &[0, 100],
            &[0, 0],
            4,
            Output::F64,
            0,
        ));
    }
}
