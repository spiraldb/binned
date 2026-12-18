// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Change how often we learn a bin table, keeping the four-lane block size,
//! column-wide float transform and PHA block size fixed.

use std::time::Instant;

use binned::{
    DEFAULT_BLOCK_SIZE, DecodeLuts, EncodedBinned, encode_u64_learned, pack_4way_from_ordered,
};
use pivco::{ByteOptions, compress_bytes, decompress_bytes};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;

use super::{Experiment, Samples, median, native, output_bits};
use crate::grid::Case;

pub(crate) const HEADER: &str = "input\tbackend\trows\tblock\tspan\tcompact\ttables\tbins\ttable_bytes\toffset_bytes\traw_bytes\tid_bytes\ttotal_bytes\tbpv\tencode_ns\tevict_mib\tsamples\tns_per_row";

// Eliminate unused gap bins and make each remaining range just wide enough
// for the values actually present. Apply the same operation at every span.
fn tighten(e: &mut EncodedBinned, ordered: &[u64], block: usize) {
    let mut ranges = [(u64::MAX, 0); 256];
    for (&id, &v) in e.bin_ids.iter().zip(ordered) {
        let (lo, hi) = &mut ranges[usize::from(id)];
        *lo = (*lo).min(v);
        *hi = (*hi).max(v);
    }
    (e.lowers, e.ebits) = ranges
        .into_iter()
        .filter(|&(a, b)| a <= b)
        .map(|(a, b)| (a, (64 - (b - a).leading_zeros()) as u8))
        .unzip();
    e.max_ebits = e.ebits.iter().copied().max().unwrap_or(0);
    (e.bin_ids, e.raw_lane_offsets, e.raw_bits) =
        pack_4way_from_ordered(ordered, &e.lowers, &e.ebits, block);
}

struct Plan {
    groups: Vec<Case>,
    span: usize,
    compact: bool,
    id_bytes: usize,
    encode_ns: u128,
    samples: Samples,
}

impl Plan {
    fn new(c: &Case, span: usize, compact: bool) -> Self {
        let mut groups = Vec::new();
        let mut encode_ns = 0;
        let mut ids = Vec::with_capacity(c.ordered.len());
        for values in c.ordered.chunks(span) {
            let start = Instant::now();
            let mut e = encode_u64_learned(values, c.block);
            if compact {
                tighten(&mut e, values, c.block);
            }
            e.tz = c.encoded.tz;
            encode_ns += start.elapsed().as_nanos();
            ids.extend_from_slice(&e.bin_ids);
            groups.push(Case {
                ordered: values.to_vec(),
                encoded: e,
                block: c.block,
                output: c.output,
            });
        }
        if !compact && groups.len() == 1 {
            assert!(groups[0].encoded == c.encoded);
        }
        // Preserve a single ID stream across all groups, including when
        // the same ID means different things in adjacent blocks.
        let bytes =
            compress_bytes(&ids, ByteOptions::pha().with_block_size(DEFAULT_BLOCK_SIZE)).unwrap();
        assert_eq!(decompress_bytes(&bytes).unwrap(), ids);
        Self {
            groups,
            span,
            compact,
            id_bytes: bytes.len(),
            encode_ns,
            samples: Samples::default(),
        }
    }

    fn decode(groups: &[Case], span: usize, out: &mut [u64]) {
        for (c, dst) in groups.iter().zip(out.chunks_mut(span)) {
            let e = &c.encoded;
            let lut = DecodeLuts::from_slices(&e.lowers, &e.ebits);
            native(c, &lut, None, None, dst);
        }
    }

    fn print(&mut self, name: &str, n: usize, exp: &Experiment) {
        let mut bins = 0;
        let mut offsets = 0;
        let mut raw = 0;
        for group in &self.groups {
            let e = &group.encoded;
            bins += e.lowers.len();
            offsets += e.raw_lane_offsets.len();
            raw += e.raw_bits.len().saturating_sub(16);
        }
        // Same header allowance as the column benchmark, applied once per
        // group to cover the directory, table length and width metadata.
        let table = 16 * self.groups.len() + 9 * bins;
        let total = table + offsets + raw + self.id_bytes;
        println!(
            "{name}\t{}\t{n}\t{}\t{}\t{}\t{}\t{bins}\t{table}\t{offsets}\t{raw}\t{}\t{total}\t{}\t{}\t{}\t{}\t{}",
            crate::backend(),
            self.groups[0].block,
            self.span,
            self.compact,
            self.groups.len(),
            self.id_bytes,
            8. * total as f64 / n as f64,
            self.encode_ns,
            exp.eviction.len() >> 20,
            self.samples.ns.len(),
            median(&mut self.samples.ns)
        );
    }
}

pub(crate) fn report(exp: &mut Experiment, name: &str, c: &Case) {
    let n = c.ordered.len();
    let blocks = n.div_ceil(c.block);
    let mut plans = Vec::new();
    let mut out = vec![0; n];
    for count in [1, 2, 4, 8, 16]
        .into_iter()
        .filter(|&s| s < blocks)
        .chain([blocks])
    {
        for compact in [false, true] {
            let plan = Plan::new(c, count * c.block, compact);
            for (v, &q) in out.iter_mut().zip(&c.ordered) {
                *v = !output_bits(c, q);
            }
            Plan::decode(&plan.groups, plan.span, &mut out);
            for (&v, &q) in out.iter().zip(&c.ordered) {
                assert_eq!(v, output_bits(c, q), "{name}, {count} blocks per table");
            }
            plans.push(plan);
        }
    }
    let mut rng = StdRng::seed_from_u64(73);
    let mut order: Vec<_> = (0..plans.len()).collect();
    for _ in 0..exp.rounds {
        order.shuffle(&mut rng);
        for &i in order.iter().chain(order.iter().rev()) {
            let p = &mut plans[i];
            p.samples.record(
                &mut |dst| Plan::decode(&p.groups, p.span, dst),
                &mut out,
                &mut exp.eviction,
            );
        }
    }
    for p in &mut plans {
        p.print(name, n, exp);
    }
}

// Same 2,048 keys and histogram, either 64 distinct keys per block or shuffled.
pub(crate) fn locality_pair(mut visit: impl FnMut(&str, &[u64])) {
    let mut rng = StdRng::seed_from_u64(42);
    let mut values: Vec<_> = (0..32 * DEFAULT_BLOCK_SIZE)
        .map(|i| {
            let key = (i / DEFAULT_BLOCK_SIZE) * 64 + i % 64;
            (key as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        })
        .collect();
    for chunk in values.chunks_mut(DEFAULT_BLOCK_SIZE) {
        chunk.shuffle(&mut rng);
    }
    visit("locality/clustered", &values);
    values.shuffle(&mut rng);
    visit("locality/shuffled", &values);
}

#[cfg(test)]
mod tests {
    use super::*;
    use binned::cost::Output;

    #[test]
    fn local_tables_can_reuse_ids_for_different_values() {
        let mut ordered = vec![10; DEFAULT_BLOCK_SIZE];
        ordered.extend([1000; DEFAULT_BLOCK_SIZE]);
        ordered.extend([0, 1, u64::MAX]);
        let c = Case {
            encoded: encode_u64_learned(&ordered, DEFAULT_BLOCK_SIZE),
            ordered,
            block: DEFAULT_BLOCK_SIZE,
            output: Output::U64,
        };
        for compact in [false, true] {
            let plan = Plan::new(&c, DEFAULT_BLOCK_SIZE, compact);
            assert_eq!(plan.groups.len(), 3);
            assert_eq!(
                plan.groups[0].encoded.bin_ids,
                plan.groups[1].encoded.bin_ids
            );
            assert_ne!(plan.groups[0].encoded.lowers, plan.groups[1].encoded.lowers);
            let mut out = vec![0; c.ordered.len()];
            Plan::decode(&plan.groups, plan.span, &mut out);
            assert_eq!(out, c.ordered);
        }
    }
}
