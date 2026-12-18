// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Process-level probe for the clustered `i64` `CodSpeed` workload.

use std::hint::black_box;
use std::time::Instant;

use binned::DEFAULT_BLOCK_SIZE;
use binned::DecodeLuts;
use binned::encode_i64_learned;
use binned::read_lane_offsets;
use binned::unpack_block_4way_i64;
use pivco::ByteOptions;
use pivco::compress_bytes;
use pivco::decompress_bytes;
use rand::Rng;
use rand::SeedableRng as _;
use rand::rngs::StdRng;

const ROWS: usize = 65_536;
fn gen_i64_clustered() -> Vec<i64> {
    let mut rng = StdRng::seed_from_u64(43);
    (0..ROWS)
        .map(|_| match rng.random_range(0..4u32) {
            0 => -1_000_000 + rng.random_range(0..1024),
            1 => 0,
            2 => 500_000 + rng.random_range(0..4096),
            _ => 10_000_000 + rng.random_range(0..256),
        })
        .collect()
}

fn median_ns(mut run: impl FnMut()) -> u128 {
    let mut ns = Vec::with_capacity(1000);
    for _ in 0..100 {
        run();
    }
    for _ in 0..1000 {
        let start = Instant::now();
        run();
        ns.push(start.elapsed().as_nanos());
    }
    ns.sort_unstable();
    u128::midpoint(ns[499], ns[500])
}

fn main() {
    let input = gen_i64_clustered();
    let enc = encode_i64_learned(&input, DEFAULT_BLOCK_SIZE);
    let opts = ByteOptions::pha().with_block_size(DEFAULT_BLOCK_SIZE);
    let packed = compress_bytes(&enc.bin_ids, opts).expect("compress ids");
    let symbols = || decompress_bytes(black_box(&packed)).expect("decode ids");
    let ids = symbols();
    assert_eq!(ids, enc.bin_ids);
    let luts = DecodeLuts::from_slices(&enc.lowers, &enc.ebits);
    let mut out = vec![0i64; ROWS];
    let unpack = |ids: &[u8], out: &mut [i64]| {
        for (b, (syms, dst)) in ids
            .chunks(DEFAULT_BLOCK_SIZE)
            .zip(out.chunks_mut(DEFAULT_BLOCK_SIZE))
            .enumerate()
        {
            let offs = read_lane_offsets(&enc.raw_lane_offsets, b);
            // SAFETY: These are matching blocks from the encoder, including its 16-byte padding.
            unsafe {
                unpack_block_4way_i64(syms, offs, &enc.raw_bits, &luts, enc.max_ebits, dst);
            }
        }
        black_box(out);
    };
    unpack(&ids, &mut out);
    assert_eq!(out, input);
    let sym = median_ns(|| {
        black_box(symbols());
    });
    let raw = median_ns(|| unpack(black_box(&ids), &mut out));
    let both = median_ns(|| unpack(&symbols(), &mut out));
    assert_eq!(out, input);
    println!("{sym} {raw} {both}");
}
