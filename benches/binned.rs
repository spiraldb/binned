// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Divan / `CodSpeed` microbenchmarks for `binned` encode and 4-way interleaved decode.

#![allow(clippy::cast_possible_truncation, clippy::unwrap_used)]

use binned::DEFAULT_BLOCK_SIZE;
use binned::DecodeLuts;
use binned::POW2_EBITS;
use binned::POW2_LOWERS;
use binned::encode_f64_learned;
use binned::encode_i64_learned;
use binned::encode_u64_learned;
use binned::encode_u64_pow2;
use binned::read_lane_offsets;
use binned::unpack_block_4way_f64;
use binned::unpack_block_4way_i64;
use binned::unpack_block_4way_u64;
use divan::Bencher;
use pivco::ByteOptions;
use pivco::compress_bytes;
use pivco::decompress_bytes;
use rand::Rng;
use rand::SeedableRng as _;
use rand::rngs::StdRng;

fn main() {
    divan::main();
}

const ROWS: usize = 65_536;

fn gen_u64_skewed() -> Vec<u64> {
    let mut rng = StdRng::seed_from_u64(42);
    (0..ROWS)
        .map(|_| match rng.random_range(0..100u32) {
            0..60 => 0,
            60..85 => rng.random_range(1..16),
            85..95 => rng.random_range(16..4096),
            _ => rng.random_range(4096..1_000_000),
        })
        .collect()
}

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

fn gen_f64_multimodal() -> Vec<f64> {
    let mut rng = StdRng::seed_from_u64(44);
    (0..ROWS)
        .map(|_| match rng.random_range(0..4u32) {
            0 => 0.0,
            1 => 100.0 + f64::from(rng.random_range(0..10_000u32)) * 0.01,
            2 => -50.0 + f64::from(rng.random_range(0..1000u32)) * 0.001,
            _ => 1_000_000.0 + f64::from(rng.random_range(0..500u32)),
        })
        .collect()
}

#[divan::bench(name = concat!("u64_pow2_encode", env!("BINNED_BENCH_SUFFIX")))]
fn u64_pow2_encode(bencher: Bencher) {
    let input = gen_u64_skewed();
    bencher
        .counter(divan::counter::BytesCount::new(input.len() * 8))
        .bench_local(|| {
            divan::black_box(encode_u64_pow2(
                divan::black_box(&input),
                DEFAULT_BLOCK_SIZE,
            ))
        });
}

#[divan::bench(name = concat!("u64_pow2_decode", env!("BINNED_BENCH_SUFFIX")))]
fn u64_pow2_decode(bencher: Bencher) {
    let input = gen_u64_skewed();
    let enc = encode_u64_pow2(&input, DEFAULT_BLOCK_SIZE);
    let luts = DecodeLuts::from_slices(&POW2_LOWERS, &POW2_EBITS);
    let mut out = vec![0u64; input.len()];
    bencher
        .counter(divan::counter::BytesCount::new(input.len() * 8))
        .bench_local(|| {
            for (b, (syms, dst)) in enc
                .bin_ids
                .chunks(DEFAULT_BLOCK_SIZE)
                .zip(out.chunks_mut(DEFAULT_BLOCK_SIZE))
                .enumerate()
            {
                let offs = read_lane_offsets(&enc.raw_lane_offsets, b);
                // SAFETY: `encode_u64_pow2` appends 16B trailing slack.
                unsafe {
                    unpack_block_4way_u64(syms, offs, &enc.raw_bits, &luts, enc.max_ebits, dst);
                }
            }
            divan::black_box(&out);
        });
}

#[divan::bench(name = concat!("u64_learned_encode", env!("BINNED_BENCH_SUFFIX")))]
fn u64_learned_encode(bencher: Bencher) {
    let input = gen_u64_skewed();
    bencher
        .counter(divan::counter::BytesCount::new(input.len() * 8))
        .bench_local(|| {
            divan::black_box(encode_u64_learned(
                divan::black_box(&input),
                DEFAULT_BLOCK_SIZE,
            ))
        });
}

#[divan::bench(name = concat!("i64_learned_decode", env!("BINNED_BENCH_SUFFIX")))]
fn i64_learned_decode(bencher: Bencher) {
    let input = gen_i64_clustered();
    let enc = encode_i64_learned(&input, DEFAULT_BLOCK_SIZE);
    let luts = DecodeLuts::from_slices(&enc.lowers, &enc.ebits);
    let mut out = vec![0i64; input.len()];
    bencher
        .counter(divan::counter::BytesCount::new(input.len() * 8))
        .bench_local(|| {
            for (b, (syms, dst)) in enc
                .bin_ids
                .chunks(DEFAULT_BLOCK_SIZE)
                .zip(out.chunks_mut(DEFAULT_BLOCK_SIZE))
                .enumerate()
            {
                let offs = read_lane_offsets(&enc.raw_lane_offsets, b);
                // SAFETY: `encode_i64_learned` appends 16B trailing slack.
                unsafe {
                    unpack_block_4way_i64(syms, offs, &enc.raw_bits, &luts, enc.max_ebits, dst);
                }
            }
            divan::black_box(&out);
        });
}

#[divan::bench(name = concat!("f64_learned_decode", env!("BINNED_BENCH_SUFFIX")))]
fn f64_learned_decode(bencher: Bencher) {
    let input = gen_f64_multimodal();
    let enc = encode_f64_learned(&input, DEFAULT_BLOCK_SIZE);
    let luts = DecodeLuts::from_slices(&enc.lowers, &enc.ebits);
    let mut out = vec![0.0f64; input.len()];
    bencher
        .counter(divan::counter::BytesCount::new(input.len() * 8))
        .bench_local(|| {
            for (b, (syms, dst)) in enc
                .bin_ids
                .chunks(DEFAULT_BLOCK_SIZE)
                .zip(out.chunks_mut(DEFAULT_BLOCK_SIZE))
                .enumerate()
            {
                let offs = read_lane_offsets(&enc.raw_lane_offsets, b);
                // SAFETY: `encode_f64_learned` appends 16B trailing slack.
                unsafe {
                    unpack_block_4way_f64(
                        syms,
                        offs,
                        &enc.raw_bits,
                        &luts,
                        enc.max_ebits,
                        enc.tz,
                        dst,
                    );
                }
            }
            divan::black_box(&out);
        });
}

#[divan::bench(name = concat!("u64_pow2_pivco_encode", env!("BINNED_BENCH_SUFFIX")))]
fn u64_pow2_pivco_encode(bencher: Bencher) {
    let input = gen_u64_skewed();
    let opts = ByteOptions::pha().with_block_size(DEFAULT_BLOCK_SIZE);
    bencher
        .counter(divan::counter::BytesCount::new(input.len() * 8))
        .bench_local(|| {
            let enc = encode_u64_pow2(divan::black_box(&input), DEFAULT_BLOCK_SIZE);
            let syms = compress_bytes(&enc.bin_ids, opts).unwrap();
            divan::black_box((enc, syms))
        });
}

#[divan::bench(name = concat!("u64_pow2_pivco_decode", env!("BINNED_BENCH_SUFFIX")))]
fn u64_pow2_pivco_decode(bencher: Bencher) {
    let input = gen_u64_skewed();
    let opts = ByteOptions::pha().with_block_size(DEFAULT_BLOCK_SIZE);
    let enc = encode_u64_pow2(&input, DEFAULT_BLOCK_SIZE);
    let compressed_syms = compress_bytes(&enc.bin_ids, opts).unwrap();
    let luts = DecodeLuts::from_slices(&POW2_LOWERS, &POW2_EBITS);
    let mut out = vec![0u64; input.len()];
    bencher
        .counter(divan::counter::BytesCount::new(input.len() * 8))
        .bench_local(|| {
            let syms_all = decompress_bytes(divan::black_box(&compressed_syms)).unwrap();
            for (b, (syms, dst)) in syms_all
                .chunks(DEFAULT_BLOCK_SIZE)
                .zip(out.chunks_mut(DEFAULT_BLOCK_SIZE))
                .enumerate()
            {
                let offs = read_lane_offsets(&enc.raw_lane_offsets, b);
                // SAFETY: `encode_u64_pow2` appends 16B trailing slack.
                unsafe {
                    unpack_block_4way_u64(syms, offs, &enc.raw_bits, &luts, enc.max_ebits, dst);
                }
            }
            divan::black_box(&out);
        });
}

#[divan::bench(name = concat!("i64_learned_pivco_encode", env!("BINNED_BENCH_SUFFIX")))]
fn i64_learned_pivco_encode(bencher: Bencher) {
    let input = gen_i64_clustered();
    let opts = ByteOptions::pha().with_block_size(DEFAULT_BLOCK_SIZE);
    bencher
        .counter(divan::counter::BytesCount::new(input.len() * 8))
        .bench_local(|| {
            let enc = encode_i64_learned(divan::black_box(&input), DEFAULT_BLOCK_SIZE);
            let syms = compress_bytes(&enc.bin_ids, opts).unwrap();
            divan::black_box((enc, syms))
        });
}

#[divan::bench(name = concat!("i64_learned_pivco_decode", env!("BINNED_BENCH_SUFFIX")))]
fn i64_learned_pivco_decode(bencher: Bencher) {
    let input = gen_i64_clustered();
    let opts = ByteOptions::pha().with_block_size(DEFAULT_BLOCK_SIZE);
    let enc = encode_i64_learned(&input, DEFAULT_BLOCK_SIZE);
    let compressed_syms = compress_bytes(&enc.bin_ids, opts).unwrap();
    let luts = DecodeLuts::from_slices(&enc.lowers, &enc.ebits);
    let mut out = vec![0i64; input.len()];
    bencher
        .counter(divan::counter::BytesCount::new(input.len() * 8))
        .bench_local(|| {
            let syms_all = decompress_bytes(divan::black_box(&compressed_syms)).unwrap();
            for (b, (syms, dst)) in syms_all
                .chunks(DEFAULT_BLOCK_SIZE)
                .zip(out.chunks_mut(DEFAULT_BLOCK_SIZE))
                .enumerate()
            {
                let offs = read_lane_offsets(&enc.raw_lane_offsets, b);
                // SAFETY: `encode_i64_learned` appends 16B trailing slack.
                unsafe {
                    unpack_block_4way_i64(syms, offs, &enc.raw_bits, &luts, enc.max_ebits, dst);
                }
            }
            divan::black_box(&out);
        });
}

#[divan::bench(name = concat!("f64_learned_pivco_encode", env!("BINNED_BENCH_SUFFIX")))]
fn f64_learned_pivco_encode(bencher: Bencher) {
    let input = gen_f64_multimodal();
    let opts = ByteOptions::pha().with_block_size(DEFAULT_BLOCK_SIZE);
    bencher
        .counter(divan::counter::BytesCount::new(input.len() * 8))
        .bench_local(|| {
            let enc = encode_f64_learned(divan::black_box(&input), DEFAULT_BLOCK_SIZE);
            let syms = compress_bytes(&enc.bin_ids, opts).unwrap();
            divan::black_box((enc, syms))
        });
}

#[divan::bench(name = concat!("f64_learned_pivco_decode", env!("BINNED_BENCH_SUFFIX")))]
fn f64_learned_pivco_decode(bencher: Bencher) {
    let input = gen_f64_multimodal();
    let opts = ByteOptions::pha().with_block_size(DEFAULT_BLOCK_SIZE);
    let enc = encode_f64_learned(&input, DEFAULT_BLOCK_SIZE);
    let compressed_syms = compress_bytes(&enc.bin_ids, opts).unwrap();
    let luts = DecodeLuts::from_slices(&enc.lowers, &enc.ebits);
    let mut out = vec![0.0f64; input.len()];
    bencher
        .counter(divan::counter::BytesCount::new(input.len() * 8))
        .bench_local(|| {
            let syms_all = decompress_bytes(divan::black_box(&compressed_syms)).unwrap();
            for (b, (syms, dst)) in syms_all
                .chunks(DEFAULT_BLOCK_SIZE)
                .zip(out.chunks_mut(DEFAULT_BLOCK_SIZE))
                .enumerate()
            {
                let offs = read_lane_offsets(&enc.raw_lane_offsets, b);
                // SAFETY: `encode_f64_learned` appends 16B trailing slack.
                unsafe {
                    unpack_block_4way_f64(
                        syms,
                        offs,
                        &enc.raw_bits,
                        &luts,
                        enc.max_ebits,
                        enc.tz,
                        dst,
                    );
                }
            }
            divan::black_box(&out);
        });
}
