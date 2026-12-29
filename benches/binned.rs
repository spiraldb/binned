// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Divan / `CodSpeed` microbenchmarks for `binned` encode and 4-way interleaved decode.

use binned::DEFAULT_BLOCK_SIZE;
use binned::DecodeLuts;
use binned::POW2_EBITS;
use binned::POW2_LOWERS;
use binned::ValueType;
use binned::encode_f32_learned;
use binned::encode_f64_learned;
use binned::encode_u64_learned;
use binned::encode_u64_pow2;
use binned::pack_4way_from_ordered;
use binned::read_lane_offsets;
use binned::unpack_block_4way_f32;
use binned::unpack_block_4way_f64;
use binned::unpack_block_4way_i16;
use binned::unpack_block_4way_i32;
use binned::unpack_block_4way_i64;
use binned::unpack_block_4way_u16;
use binned::unpack_block_4way_u32;
use binned::unpack_block_4way_u64;
use divan::Bencher;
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

#[divan::bench(name = concat!("f32_learned_decode", env!("BINNED_BENCH_SUFFIX")))]
fn f32_learned_decode(bencher: Bencher) {
    let input: Vec<f32> = gen_f64_multimodal().into_iter().map(|x| x as f32).collect();
    let enc = encode_f32_learned(&input, DEFAULT_BLOCK_SIZE);
    let luts = DecodeLuts::from_slices(&enc.lowers, &enc.ebits);
    let mut out = vec![0.0f32; input.len()];
    bencher
        .counter(divan::counter::BytesCount::new(input.len() * 4))
        .bench_local(|| {
            for (b, (syms, dst)) in enc
                .bin_ids
                .chunks(DEFAULT_BLOCK_SIZE)
                .zip(out.chunks_mut(DEFAULT_BLOCK_SIZE))
                .enumerate()
            {
                let offs = read_lane_offsets(&enc.raw_lane_offsets, b);
                // SAFETY: `encode_f32_learned` appends 16B trailing slack.
                unsafe {
                    unpack_block_4way_f32(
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

/// Benchmarks the structural checks a reader runs before decoding an untrusted column.
fn bench_validate(bencher: Bencher, block_size: usize) {
    let input = gen_u64_skewed();
    let enc = encode_u64_learned(&input, block_size);
    let parts = enc.parts(ValueType::U64, block_size as u32);
    assert!(parts.validate().is_ok());
    bencher
        .counter(divan::counter::ItemsCount::new(input.len()))
        .bench_local(|| divan::black_box(divan::black_box(&parts).validate().is_ok()));
}

#[divan::bench(name = concat!("validate_block8192", env!("BINNED_BENCH_SUFFIX")))]
fn validate_block8192(bencher: Bencher) {
    bench_validate(bencher, DEFAULT_BLOCK_SIZE);
}

/// Small blocks also exercise the lane offset checks, which run once per block.
#[divan::bench(name = concat!("validate_block64", env!("BINNED_BENCH_SUFFIX")))]
fn validate_block64(bencher: Bencher) {
    bench_validate(bencher, 64);
}

/// The widest remainder in the grid, which every kernel takes.
const GRID_MAX_EBITS: u32 = 12;

/// A block table for the decode grid: the Pow2 rule, or an explicit table of this many bins.
#[derive(Clone, Copy)]
enum Shape {
    Pow2,
    Bins(usize),
    /// Bins of zero width: every row is its bin's lower bound.
    Dict(usize),
    /// One bin of 12 bits, so every row has the same ID.
    One,
}

/// Blocks of [`ROWS`] rows, packed for one table shape.
struct Packed {
    bin_ids: Vec<u8>,
    raw_lane_offsets: Vec<u8>,
    raw_bits: Vec<u8>,
    luts: DecodeLuts,
    max_ebits: u8,
}

impl Packed {
    /// Rows spread evenly over the bins, each with a random remainder. The kernels don't branch
    /// on values, so their speed depends only on the table shape and the widest remainder.
    fn new(shape: Shape) -> Self {
        let mut rng = StdRng::seed_from_u64(48);
        let ebits: Vec<u8> = match shape {
            Shape::Pow2 => {
                let input: Vec<u64> = (0..ROWS)
                    .map(|_| match rng.random_range(0..=GRID_MAX_EBITS) {
                        0 => 0,
                        len => 1 << (len - 1) | rng.random_range(0..1 << (len - 1)),
                    })
                    .collect();
                let enc = encode_u64_pow2(&input, DEFAULT_BLOCK_SIZE);
                return Self {
                    bin_ids: enc.bin_ids,
                    raw_lane_offsets: enc.raw_lane_offsets,
                    raw_bits: enc.raw_bits,
                    luts: DecodeLuts::from_slices(&POW2_LOWERS, &POW2_EBITS),
                    max_ebits: enc.max_ebits,
                };
            }
            // Widths cycle through 0..=12 bits, so neighbouring rows differ.
            Shape::Bins(bins) => (0..bins).map(|k| (k * 5 % 13) as u8).collect(),
            Shape::Dict(bins) => vec![0; bins],
            Shape::One => vec![GRID_MAX_EBITS as u8],
        };
        let bins = ebits.len();
        let lowers: Vec<u64> = ebits
            .iter()
            .scan(0u64, |next, &e| {
                let lower = *next;
                *next += 1 << e;
                Some(lower)
            })
            .collect();
        let input: Vec<u64> = (0..ROWS)
            .map(|_| {
                let k = rng.random_range(0..bins);
                lowers[k] + rng.random_range(0..1u64 << ebits[k])
            })
            .collect();
        let (bin_ids, raw_lane_offsets, raw_bits) =
            pack_4way_from_ordered(&input, &lowers, &ebits, DEFAULT_BLOCK_SIZE);
        Self {
            bin_ids,
            raw_lane_offsets,
            raw_bits,
            luts: DecodeLuts::from_slices(&lowers, &ebits),
            max_ebits: ebits.iter().copied().max().unwrap_or(0),
        }
    }
}

/// A block decoder, as `unpack_block_4way_u64` and its siblings are.
type Decode<T> = unsafe fn(&[u8], [usize; 4], &[u8], &DecodeLuts, u8, &mut [T]);

/// Benchmarks decoding every block of a `shape` table with `decode`.
fn bench_decode<T: Copy + Default>(bencher: Bencher, shape: Shape, decode: Decode<T>) {
    let packed = Packed::new(shape);
    let mut out = vec![T::default(); ROWS];
    bencher
        .counter(divan::counter::ItemsCount::new(ROWS))
        .bench_local(|| {
            for (b, (syms, dst)) in packed
                .bin_ids
                .chunks(DEFAULT_BLOCK_SIZE)
                .zip(out.chunks_mut(DEFAULT_BLOCK_SIZE))
                .enumerate()
            {
                // Blocks without remainder bits have no lane offsets.
                let offs = if packed.max_ebits == 0 {
                    [0; 4]
                } else {
                    read_lane_offsets(&packed.raw_lane_offsets, b)
                };
                // SAFETY: Packing appends 16 bytes of trailing slack, and blocks without
                // remainder bits read none.
                unsafe {
                    decode(
                        syms,
                        offs,
                        &packed.raw_bits,
                        &packed.luts,
                        packed.max_ebits,
                        dst,
                    );
                }
            }
            divan::black_box(&out);
        });
}

/// One benchmark per output type and table shape. The shapes cover the kernel variants that
/// depend on the table: the Pow2 rule, small and large explicit tables, dictionaries whose bins
/// have no remainder bits, and blocks with one ID. Signed narrow outputs get one shape each.
macro_rules! decode_grid {
    ($($name:ident: $decode:ident, $shape:expr;)*) => {$(
        #[divan::bench(name = concat!(stringify!($name), env!("BINNED_BENCH_SUFFIX")))]
        fn $name(bencher: Bencher) {
            bench_decode(bencher, $shape, $decode);
        }
    )*};
}

decode_grid! {
    decode_u64_pow2: unpack_block_4way_u64, Shape::Pow2;
    decode_u64_bins4: unpack_block_4way_u64, Shape::Bins(4);
    decode_u64_bins8: unpack_block_4way_u64, Shape::Bins(8);
    decode_u64_bins32: unpack_block_4way_u64, Shape::Bins(32);
    decode_u64_bins256: unpack_block_4way_u64, Shape::Bins(256);
    decode_i64_pow2: unpack_block_4way_i64, Shape::Pow2;
    decode_i64_bins4: unpack_block_4way_i64, Shape::Bins(4);
    decode_i64_bins8: unpack_block_4way_i64, Shape::Bins(8);
    decode_i64_bins32: unpack_block_4way_i64, Shape::Bins(32);
    decode_i64_bins256: unpack_block_4way_i64, Shape::Bins(256);
    decode_u64_dict8: unpack_block_4way_u64, Shape::Dict(8);
    decode_u64_dict256: unpack_block_4way_u64, Shape::Dict(256);
    decode_u64_one: unpack_block_4way_u64, Shape::One;
    decode_u32_pow2: unpack_block_4way_u32, Shape::Pow2;
    decode_u32_bins4: unpack_block_4way_u32, Shape::Bins(4);
    decode_u32_bins8: unpack_block_4way_u32, Shape::Bins(8);
    decode_u32_bins32: unpack_block_4way_u32, Shape::Bins(32);
    decode_u32_bins256: unpack_block_4way_u32, Shape::Bins(256);
    decode_i32_bins8: unpack_block_4way_i32, Shape::Bins(8);
    decode_u16_pow2: unpack_block_4way_u16, Shape::Pow2;
    decode_u16_bins4: unpack_block_4way_u16, Shape::Bins(4);
    decode_u16_bins8: unpack_block_4way_u16, Shape::Bins(8);
    decode_u16_bins32: unpack_block_4way_u16, Shape::Bins(32);
    decode_u16_bins256: unpack_block_4way_u16, Shape::Bins(256);
    decode_i16_bins8: unpack_block_4way_i16, Shape::Bins(8);
}
