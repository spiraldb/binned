// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! The dispatched unpackers must match the scalar reader on every block shape.

use alloc::vec;
use alloc::vec::Vec;

use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;

#[cfg(all(target_arch = "x86_64", not(miri)))]
use super::Kernel;
#[cfg(all(target_arch = "x86_64", not(miri)))]
use super::PackedBlock;
use crate::DecodeLuts;
use crate::POW2_EBITS;
use crate::POW2_LOWERS;
#[cfg(all(target_arch = "x86_64", not(miri)))]
use crate::pack::decode::MAX_SINGLE_WORD_BITS;
use crate::pack::decode::unpack_scalar;
use crate::unpack_block_4way_i64;
use crate::unpack_block_4way_u16;
use crate::unpack_block_4way_u32;
use crate::unpack_block_4way_u64;

/// One block: IDs, lane starts, and random residual bytes that end with exactly 16 bytes of
/// padding after the last lane.
struct Block {
    ids: Vec<u8>,
    starts: [usize; 4],
    raw: Vec<u8>,
    max_ebits: u8,
}

/// Lays out a block with its lanes stored in `order`.
fn laid_out(rng: &mut StdRng, luts: &DecodeLuts, ids: Vec<u8>, order: [usize; 4]) -> Block {
    let full = ids.len() / 4 * 4;
    let mut bits = [0usize; 4];
    for (i, &id) in ids.iter().enumerate() {
        bits[if i < full { i % 4 } else { 0 }] += usize::from(luts.eb[usize::from(id)]);
    }
    // Earlier blocks come first, so the lanes rarely start at byte 0.
    let mut at = rng.random_range(0..40);
    let mut starts = [0; 4];
    for lane in order {
        starts[lane] = at;
        at += bits[lane].div_ceil(8);
    }
    let mut raw = vec![0u8; at + 16];
    rng.fill(&mut raw[..]);
    let max_ebits = ids
        .iter()
        .map(|&id| luts.eb[usize::from(id)])
        .max()
        .unwrap_or(0);
    Block {
        ids,
        starts,
        raw,
        max_ebits,
    }
}

fn check(luts: &DecodeLuts, b: &Block) {
    let n = b.ids.len();
    let (mut want, mut got) = (vec![0u64; n], vec![0u64; n]);
    let mut signed = vec![0i64; n];
    let (mut narrow, mut short) = (vec![0u32; n], vec![0u16; n]);
    // SAFETY: `block` sized the lanes from the IDs' widths and added 16 bytes of padding.
    unsafe {
        unpack_scalar(
            &b.ids,
            b.starts,
            &b.raw,
            luts,
            b.max_ebits,
            &mut want,
            core::convert::identity,
        );
        unpack_block_4way_u64(&b.ids, b.starts, &b.raw, luts, b.max_ebits, &mut got);
        unpack_block_4way_i64(&b.ids, b.starts, &b.raw, luts, b.max_ebits, &mut signed);
        unpack_block_4way_u32(&b.ids, b.starts, &b.raw, luts, b.max_ebits, &mut narrow);
        unpack_block_4way_u16(&b.ids, b.starts, &b.raw, luts, b.max_ebits, &mut short);
    }
    for (i, &w) in want.iter().enumerate() {
        assert_eq!(
            narrow[i], w as u32,
            "u32 row {i} of {n}, max width {}",
            b.max_ebits
        );
        assert_eq!(
            short[i], w as u16,
            "u16 row {i} of {n}, max width {}",
            b.max_ebits
        );
    }
    assert_eq!(got, want, "u64, {n} rows, max width {}", b.max_ebits);
    for (s, w) in signed.iter().zip(&want) {
        assert_eq!(*s, (w ^ 1 << 63) as i64);
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    check_kernels(luts, b, &want);
}

/// A kernel's output type, and the row it must hold for each `u64` value.
#[cfg(all(target_arch = "x86_64", not(miri)))]
trait Row: Copy + Default + PartialEq + core::fmt::Debug {
    fn of(value: u64) -> Self;
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
impl Row for u64 {
    fn of(value: u64) -> Self {
        value
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
impl Row for i64 {
    fn of(value: u64) -> Self {
        (value ^ 1 << 63) as i64
    }
}

/// Runs kernel `K`, whose vector loop takes `chunk` rows at a time, on the block, then again
/// with room for every window. The dispatcher picks one kernel per CPU, so this covers the
/// others. With room, a kernel that `takes` the block must also decode every whole chunk in its
/// vector loop: one that gives up early still matches the scalar reader, because the BMI2 tail
/// takes over.
#[cfg(all(target_arch = "x86_64", not(miri)))]
fn check_kernel<K: Kernel<T>, T: Row>(
    luts: &DecodeLuts,
    b: &Block,
    want: &[u64],
    takes: bool,
    chunk: usize,
) {
    let n = b.ids.len();
    let name = core::any::type_name::<(K, T)>();
    let want: Vec<T> = want.iter().map(|&v| T::of(v)).collect();
    let mut padded = b.raw.clone();
    padded.resize(padded.len() + 64, 0);
    for (raw_bits, roomy) in [(&b.raw, false), (&padded, true)] {
        let block = PackedBlock {
            syms: &b.ids,
            lane_byte_offs: b.starts,
            raw_bits,
            max_ebits: b.max_ebits,
        };
        let mut got = vec![T::default(); n];
        // SAFETY: As in `check`, with at least as much padding.
        let Some(rows) = (unsafe { K::try_unpack(block, luts, &mut got) }) else {
            assert!(!(roomy && takes), "{name} declined {n} rows");
            continue;
        };
        assert_eq!(got, want, "{name}, {n} rows, max width {}", b.max_ebits);
        if roomy {
            assert_eq!(rows, n / chunk * chunk, "{name} vector rows of {n}");
        }
    }
}

/// Checks each kernel this CPU supports, and says which blocks each must take.
#[cfg(all(target_arch = "x86_64", not(miri)))]
fn check_kernels(luts: &DecodeLuts, b: &Block, want: &[u64]) {
    use super::avx2_unpack::Avx2Bmi2;
    use super::avx2_unpack::STEP;
    use super::avx512_vbmi::Avx512Vbmi2;
    use super::avx512_vbmi::CHUNK;
    let wide = b.ids.len() >= 64 && (1..=MAX_SINGLE_WORD_BITS).contains(&b.max_ebits);
    let avx512 = wide && super::has_avx512_vbmi2();
    check_kernel::<Avx512Vbmi2, u64>(luts, b, want, avx512, CHUNK);
    check_kernel::<Avx512Vbmi2, i64>(luts, b, want, avx512, CHUNK);
    let avx2 = wide
        && super::has_avx2()
        && super::has_bmi2()
        && super::avx2_unpack::supports(super::TableShape::of(&b.ids, luts));
    check_kernel::<Avx2Bmi2, u64>(luts, b, want, avx2, STEP);
    check_kernel::<Avx2Bmi2, i64>(luts, b, want, avx2, STEP);
}

const LENGTHS: [usize; 14] = [
    0, 1, 3, 63, 64, 65, 127, 128, 129, 191, 256, 1000, 4099, 8192,
];

/// IDs below `bins`, mostly from a few of them, as in real columns.
fn ids(rng: &mut StdRng, n: usize, bins: usize) -> Vec<u8> {
    let common: Vec<u8> = (0..3).map(|_| rng.random_range(0..bins) as u8).collect();
    (0..n)
        .map(|_| {
            if rng.random_bool(0.7) {
                common[rng.random_range(0..3)]
            } else {
                rng.random_range(0..bins) as u8
            }
        })
        .collect()
}

/// Checks blocks of every length in [`LENGTHS`], with IDs below `bins` and lanes in `order`.
fn check_lengths(rng: &mut StdRng, luts: &DecodeLuts, bins: usize, order: [usize; 4]) {
    for n in LENGTHS {
        let ids = ids(rng, n, bins);
        check(luts, &laid_out(rng, luts, ids, order));
    }
}

#[test]
fn explicit_tables_match_scalar() {
    let mut rng = StdRng::seed_from_u64(1);
    for bins in [1, 2, 5, 16, 17, 31, 32, 33, 64, 65, 100, 128, 129, 200, 256] {
        for max_width in [0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 56, 57, 58, 64] {
            let lowers: Vec<u64> = (0..bins).map(|_| rng.random()).collect();
            let widths: Vec<u8> = (0..bins).map(|_| rng.random_range(0..=max_width)).collect();
            check_lengths(
                &mut rng,
                &DecodeLuts::from_slices(&lowers, &widths),
                bins,
                [0, 1, 2, 3],
            );
        }
    }
}

#[test]
fn pow2_tables_match_scalar() {
    let mut rng = StdRng::seed_from_u64(2);
    let luts = DecodeLuts::from_slices(&POW2_LOWERS, &POW2_EBITS);
    // ID 58 is the widest that fits one word, and 65 covers the whole table.
    for bins in [1, 2, 3, 9, 17, 18, 33, 58, 59, 65] {
        check_lengths(&mut rng, &luts, bins, [0, 1, 2, 3]);
    }
}

#[test]
fn unused_entries_do_not_change_the_result() {
    let mut rng = StdRng::seed_from_u64(3);
    // A Pow2 prefix with arbitrary entries after it, including widths over 57 bits that the
    // block never uses.
    let mut lowers = POW2_LOWERS[..20].to_vec();
    let mut widths = POW2_EBITS[..20].to_vec();
    lowers.extend((0..200).map(|_| rng.random::<u64>()));
    widths.extend((0..200).map(|_| rng.random_range(0..=64)));
    let luts = DecodeLuts::from_slices(&lowers, &widths);
    for bins in [5, 16, 20, 21, 40, 220] {
        check_lengths(&mut rng, &luts, bins, [0, 1, 2, 3]);
    }
}

#[test]
fn lanes_in_any_order_stay_in_bounds() {
    let mut rng = StdRng::seed_from_u64(4);
    // Narrow rows leave the last window of a lane close to the end of the buffer.
    let widths: Vec<u8> = (0..8).map(|_| rng.random_range(0..=12)).collect();
    let lowers: Vec<u64> = (0..8).map(|_| rng.random()).collect();
    let luts = DecodeLuts::from_slices(&lowers, &widths);
    for order in [[3, 2, 1, 0], [0, 3, 1, 2], [1, 0, 3, 2]] {
        check_lengths(&mut rng, &luts, 8, order);
    }
}
