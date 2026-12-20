// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! The dispatched unpackers must match the scalar reader on every block shape.

use alloc::vec;
use alloc::vec::Vec;

use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;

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
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    check_kernels(luts, b, &want);
    for (s, w) in signed.iter().zip(&want) {
        assert_eq!(*s, (w ^ 1 << 63) as i64);
    }
}

/// The dispatcher picks one kernel per CPU, so also run each kernel this CPU supports. With
/// room for every window, each must also decode every whole chunk in its vector loop: a kernel
/// that gives up early still matches the scalar reader, because the BMI2 tail takes over.
#[cfg(all(target_arch = "x86_64", not(miri)))]
fn check_kernels(luts: &DecodeLuts, b: &Block, want: &[u64]) {
    use super::avx2_unpack;
    use super::avx512_vbmi;
    if !(1..=MAX_SINGLE_WORD_BITS).contains(&b.max_ebits) {
        return;
    }
    let n = b.ids.len();
    let mut padded = b.raw.clone();
    padded.resize(padded.len() + avx512_vbmi::WINDOW, 0);
    let flipped: Vec<u64> = want.iter().map(|w| w ^ 1 << 63).collect();
    let mut got = vec![0u64; n];
    for (raw, roomy) in [(&b.raw, false), (&padded, true)] {
        if super::has_avx512_vbmi2() {
            // SAFETY: As in `check`, and the CPU features were checked.
            let rows =
                unsafe { avx512_vbmi::unpack_u64::<false>(&b.ids, b.starts, raw, luts, &mut got) };
            assert_eq!(
                got, want,
                "AVX-512 u64, {n} rows, max width {}",
                b.max_ebits
            );
            if roomy {
                assert_eq!(
                    rows,
                    n / avx512_vbmi::CHUNK * avx512_vbmi::CHUNK,
                    "AVX-512 rows"
                );
            }
        }
        if !(super::has_avx2() && super::has_bmi2()) {
            continue;
        }
        // The signed kernel differs from the unsigned one only in the sign it flips.
        // SAFETY: As above.
        if let Some(rows) =
            unsafe { avx2_unpack::unpack_u64::<true>(&b.ids, b.starts, raw, luts, &mut got) }
        {
            assert_eq!(
                got, flipped,
                "AVX2 i64, {n} rows, max width {}",
                b.max_ebits
            );
            if roomy {
                assert_eq!(rows, n / avx2_unpack::STEP * avx2_unpack::STEP, "AVX2 rows");
            }
        }
    }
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
