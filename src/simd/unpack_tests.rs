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
use crate::float::ordered_quant_to_f32;
use crate::float::ordered_quant_to_f64;
#[cfg(all(target_arch = "x86_64", not(miri)))]
use crate::pack::decode::MAX_SINGLE_WORD_BITS;
#[cfg(all(target_arch = "x86_64", not(miri)))]
use crate::pack::decode::MAX_U32_BITS;
use crate::pack::decode::unpack_scalar;
use crate::unpack_block_4way_f32;
use crate::unpack_block_4way_f64;
use crate::unpack_block_4way_i16;
use crate::unpack_block_4way_i32;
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
    let mut want = vec![0u64; b.ids.len()];
    // SAFETY: `laid_out` sized the lanes from the IDs' widths and added 16 bytes of padding.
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
    }
    check_output::<u64>("u64", unpack_block_4way_u64, luts, b, &want);
    check_output::<i64>("i64", unpack_block_4way_i64, luts, b, &want);
    check_output::<u32>("u32", unpack_block_4way_u32, luts, b, &want);
    check_output::<i32>("i32", unpack_block_4way_i32, luts, b, &want);
    check_output::<u16>("u16", unpack_block_4way_u16, luts, b, &want);
    check_output::<i16>("i16", unpack_block_4way_i16, luts, b, &want);
    check_floats(luts, b, &want);
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    check_kernels(luts, b, &want);
}

fn check_floats(luts: &DecodeLuts, b: &Block, want: &[u64]) {
    let mut got64 = vec![0.0f64; want.len()];
    let mut got32 = vec![0.0f32; want.len()];
    for tz in [0u8, 7, 23] {
        // SAFETY: As in `check`, and `tz <= 23 <= 52`.
        unsafe {
            unpack_block_4way_f64(&b.ids, b.starts, &b.raw, luts, b.max_ebits, tz, &mut got64);
            unpack_block_4way_f32(&b.ids, b.starts, &b.raw, luts, b.max_ebits, tz, &mut got32);
        }
        let wm64 = u64::MAX >> tz;
        let tb64 = 1u64 << (63 - tz);
        let wm32 = u32::MAX >> tz;
        let tb32 = 1u32 << (31 - tz);
        for (i, &w) in want.iter().enumerate() {
            assert_eq!(
                got64[i].to_bits(),
                ordered_quant_to_f64(w, tz, wm64, tb64).to_bits(),
                "f64 tz={tz} row {i} of {}, max width {}",
                want.len(),
                b.max_ebits
            );
            assert_eq!(
                got32[i].to_bits(),
                ordered_quant_to_f32(w, tz, wm32, tb32).to_bits(),
                "f32 tz={tz} row {i} of {}, max width {}",
                want.len(),
                b.max_ebits
            );
        }
    }
}

/// One of the public `unpack_block_4way_*` functions.
type Decode<T> = unsafe fn(&[u8], [usize; 4], &[u8], &DecodeLuts, u8, &mut [T]);

/// Checks that `decode` returns the row of each scalar-decoded value.
fn check_output<T: Row>(name: &str, decode: Decode<T>, luts: &DecodeLuts, b: &Block, want: &[u64]) {
    let mut got = vec![T::default(); want.len()];
    // SAFETY: As in `check`.
    unsafe { decode(&b.ids, b.starts, &b.raw, luts, b.max_ebits, &mut got) };
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            g,
            T::of(w),
            "{name} row {i} of {}, max width {}",
            want.len(),
            b.max_ebits
        );
    }
}

/// A kernel's output type, and the row it must hold for each `u64` value.
trait Row: Copy + Default + PartialEq + core::fmt::Debug {
    fn of(value: u64) -> Self;
}

impl Row for u64 {
    fn of(value: u64) -> Self {
        value
    }
}

impl Row for u32 {
    fn of(value: u64) -> Self {
        value as u32
    }
}

impl Row for u16 {
    fn of(value: u64) -> Self {
        value as u16
    }
}

impl Row for i32 {
    fn of(value: u64) -> Self {
        (value as u32 ^ 1 << 31).cast_signed()
    }
}

impl Row for i16 {
    fn of(value: u64) -> Self {
        (value as u16 ^ 1 << 15).cast_signed()
    }
}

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

#[cfg(all(target_arch = "x86_64", not(miri)))]
fn assert_f64_bits(got: &[f64], want: &[u64], tz: u8) {
    let wm = u64::MAX >> tz;
    let tb = 1u64 << (63 - tz);
    for (i, &w) in want.iter().enumerate() {
        assert_eq!(
            got[i].to_bits(),
            ordered_quant_to_f64(w, tz, wm, tb).to_bits()
        );
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
fn assert_f32_bits(got: &[f32], want: &[u64], tz: u8) {
    let wm = u32::MAX >> tz;
    let tb = 1u32 << (31 - tz);
    for (i, &w) in want.iter().enumerate() {
        assert_eq!(
            got[i].to_bits(),
            ordered_quant_to_f32(w, tz, wm, tb).to_bits()
        );
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
type FloatUnpack<T> = unsafe fn(&[u8], [usize; 4], &[u8], &DecodeLuts, u8, &mut [T]);

#[cfg(all(target_arch = "x86_64", not(miri)))]
fn check_float_kernels(luts: &DecodeLuts, b: &Block, want: &[u64], avx512: bool, avx2_u32: bool) {
    use super::avx2_unpack::Avx2Bmi2;
    use super::avx2_unpack::STEP;
    use super::avx512_vbmi::Avx512Vbmi2;
    use super::avx512_vbmi::CHUNK;

    let mut padded = b.raw.clone();
    padded.resize(padded.len() + 64, 0);
    let n = b.ids.len();

    if avx2_u32 {
        for tz in [0u8, 7, 23] {
            for (raw_bits, roomy) in [(&b.raw, false), (&padded, true)] {
                let block = PackedBlock {
                    syms: &b.ids,
                    lane_byte_offs: b.starts,
                    raw_bits,
                    max_ebits: b.max_ebits,
                };
                let mut got32 = vec![0.0f32; n];
                // SAFETY: As in `check`, with at least as much padding.
                if let Some(rows) = unsafe { Avx2Bmi2::try_unpack_f32(block, luts, tz, &mut got32) }
                {
                    assert_f32_bits(&got32, want, tz);
                    if roomy {
                        assert_eq!(rows, n / STEP * STEP);
                    }
                } else {
                    assert!(!roomy, "Avx2Bmi2 f32 declined {n} rows");
                }
            }
        }
    }

    if (1..=MAX_SINGLE_WORD_BITS).contains(&b.max_ebits) {
        let mut f64_fns: Vec<FloatUnpack<f64>> = Vec::new();
        let mut f32_fns: Vec<FloatUnpack<f32>> = Vec::new();
        if super::has_avx2() {
            f64_fns.push(super::avx2::unpack_block_4way_f64_avx2);
            f32_fns.push(super::avx2::unpack_block_4way_f32_avx2);
            if super::has_bmi2() {
                f64_fns.push(super::avx2::unpack_block_4way_f64_avx2_bmi2);
                f32_fns.push(super::avx2::unpack_block_4way_f32_avx2_bmi2);
            }
        }
        if super::has_avx512f() {
            f64_fns.push(super::avx512::unpack_block_4way_f64_avx512);
            f32_fns.push(super::avx512::unpack_block_4way_f32_avx512);
            if super::has_bmi2() {
                f64_fns.push(super::avx512::unpack_block_4way_f64_avx512_bmi2);
                f32_fns.push(super::avx512::unpack_block_4way_f32_avx512_bmi2);
            }
        }
        for tz in [0u8, 7, 23] {
            for &f in &f64_fns {
                let mut got = vec![0.0f64; n];
                // SAFETY: Required CPU features were checked above; widths <= 57.
                unsafe { f(&b.ids, b.starts, &b.raw, luts, tz, &mut got) };
                assert_f64_bits(&got, want, tz);
            }
            if b.max_ebits <= 32 {
                for &f in &f32_fns {
                    let mut got = vec![0.0f32; n];
                    // SAFETY: Required CPU features were checked above; widths <= 32.
                    unsafe { f(&b.ids, b.starts, &b.raw, luts, tz, &mut got) };
                    assert_f32_bits(&got, want, tz);
                }
            }
        }
    }

    if !avx512 {
        return;
    }
    for tz in [0u8, 7, 23] {
        for (raw_bits, roomy) in [(&b.raw, false), (&padded, true)] {
            let block = PackedBlock {
                syms: &b.ids,
                lane_byte_offs: b.starts,
                raw_bits,
                max_ebits: b.max_ebits,
            };
            let mut got64 = vec![0.0f64; n];
            // SAFETY: As in `check`, with at least as much padding.
            if let Some(rows) = unsafe { Avx512Vbmi2::try_unpack_f64(block, luts, tz, &mut got64) }
            {
                assert_f64_bits(&got64, want, tz);
                if roomy {
                    assert_eq!(rows, n / CHUNK * CHUNK);
                }
            } else {
                assert!(!roomy, "Avx512Vbmi2 f64 declined {n} rows");
            }
            if b.max_ebits <= 32 {
                let mut got32 = vec![0.0f32; n];
                // SAFETY: As above.
                if let Some(rows) =
                    unsafe { Avx512Vbmi2::try_unpack_f32(block, luts, tz, &mut got32) }
                {
                    assert_f32_bits(&got32, want, tz);
                    if roomy {
                        assert_eq!(rows, n / CHUNK * CHUNK);
                    }
                } else {
                    assert!(!roomy, "Avx512Vbmi2 f32 declined {n} rows");
                }
            }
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
    check_kernel::<Avx512Vbmi2, u32>(luts, b, want, avx512 && b.max_ebits <= 32, CHUNK);
    check_kernel::<Avx512Vbmi2, i32>(luts, b, want, avx512 && b.max_ebits <= 32, CHUNK);
    check_kernel::<Avx512Vbmi2, u16>(luts, b, want, avx512 && b.max_ebits <= 16, CHUNK);
    check_kernel::<Avx512Vbmi2, i16>(luts, b, want, avx512 && b.max_ebits <= 16, CHUNK);
    let avx2 = wide && super::has_avx2() && super::has_bmi2() && {
        // Pow2 up to bin 57, restated here so that a change to the kernel's rule fails.
        let shape = super::TableShape::of(&b.ids, luts);
        shape.pow2 && shape.bins <= 58
    };
    check_kernel::<Avx2Bmi2, u64>(luts, b, want, avx2, STEP);
    check_kernel::<Avx2Bmi2, i64>(luts, b, want, avx2, STEP);
    let avx2_u16 = b.ids.len() >= 64
        && (1..=16).contains(&b.max_ebits)
        && super::has_avx2()
        && super::has_bmi2();
    check_kernel::<Avx2Bmi2, u16>(luts, b, want, avx2_u16, STEP);
    check_kernel::<Avx2Bmi2, i16>(luts, b, want, avx2_u16, STEP);
    let avx2_u32 = b.ids.len() >= 64
        && (1..=MAX_U32_BITS).contains(&b.max_ebits)
        && super::has_avx2()
        && super::has_bmi2();
    check_kernel::<Avx2Bmi2, u32>(luts, b, want, avx2_u32, STEP);
    check_kernel::<Avx2Bmi2, i32>(luts, b, want, avx2_u32, STEP);
    check_float_kernels(luts, b, want, avx512, avx2_u32);
}

// Miri runs only the scalar reader, thousands of times slower, so long blocks add nothing there.
const LENGTHS: &[usize] = if cfg!(miri) {
    &[0, 1, 3, 64, 65, 130]
} else {
    &[
        0, 1, 3, 63, 64, 65, 127, 128, 129, 191, 256, 1000, 4099, 8192,
    ]
};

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
    for &n in LENGTHS {
        let ids = ids(rng, n, bins);
        check(luts, &laid_out(rng, luts, ids, order));
    }
}

#[test]
fn explicit_tables_match_scalar() {
    let mut rng = StdRng::seed_from_u64(1);
    let bin_counts: &[usize] = if cfg!(miri) {
        &[1, 2, 17, 256]
    } else {
        &[1, 2, 5, 16, 17, 31, 32, 33, 64, 65, 100, 128, 129, 200, 256]
    };
    let max_widths: &[u8] = if cfg!(miri) {
        &[0, 8, 33, 57, 64]
    } else {
        &[0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 56, 57, 58, 64]
    };
    for &bins in bin_counts {
        for &max_width in max_widths {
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
fn unused_wide_gap_bins_still_use_fast_paths() {
    let mut rng = StdRng::seed_from_u64(5);
    // Bins 0..16 have narrow widths (<= 16), while unused gap bins 16..18 have widths 30 and 63.
    let mut lowers: Vec<u64> = (0..18).map(|_| rng.random()).collect();
    let mut widths: Vec<u8> = (0..16).map(|k| (k % 17) as u8).collect();
    widths.push(30);
    widths.push(63);
    lowers[17] = 0;
    let luts = DecodeLuts::from_slices(&lowers, &widths);
    for &n in &[64usize, 130, 513] {
        let syms = ids(&mut rng, n, 16);
        let mut b = laid_out(&mut rng, &luts, syms, [0, 1, 2, 3]);
        // Pass the table-wide max_ebits (63) even though all present IDs have width <= 16.
        b.max_ebits = 63;
        let mut want = vec![0u64; n];
        // SAFETY: `laid_out` sized the lanes from the IDs' widths and added 16 bytes of slack.
        unsafe {
            unpack_scalar(
                &b.ids,
                b.starts,
                &b.raw,
                &luts,
                b.max_ebits,
                &mut want,
                core::convert::identity,
            );
        }
        check_output::<u64>("u64", unpack_block_4way_u64, &luts, &b, &want);
        check_output::<i64>("i64", unpack_block_4way_i64, &luts, &b, &want);
        check_output::<u32>("u32", unpack_block_4way_u32, &luts, &b, &want);
        check_output::<i32>("i32", unpack_block_4way_i32, &luts, &b, &want);
        check_output::<u16>("u16", unpack_block_4way_u16, &luts, &b, &want);
        check_output::<i16>("i16", unpack_block_4way_i16, &luts, &b, &want);
        check_floats(&luts, &b, &want);
        check_unused_wide_simd_selection(&luts, &b, &want);
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
fn check_unused_wide_simd_selection(luts: &DecodeLuts, b: &Block, want: &[u64]) {
    use super::avx2_unpack::Avx2Bmi2;
    use super::avx2_unpack::STEP;
    use super::avx512_vbmi::Avx512Vbmi2;
    use super::avx512_vbmi::CHUNK;

    let n = b.ids.len();
    let avx512 = super::has_avx512_vbmi2();
    check_kernel::<Avx512Vbmi2, u64>(luts, b, want, avx512, CHUNK);
    check_kernel::<Avx512Vbmi2, i64>(luts, b, want, avx512, CHUNK);
    check_kernel::<Avx512Vbmi2, u32>(luts, b, want, avx512, CHUNK);
    check_kernel::<Avx512Vbmi2, i32>(luts, b, want, avx512, CHUNK);
    check_kernel::<Avx512Vbmi2, u16>(luts, b, want, avx512, CHUNK);
    check_kernel::<Avx512Vbmi2, i16>(luts, b, want, avx512, CHUNK);

    let avx2_bmi2 = super::has_avx2() && super::has_bmi2();
    check_kernel::<Avx2Bmi2, u32>(luts, b, want, avx2_bmi2, STEP);
    check_kernel::<Avx2Bmi2, i32>(luts, b, want, avx2_bmi2, STEP);
    check_kernel::<Avx2Bmi2, u16>(luts, b, want, avx2_bmi2, STEP);
    check_kernel::<Avx2Bmi2, i16>(luts, b, want, avx2_bmi2, STEP);

    let mut padded = b.raw.clone();
    padded.resize(padded.len() + 64, 0);
    let block = PackedBlock {
        syms: &b.ids,
        lane_byte_offs: b.starts,
        raw_bits: &padded,
        max_ebits: b.max_ebits,
    };
    if avx512 {
        for tz in [0u8, 7, 23] {
            let mut got64 = vec![0.0f64; n];
            // SAFETY: Padded block with actual widths <= 16 and AVX-512 VBMI2 checked.
            let rows = unsafe { Avx512Vbmi2::try_unpack_f64(block, luts, tz, &mut got64) }
                .expect("Avx512Vbmi2 f64 must take narrow block despite unused 63-bit bin");
            assert_eq!(rows, n / CHUNK * CHUNK);
            assert_f64_bits(&got64, want, tz);

            let mut got32 = vec![0.0f32; n];
            // SAFETY: As above.
            let rows = unsafe { Avx512Vbmi2::try_unpack_f32(block, luts, tz, &mut got32) }
                .expect("Avx512Vbmi2 f32 must take narrow block despite unused 63-bit bin");
            assert_eq!(rows, n / CHUNK * CHUNK);
            assert_f32_bits(&got32, want, tz);
        }
    }
    if avx2_bmi2 {
        for tz in [0u8, 7, 23] {
            let mut got32 = vec![0.0f32; n];
            // SAFETY: Padded block with actual widths <= 16 and AVX2+BMI2 checked.
            let rows = unsafe { Avx2Bmi2::try_unpack_f32(block, luts, tz, &mut got32) }
                .expect("Avx2Bmi2 f32 must take narrow block despite unused 63-bit bin");
            assert_eq!(rows, n / STEP * STEP);
            assert_f32_bits(&got32, want, tz);
        }
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little",
    not(miri)
))]
fn check_unused_wide_simd_selection(luts: &DecodeLuts, b: &Block, want: &[u64]) {
    let n = b.ids.len();
    let mut u16_out = vec![0u16; n];
    // SAFETY: NEON target, valid block with actual widths <= 16.
    assert!(unsafe {
        super::neon_narrow::try_unpack_u16_neon(
            &b.ids,
            b.starts,
            &b.raw,
            luts,
            b.max_ebits,
            &mut u16_out,
        )
    });
    assert_eq!(u16_out, want.iter().map(|&w| w as u16).collect::<Vec<_>>());

    let mut u32_out = vec![0u32; n];
    // SAFETY: As above.
    assert!(unsafe {
        super::neon_narrow::try_unpack_u32_neon(
            &b.ids,
            b.starts,
            &b.raw,
            luts,
            b.max_ebits,
            &mut u32_out,
        )
    });
    assert_eq!(u32_out, want.iter().map(|&w| w as u32).collect::<Vec<_>>());

    for tz in [0u8, 7, 23] {
        let mut f32_out = vec![0.0f32; n];
        // SAFETY: As above.
        assert!(unsafe {
            super::neon_narrow::try_unpack_f32_neon(
                &b.ids,
                b.starts,
                &b.raw,
                luts,
                b.max_ebits,
                tz,
                &mut f32_out,
            )
        });
        let wm = u32::MAX >> tz;
        let tb = 1u32 << (31 - tz);
        for (i, &w) in want.iter().enumerate() {
            assert_eq!(
                f32_out[i].to_bits(),
                ordered_quant_to_f32(w, tz, wm, tb).to_bits()
            );
        }
    }
}

#[cfg(not(any(
    all(target_arch = "x86_64", not(miri)),
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little",
        not(miri)
    )
)))]
fn check_unused_wide_simd_selection(_luts: &DecodeLuts, _b: &Block, _want: &[u64]) {}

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
