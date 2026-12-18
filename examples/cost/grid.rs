// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use binned::cost::Output;
use binned::{EncodedBinned, encode_u64_pow2, pack_4way_from_ordered};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const ROWS: [usize; 6] = [127, 1024, 8192, 32_771, 262_144, 1_048_576];
const BLOCKS: [usize; 6] = [7, 64, 128, 257, 1024, 8192];
// All maximum widths for u64, i64 and f64, plus shifted f64 (0..63).
// One more table for each possible Pow2 maximum (0..63).
const EXPLICIT: u64 = (65 * 3 + 64) * 256;
const TABLES: u64 = EXPLICIT + 64;
pub const SPACE: u64 = TABLES * 4 * ROWS.len() as u64 * BLOCKS.len() as u64;

/// One bin is only 1/256 of the explicit tables, but every search can
/// consider one. Cover all width and output combinations at the same
/// column and block sizes as the comparison suite.
pub fn single_bin_cases() -> impl Iterator<Item = u64> {
    let rows = ROWS.iter().position(|&n| n == 262_144).expect("suite rows");
    let block = BLOCKS
        .iter()
        .position(|&n| n == binned::DEFAULT_BLOCK_SIZE)
        .expect("suite block");
    let start = (block * ROWS.len() + rows) as u64 * 4 * TABLES;
    (0..EXPLICIT).step_by(256).map(move |table| start + table)
}

/// An affine permutation, so seeking is O(1) and shards cannot overlap.
pub fn index(seed: u64, position: u64) -> u64 {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut step = rng.random_range(1..SPACE);
    while gcd(step, SPACE) != 1 {
        step += 1;
    }
    (position * step + rng.random_range(0..SPACE)) % SPACE
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

pub struct Case {
    pub ordered: Vec<u64>,
    pub encoded: EncodedBinned,
    pub block: usize,
    pub output: Output,
}

pub fn sample(id: u64) -> Case {
    let table = id % TABLES;
    let mut rest = (id / TABLES) as usize;
    let pattern = rest % 4;
    rest /= 4;
    let n = ROWS[rest % ROWS.len()];
    let block = BLOCKS[rest / ROWS.len()];
    let mut rng = StdRng::seed_from_u64(id);
    let pow2 = table >= EXPLICIT;
    let (output, peak, bins) = if pow2 {
        let peak = (table - EXPLICIT) as u8;
        (Output::U64, peak, usize::from(peak) + 2)
    } else {
        let mode = table / 256;
        let output = match mode / 65 {
            0 => Output::U64,
            1 => Output::I64,
            _ => Output::F64,
        };
        (output, (mode % 65) as u8, (table % 256 + 1) as usize)
    };
    let tz = if !pow2 && table / 256 >= 195 {
        (64 - peak).clamp(1, 12)
    } else {
        0
    };
    // Reserve enough of the ordered domain for every bin, even at width 64.
    // Place the widest bin last. Smaller bins can be singletons or mixed widths.
    let mut lowers = Vec::with_capacity(bins);
    let mut ebits = Vec::with_capacity(bins);
    let mut next = 0u64;
    for i in 0..bins {
        let w = if pow2 {
            i.saturating_sub(1) as u8
        } else if i == bins - 1 {
            peak
        } else if i == 0 && pattern != 0 {
            0
        } else {
            rng.random_range(0..=peak.min(55 - tz))
        };
        lowers.push(next);
        ebits.push(w);
        if i != bins - 1 {
            next += 1u64 << w;
        }
    }
    let ordered: Vec<_> = (0..n)
        .map(|i| {
            let bin = if i == n - 1 {
                bins - 1
            } else {
                match pattern {
                    1 if rng.random_ratio(15, 16) => 0,
                    2 if i % 1024 < 768 => 0,
                    3 if rng.random_ratio(7, 8) => bins - 1,
                    _ => rng.random_range(0..bins),
                }
            };
            let limit = 1u64
                .checked_shl(u32::from(ebits[bin]))
                .unwrap_or(0)
                .wrapping_sub(1);
            let delta = (rng.random::<u64>() & limit).min((u64::MAX >> tz) - lowers[bin]);
            lowers[bin] + delta
        })
        .collect();
    let encoded = if pow2 {
        encode_u64_pow2(&ordered, block)
    } else {
        let (bin_ids, raw_lane_offsets, raw_bits) =
            pack_4way_from_ordered(&ordered, &lowers, &ebits, block);
        EncodedBinned {
            bin_ids,
            raw_lane_offsets,
            raw_bits,
            tz,
            lowers,
            ebits,
            max_ebits: peak,
            pow2_table: false,
        }
    };
    Case {
        ordered,
        encoded,
        block,
        output,
    }
}

/// Dense sweep around register-table limits. The ordinary grid rarely
/// draws a multi-bin table with one shared, nonzero remainder width.
pub fn kernels(mut emit: impl FnMut(&str, &Case)) {
    for bins in [2, 8, 9, 16, 17, 32, 64, 65, 256] {
        for (kind, peak) in [
            ("dict", 0),
            ("uniform", 12),
            ("uniform", 39),
            ("mixed", 21),
            ("mixed", 47),
        ] {
            // All ordered values fit in 57 bits, including the sign bit.
            // Spacing exceeds every possible remainder. Gaps ensure the
            // lookup cannot be replaced with id << width.
            let lowers: Vec<_> = (0..bins).map(|i| (i as u64 * 3) << 47).collect();
            let ebits: Vec<u8> = (0..bins)
                .map(|i| {
                    if kind == "mixed" && i % 2 == 0 {
                        (i % 11) as u8
                    } else {
                        peak
                    }
                })
                .collect();
            let mut rng = StdRng::seed_from_u64((bins as u64) << 8 | u64::from(peak));
            let ordered: Vec<_> = (0..262_144)
                .map(|_| {
                    let id = rng.random_range(0..bins);
                    lowers[id] + (rng.random::<u64>() & ((1 << ebits[id]) - 1))
                })
                .collect();
            let block = binned::DEFAULT_BLOCK_SIZE;
            let (bin_ids, raw_lane_offsets, raw_bits) =
                pack_4way_from_ordered(&ordered, &lowers, &ebits, block);
            let encoded = EncodedBinned {
                bin_ids,
                raw_lane_offsets,
                raw_bits,
                tz: 0,
                lowers,
                ebits,
                max_ebits: peak,
                pow2_table: false,
            };
            let mut case = Case {
                ordered,
                encoded,
                block,
                output: Output::U64,
            };
            for (name, output, tz) in [
                ("u64", Output::U64, 0),
                ("i64", Output::I64, 0),
                ("f64", Output::F64, 0),
                ("shift", Output::F64, 7),
            ] {
                case.output = output;
                case.encoded.tz = tz;
                emit(&format!("kernels/{kind}/{name}/{bins}/{peak}"), &case);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn single_bin_cases_are_replayable() {
        let ids: Vec<_> = single_bin_cases().collect();
        assert_eq!(ids.len(), 259);
        assert!(
            ids.iter()
                .all(|&id| id < SPACE && (id % TABLES).is_multiple_of(256))
        );
        for i in [0, 64, 129, 194, 258] {
            let case = sample(ids[i]);
            assert_eq!(case.block, binned::DEFAULT_BLOCK_SIZE);
            assert_eq!(case.ordered.len(), 262_144);
            assert_eq!(
                case.encoded.ebits,
                [u8::try_from(i % 65).expect("valid width")]
            );
        }
    }

    #[test]
    fn grid_extremes_and_replay() {
        for id in [0, 255, 64 * 256 + 255, EXPLICIT - 1, EXPLICIT, TABLES - 1] {
            let a = sample(id);
            let b = sample(id);
            assert!(a.encoded == b.encoded);
            assert_eq!(a.ordered, b.ordered);
            assert!(a.ordered.iter().all(|&x| x <= u64::MAX >> a.encoded.tz));
            assert!(super::super::time(&a).ns > 0.);
        }
    }

    #[test]
    fn resumes_without_replacement() {
        let ids: Vec<_> = (0..SPACE).map(|p| index(123, p)).take(1000).collect();
        assert_eq!(ids[873], index(123, 873));
        assert_ne!(ids[873], index(124, 873));
        let stride = (ids[1] + SPACE - ids[0]) % SPACE;
        assert_eq!(gcd(stride, SPACE), 1);
        assert_eq!(index(123, SPACE), ids[0]);
    }
}
