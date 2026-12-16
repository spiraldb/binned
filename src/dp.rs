// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Sampled dynamic-programming bin learner and branchless binary-search bin lookup.

use alloc::vec;
use alloc::vec::Vec;

/// Maximum DP-learned bins before contiguous gap insertion (`<= 256` total bins after gaps).
pub(crate) const MAX_DP_BINS: usize = 120;
const MAX_SPLITTERS: usize = 220;
// One more interval than splitters, plus the empty prefix.
pub(crate) const MAX_PREFIXES: usize = MAX_SPLITTERS + 2;
const QUANTILE_SPLITS: usize = 160;
pub(crate) const BIN_META_BITS: f64 = 80.0;

/// Fast `log2(x)` for positive `f64` values, usable in `no_std` builds without `libm`.
#[inline]
#[must_use]
pub(crate) fn log2_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.log2()
    }
    #[cfg(not(feature = "std"))]
    {
        // Decompose `x = m * 2^e` with `m in [1.0, 2.0)` and approximate `log2(m)` via a
        // degree-3 minimax polynomial in `(m - 1)` (max error < 1e-3, plenty for DP cost).
        let bits = x.to_bits();
        let exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
        let mant = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
        let t = mant - 1.0;
        let log2_e = core::f64::consts::LOG2_E;
        let log2_m = t * (log2_e - t * (log2_e * 0.5 - t * 0.278_652_48));
        f64::from(exp) + log2_m
    }
}

#[inline]
pub(crate) fn find_bin_8(lowers: &[u64; 8], last_bin: usize, u: u64) -> usize {
    let mut idx = 0usize;
    if lowers[idx + 4] <= u {
        idx += 4;
    }
    if lowers[idx + 2] <= u {
        idx += 2;
    }
    if lowers[idx + 1] <= u {
        idx += 1;
    }
    idx.min(last_bin)
}

#[inline]
pub(crate) fn find_bin_16(lowers: &[u64; 16], last_bin: usize, u: u64) -> usize {
    let mut idx = 0usize;
    if lowers[idx + 8] <= u {
        idx += 8;
    }
    if lowers[idx + 4] <= u {
        idx += 4;
    }
    if lowers[idx + 2] <= u {
        idx += 2;
    }
    if lowers[idx + 1] <= u {
        idx += 1;
    }
    idx.min(last_bin)
}

#[inline]
pub(crate) fn find_bin_32(lowers: &[u64; 32], last_bin: usize, u: u64) -> usize {
    let mut idx = 0usize;
    if lowers[idx + 16] <= u {
        idx += 16;
    }
    if lowers[idx + 8] <= u {
        idx += 8;
    }
    if lowers[idx + 4] <= u {
        idx += 4;
    }
    if lowers[idx + 2] <= u {
        idx += 2;
    }
    if lowers[idx + 1] <= u {
        idx += 1;
    }
    idx.min(last_bin)
}

#[inline]
pub(crate) fn find_bin_64(lowers: &[u64; 64], last_bin: usize, u: u64) -> usize {
    let mut idx = 0usize;
    if lowers[idx + 32] <= u {
        idx += 32;
    }
    if lowers[idx + 16] <= u {
        idx += 16;
    }
    if lowers[idx + 8] <= u {
        idx += 8;
    }
    if lowers[idx + 4] <= u {
        idx += 4;
    }
    if lowers[idx + 2] <= u {
        idx += 2;
    }
    if lowers[idx + 1] <= u {
        idx += 1;
    }
    idx.min(last_bin)
}

#[inline]
pub(crate) fn find_bin_128(lowers: &[u64; 128], last_bin: usize, u: u64) -> usize {
    let mut idx = 0usize;
    if lowers[idx + 64] <= u {
        idx += 64;
    }
    if lowers[idx + 32] <= u {
        idx += 32;
    }
    if lowers[idx + 16] <= u {
        idx += 16;
    }
    if lowers[idx + 8] <= u {
        idx += 8;
    }
    if lowers[idx + 4] <= u {
        idx += 4;
    }
    if lowers[idx + 2] <= u {
        idx += 2;
    }
    if lowers[idx + 1] <= u {
        idx += 1;
    }
    idx.min(last_bin)
}

/// Branchless 8-step binary search on a `u64::MAX`-padded 256-entry `lowers` table.
#[inline]
#[must_use]
pub fn find_bin_256(lowers: &[u64; 256], last_bin: usize, u: u64) -> usize {
    let mut idx = 0usize;
    if lowers[idx + 128] <= u {
        idx += 128;
    }
    if lowers[idx + 64] <= u {
        idx += 64;
    }
    if lowers[idx + 32] <= u {
        idx += 32;
    }
    if lowers[idx + 16] <= u {
        idx += 16;
    }
    if lowers[idx + 8] <= u {
        idx += 8;
    }
    if lowers[idx + 4] <= u {
        idx += 4;
    }
    if lowers[idx + 2] <= u {
        idx += 2;
    }
    if lowers[idx + 1] <= u {
        idx += 1;
    }
    idx.min(last_bin)
}

/// Populate consecutive nonempty ranges of a sorted, nonempty sample.
/// Return the number of ranges, excluding the initial zero offset.
pub(crate) fn candidate_offsets(sample: &[u64], offsets: &mut [usize; MAX_PREFIXES]) -> usize {
    let sn = sample.len();
    offsets[0] = 0;
    let mut splitters: Vec<u64> = Vec::with_capacity(256);
    for k in 1..QUANTILE_SPLITS {
        splitters.push(sample[k * sn / QUANTILE_SPLITS]);
    }
    add_frequent_values(sample, (sn / 300).max(2), &mut splitters);
    splitters.sort_unstable();
    splitters.dedup();
    if splitters.len() > MAX_SPLITTERS {
        let stride_s = splitters.len() as f64 / MAX_SPLITTERS as f64;
        splitters = (0..MAX_SPLITTERS)
            .map(|k| splitters[(k as f64 * stride_s) as usize])
            .collect();
        splitters.dedup();
    }

    let mut m = 0;
    let mut end = 0;
    for limit in splitters {
        let start = end;
        end += sample[start..].partition_point(|&v| v < limit);
        if end > start {
            m += 1;
            offsets[m] = end;
        }
    }
    if end < sn {
        m += 1;
        offsets[m] = sn;
    }
    m
}

/// Learns `<= 256` sorted, contiguous bins `(lowers, ebits)` covering `[global_min, global_max]`
/// with zero patches from a strided `sample`.
#[must_use]
pub fn learn_bins_dp(
    sample: &mut [u64],
    total_valid: usize,
    global_min: u64,
    global_max: u64,
) -> (Vec<u64>, Vec<u8>) {
    if global_min >= global_max {
        return (vec![global_min], vec![0]);
    }
    if sample.is_empty() {
        let span = global_max - global_min;
        let eb = (64 - span.leading_zeros()) as u8;
        return (vec![global_min], vec![eb]);
    }
    sample.sort_unstable();
    let sn = sample.len();

    let mut offsets = [0; MAX_PREFIXES];
    let m = candidate_offsets(sample, &mut offsets);
    let scale = total_valid.max(1) as f64 / sn as f64;
    let log2_sn = log2_f64(sn as f64);
    let bin_cost = |l: usize, r: usize| {
        let count = (offsets[r] - offsets[l]) as f64;
        let span = sample[offsets[r] - 1] - sample[offsets[l]];
        let width = u64::BITS - span.leading_zeros();
        (count * scale) * (log2_sn - log2_f64(count) + f64::from(width)) + BIN_META_BITS
    };

    let mut parent = [0; MAX_PREFIXES];
    let bin_count = partition::<MAX_DP_BINS>(m, bin_cost, &mut parent);
    let mut lowers = Vec::with_capacity(2 * bin_count + 1);
    let mut ebits = Vec::with_capacity(2 * bin_count + 1);
    let mut push = |lo: u64, hi: u64| {
        lowers.push(lo);
        ebits.push((u64::BITS - (hi - lo).leading_zeros()) as u8);
    };
    // Walk the partition backwards, filling gaps between sampled ranges.
    let mut j = m;
    if sample[sn - 1] < global_max {
        push(sample[sn - 1] + 1, global_max);
    }
    while j > 0 {
        let l = parent[j];
        let lo = sample[offsets[l]];
        push(lo, sample[offsets[j] - 1]);
        let gap_lo = if l == 0 {
            global_min
        } else {
            sample[offsets[l] - 1] + 1
        };
        if gap_lo < lo {
            push(gap_lo, lo - 1);
        }
        j = l;
    }
    lowers.reverse();
    ebits.reverse();
    (lowers, ebits)
}

fn add_frequent_values(sorted: &[u64], threshold: usize, splitters: &mut Vec<u64>) {
    // Every run of at least `threshold` values crosses a chunk end. At the
    // first such end, the run starts inside this chunk. Probe its last
    // required element, which may be in the final partial chunk.
    let mut previous = None;
    for (i, chunk) in sorted.chunks_exact(threshold).enumerate() {
        let value = chunk[threshold - 1];
        if previous == Some(value) {
            continue;
        }
        previous = Some(value);
        let start = chunk.partition_point(|&v| v < value);
        let chunk_end = (i + 1) * threshold - 1;
        if sorted.get(chunk_end + start) == Some(&value) {
            splitters.push(value);
            if let Some(next) = value.checked_add(1) {
                splitters.push(next);
            }
        }
    }
}

/// Set `parent[j]` to the start of each bin on the cheapest path to `m`.
fn partition<const K: usize>(
    m: usize,
    bin_cost: impl Fn(usize, usize) -> f64,
    parent: &mut [usize],
) -> usize {
    // The per-bin penalty is additive, so the unrestricted optimum suffices if it fits.
    let mut costs = [0.0; MAX_PREFIXES];
    for j in 1..=m {
        let mut best = bin_cost(0, j);
        let mut best_l = 0;
        for l in 1..j {
            let cost = costs[l] + bin_cost(l, j);
            if cost < best {
                best = cost;
                best_l = l;
            }
        }
        costs[j] = best;
        parent[j] = best_l;
    }

    let mut bin_count = 0;
    let mut j = m;
    while j > 0 {
        bin_count += 1;
        j = parent[j];
    }
    if bin_count <= K {
        return bin_count;
    }
    bounded_partition::<K>(m, bin_cost, parent)
}

fn bounded_partition<const K: usize>(
    m: usize,
    bin_cost: impl Fn(usize, usize) -> f64,
    parent: &mut [usize],
) -> usize {
    // costs[j][k] covers j intervals with k + 1 bins. Update all bin counts for one edge at a time.
    let mut costs = vec![[f64::INFINITY; K]; m + 1];
    for j in 1..=m {
        let (prefixes, rest) = costs.split_at_mut(j);
        let best = &mut rest[0];
        best[0] = bin_cost(0, j);
        for l in 1..j {
            let edge = bin_cost(l, j);
            let prefix = &prefixes[l];
            for k in 0..l.min(K - 1) {
                let cost = prefix[k] + edge;
                best[k + 1] = best[k + 1].min(cost);
            }
        }
    }

    let mut best = 0;
    for k in 1..K {
        if costs[m][k] < costs[m][best] {
            best = k;
        }
    }
    // Recompute just the winning path instead of maintaining a second table of parents.
    let mut j = m;
    for k in (1..=best).rev() {
        let mut min_cost = f64::INFINITY;
        for l in k..j {
            let cost = costs[l][k - 1] + bin_cost(l, j);
            if cost < min_cost {
                min_cost = cost;
                parent[j] = l;
            }
        }
        j = parent[j];
    }
    parent[j] = 0;
    best + 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frequent_values_match_full_run_counts_at_every_alignment() {
        for threshold in 2..=12 {
            for prefix in 0..threshold {
                for len in 0..=3 * threshold {
                    let mut sample = vec![0; prefix];
                    sample.extend(core::iter::repeat_n(1, len));
                    sample.extend(core::iter::repeat_n(2, threshold - 1));
                    sample.extend(core::iter::repeat_n(u64::MAX, threshold));

                    let mut expected = Vec::new();
                    for run in sample.chunk_by(|a, b| a == b) {
                        if run.len() >= threshold {
                            expected.push(run[0]);
                            expected.extend(run[0].checked_add(1));
                        }
                    }
                    let mut actual = Vec::new();
                    add_frequent_values(&sample, threshold, &mut actual);
                    assert_eq!(actual, expected);
                }
            }
        }
    }

    #[test]
    fn partition_matches_exhaustive_search() {
        const N: usize = 8;
        const LIMIT: usize = 3;
        // Vary the penalty so the optimum falls on both sides of the limit.
        for penalty in [0, 2, 6, 12, 40] {
            let cost = |l: usize, r: usize| (r - l).pow(2) + penalty;
            let mut expected = cost(0, N);
            for i in 1..N {
                expected = expected.min(cost(0, i) + cost(i, N));
                for j in i + 1..N {
                    expected = expected.min(cost(0, i) + cost(i, j) + cost(j, N));
                }
            }

            let mut parent = [0; N + 1];
            let count = partition::<LIMIT>(N, |l, r| cost(l, r) as f64, &mut parent);
            assert!(count <= LIMIT);
            let mut actual = 0;
            let mut j = N;
            for _ in 0..count {
                assert!(parent[j] < j);
                actual += cost(parent[j], j);
                j = parent[j];
            }
            assert_eq!(j, 0);
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn sparse_sample_respects_bin_limit_and_fills_gaps() {
        for n in [MAX_DP_BINS, MAX_DP_BINS + 1] {
            let mut sample: Vec<_> = (1..=n as u64).map(|v| v << 32).collect();
            let (lowers, widths) = learn_bins_dp(&mut sample, 65_536, 0, u64::MAX);
            assert_eq!(lowers.len(), 2 * MAX_DP_BINS + 1);
            assert_eq!(lowers[0], 0);
            assert_eq!(lowers.len(), widths.len());
            for (i, (&lo, &width)) in lowers.iter().zip(&widths).enumerate() {
                let hi = lowers.get(i + 1).map_or(u64::MAX, |&next| next - 1);
                assert_eq!(u32::from(width), u64::BITS - (hi - lo).leading_zeros());
            }
        }
    }
}
