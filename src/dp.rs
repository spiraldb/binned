// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Sampled dynamic-programming bin learner and branchless binary-search bin lookup.

use alloc::vec;
use alloc::vec::Vec;

use crate::pack::decode::MAX_SINGLE_WORD_BITS;

/// Maximum DP-learned bins before contiguous gap insertion (`<= 256` total bins after gaps).
pub(crate) const MAX_DP_BINS: usize = 120;
const MAX_SPLITTERS: usize = 220;
// One more interval than splitters, plus the empty prefix.
pub(crate) const MAX_PREFIXES: usize = MAX_SPLITTERS + 2;
const QUANTILE_SPLITS: usize = 160;
pub(crate) const BIN_META_BITS: f64 = 80.0;
// A single wide remainder can force a whole 16-value group down the
// two-word decode path. The penalty affects partition selection only.
const WIDE_PENALTY_BITS: f64 = 16.0;
const WORD_SPAN: u64 = 1 << MAX_SINGLE_WORD_BITS;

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
        // cubic in `(m - 1)`, continuous across powers of two (max error < 0.014, enough for
        // DP cost).
        let bits = x.to_bits();
        let exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
        let mant = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
        let t = mant - 1.0;
        let log2_e = core::f64::consts::LOG2_E;
        let log2_m = t * (log2_e - t * (log2_e * 0.5 - t * 0.278_652_48));
        f64::from(exp) + log2_m
    }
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
    let (m, wide_gap) = sample_intervals(sample, &mut offsets);

    let scale = total_valid.max(1) as f64 / sn as f64;
    let log2_sn = log2_f64(sn as f64);
    // A candidate endpoint participates in many cost comparisons. Keep
    // the first and last values together in the working set instead of
    // looking them up through offsets in the sorted sample each time.
    let mut first = [0; MAX_PREFIXES];
    let mut last = [0; MAX_PREFIXES];
    for i in 0..m {
        first[i] = sample[offsets[i]];
        last[i + 1] = sample[offsets[i + 1] - 1];
    }
    let bin_cost = |l: usize, r: usize| {
        let count = (offsets[r] - offsets[l]) as f64;
        let span = last[r] - first[l];
        let width = u64::BITS - span.leading_zeros();
        let penalty = if wide_gap && span >= WORD_SPAN {
            WIDE_PENALTY_BITS
        } else {
            0.0
        };
        (count * scale) * (log2_sn - log2_f64(count) + f64::from(width) + penalty) + BIN_META_BITS
    };

    let mut parent = [0; MAX_PREFIXES];
    let bin_count = if prefer_merges(sample, &offsets[..=m]) {
        merge_bins::<MAX_DP_BINS>(m, bin_cost, &mut parent)
    } else {
        partition::<MAX_DP_BINS>(m, bin_cost, &mut parent)
    };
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

fn frequent_runs(
    sorted: &[u64],
    threshold: usize,
) -> impl Iterator<Item = core::ops::Range<usize>> + '_ {
    // Every qualifying run crosses a chunk end. Its first such chunk
    // contains the start, even if the run ends in a partial chunk.
    let mut previous = None;
    sorted
        .chunks_exact(threshold)
        .enumerate()
        .filter_map(move |(i, chunk)| {
            let value = chunk[threshold - 1];
            if previous == Some(value) {
                return None;
            }
            previous = Some(value);
            let start = i * threshold + chunk.partition_point(|&v| v < value);
            let tail = &sorted[start..];
            if tail.get(threshold - 1) != Some(&value) {
                return None;
            }
            let end = start + threshold + tail[threshold..].partition_point(|&v| v == value);
            Some(start..end)
        })
}

/// Select candidate boundaries in the sorted sample. A frequent value needs
/// both ends of its run as candidates to give the DP a zero-bit option.
/// Also return whether a tail gap needs wider than single-word reads.
pub(crate) fn sample_intervals(
    sample: &[u64],
    offsets: &mut [usize; MAX_PREFIXES],
) -> (usize, bool) {
    let n = sample.len();
    let mut frequent = Vec::new();
    let mut quantiles = Vec::with_capacity(QUANTILE_SPLITS);
    // Divide before multiplying so the quantile positions also fit usize
    // for large externally supplied samples.
    let quantile =
        |k: usize| (n / QUANTILE_SPLITS) * k + (n % QUANTILE_SPLITS) * k / QUANTILE_SPLITS;
    let mut prev = sample[0];
    let mut start = 0;
    for k in 1..QUANTILE_SPLITS {
        let i = quantile(k);
        let value = sample[i];
        if value != prev {
            start += sample[start..i].partition_point(|&v| v < value);
            quantiles.push(start);
            prev = value;
        }
    }

    for run in frequent_runs(sample, (n / 512).max(2)) {
        let start = run.start;
        let end = run.end;
        if run.len() >= (n / 300).max(2) || isolated(sample, start, end) {
            frequent.push((run.len(), start));
        }
    }

    let mut splits = Vec::with_capacity(MAX_PREFIXES);
    splits.push(0);
    splits.push(n);
    // Give tail gaps priority over the frequency and quantile budgets.
    if sample[n - 1] - sample[0] >= WORD_SPAN {
        for cut in wide_tail_cuts(sample) {
            if splits.last() != Some(&cut) {
                splits.push(cut);
            }
        }
    }
    let wide_gap = splits.len() > 2;
    let limit = (MAX_PREFIXES - splits.len()) / 2;
    if frequent.len() > limit {
        frequent.select_nth_unstable_by(limit, |a, b| b.cmp(a));
        frequent.truncate(limit);
    }
    for (count, start) in frequent {
        splits.extend([start, start + count]);
    }
    splits.sort_unstable();
    splits.dedup();
    quantiles.retain(|q| splits.binary_search(q).is_err());
    let count = (MAX_PREFIXES - splits.len()).min(quantiles.len());
    for k in 0..count {
        splits.push(quantiles[k * quantiles.len() / count]);
    }
    splits.sort_unstable();
    offsets[..splits.len()].copy_from_slice(&splits);
    (splits.len() - 1, wide_gap)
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
        #[expect(clippy::needless_range_loop, reason = "`l` is also a boundary")]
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
        #[expect(clippy::needless_range_loop, reason = "`l` is also a boundary")]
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
        #[expect(clippy::needless_range_loop, reason = "`l` is also a boundary")]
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

/// Find the inner edges of distant tails. A value in a bin spanning
/// this gap would need a second word on unaligned reads.
fn wide_tail_cuts(sample: &[u64]) -> impl Iterator<Item = usize> + '_ {
    let first = sample[0];
    let last = sample[sample.len() - 1];
    let left = sample.partition_point(|&v| v - first < WORD_SPAN);
    let right = sample.partition_point(|&v| last - v >= WORD_SPAN);
    [left, right].into_iter().filter(move |&cut| {
        cut > 0 && cut < sample.len() && sample[cut] - sample[cut - 1] >= WORD_SPAN
    })
}

/// Absorbing the value into either neighbouring range would require
/// more than 32 remainder bits per occurrence.
fn isolated(sample: &[u64], start: usize, end: usize) -> bool {
    start > 0
        && end < sample.len()
        && sample[start] - sample[start - 1] > u64::from(u32::MAX)
        && sample[end] - sample[start] > u64::from(u32::MAX)
}

/// Preserving both ends of repeated runs can make even the first DP
/// expensive. Prefer local merges once isolated runs fill half the budget.
fn prefer_merges(sample: &[u64], offsets: &[usize]) -> bool {
    if offsets.len() <= MAX_DP_BINS / 2 + 1 {
        return false;
    }
    offsets
        .windows(2)
        .filter(|w| {
            let (start, end) = (w[0], w[1]);
            end - start >= 2 && sample[start] == sample[end - 1] && isolated(sample, start, end)
        })
        .count()
        >= MAX_DP_BINS / 2
}

/// Approximate the constrained partition by repeatedly dropping the cheapest
/// boundary. After reaching the limit, keep merging only if it saves bits.
fn merge_bins<const K: usize>(
    m: usize,
    bin_cost: impl Fn(usize, usize) -> f64,
    parent: &mut [usize],
) -> usize {
    let mut bin_count = m;
    #[expect(clippy::needless_range_loop, reason = "`j` is also the value")]
    for j in 1..=m {
        parent[j] = j - 1;
    }
    // Each live boundary has two neighbours. Removing it changes only their costs.
    let merge_cost =
        |left, mid, right| bin_cost(left, right) - bin_cost(left, mid) - bin_cost(mid, right);
    let mut next = [0; MAX_PREFIXES];
    let mut delta = [f64::INFINITY; MAX_PREFIXES];
    for i in 0..m {
        next[i] = i + 1;
        if i > 0 {
            delta[i] = merge_cost(i - 1, i, i + 1);
        }
    }
    while bin_count > 1 {
        // Reduce first so the minimum can be vectorized. Ties go to the first cut.
        let mut best = f64::INFINITY;
        for &cost in &delta[1..m] {
            best = best.min(cost);
        }
        if bin_count <= K && best >= 0.0 {
            break;
        }
        let mut cut = 1;
        while delta[cut] > best {
            cut += 1;
        }
        delta[cut] = f64::INFINITY;
        let left = parent[cut];
        let right = next[cut];
        next[left] = right;
        parent[right] = left;
        for middle in [left, right] {
            if middle != 0 && middle != m {
                delta[middle] = merge_cost(parent[middle], middle, next[middle]);
            }
        }
        bin_count -= 1;
    }
    // Refine each remaining cut once with both neighbours fixed.
    let mut left = 0;
    while next[left] != m {
        let middle = next[left];
        let right = next[middle];
        let mut cut = middle;
        if right > left + 2 {
            let mut best = bin_cost(left, middle) + bin_cost(middle, right);
            for i in left + 1..right {
                let score = bin_cost(left, i) + bin_cost(i, right);
                if score < best {
                    cut = i;
                    best = score;
                }
            }
            parent[cut] = left;
            parent[right] = cut;
            next[cut] = right;
        }
        left = cut;
    }
    bin_count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frequent_runs_match_full_run_counts_at_every_alignment() {
        for threshold in 2..=12 {
            for prefix in 0..threshold {
                for len in 0..=3 * threshold {
                    let mut sample = vec![0; prefix];
                    sample.extend(core::iter::repeat_n(1, len));
                    sample.extend(core::iter::repeat_n(2, threshold - 1));
                    sample.extend(core::iter::repeat_n(u64::MAX, threshold));

                    let mut expected = Vec::new();
                    let mut start = 0;
                    for run in sample.chunk_by(|a, b| a == b) {
                        if run.len() >= threshold {
                            expected.push(start..start + run.len());
                        }
                        start += run.len();
                    }
                    let actual: Vec<_> = frequent_runs(&sample, threshold).collect();
                    assert_eq!(actual, expected);
                }
            }
        }
    }

    #[test]
    fn isolated_run_below_the_usual_frequency_cutoff_gets_both_boundaries() {
        // The first quantile is at row 19. The six copies are below the
        // ordinary frequency cutoff. Only a wide gap justifies both cuts.
        for gap in [1024, 1u64 << 40] {
            let mut sample = vec![0; 6];
            sample.extend([gap; 6]);
            sample.extend(2 * gap..2 * gap + 3060);
            let mut offsets = [0; MAX_PREFIXES];
            let (m, _) = sample_intervals(&sample, &mut offsets);
            assert_eq!(
                offsets[..=m].windows(2).any(|w| w == [6, 12]),
                gap > u64::from(u32::MAX)
            );
        }
    }

    #[test]
    fn wide_tails_keep_both_cuts_under_pressure() {
        let mut sample = vec![0];
        for v in 0..200u64 {
            sample.extend([WORD_SPAN * 2 + (v << 40); 64]);
        }
        sample.push(u64::MAX);
        let mut offsets = [0; MAX_PREFIXES];
        let (m, wide) = sample_intervals(&sample, &mut offsets);
        assert!(wide);
        assert_eq!(offsets[1], 1);
        assert_eq!(offsets[m - 1], sample.len() - 1);
        assert!(offsets[..=m].windows(2).all(|w| w[0] < w[1]));
        let (lo, widths) = learn_bins_dp(&mut sample, 262_144, 0, u64::MAX);
        assert!(lo.len() <= MAX_DP_BINS * 2 + 1);
        for v in sample {
            let i = lo.partition_point(|&x| x <= v) - 1;
            assert!(u64::BITS - (v - lo[i]).leading_zeros() <= u32::from(widths[i]));
        }
    }

    #[test]
    fn frequent_runs_keep_both_endpoints_under_splitter_pressure() {
        let mut sample = Vec::new();
        for v in 0..300u64 {
            sample.extend(core::iter::repeat_n(
                v << 40,
                if v % 3 == 0 { 80 } else { 20 },
            ));
        }
        let mut offsets = [0; MAX_PREFIXES];
        let (m, _) = sample_intervals(&sample, &mut offsets);
        let cuts = &offsets[..=m];
        assert_eq!(cuts[0], 0);
        assert_eq!(cuts[m], sample.len());
        assert!(cuts.windows(2).all(|p| p[0] < p[1]));
        for start in (0..sample.len()).step_by(120) {
            assert!(cuts.contains(&start));
            assert!(cuts.contains(&(start + 80)));
        }
    }

    #[test]
    fn tail_cuts_require_a_gap_wider_than_one_unaligned_read() {
        let sample = [0, WORD_SPAN - 1];
        assert_eq!(wide_tail_cuts(&sample).count(), 0);
        let sample = [0, WORD_SPAN, WORD_SPAN + 1, u64::MAX];
        assert_eq!(wide_tail_cuts(&sample).collect::<Vec<_>>(), [1, 3]);
    }

    #[test]
    fn merge_selection_counts_only_isolated_interior_runs() {
        let offsets: Vec<_> = (0..=MAX_DP_BINS + 1).map(|i| 2 * i).collect();
        let sample: Vec<_> = (0..=MAX_DP_BINS)
            .flat_map(|i| [(i as u64) << 40; 2])
            .collect();
        assert!(prefer_merges(&sample, &offsets));
        // The first and last runs have only one neighbour each.
        for interior in [MAX_DP_BINS / 2 - 1, MAX_DP_BINS / 2] {
            let end = interior + 2;
            assert_eq!(
                prefer_merges(&sample[..offsets[end]], &offsets[..=end]),
                interior >= MAX_DP_BINS / 2
            );
        }
        let dense: Vec<_> = sample.iter().map(|v| v >> 40).collect();
        assert!(!prefer_merges(&dense, &offsets));
    }

    #[test]
    fn adjacent_merges_keep_a_valid_path_and_can_stop_below_the_limit() {
        const N: usize = 190;
        for penalty in [0.0, 1e6] {
            let mut parent = [0; N + 1];
            let count =
                merge_bins::<MAX_DP_BINS>(N, |a, b| ((b - a).pow(2) as f64) + penalty, &mut parent);
            assert_eq!(count, if penalty > 0.0 { 1 } else { MAX_DP_BINS });
            let mut end = N;
            for _ in 0..count {
                assert!(parent[end] < end);
                end = parent[end];
            }
            assert_eq!(end, 0);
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
