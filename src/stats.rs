// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Count symbols and residual bits without materializing the encoded streams.

use alloc::vec::Vec;

use crate::POW2_EBITS;
use crate::dp::BIN_META_BITS;
use crate::dp::MAX_DP_BINS;
use crate::dp::MAX_PREFIXES;
use crate::dp::log2_f64;
use crate::dp::sample_intervals;
use crate::learn_bins_dp;
use crate::pow2_sym;

/// Sample costs before encoding the bin IDs or padding the residual lanes.
#[derive(Debug, PartialEq, Eq)]
pub struct BinStats {
    /// Number of sampled values assigned to each bin ID.
    pub counts: [u64; 256],
    /// Sum of the assigned bin widths over the sample.
    pub residual_bits: u64,
    /// Number of entries to store in the explicit table, including gap bins.
    /// The implicit power-of-two table needs no entries.
    pub explicit_bins: usize,
}

impl BinStats {
    /// Score nonnegative integers using the implicit power-of-two table.
    #[must_use]
    pub fn pow2(values: impl IntoIterator<Item = u64>) -> Self {
        let mut counts = [0; 256];
        let mut residual_bits = 0;
        for value in values {
            let id = usize::from(pow2_sym(value));
            counts[id] += 1;
            residual_bits += u64::from(POW2_EBITS[id]);
        }
        Self {
            counts,
            residual_bits,
            explicit_bins: 0,
        }
    }

    /// Sort a sample of ordered values in place and score every value against a learned table.
    ///
    /// `total_values` is the column length used to amortize table costs during learning.
    /// If the sample exceeds the scratch space, train on evenly spaced quantiles including
    /// both endpoints. Returns `None` for an empty sample or insufficient space for both
    /// endpoints when subsampling.
    #[must_use]
    pub fn learned(sample: &mut [u64], total_values: usize, scratch: &mut [u64]) -> Option<Self> {
        sample.sort_unstable();
        let min = *sample.first()?;
        let max = *sample.last()?;
        let training = if sample.len() <= scratch.len() {
            &mut *sample
        } else {
            if scratch.len() < 2 {
                return None;
            }
            let intervals = (scratch.len() - 1) as u128;
            for (i, point) in scratch.iter_mut().enumerate() {
                let index = i as u128 * (sample.len() - 1) as u128 / intervals;
                *point = sample[index as usize];
            }
            scratch
        };
        let (lowers, widths) = learn_bins_dp(training, total_values, min, max);
        let mut counts = [0; 256];
        let mut residual_bits = 0;
        let mut start = 0;
        for (id, &width) in widths.iter().enumerate() {
            let end = match lowers.get(id + 1) {
                Some(&next) => start + sample[start..].partition_point(|&v| v < next),
                None => sample.len(),
            };
            counts[id] = (end - start) as u64;
            residual_bits += counts[id] * u64::from(width);
            start = end;
        }
        Some(Self {
            counts,
            residual_bits,
            explicit_bins: lowers.len(),
        })
    }

    /// Estimate the learned histogram without running the full partition search.
    /// Start at the encoder's candidate boundaries, then merge adjacent ranges.
    ///
    /// Sorts the ordered values in place. Uses the column length `total_values`
    /// to price table entries, retaining frequent values as candidates even
    /// when there are many distinct values. Returns `None` for an empty sample.
    /// Use [`Self::learned`] to score a table trained by the encoder instead.
    #[must_use]
    pub fn estimate_learned(sample: &mut [u64], total_values: usize) -> Option<Self> {
        if sample.is_empty() {
            return None;
        }
        sample.sort_unstable();
        let mut offsets = [0; MAX_PREFIXES];
        let (m, _) = sample_intervals(sample, &mut offsets);
        let mut edges = offsets[..=m].to_vec();
        let width = |l: usize, r: usize| u64::BITS - (sample[r - 1] - sample[l]).leading_zeros();

        // Compare costs in sample bits. The common log2(sample.len()) term cancels.
        let overhead = BIN_META_BITS * sample.len() as f64 / total_values.max(1) as f64;
        let cost = |l: usize, r: usize| {
            let count = (r - l) as f64;
            count * (f64::from(width(l, r)) - log2_f64(count)) + overhead
        };
        let merge_cost = |w: &[usize]| cost(w[0], w[2]) - cost(w[0], w[1]) - cost(w[1], w[2]);
        let mut costs: Vec<_> = edges.windows(3).map(merge_cost).collect();
        while !costs.is_empty() {
            let best = costs.iter().copied().fold(f64::INFINITY, f64::min);
            if edges.len() <= MAX_DP_BINS + 1 && best >= 0.0 {
                break;
            }
            let i = costs.iter().position(|&c| c <= best)?;
            edges.remove(i + 1);
            costs.remove(i);
            // Only the costs of the two neighbouring boundaries changed.
            if i > 0 {
                costs[i - 1] = merge_cost(&edges[i - 1..]);
            }
            if i < costs.len() {
                costs[i] = merge_cost(&edges[i..]);
            }
        }

        let mut counts = [0; 256];
        let mut residual_bits = 0;
        let mut explicit_bins = 0;
        for pair in edges.windows(2) {
            let (l, r) = (pair[0], pair[1]);
            // Reserve an ID for an unobserved gap, as the encoder does.
            if l > 0 && sample[l] - sample[l - 1] > 1 {
                explicit_bins += 1;
            }
            let count = (r - l) as u64;
            counts[explicit_bins] = count;
            residual_bits += count * u64::from(width(l, r));
            explicit_bins += 1;
        }
        Some(Self {
            counts,
            residual_bits,
            explicit_bins,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack_4way_from_ordered;

    #[test]
    fn pow2_counts_include_zero_width_ids_and_the_largest_integer() {
        let stats = BinStats::pow2([0, 1, 1, 2, 3, u64::MAX]);
        assert_eq!(stats.explicit_bins, 0);
        assert_eq!(&stats.counts[..3], &[1, 2, 2]);
        assert_eq!(stats.counts[64], 1);
        assert_eq!(stats.residual_bits, 65);
        assert_eq!(BinStats::pow2([0, 1]).residual_bits, 0);
    }

    #[test]
    fn quantile_training_scores_the_full_sample_including_gaps() {
        let values = [u64::MAX, 4, 1, 4, 0, 42, u64::MAX - 1];
        let mut sorted = values;
        let stats = BinStats::learned(&mut sorted, 8192, &mut [0; 3]).expect("valid sample");
        assert_eq!(sorted, [0, 1, 4, 4, 42, u64::MAX - 1, u64::MAX]);
        let (lo, widths) = learn_bins_dp(&mut [0, 4, u64::MAX], 8192, 0, u64::MAX);
        let (ids, _, _) = pack_4way_from_ordered(&values, &lo, &widths, 4);
        let mut counts = [0u64; 256];
        let mut bits = 0;
        for id in ids {
            counts[usize::from(id)] += 1;
            bits += u64::from(widths[usize::from(id)]);
        }
        assert_eq!(stats.counts, counts);
        assert_eq!(stats.residual_bits, bits);
        assert_eq!(stats.explicit_bins, lo.len());
    }

    #[test]
    fn learned_handles_empty_short_and_constant_samples() {
        assert!(BinStats::learned(&mut [], 0, &mut [0; 4]).is_none());
        assert!(BinStats::learned(&mut [1, 2], 2, &mut [0; 1]).is_none());
        let stats = BinStats::learned(&mut [7; 3], 3, &mut [0; 4]).expect("constant");
        assert_eq!(stats.counts[0], 3);
        assert_eq!(stats.residual_bits, 0);
        assert_eq!(stats.explicit_bins, 1);
    }

    #[test]
    fn estimate_keeps_repeated_values_and_their_gaps() {
        assert!(BinStats::estimate_learned(&mut [], 0).is_none());
        let constant = BinStats::estimate_learned(&mut [7; 64], 64).expect("constant");
        assert_eq!(constant.counts[0], 64);
        assert_eq!(constant.explicit_bins, 1);
        assert_eq!(constant.residual_bits, 0);

        let mut values: Vec<_> = (0..96u64)
            .rev()
            .map(|v| v << 48)
            .cycle()
            .take(96 * 64)
            .collect();
        let n = values.len();
        let stats = BinStats::estimate_learned(&mut values, n).expect("sample");
        assert_eq!(stats.explicit_bins, 191);
        assert_eq!(stats.residual_bits, 0);
        for (i, &count) in stats.counts[..191].iter().enumerate() {
            assert_eq!(count, if i % 2 == 0 { 64 } else { 0 });
        }
    }

    #[test]
    fn estimate_bounds_the_table_even_with_many_sparse_values() {
        let mut values: Vec<_> = (0..256u64)
            .map(|v| v * (u64::MAX / 255))
            .cycle()
            .take(8192)
            .collect();
        let stats = BinStats::estimate_learned(&mut values, 8192).expect("sample");
        assert_eq!(stats.counts.iter().sum::<u64>(), 8192);
        assert!(stats.explicit_bins < 2 * MAX_DP_BINS);
        assert!(stats.counts[stats.explicit_bins..].iter().all(|&n| n == 0));
        assert!(stats.residual_bits > 0);
    }
}
