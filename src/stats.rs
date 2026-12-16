// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Count symbols and residual bits without materializing the encoded streams.

use crate::POW2_EBITS;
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
}
