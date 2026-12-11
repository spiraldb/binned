// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Sampled dynamic-programming bin learner and branchless binary-search bin lookup.

use alloc::vec;
use alloc::vec::Vec;
use core::mem;

/// Maximum DP-learned bins before contiguous gap insertion (`<= 256` total bins after gaps).
const MAX_DP_BINS: usize = 120;
const QUANTILE_SPLITS: usize = 160;
const BIN_META_BITS: f64 = 80.0;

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

#[derive(Clone, Copy)]
struct ElemInterval {
    min: u64,
    max: u64,
    count: u64,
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

    let mut splitters: Vec<u64> = Vec::with_capacity(256);
    for k in 1..QUANTILE_SPLITS {
        splitters.push(sample[k * sn / QUANTILE_SPLITS]);
    }
    let hh_thresh = (sn / 300).max(2);
    let mut idx = 0;
    while idx < sn {
        let v = sample[idx];
        let mut end = idx + 1;
        while end < sn && sample[end] == v {
            end += 1;
        }
        if end - idx >= hh_thresh {
            splitters.push(v);
            if let Some(next_v) = v.checked_add(1) {
                splitters.push(next_v);
            }
        }
        idx = end;
    }
    splitters.sort_unstable();
    splitters.dedup();
    if splitters.len() > 220 {
        let stride_s = splitters.len() as f64 / 220.0;
        splitters = (0..220)
            .map(|k| splitters[(f64::from(k) * stride_s) as usize])
            .collect();
        splitters.dedup();
    }

    let mut intervals: Vec<ElemInterval> = Vec::with_capacity(splitters.len() + 1);
    let mut s_idx = 0usize;
    let mut split_cursor = 0usize;
    while s_idx < sn {
        while split_cursor < splitters.len() && splitters[split_cursor] <= sample[s_idx] {
            split_cursor += 1;
        }
        let limit = if split_cursor < splitters.len() {
            splitters[split_cursor]
        } else {
            u64::MAX
        };
        let start = s_idx;
        let lo = sample[start];
        while s_idx < sn && (split_cursor == splitters.len() || sample[s_idx] < limit) {
            s_idx += 1;
        }
        intervals.push(ElemInterval {
            min: lo,
            max: sample[s_idx - 1],
            count: (s_idx - start) as u64,
        });
    }

    let m = intervals.len();
    let k_max = MAX_DP_BINS.min(m);
    let scale = (total_valid.max(1) as f64) / (sn as f64);
    let mut prefix_counts = vec![0u64; m + 1];
    for i in 0..m {
        prefix_counts[i + 1] = prefix_counts[i] + intervals[i].count;
    }
    let log2_sn = log2_f64(sn as f64);

    let bin_cost = |l: usize, r: usize| -> f64 {
        let c = prefix_counts[r] - prefix_counts[l];
        let span = intervals[r - 1].max - intervals[l].min;
        let ebits = if span == 0 {
            0u32
        } else {
            64 - span.leading_zeros()
        };
        let c_f = c as f64;
        (c_f * scale) * (log2_sn - log2_f64(c_f) + f64::from(ebits)) + BIN_META_BITS
    };

    // Fast path: unconstrained 1D shortest-path DP in O(M^2). Because `BIN_META_BITS` is an
    // additive per-bin cost, whenever the unconstrained optimum uses `<= k_max` bins it is
    // identical to the global optimum over `1..=k_max` bins without the `O(K)` outer loop.
    let mut dp = vec![f64::INFINITY; m + 1];
    let mut prev_idx = vec![0u16; m + 1];
    dp[0] = 0.0;
    for j in 1..=m {
        let mut best = f64::INFINITY;
        let mut best_l = 0usize;
        for l in 0..j {
            let c = dp[l] + bin_cost(l, j);
            if c < best {
                best = c;
                best_l = l;
            }
        }
        dp[j] = best;
        prev_idx[j] = best_l as u16;
    }

    let mut dp_ranges = Vec::with_capacity(k_max);
    let mut j = m;
    while j > 0 {
        let l = usize::from(prev_idx[j]);
        dp_ranges.push((intervals[l].min, intervals[j - 1].max));
        j = l;
    }

    // Rare fallback: unconstrained optimum exceeded `k_max`; solve k-bounded DP with a
    // precomputed `O(M^2)` cost table so `log2` is never recomputed inside the `k` loop.
    if dp_ranges.len() > k_max {
        let stride = m + 1;
        let mut costs = vec![f64::INFINITY; m * stride];
        for l in 0..m {
            let row = &mut costs[l * stride..(l + 1) * stride];
            for r in (l + 1)..=m {
                row[r] = bin_cost(l, r);
            }
        }
        let mut prev = vec![f64::INFINITY; m + 1];
        let mut curr = vec![f64::INFINITY; m + 1];
        let mut parent = vec![vec![0u16; m + 1]; k_max + 1];
        prev[1..=m].copy_from_slice(&costs[1..=m]);
        let mut best_k = 1usize;
        let mut best_cost = prev[m];
        for k in 2..=k_max {
            curr.fill(f64::INFINITY);
            for j in k..=m {
                let mut best = f64::INFINITY;
                let mut best_i = k - 1;
                for l in (k - 1)..j {
                    let c = prev[l] + costs[l * stride + j];
                    if c < best {
                        best = c;
                        best_i = l;
                    }
                }
                curr[j] = best;
                parent[k][j] = best_i as u16;
            }
            if curr[m] < best_cost {
                best_cost = curr[m];
                best_k = k;
            }
            mem::swap(&mut prev, &mut curr);
            if k >= best_k + 4 {
                break;
            }
        }
        dp_ranges.clear();
        let mut cur = m;
        for k in (1..=best_k).rev() {
            let l = usize::from(parent[k][cur]);
            dp_ranges.push((intervals[l].min, intervals[cur - 1].max));
            cur = l;
        }
    }
    dp_ranges.reverse();

    let mut lowers = Vec::with_capacity(dp_ranges.len() * 2 + 2);
    let mut ebits = Vec::with_capacity(dp_ranges.len() * 2 + 2);
    let mut push = |lo: u64, hi: u64| {
        let span = hi - lo;
        let eb = if span == 0 {
            0
        } else {
            (64 - span.leading_zeros()) as u8
        };
        lowers.push(lo);
        ebits.push(eb);
    };
    if global_min < dp_ranges[0].0 {
        push(global_min, dp_ranges[0].0 - 1);
    }
    for (idx, &(lo, hi)) in dp_ranges.iter().enumerate() {
        push(lo, hi);
        if idx + 1 < dp_ranges.len() {
            let next_lo = dp_ranges[idx + 1].0;
            if let Some(gap_lo) = hi.checked_add(1)
                && gap_lo < next_lo
            {
                push(gap_lo, next_lo - 1);
            }
        }
    }
    if let Some(&(_, last_hi)) = dp_ranges.last()
        && last_hi < global_max
    {
        push(last_hi + 1, global_max);
    }
    (lowers, ebits)
}
