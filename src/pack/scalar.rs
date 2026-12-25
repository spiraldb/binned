// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Scalar bin lookup and four-lane packing for explicit tables.

use alloc::vec;
use alloc::vec::Vec;

use super::LaneWriter;
use crate::dp::find_bin_256;

#[inline]
pub(crate) unsafe fn write_bits_u128(ptr: *mut u8, bit_off: usize, delta: u64) {
    // SAFETY: Caller guarantees `ptr` has >= 16 bytes slack past `bit_off >> 3`.
    unsafe {
        #[expect(
            clippy::cast_ptr_alignment,
            reason = "only used for unaligned accesses"
        )]
        let p = ptr.add(bit_off >> 3).cast::<u128>();
        p.write_unaligned(p.read_unaligned() | (u128::from(delta) << (bit_off & 7)));
    }
}

/// Amortize a byte per key across the column when the bin starts are close
/// together. Bound scratch independently of the column's length and range.
fn direct_table(n: usize, lowers: &[u64]) -> Option<Vec<u8>> {
    let (&first, &last) = (lowers.first()?, lowers.last()?);
    let span = last.checked_sub(first)?;
    if n < 128 || span > (n / 2).min(1 << 17) as u64 {
        return None;
    }
    let mut ids = vec![0u8; span as usize + 1];
    let mut start = 0;
    for (i, &lo) in lowers.iter().enumerate().skip(1) {
        let end = usize::try_from(lo.checked_sub(first)?).ok()?;
        ids.get_mut(start..end)?.fill((i - 1) as u8);
        start = end;
    }
    ids[start] = (lowers.len() - 1) as u8;
    Some(ids)
}

/// Interleave 16 independent searches. Byte indices fit a batch in 128 bits and
/// keep every probe in bounds, including for a full table.
///
/// `SELECT` picks how a hit updates its index. LLVM vectorizes an `if` better
/// where it can, but otherwise compiles it to a branch per value, and most of
/// those mispredict. The result is the same either way.
#[expect(
    clippy::inline_always,
    reason = "a call per batch costs several percent"
)]
#[inline(always)]
fn search_batch<const SELECT: bool>(
    batch: &[u64; 16],
    lowers: &[u64; 256],
    levels: u32,
    last_bin: usize,
) -> [u8; 16] {
    let mut idx = [0u8; 16];
    for level in (0..levels).rev() {
        let step = 1u8 << level;
        for k in 0..16 {
            let next = idx[k] | step;
            let hit = lowers[usize::from(next)] <= batch[k];
            if SELECT {
                if hit {
                    idx[k] = next;
                }
            } else {
                idx[k] |= u8::from(hit) << level;
            }
        }
    }
    // u64::MAX can match the padding too.
    idx.map(|i| i.min(last_bin as u8))
}

/// Fill batches whose values all share one bin without searching, as sorted and
/// clustered columns allow. Stops once searches outnumber such batches,
/// and returns how many batches it classified.
#[inline(never)]
fn classify_runs(
    batches: &[[u64; 16]],
    ids: &mut [[u8; 16]],
    lowers: &[u64; 256],
    levels: u32,
    last_bin: usize,
) -> usize {
    const MAX_SEARCHES: u32 = 8;
    // On Arm, blocks without runs are searched faster elsewhere, so give up sooner.
    let mut searches = if cfg!(target_arch = "aarch64") {
        2
    } else {
        MAX_SEARCHES
    };
    let mut bin = 0;
    let (mut lower, mut width) = (0, 0);
    for (i, (batch, dst)) in batches.iter().zip(ids).enumerate() {
        let inside = |value: u64| value.wrapping_sub(lower) < width;
        // `width` is zero unless the last searched batch landed in one bin.
        if inside(batch[0]) && inside(batch[15]) && batch.iter().all(|&value| inside(value)) {
            dst.fill(bin);
            searches = MAX_SEARCHES.min(searches + 1);
            continue;
        }
        if searches == 0 {
            return i;
        }
        searches -= 1;
        // LLVM does not vectorize the `if` in this loop on Arm.
        *dst = search_batch::<{ cfg!(target_feature = "avx2") }>(batch, lowers, levels, last_bin);
        bin = dst[15];
        width = 0;
        if *dst == [bin; 16] {
            lower = lowers[usize::from(bin)];
            let end = lowers.get(usize::from(bin) + 1).copied();
            width = end.unwrap_or(u64::MAX).wrapping_sub(lower);
        }
    }
    batches.len()
}

/// Classify a block before packing so the four bit streams do not depend on
/// chains of binary searches. The caller pads unused lowers with `u64::MAX`.
fn classify(
    values: &[u64],
    ids: &mut [u8],
    lowers: &[u64; 256],
    last_bin: usize,
    direct: Option<&[u8]>,
) {
    debug_assert_eq!(values.len(), ids.len());
    if last_bin == 0 {
        ids.fill(0);
        return;
    }
    if let Some(map) = direct {
        let last = (map.len() - 1) as u64;
        for (&value, id) in values.iter().zip(ids) {
            *id = map[value.saturating_sub(lowers[0]).min(last) as usize];
        }
        return;
    }
    let levels = usize::BITS - last_bin.leading_zeros();
    let (batches, tail) = values.as_chunks::<16>();
    let (out, rest) = ids.as_chunks_mut::<16>();
    let done = classify_runs(batches, out, lowers, levels, last_bin);
    for (batch, dst) in batches[done..].iter().zip(&mut out[done..]) {
        *dst = search_batch::<{ cfg!(any(target_feature = "avx2", target_arch = "aarch64")) }>(
            batch, lowers, levels, last_bin,
        );
    }
    for (&value, id) in tail.iter().zip(rest) {
        *id = find_bin_256(lowers, last_bin, value) as u8;
    }
}

/// Keep each lane's unfinished byte in a register. Overlapping stores
/// overwrite the previous partial byte, so scratch need not be cleared.
#[inline]
fn pack_remainders<const WIDE: bool>(
    values: &[u64],
    ids: &[u8],
    lowers: &[u64; 256],
    widths: &[u8; 256],
    lanes: &mut [&mut [u8]; 4],
) -> [usize; 4] {
    assert_eq!(ids.len(), values.len());
    let mut bits = [0usize; 4];
    let mut buf = [0u64; 4];
    let mut write = |i: usize, lane: usize| {
        let id = usize::from(ids[i]);
        let width = usize::from(widths[id]);
        let delta = values[i].wrapping_sub(lowers[id]);
        let bit = bits[lane];
        bits[lane] += width;
        let shift = bit & 7;
        let dst = &mut lanes[lane][bit >> 3..];
        let consumed = (shift + width) & !7;
        if WIDE {
            let word = u128::from(buf[lane]) | (u128::from(delta) << shift);
            dst[..16].copy_from_slice(&word.to_le_bytes());
            buf[lane] = (word >> consumed) as u64;
        } else {
            // At most 56 bits plus the previous seven fit in a u64.
            let word = buf[lane] | (delta << shift);
            dst[..8].copy_from_slice(&word.to_le_bytes());
            buf[lane] = word >> consumed;
        }
    };
    let end = values.len() / 4 * 4;
    for base in (0..end).step_by(4) {
        for lane in 0..4 {
            write(base + lane, lane);
        }
    }
    // The final incomplete quad belongs entirely to lane zero.
    for i in end..values.len() {
        write(i, 0);
    }
    bits
}

/// Find the last of `lowers` that is at most `value`, or 0 if none is.
#[inline]
fn search<const N: usize>(lowers: &[u64; N], value: u64) -> usize {
    const { assert!(N.is_power_of_two()) };
    let mut bin = 0;
    let mut step = N / 2;
    while step > 0 {
        let hit = lowers[(bin + step) & (N - 1)] <= value;
        // An `if` takes less time in large tables. In small ones, LLVM compiles it
        // to a branch, and most of those mispredict.
        if N > 32 {
            if hit {
                bin += step;
            }
        } else {
            bin += usize::from(hit) * step;
        }
        step /= 2;
    }
    bin
}

struct PackTable {
    lowers: [u64; 256],
    ebits: [u8; 256],
    len: usize,
    direct: Option<Vec<u8>>,
    max_ebits: u8,
}

impl PackTable {
    fn new(n: usize, lowers: &[u64], ebits: &[u8]) -> Self {
        let len = lowers.len().min(ebits.len()).min(256);
        let mut table = Self {
            lowers: [u64::MAX; 256],
            ebits: [0; 256],
            len,
            direct: direct_table(n, &lowers[..len]),
            max_ebits: ebits[..len].iter().copied().max().unwrap_or(0),
        };
        table.lowers[..len].copy_from_slice(&lowers[..len]);
        table.ebits[..len].copy_from_slice(&ebits[..len]);
        table
    }

    fn symbols(&self, ordered: &[u64], syms: &mut [u8]) {
        classify(
            ordered,
            syms,
            &self.lowers,
            self.len - 1,
            self.direct.as_deref(),
        );
    }

    /// The bin of a block whose values are all equal and fall in a zero-width bin.
    #[cold]
    #[inline(never)]
    fn constant_bin(&self, vals: &[u64]) -> Option<u8> {
        // Sorted columns have long runs, so a block can start and end on one
        // value yet differ in the middle. Spot checks reject those before the
        // full scan.
        let n = vals.len();
        if (1..16).any(|k| vals[k * n / 16] != vals[0]) || vals[1..] != vals[..n - 1] {
            return None;
        }
        let bin = self.lowers[..self.len]
            .partition_point(|&lo| lo <= vals[0])
            .saturating_sub(1);
        (self.ebits[bin] == 0).then_some(bin as u8)
    }

    /// Fill the bin IDs of a block made mostly of runs that share a bin.
    fn symbols_of_runs(&self, vals: &[u64], syms: &mut [u8]) -> bool {
        let (batches, []) = vals.as_chunks::<16>() else {
            return false;
        };
        let last_bin = self.len - 1;
        let levels = usize::BITS - last_bin.leading_zeros();
        let ids = syms.as_chunks_mut::<16>().0;
        classify_runs(batches, ids, &self.lowers, levels, last_bin) == batches.len()
    }

    /// Search for four values, then append each to its lane. `N` is at least
    /// the number of bins, and remainders are at most 56 bits.
    #[inline(never)]
    fn search_and_pack<const N: usize>(
        &self,
        vals: &[u64],
        syms: &mut [u8],
        lanes: &mut [&mut [u8]; 4],
    ) -> [usize; 4] {
        let mut lowers = [0; N];
        lowers.copy_from_slice(&self.lowers[..N]);
        // u64::MAX can match the padding too.
        let last_bin = self.len - 1;
        let find = |value| search(&lowers, value).min(last_bin);
        let mut bits = [0; 4];
        let mut buf = [0; 4];
        let mut write = |value: u64, bin: usize, lane: usize| {
            let width = usize::from(self.ebits[bin & 255]);
            let delta = value.wrapping_sub(lowers[bin & (N - 1)]);
            let bit: usize = bits[lane];
            bits[lane] += width;
            let shift = bit & 7;
            // At most 56 bits plus the previous seven fit in a u64.
            let word = buf[lane] | (delta << shift);
            lanes[lane][bit >> 3..][..8].copy_from_slice(&word.to_le_bytes());
            buf[lane] = word >> ((shift + width) & !7);
        };
        let (quads, tail) = vals.as_chunks::<4>();
        let (out, rest) = syms.as_chunks_mut::<4>();
        for (quad, ids) in quads.iter().zip(out) {
            // Loops over the four values take up to 20% longer.
            let [v0, v1, v2, v3] = *quad;
            let (b0, b1, b2, b3) = (find(v0), find(v1), find(v2), find(v3));
            *ids = [b0 as u8, b1 as u8, b2 as u8, b3 as u8];
            write(v0, b0, 0);
            write(v1, b1, 1);
            write(v2, b2, 2);
            write(v3, b3, 3);
        }
        // The final incomplete quad belongs entirely to lane zero.
        for (&value, id) in tail.iter().zip(rest) {
            let bin = find(value);
            *id = bin as u8;
            write(value, bin, 0);
        }
        bits
    }

    fn pack(&self, vals: &[u64], syms: &mut [u8], writer: &mut LaneWriter) {
        // On ARM, interleave the wide stores with four independent searches.
        // This avoids a second pass over the block for wide float residuals.
        if cfg!(target_arch = "aarch64") && self.max_ebits > 56 && self.direct.is_none() {
            let lanes = writer.lanes().map(<[u8]>::as_mut_ptr);
            let mut bits = [0; 4];
            let mut write = |v: u64, id: &mut u8, lane: usize| {
                let bin = find_bin_256(&self.lowers, self.len - 1, v);
                *id = bin as u8;
                let delta = v.wrapping_sub(self.lowers[bin]);
                // SAFETY: LaneWriter reserves max_ebits per value plus 16 bytes
                // of slack per lane, including the entire tail in lane zero.
                unsafe { write_bits_u128(lanes[lane], bits[lane], delta) };
                bits[lane] += usize::from(self.ebits[bin]);
            };
            let (quads, tail) = vals.as_chunks::<4>();
            let (out, rest) = syms.as_chunks_mut::<4>();
            for (values, ids) in quads.iter().zip(out) {
                for i in 0..4 {
                    write(values[i], &mut ids[i], i);
                }
            }
            for (&v, id) in tail.iter().zip(rest) {
                write(v, id, 0);
            }
            writer.append(bits);
            return;
        }
        // A constant block in a zero-width bin only needs IDs and an empty
        // lane record. The cheap test stays inline and the scan out of line.
        if vals[0] == vals[vals.len() - 1]
            && let Some(bin) = self.constant_bin(vals)
        {
            syms.fill(bin);
            writer.append([0; 4]);
            return;
        }
        // On Arm, a search takes less time than moving a vector of bin IDs
        // back to index the tables, unless a run can skip the search.
        if cfg!(target_arch = "aarch64")
            && self.direct.is_none()
            && self.len > 1
            && self.max_ebits <= 56
        {
            if !self.symbols_of_runs(vals, syms) {
                let lanes = &mut writer.overwrite_lanes();
                let bits = match self.len {
                    0..=8 => self.search_and_pack::<8>(vals, syms, lanes),
                    9..=16 => self.search_and_pack::<16>(vals, syms, lanes),
                    17..=32 => self.search_and_pack::<32>(vals, syms, lanes),
                    33..=64 => self.search_and_pack::<64>(vals, syms, lanes),
                    65..=128 => self.search_and_pack::<128>(vals, syms, lanes),
                    _ => self.search_and_pack::<256>(vals, syms, lanes),
                };
                writer.append(bits);
                return;
            }
        } else {
            self.symbols(vals, syms);
        }
        let bits = if self.max_ebits <= 56 {
            pack_remainders::<false>(
                vals,
                syms,
                &self.lowers,
                &self.ebits,
                &mut writer.overwrite_lanes(),
            )
        } else {
            pack_remainders::<true>(
                vals,
                syms,
                &self.lowers,
                &self.ebits,
                &mut writer.overwrite_lanes(),
            )
        };
        writer.append(bits);
    }
}

/// Packs `ordered` values into `(bin_ids, raw_lane_offsets, raw_bits)` with `block_size`-row blocks.
///
/// # Panics
///
/// Panics if the remainder bits need more than `u32::MAX` bytes, the format's limit per column.
#[must_use]
pub fn pack_4way_from_ordered(
    ordered: &[u64],
    lowers: &[u64],
    ebits: &[u8],
    block_size: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let n = ordered.len();
    if n == 0 || lowers.is_empty() || ebits.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let block_size = block_size.max(1);
    let table = PackTable::new(n, lowers, ebits);
    let mut syms = vec![0; n];
    if table.max_ebits == 0 {
        table.symbols(ordered, &mut syms);
        return (syms, Vec::new(), Vec::new());
    }
    let mut writer = LaneWriter::new(n, block_size, table.max_ebits);
    for (vals, ids) in ordered.chunks(block_size).zip(syms.chunks_mut(block_size)) {
        table.pack(vals, ids, &mut writer);
    }
    let (offsets, raw) = writer.finish();
    (syms, offsets, raw)
}

/// Streams blocks of ordered `u64` values via `fill_block(start, dst)` and packs them into
/// `(bin_ids, raw_lane_offsets, raw_bits)` with 16 bytes of trailing slack on `raw_bits`.
///
/// # Panics
///
/// Panics if the remainder bits need more than `u32::MAX` bytes, the format's limit per column.
#[must_use]
pub fn pack_4way_streaming(
    n: usize,
    lowers: &[u64],
    ebits: &[u8],
    block_size: usize,
    mut fill_block: impl FnMut(usize, &mut [u64]),
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    if n == 0 || lowers.is_empty() || ebits.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let block_size = block_size.max(1);
    let table = PackTable::new(n, lowers, ebits);
    let mut syms = vec![0; n];
    let mut block_buf = vec![0; block_size.min(n)];
    let mut writer = (table.max_ebits > 0).then(|| LaneWriter::new(n, block_size, table.max_ebits));
    for (index, ids) in syms.chunks_mut(block_size).enumerate() {
        let vals = &mut block_buf[..ids.len()];
        fill_block(index * block_size, vals);
        if let Some(writer) = &mut writer {
            table.pack(vals, ids, writer);
        } else {
            table.symbols(vals, ids);
        }
    }
    let (offsets, raw) = writer.map(LaneWriter::finish).unwrap_or_default();
    (syms, offsets, raw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::read_lane_offsets;
    use crate::pack::tests::pack_streamed;
    use crate::pack::tests::two_bin_values;

    #[test]
    fn direct_and_batched_search_match_sorted_boundaries() {
        for bins in [
            1, 2, 3, 8, 9, 15, 16, 17, 31, 32, 63, 64, 65, 127, 128, 129, 255, 256,
        ] {
            let mut lowers = [u64::MAX; 256];
            for (i, lower) in lowers[..bins].iter_mut().enumerate() {
                *lower = u64::MAX - 3 * (bins - i) as u64;
            }
            let values: Vec<_> = (0..2051).map(|i| u64::MAX - (i * 43 % 771)).collect();
            let map = direct_table(values.len(), &lowers[..bins]).expect("small range");
            for table in [Some(map.as_slice()), None] {
                let mut ids = vec![0; values.len()];
                classify(&values, &mut ids, &lowers, bins - 1, table);
                for (&value, id) in values.iter().zip(ids) {
                    let end = lowers[..bins].partition_point(|&lo| lo <= value);
                    assert_eq!(usize::from(id), end.saturating_sub(1));
                }
            }
        }
    }

    #[test]
    fn search_and_pack_matches_separate_passes() {
        fn check<const N: usize>(bins: usize) {
            let mut lowers: Vec<_> = (0..bins as u64).map(|i| 7 + i * 10_007).collect();
            if bins == N {
                // The last bin can start at the padding value.
                lowers[bins - 1] = u64::MAX;
            }
            let ebits: Vec<_> = (0..bins).map(|i| (i % 57) as u8).collect();
            let edges = lowers.iter().flat_map(|&lo| [lo - 1, lo, lo + 1.min(!lo)]);
            let mut values: Vec<_> = edges.chain([0, u64::MAX]).collect();
            values.extend_from_within(..values.len() / 2);
            let table = PackTable::new(values.len(), &lowers, &ebits);

            let size = values.len() * 8 + 16;
            let (mut ids, mut expected_ids) = (vec![0; values.len()], vec![0; values.len()]);
            let mut lanes = [(); 4].map(|()| vec![0; size]);
            let mut expected = lanes.clone();
            let written = table.search_and_pack::<N>(
                &values,
                &mut ids,
                &mut lanes.each_mut().map(|lane| &mut lane[..]),
            );
            classify(&values, &mut expected_ids, &table.lowers, bins - 1, None);
            let expected_written = pack_remainders::<false>(
                &values,
                &expected_ids,
                &table.lowers,
                &table.ebits,
                &mut expected.each_mut().map(|lane| &mut lane[..]),
            );
            assert_eq!(ids, expected_ids, "{bins} bins");
            assert_eq!(written, expected_written, "{bins} bins");
            assert_eq!(lanes, expected, "{bins} bins");
        }
        for bins in 2..=8 {
            check::<8>(bins);
        }
        for bins in [9, 15, 16] {
            check::<16>(bins);
        }
        for bins in [17, 31, 32] {
            check::<32>(bins);
        }
        for bins in [33, 63, 64] {
            check::<64>(bins);
        }
        for bins in [65, 127, 128] {
            check::<128>(bins);
        }
        for bins in [129, 255, 256] {
            check::<256>(bins);
        }
    }

    #[test]
    fn runs_within_one_bin_match_sorted_boundaries() {
        // Runs of each length step through the bins, so they leave a bin at every
        // position of a batch. They also start below the first bin and end at
        // u64::MAX, which equals the padding after the last one.
        // Miri is slow, and this search has no unsafe code.
        let (bin_counts, runs): (&[usize], &[usize]) = if cfg!(miri) {
            (&[3, 256], &[1, 17])
        } else {
            (&[2, 3, 200, 256], &[1, 15, 16, 17, 33, 50])
        };
        for &bins in bin_counts {
            let mut lowers = [u64::MAX; 256];
            for (i, lower) in lowers[..bins].iter_mut().enumerate() {
                *lower = 10 + 1000 * i as u64;
            }
            let edges: Vec<_> = lowers[..bins]
                .iter()
                .flat_map(|&lo| [lo - 1, lo, lo + 1])
                .chain([u64::MAX - 1, u64::MAX, 0])
                .collect();
            for &run in runs {
                let values: Vec<_> = edges
                    .iter()
                    .flat_map(|&edge| core::iter::repeat_n(edge, run))
                    .collect();
                let mut ids = vec![0; values.len()];
                classify(&values, &mut ids, &lowers, bins - 1, None);
                for (&value, id) in values.iter().zip(ids) {
                    let end = lowers[..bins].partition_point(|&lo| lo <= value);
                    assert_eq!(usize::from(id), end.saturating_sub(1), "{value} in {bins}");
                }
            }
        }
    }

    #[test]
    fn constant_blocks_skip_only_zero_width_remainders() {
        // Constant, mixed with equal endpoints, constant with remainders,
        // and a short final block. Only the middle two write any bytes.
        let values = [8, 8, 8, 8, 8, 3, 8, 8, 5, 5, 5, 5, 8];
        let packed = pack_4way_from_ordered(&values, &[0, 8], &[3, 0], 4);
        assert_eq!(packed.0, [1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1]);
        let offsets = [0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 3, 4, 5, 5, 5, 5, 5];
        assert_eq!(
            packed.1,
            offsets
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>()
        );
        assert_eq!(&packed.2[..5], &[3, 5, 5, 5, 5]);
        let streamed = pack_streamed(&values, &[0, 8], &[3, 0], 4);
        assert_eq!(streamed, packed);
    }

    #[test]
    fn learned_lane_bytes_across_word_boundaries() {
        // Exercise both sides of the direct lookup threshold.
        check_learned_lane_bytes(127);
        check_learned_lane_bytes(259);
    }

    fn check_learned_lane_bytes(len: u64) {
        for width in [1, 7, 28, 56, 57, 58, 63, 64] {
            let lowers = [0, 1];
            let widths = [0, width];
            let values = two_bin_values(len, width);
            for size in [1, 3, 4, 7, 16, 19, 32, 63, 8192] {
                let (ids, offsets, raw) = pack_4way_from_ordered(&values, &lowers, &widths, size);
                let streamed = pack_streamed(&values, &lowers, &widths, size);
                assert_eq!(ids, streamed.0);
                assert_eq!(offsets, streamed.1);
                assert_eq!(raw, streamed.2);
                let mut reference = Vec::new();
                for (b, (block, syms)) in values.chunks(size).zip(ids.chunks(size)).enumerate() {
                    let starts = read_lane_offsets(&offsets, b);
                    // Independent bit-at-a-time writer including lane padding and partial quads.
                    for (lane, start) in starts.into_iter().enumerate() {
                        assert_eq!(start, reference.len());
                        let mut shift = 0;
                        for (i, &v) in block.iter().enumerate() {
                            assert_eq!(syms[i], u8::from(v != 0));
                            let owner = if i < block.len() / 4 * 4 { i % 4 } else { 0 };
                            if owner != lane || v == 0 {
                                continue;
                            }
                            for bit in 0..width {
                                if shift == 0 {
                                    reference.push(0u8);
                                }
                                let last = reference.len() - 1;
                                reference[last] |= (((v - 1) >> bit) as u8 & 1) << shift;
                                shift = (shift + 1) % 8;
                            }
                        }
                    }
                }
                reference.resize(reference.len() + 16, 0);
                assert_eq!(raw, reference);
            }
        }
    }
}
