// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Opt-in layout search. Only the winning table is bit-packed.

use alloc::borrow::Cow;
use alloc::collections::BTreeSet;
use alloc::vec;
use alloc::vec::Vec;

use crate::cost::{Arch, DecodeModel, LayoutMetrics, Output};
use crate::pack::decode::{MAX_SINGLE_WORD_BITS, MAX_U32_BITS};
use crate::{
    EncodedBinned, detect_f32_tz, detect_f64_tz, encode_u64_pow2, f32_to_ordered_quant,
    f64_to_ordered_quant, pack_4way_from_ordered, pow2_sym,
};

#[derive(Clone, Copy)]
pub enum Input<'a> {
    U64(&'a [u64]),
    I64(&'a [i64]),
    F32(&'a [f32]),
    F64(&'a [f64]),
}

/// Minimize `decodes * unpack_ns + ns_per_byte * total_bytes`.
/// IDs contribute their stored size only. Unpacking starts with expanded IDs.
/// Use finite nonnegative prices. Ties keep the earlier candidate.
pub struct Search {
    pub model: DecodeModel,
    pub decodes: f64,
    pub ns_per_byte: f64,
}

impl Search {
    /// Use order-zero entropy to approximate ID size, ignoring ID decode time.
    #[must_use]
    pub fn encode(&self, input: Input<'_>, block_size: usize) -> EncodedBinned {
        self.encode_with(input, block_size, |_, m| m.entropy_bits / 8.)
    }

    /// Return the stored byte count for the complete ID sequence in original order.
    /// The callback is skipped when `ns_per_byte` is zero.
    #[must_use]
    pub fn encode_with(
        &self,
        input: Input<'_>,
        block_size: usize,
        mut id_bytes: impl FnMut(&[u8], &LayoutMetrics) -> f64,
    ) -> EncodedBinned {
        let (values, tz, output): (Cow<'_, [u64]>, _, _) = match input {
            Input::U64(v) => (Cow::Borrowed(v), 0, Output::U64),
            Input::I64(v) => (
                v.iter().map(|&x| (x as u64) ^ (1 << 63)).collect(),
                0,
                Output::I64,
            ),
            Input::F32(v) => {
                let t = detect_f32_tz(v);
                (
                    v.iter()
                        .map(|&x| f32_to_ordered_quant(x, t, u32::MAX >> t, 1 << (31 - t)))
                        .collect(),
                    t,
                    Output::U64,
                )
            }
            Input::F64(v) => {
                let t = detect_f64_tz(v);
                (
                    v.iter()
                        .map(|&x| f64_to_ordered_quant(x, t, u64::MAX >> t, 1 << (63 - t)))
                        .collect(),
                    t,
                    Output::F64,
                )
            }
        };
        let (lowers, ebits) = crate::encode::learn(&values, core::convert::identity);
        let mut ids = vec![0; values.len()];
        crate::pack::symbols(&values, &lowers, &ebits, &mut ids);
        let mut score = |ids: &[u8], widths: Option<&[u8]>, peak| {
            let m = LayoutMetrics::from_symbols(ids, widths, peak, block_size, output, tz);
            let unpack_ns = self.decodes * self.model.predict_ns(&m);
            if self.ns_per_byte == 0. {
                return unpack_ns;
            }
            unpack_ns + self.ns_per_byte * (m.bytes_without_ids() as f64 + id_bytes(ids, &m))
        };
        let mut best = score(&ids, Some(&ebits), max_width(&ebits));
        let mut winner = (lowers, ebits);
        // DP includes gap bins for unseen values. Once all IDs are known, tighten
        // occupied ranges and drop empty bins (which can force a wide decoder).
        let mut ranges = [(u64::MAX, 0); 256];
        for (&id, &v) in ids.iter().zip(values.iter()) {
            let (lo, hi) = &mut ranges[usize::from(id)];
            *lo = (*lo).min(v);
            *hi = (*hi).max(v);
        }
        let mut consider = |lo: Vec<u64>, widths: Vec<u8>, ids: &[u8]| {
            if lo == winner.0 && widths == winner.1 {
                return;
            }
            let cost = score(ids, Some(&widths), max_width(&widths));
            if cost < best {
                best = cost;
                winner = (lo, widths);
            }
        };
        // Merge adjacent ranges by remapping IDs. No further per-value binary
        // searches are needed for the compact, 64-bin or one-range candidates.
        let mut remap = [0u8; 256];
        let mut used = Vec::new();
        for (id, (lo, hi)) in ranges.into_iter().enumerate() {
            if lo <= hi {
                remap[id] = used.len() as u8;
                used.push((lo, hi));
            }
        }
        if !used.is_empty() {
            for id in &mut ids {
                *id = remap[usize::from(*id)];
            }
            let (lo, widths): (Vec<_>, Vec<_>) =
                used.iter().map(|&(lo, hi)| (lo, width(lo, hi))).unzip();
            // Widening fields leaves the lower bounds and the ID stream
            // unchanged. Price the extra bytes only when the target can
            // decode the result with one cursor per quad.
            let peak = max_width(&widths);
            let uniform = self.model.arch == Arch::Neon
                && self.decodes > 0.
                && ids.len().min(block_size) >= 256
                && (1..=MAX_SINGLE_WORD_BITS).contains(&peak)
                && (output == Output::F64 || peak > MAX_U32_BITS || used.len() > 64)
                && widths.iter().any(|&w| w != peak);
            if uniform {
                consider(lo.clone(), widths, &ids);
                consider(lo, vec![peak; used.len()], &ids);
            } else {
                consider(lo, widths, &ids);
            }
        }
        if used.len() > 64 {
            let (lo, widths) = (0..64)
                .map(|i| {
                    let start = i * used.len() / 64;
                    let end = (i + 1) * used.len() / 64;
                    remap[start..end].fill(i as u8);
                    let lo = used[start].0;
                    (lo, width(lo, used[end - 1].1))
                })
                .unzip();
            for id in &mut ids {
                *id = remap[usize::from(*id)];
            }
            consider(lo, widths, &ids);
        }
        if used.len() > 1 {
            let lo = used[0].0;
            ids.fill(0);
            consider(vec![lo], vec![width(lo, used[used.len() - 1].1)], &ids);
        }
        // A dictionary with no remainder stream is legal even for sparse keys.
        // The compact table already handles columns made entirely of singletons.
        if used.iter().any(|(lo, hi)| lo != hi) {
            let mut keys = BTreeSet::new();
            for &v in values.iter() {
                keys.insert(v);
                if keys.len() > 256 {
                    break;
                }
            }
            if keys.len() <= 256 {
                let widths = vec![0; keys.len()];
                let lo = keys.into_iter().collect::<Vec<_>>();
                crate::pack::symbols(&values, &lo, &widths, &mut ids);
                consider(lo, widths, &ids);
            }
        }
        if matches!(input, Input::U64(_)) {
            for (id, &v) in ids.iter_mut().zip(values.iter()) {
                *id = pow2_sym(v);
            }
            let peak = max_width(&ids).saturating_sub(1);
            if score(&ids, None, peak) < best {
                return encode_u64_pow2(&values, block_size);
            }
        }
        let (lowers, ebits) = winner;
        let (bin_ids, raw_lane_offsets, raw_bits) =
            pack_4way_from_ordered(&values, &lowers, &ebits, block_size);
        EncodedBinned {
            bin_ids,
            raw_lane_offsets,
            raw_bits,
            tz,
            lowers,
            max_ebits: max_width(&ebits),
            ebits,
            pow2_table: false,
        }
    }
}

fn width(lo: u64, hi: u64) -> u8 {
    (64 - (hi - lo).leading_zeros()) as u8
}

fn max_width(widths: &[u8]) -> u8 {
    widths.iter().copied().max().unwrap_or(0)
}
