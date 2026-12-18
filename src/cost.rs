// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Predict one warm pass over a column with expanded IDs and prebuilt decode LUTs.
//! Metrics are independent of the CPU and need no packed remainder buffer.

use crate::pack::decode::{
    MAX_SINGLE_WORD_BITS, MAX_U32_BITS, ids_below, prefer_singleton_loop, prefer_wide_loop,
    repeated_id, uniform_width,
};
use crate::{EncodedBinned, POW2_EBITS, shannon_entropy_bits};

/// Destination of the block unpacker. Use U64 for ordered output, including f32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    U64,
    I64,
    F64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    Neon,
    X86V3,
    X86V4,
    Scalar,
}

/// Sufficient statistics for both size and time, including the order of IDs within blocks.
#[derive(Clone, Debug)]
pub struct LayoutMetrics {
    pub rows: usize,
    pub blocks: usize,
    pub max_ebits: u8,
    pub raw_bytes: usize,
    pub offset_bytes: usize,
    pub table_bytes: usize,
    pub entropy_bits: f64,
    pub active_bins: usize,
    /// Rows skipped by the NEON sparse integer loop.
    pub singleton_rows: usize,
    /// Rows requiring the wide NEON reader, including tails.
    pub wide16_rows: usize,
    /// Rows requiring the wide BMI2 float reader, including tails.
    pub wide256_rows: usize,
    /// Rows in blocks decoded with a single bin lookup, grouped by
    /// fill, byte-aligned, single-word and double-word reads.
    pub repeated_rows: [usize; 4],
    output: Output,
    tz: u8,
    // Only blocks requiring the full NEON width table contribute here.
    high_rows: usize,
    high_singletons: usize,
    uniform_rows: usize,
    // Disjoint groups. AVX-512 handles both groups with one register pair.
    dict8: usize,
    dict16: usize,
    // Rows whose float conversion was amortized over the dictionary.
    converted_rows: usize,
    fused_rows: usize,
    signed_blocks: usize,
    short_signed: usize,
    tail_rows: usize,
    probes: usize,
    vector_rows: usize,
    vector_blocks: usize,
}

fn fixed_lane_bytes(n: usize, width: u8) -> usize {
    let w = usize::from(width);
    let bits = (n / 4) * w;
    3 * bits.div_ceil(8) + (bits + n % 4 * w).div_ceil(8)
}

impl LayoutMetrics {
    /// Measure an encoder result with the original block size (zero means one).
    #[must_use]
    pub fn from_encoded(enc: &EncodedBinned, block_size: usize, output: Output) -> Self {
        Self::from_symbols(
            &enc.bin_ids,
            (!enc.pow2_table).then_some(enc.ebits.as_slice()),
            enc.max_ebits,
            block_size,
            output,
            enc.tz,
        )
    }

    /// Measure before packing. Pass `None` for the implicit power-of-two table.
    /// `max_ebits` is the decoder's global bound, even if no row uses that width.
    ///
    /// # Panics
    /// Each ID must have a corresponding table entry. Invalid IDs can panic.
    #[must_use]
    pub fn from_symbols(
        ids: &[u8],
        explicit: Option<&[u8]>,
        max_ebits: u8,
        block_size: usize,
        output: Output,
        tz: u8,
    ) -> Self {
        let widths = explicit.unwrap_or(&POW2_EBITS);
        let block_size = block_size.max(1);
        let blocks = ids.len().div_ceil(block_size);
        let wide = max_ebits > MAX_SINGLE_WORD_BITS;
        // BMI2 checks up to two wide IDs per 256 rows before falling back to all wide.
        let scan = wide
            && tz == 0
            && output == Output::F64
            && widths.iter().filter(|&&w| w > MAX_SINGLE_WORD_BITS).count() <= 2;
        let mut counts = [0; 256];
        let high_table = widths.iter().skip(64).any(|&w| w != 0 && w <= max_ebits);
        let float = output == Output::F64;
        let narrow = (1..=MAX_U32_BITS).contains(&max_ebits) && !(float && tz > 0);
        let mut m = Self {
            rows: ids.len(),
            blocks,
            max_ebits,
            output,
            tz,
            table_bytes: explicit.map_or(0, |w| 9 * w.len()),
            raw_bytes: 0,
            offset_bytes: if blocks == 0 || max_ebits == 0 {
                0
            } else {
                16 * blocks + 4
            },
            entropy_bits: 0.,
            active_bins: 0,
            repeated_rows: [0; 4],
            singleton_rows: 0,
            wide16_rows: 0,
            wide256_rows: 0,
            signed_blocks: 0,
            short_signed: 0,
            tail_rows: 0,
            probes: 0,
            vector_rows: 0,
            vector_blocks: 0,
            high_rows: 0,
            high_singletons: 0,
            uniform_rows: 0,
            dict8: 0,
            dict16: 0,
            converted_rows: 0,
            fused_rows: 0,
        };
        for block in ids.chunks(block_size) {
            let n = block.len();
            if let Some(id) = repeated_id(block) {
                let width = widths[id];
                let class = match width {
                    0 => 0,
                    w if w.is_multiple_of(8) => 1,
                    1..=MAX_SINGLE_WORD_BITS => 2,
                    _ => 3,
                };
                m.repeated_rows[class] += n;
                counts[id] += n as u64;
                m.raw_bytes += fixed_lane_bytes(n, width);
                continue;
            }
            let short = output == Output::I64 && n <= 128;
            if output == Output::I64 {
                if short {
                    m.short_signed += n;
                } else {
                    m.signed_blocks += 1;
                }
            }
            m.tail_rows += n % 4;
            // Model each ISA from the same symbols, including blocks where
            // a high ID exists in the table but never appears in this block.
            if max_ebits == 0 {
                if ids_below(block, 8) {
                    m.dict8 += n;
                } else {
                    if ids_below(block, 16) {
                        m.dict16 += n;
                    }
                    if float && n >= 1024 {
                        // NEON converts 256 entries once and expands as integers.
                        m.converted_rows += n - 256;
                    }
                }
            } else if !wide && float && ids_below(block, 8) {
                m.fused_rows += n;
            }
            let uniform = uniform_width(block, widths, max_ebits, float);
            if uniform {
                m.uniform_rows += n;
            }
            let sparse = !short
                && output != Output::F64
                && max_ebits != 0
                && prefer_singleton_loop(block, widths);
            let all_wide = wide && !sparse && prefer_wide_loop(block, widths);
            let high = high_table && !(narrow && ids_below(block, 64));
            if !short && n >= 16 && max_ebits != 0 && !all_wide && !uniform {
                if high {
                    m.high_rows += n / 16 * 16;
                }
                m.vector_blocks += 1;
                m.vector_rows += n / 16 * 16;
            }
            if !short && output != Output::F64 && max_ebits != 0 && n >= 128 {
                m.probes += 1;
            }
            // A single-range candidate has identical widths and a constant
            // ID stream. Count its lanes directly, including lane zero's tail.
            if let [width] = widths
                && *width == max_ebits
            {
                counts[0] += n as u64;
                m.raw_bytes += fixed_lane_bytes(n, *width);
                if wide {
                    m.wide16_rows += n;
                    m.wide256_rows += n;
                }
                continue;
            }
            let mut lanes = [0usize; 4];
            for group in block.chunks(256) {
                let mut group_wide = !scan || group.len() < 256;
                for chunk in group.chunks(16) {
                    let mut peak = 0;
                    let (quads, tail) = chunk.as_chunks::<4>();
                    for quad in quads {
                        for (lane, &id) in lanes.iter_mut().zip(quad) {
                            let bin = usize::from(id);
                            counts[bin] += 1;
                            let w = widths[bin];
                            peak = peak.max(w);
                            *lane += usize::from(w);
                        }
                    }
                    // All partial-quad values belong to lane zero. The decoder
                    // always takes the global-width path for a partial chunk.
                    for &id in tail {
                        let bin = usize::from(id);
                        counts[bin] += 1;
                        lanes[0] += usize::from(widths[bin]);
                    }
                    if sparse && chunk.len() == 16 && peak == 0 {
                        m.singleton_rows += 16;
                        if high {
                            m.high_singletons += 16;
                        }
                    }
                    group_wide |= peak > MAX_SINGLE_WORD_BITS;
                    if wide
                        && (short || all_wide || chunk.len() < 16 || peak > MAX_SINGLE_WORD_BITS)
                    {
                        m.wide16_rows += chunk.len();
                    }
                }
                if wide && group_wide {
                    m.wide256_rows += group.len();
                }
            }
            m.raw_bytes += lanes.iter().map(|b| b.div_ceil(8)).sum::<usize>();
        }
        m.entropy_bits = shannon_entropy_bits(&counts, ids.len());
        m.active_bins = counts.iter().filter(|&&c| c != 0).count();
        m
    }

    /// Same 16-byte container allowance as the comparison benchmark, excluding decode slack.
    #[must_use]
    pub fn bytes_without_ids(&self) -> usize {
        16 + self.table_bytes + self.offset_bytes + self.raw_bytes
    }

    /// Estimated wire bits using ideal order-zero entropy, or exact bytes for raw IDs.
    #[must_use]
    pub fn bits(&self, entropy_coded: bool) -> f64 {
        (8 * self.bytes_without_ids()) as f64
            + if entropy_coded {
                self.entropy_bits
            } else {
                8. * self.rows as f64
            }
    }
}

/// Feature order for the linear model and calibration files. Each coefficient is
/// nanoseconds per unit of the corresponding feature.
pub const TERMS: [&str; 35] = [
    "int_zero",
    "int_narrow",
    "int_wide",
    "float_zero",
    "float_narrow",
    "float_wide",
    "float_shift",
    "signed",
    "short_signed",
    "high_table",
    "wide_path",
    "blocks",
    "signed_blocks",
    "tails",
    "raw_bytes",
    "past_l1",
    "past_l2",
    "past_llc",
    "sparse_zero",
    "probe_blocks",
    "float_scan",
    "int_gather",
    "float_gather",
    "fill",
    "fixed_aligned",
    "fixed_narrow",
    "fixed_wide",
    "fixed_float",
    "fixed_shift",
    "vector_blocks",
    "gather_high",
    "uniform_int",
    "uniform_float",
    "register_dict",
    "register_float",
];

/// CPU parameters. Capacities are effective bytes available to a single decoding thread.
/// A CPU without a third cache level can set the last entry equal to L2.
#[derive(Clone, Copy, Debug)]
pub struct DecodeModel {
    pub arch: Arch,
    pub cache_bytes: [usize; 3],
    pub ns: [f64; TERMS.len()],
}

impl DecodeModel {
    /// Arm Neoverse V1 (c7g).
    pub const NEON: Self = Self {
        arch: Arch::Neon,
        cache_bytes: [64 << 10, 1 << 20, 32 << 20],
        ns: [
            0.2806, 0.9262, 1.6, 0.48, 1.187, 1.485, 0.09, 0.01013, 0.25, 0.1503, 0.1481, 11.99,
            40.26, 1., 0.002_643, 0.001_831, 0.000_959, 0.018, 0.03965, 7.998, 0., 0.9262, 1.187,
            0.21, 0.48, 0.6, 1.0, 0.12, 0.15, 0., 0., 0.9262, 1.187, 0.2806, 0.,
        ],
    };
    /// Apple M3 Max performance cluster.
    pub const M3_MAX: Self = Self {
        arch: Arch::Neon,
        cache_bytes: [128 << 10, 16 << 20, 16 << 20],
        ns: [
            0.129_062,
            0.444_029,
            0.541_513,
            0.210_225,
            0.488_71,
            0.648_343,
            0.043_408_6,
            0.008_554_66,
            0.113_664,
            0.047_379_7,
            0.037_945_8,
            1.786_1,
            37.492_1,
            0.498_812,
            0.001_475_09,
            0.002_332_95,
            0.000_998_945,
            0.007_932_46,
            0.035_658,
            6.571_38,
            0.,
            0.315_946,
            0.418_392,
            0.113_324,
            0.185_215,
            0.249_38,
            0.423_102,
            0.037_658_9,
            0.141_596,
            5.952_58,
            0.075_707_1,
            0.308_724,
            0.326_424,
            0.118_958,
            0.,
        ],
    };
    /// AMD EPYC 7R13 (c6a).
    pub const X86_V3: Self = Self {
        arch: Arch::X86V3,
        cache_bytes: [32 << 10, 512 << 10, 16 << 20],
        ns: [
            0.25, 0.7861, 1.35, 0.45, 0.9284, 1.564, 0.1, 0.0201, 0., 0., 0.12, 8., 0., 1.,
            0.001_001, 0.001_001, 0.001_001, 0.018, 0., 0., 1.095, 0.0, 0.0, 0.2, 0.42, 0.53, 0.9,
            0.12, 0.15, 0., 0., 0., 0., 0.25, 0.,
        ],
    };
    /// Intel Xeon Platinum 8488C (c7i).
    pub const X86_V4: Self = Self {
        arch: Arch::X86V4,
        cache_bytes: [48 << 10, 2 << 20, 105 << 20],
        ns: [
            0.2, 0.5458, 0.83, 0.38, 0.8737, 0.9255, 0.1, 0.09001, 0., 0., 0.03, 8., 0., 1.,
            0.002_021, 0.001_005, 0.001_005, 0.015, 0., 0., 0.7514, 0.0, 0.0, 0.16, 0.3, 0.4, 0.7,
            0.1, 0.13, 0., 0., 0., 0., 0.2, 0.8737,
        ],
    };

    /// Expand measured counts into architecture-specific decoder work.
    #[must_use]
    pub fn features(&self, m: &LayoutMetrics) -> [f64; TERMS.len()] {
        let neon = self.arch == Arch::Neon;
        let float = m.output == Output::F64;
        let repeated = m.repeated_rows.iter().sum::<usize>();
        let fixed_values = repeated - m.repeated_rows[0];
        // A block can qualify for different kernels on different targets.
        // Charge its rows once, using only the chosen ISA's dispatch.
        let uniform = if neon { m.uniform_rows } else { 0 };
        let dict = match self.arch {
            Arch::Neon | Arch::X86V3 => m.dict8,
            Arch::X86V4 => m.dict8 + m.dict16,
            Arch::Scalar => 0,
        };
        let fused = if self.arch == Arch::X86V4 {
            m.fused_rows
        } else {
            0
        };
        let converted = if neon { m.converted_rows } else { 0 };
        let n = m.rows - repeated - uniform - dict - fused - converted;
        let wide = m.max_ebits > MAX_SINGLE_WORD_BITS;
        let zero = if m.max_ebits == 0 {
            n
        } else if neon {
            m.singleton_rows
        } else {
            0
        };
        let heavy = match self.arch {
            Arch::Neon => m.wide16_rows,
            Arch::X86V3 | Arch::X86V4 if float => m.wide256_rows,
            _ if wide => n,
            _ => 0,
        };
        // The narrow path inside the x86 wide-float kernel uses BMI2, not AVX.
        let scan = if matches!(self.arch, Arch::X86V3 | Arch::X86V4) && wide && float {
            n - heavy
        } else {
            0
        };
        // Only full vector groups use the u32 gather. Short signed
        // blocks, partial groups and skipped singletons were counted separately.
        let gather = if neon && !(float && m.tz > 0) && (1..=MAX_U32_BITS).contains(&m.max_ebits) {
            m.vector_rows - m.singleton_rows
        } else {
            0
        };
        let mut work = [0.; 6];
        let start = if float { 3 } else { 0 };
        work[start] = zero as f64;
        work[start + 1] = (n - zero - heavy - scan - gather) as f64;
        work[start + 2] = heavy as f64;
        work[0] += converted as f64;
        let traffic = (9 * m.rows + m.raw_bytes + m.offset_bytes) as f64;
        let footprint = traffic + (17 * m.active_bins) as f64;
        let spill = self.cache_bytes.map(|c| {
            // Interpolate from entirely resident to fully streaming.
            if footprint > c as f64 {
                traffic * (1. - c as f64 / footprint)
            } else {
                0.
            }
        });
        let rows_if = |flag| if flag { n as f64 } else { 0. };
        [
            work[0],
            work[1],
            work[2],
            work[3],
            work[4],
            work[5],
            if float && m.tz > 0 {
                (n + uniform + fused) as f64
            } else {
                0.
            },
            rows_if(m.output == Output::I64),
            if neon { m.short_signed as f64 } else { 0. },
            if neon { m.high_rows as f64 } else { 0. },
            rows_if(wide && neon),
            m.blocks as f64,
            if neon { m.signed_blocks as f64 } else { 0. },
            m.tail_rows as f64,
            m.raw_bytes as f64,
            spill[0],
            spill[1],
            spill[2],
            if neon { m.singleton_rows as f64 } else { 0. },
            if neon { m.probes as f64 } else { 0. },
            scan as f64,
            if float { 0. } else { gather as f64 },
            if float { gather as f64 } else { 0. },
            m.repeated_rows[0] as f64,
            m.repeated_rows[1] as f64,
            m.repeated_rows[2] as f64,
            m.repeated_rows[3] as f64,
            if float { fixed_values as f64 } else { 0. },
            if float && m.tz > 0 {
                fixed_values as f64
            } else {
                0.
            },
            if neon { m.vector_blocks as f64 } else { 0. },
            if gather > 0 {
                (m.high_rows - m.high_singletons) as f64
            } else {
                0.
            },
            if float { 0. } else { uniform as f64 },
            if float { uniform as f64 } else { 0. },
            dict as f64,
            fused as f64,
        ]
    }

    /// Predicted nanoseconds for all blocks, excluding entropy decoding and allocation.
    #[must_use]
    pub fn predict_ns(&self, metrics: &LayoutMetrics) -> f64 {
        self.features(metrics)
            .iter()
            .zip(self.ns)
            .map(|(x, w)| x * w)
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{encode_u64_learned, encode_u64_pow2};

    #[test]
    fn lane_sizes_match_the_writer_including_partial_quads() {
        let values = [0, 1, 0, 7, 23, 1 << 57, u64::MAX, 2, 7, 35, 2, 3, 4, 5, 6];
        for end in 0..=values.len() {
            for block in [0, 1, 3, 4, 7, 8, 128] {
                for enc in [
                    encode_u64_pow2(&values[..end], block),
                    encode_u64_learned(&values[..end], block),
                ] {
                    let m = LayoutMetrics::from_encoded(&enc, block, Output::U64);
                    assert_eq!(m.raw_bytes, enc.raw_bits.len().saturating_sub(16));
                    assert_eq!(m.offset_bytes, enc.raw_lane_offsets.len());
                    assert_eq!(m.table_bytes, 9 * enc.lowers.len());
                    for model in [
                        DecodeModel::NEON,
                        DecodeModel::M3_MAX,
                        DecodeModel::X86_V3,
                        DecodeModel::X86_V4,
                    ] {
                        let time = model.predict_ns(&m);
                        assert!(time.is_finite());
                        assert_eq!(time > 0., end > 0);
                    }
                }
            }
        }
    }

    #[test]
    fn wide_float_dispatch_observes_id_order_and_block_tails() {
        let mut ids = [0; 515];
        let measure = |ids: &[u8], widths: &[u8]| {
            LayoutMetrics::from_symbols(ids, Some(widths), 64, 515, Output::F64, 0)
        };
        ids[0] = 1;
        ids[257] = 1;
        let dense = measure(&ids, &[57, 64]);
        assert_eq!((dense.wide16_rows, dense.wide256_rows), (515, 515));
        ids.fill(0);
        ids[16..18].fill(1);
        let a = measure(&ids, &[57, 64]);
        assert_eq!((a.wide16_rows, a.wide256_rows), (19, 259));
        ids.swap(17, 256);
        let b = measure(&ids, &[57, 64]);
        assert_eq!((b.wide16_rows, b.wide256_rows), (35, 515));
        ids.fill(0);
        ids[1] = 1;
        let c = measure(&ids, &[1, 1, 58, 59, 64]);
        assert_eq!((c.wide16_rows, c.wide256_rows), (3, 515));
        assert!(DecodeModel::X86_V3.predict_ns(&a) < DecodeModel::X86_V3.predict_ns(&b));
    }

    #[test]
    fn single_bin_and_gather_work_do_not_overlap() {
        let mut ids = [0; 128 * 5 + 3];
        for (id, block) in ids.as_chunks_mut::<128>().0.iter_mut().enumerate() {
            block.fill(id as u8);
        }
        ids[513] = 1;
        let measure = |widths: &[u8], peak| {
            LayoutMetrics::from_symbols(&ids, Some(widths), peak, 128, Output::U64, 0)
        };
        let m = measure(&[0, 64, 5, 59, 25], 64);
        assert_eq!(m.repeated_rows, [128; 4]);
        assert_eq!(m.wide16_rows, 19);
        let m = measure(&[0, 8, 5, 25, 25], 25);
        assert_eq!(m.repeated_rows, [128, 128, 256, 0]);
        let at = |model: DecodeModel, term| {
            model.features(&m)[TERMS
                .iter()
                .position(|&name| name == term)
                .expect("known term")]
        };
        assert_eq!(at(DecodeModel::M3_MAX, "int_gather") as usize, 128);
        assert_eq!(at(DecodeModel::M3_MAX, "int_narrow") as usize, 3);
        assert_eq!(at(DecodeModel::X86_V3, "int_narrow") as usize, 131);
    }

    #[test]
    fn block_dispatch_charges_each_specialization_once() {
        let mut ids: [u8; 2048] = core::array::from_fn(|i| (i % 8) as u8);
        let at = |model: DecodeModel, m: &LayoutMetrics, term| {
            model.features(m)[TERMS
                .iter()
                .position(|&name| name == term)
                .expect("known term")] as usize
        };
        let measure = |ids: &[u8], widths: &[u8], max| {
            LayoutMetrics::from_symbols(ids, Some(widths), max, 1024, Output::F64, 0)
        };
        let m = measure(&ids, &[39; 8], 39);
        let arm = DecodeModel::M3_MAX;
        assert_eq!(at(arm, &m, "uniform_float"), 2048);
        assert_eq!(at(arm, &m, "float_narrow"), 0);
        assert_eq!(at(DecodeModel::X86_V4, &m, "register_float"), 2048);
        assert_eq!(at(DecodeModel::X86_V3, &m, "float_narrow"), 2048);
        ids[2047] = 9;
        let m = measure(&ids, &[0; 16], 0);
        assert_eq!(at(arm, &m, "register_dict"), 1024);
        assert_eq!(at(arm, &m, "int_zero"), 768);
        assert_eq!(at(arm, &m, "float_zero"), 256);
        assert_eq!(at(DecodeModel::X86_V3, &m, "register_dict"), 1024);
        assert_eq!(at(DecodeModel::X86_V4, &m, "register_dict"), 2048);
        ids[2047] = 64;
        let mut widths = [7; 65];
        widths[1] = 6;
        let m = measure(&ids, &widths, 7);
        assert_eq!(at(arm, &m, "high_table"), 1024);
        assert_eq!(at(arm, &m, "gather_high"), 1024);
        assert_eq!(at(arm, &m, "float_gather"), 2048);
    }

    #[test]
    fn sparse_integer_paths_and_cache_pressure() {
        let mut ids = [0; 128];
        ids[126] = 1;
        let measure = |out| LayoutMetrics::from_symbols(&ids, Some(&[0, 7]), 7, 128, out, 0);
        let m = measure(Output::U64);
        assert_eq!(m.singleton_rows, 112);
        assert_eq!(measure(Output::I64).singleton_rows, 0);
        assert_eq!(measure(Output::F64).singleton_rows, 0);
        let mut tiny = DecodeModel::NEON;
        tiny.cache_bytes = [64, 128, 256];
        assert!(tiny.predict_ns(&m) > DecodeModel::NEON.predict_ns(&m));
    }
}
