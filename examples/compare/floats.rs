// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use std::hint::black_box;

use alp::ALPFloat;
use binned::DEFAULT_BLOCK_SIZE;
use binned::DecodeLuts;
use binned::encode_f64_learned;

use crate::ColumnResult;
use crate::Metrics;
use crate::adapters::FlForU64;
use crate::adapters::bench_baselines;
use crate::adapters::binned_meta_and_raw_bytes;
use crate::adapters::decode_binned_f64;
use crate::adapters::fl_for_pack_u64;
use crate::adapters::fl_for_unpack_u64;
use crate::adapters::fl_pack_u8;
use crate::adapters::fl_unpack_u8;
use crate::measure::time_median;
use crate::measure::to_gbs;

pub(super) const FLOAT_CODECS: &[&str] = &[
    "binned-raw",
    "binned+fl",
    "alp+fl",
    "pcodec(o0)",
    "pcodec",
    "pcodec-12",
    "zstd-3",
    "zstd-9",
];

struct AlpEncoded {
    exponents: alp::Exponents,
    packed_ints: FlForU64,
    exc_pos: Vec<u32>,
    exc_vals: Vec<f64>,
}

fn alp_fl_encode(input: &[f64]) -> AlpEncoded {
    let (exponents, encoded, exc_pos_u64, exc_vals, _chunk_offsets) = f64::encode(input, None);
    let ordered: Vec<u64> = encoded
        .iter()
        .map(|&v| v.cast_unsigned() ^ (1u64 << 63))
        .collect();
    let packed_ints = fl_for_pack_u64(&ordered);
    let exc_pos: Vec<u32> = exc_pos_u64.into_iter().map(|p| p as u32).collect();
    AlpEncoded {
        exponents,
        packed_ints,
        exc_pos,
        exc_vals,
    }
}

fn alp_fl_decode(enc: &AlpEncoded, tmp_u64: &mut [u64], out: &mut [f64]) {
    fl_for_unpack_u64(&enc.packed_ints, tmp_u64);
    for (dst, &u) in out.iter_mut().zip(tmp_u64.iter()) {
        let i = (u ^ (1u64 << 63)).cast_signed();
        *dst = f64::decode_single(i, enc.exponents);
    }
    for (&pos, &val) in enc.exc_pos.iter().zip(enc.exc_vals.iter()) {
        out[pos as usize] = val;
    }
}

impl AlpEncoded {
    fn total_bytes(&self) -> usize {
        2 + self.packed_ints.total_bytes() + self.exc_pos.len() * 4 + self.exc_vals.len() * 8
    }
}

pub(super) fn bench_f64_column(name: &str, is_real: bool, input: &[f64]) -> ColumnResult {
    let n = input.len();
    let raw_bytes = n * 8;

    // binned-raw
    let enc0 = encode_f64_learned(input, DEFAULT_BLOCK_SIZE);
    let luts0 = DecodeLuts::from_slices(&enc0.lowers, &enc0.ebits);
    let mut out = vec![0.0f64; n];
    decode_binned_f64(&enc0, &enc0.bin_ids, &luts0, &mut out);
    for (a, b) in out.iter().zip(input.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "binned-raw f64 failed on {name}");
    }
    let m_raw = Metrics {
        bpv: (binned_meta_and_raw_bytes(&enc0) + enc0.bin_ids.len()) as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| encode_f64_learned(black_box(input), DEFAULT_BLOCK_SIZE)),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                decode_binned_f64(&enc0, black_box(&enc0.bin_ids), &luts0, &mut out);
                out[0]
            }),
        ),
    };

    let mut result = ColumnResult::binned(name, is_real, m_raw);
    if *crate::BINNED_ONLY {
        return result;
    }

    // binned + fastlanes(bp u8)
    let syms_fl = fl_pack_u8(&enc0.bin_ids);
    let mut syms_buf = vec![0u8; n];
    let m_bfl = Metrics {
        bpv: (binned_meta_and_raw_bytes(&enc0) + syms_fl.total_bytes()) as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let enc = encode_f64_learned(black_box(input), DEFAULT_BLOCK_SIZE);
                let s = fl_pack_u8(&enc.bin_ids);
                (enc, s)
            }),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                fl_unpack_u8(black_box(&syms_fl), &mut syms_buf);
                decode_binned_f64(&enc0, &syms_buf, &luts0, &mut out);
                out[0]
            }),
        ),
    };

    // ALP + FastLanes(FoR+BP)
    let alp_enc = alp_fl_encode(input);
    let mut tmp_u64 = vec![0u64; n];
    alp_fl_decode(&alp_enc, &mut tmp_u64, &mut out);
    for (a, b) in out.iter().zip(input.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "alp+fl f64 failed on {name}");
    }
    let m_alp = Metrics {
        bpv: alp_enc.total_bytes() as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(raw_bytes, time_median(|| alp_fl_encode(black_box(input)))),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                alp_fl_decode(black_box(&alp_enc), &mut tmp_u64, &mut out);
                out[0]
            }),
        ),
    };

    result.metrics.extend([m_bfl, m_alp]);
    result
        .metrics
        .extend(bench_baselines(input, f64::to_le_bytes));
    result
}
