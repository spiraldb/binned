// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use std::hint::black_box;

use alp::ALPFloat;
use binned::DEFAULT_BLOCK_SIZE;
use binned::DecodeLuts;
use binned::EncodedBinned;
use binned::encode_f64_learned;
use binned::encode_i64_learned;
use pivco::ByteOptions;
use pivco::compress_bytes;
use pivco::decompress_bytes;

use crate::ColumnResult;
use crate::Metrics;
use crate::adapters::FlForU64;
use crate::adapters::bench_baselines;
use crate::adapters::binned_meta_and_raw_bytes;
use crate::adapters::decode_binned_f64;
use crate::adapters::decode_binned_i64;
use crate::adapters::fl_for_pack_u64;
use crate::adapters::fl_for_unpack_u64;
use crate::adapters::fl_pack_u8;
use crate::adapters::fl_unpack_u8;
use crate::measure::time_median;
use crate::measure::to_gbs;

pub(super) const FLOAT_CODECS: &[&str] = &[
    "binned-raw",
    "binned+pivco",
    "binned+op",
    "binned+fl",
    "alp+fl",
    "alp+bin+piv",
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

struct AlpBinnedPivcoEncoded {
    exponents: alp::Exponents,
    binned: EncodedBinned,
    syms_pha: Vec<u8>,
    exc_pos: Vec<u32>,
    exc_vals: Vec<f64>,
}

fn alp_binned_pivco_encode(input: &[f64], pha_opts: ByteOptions) -> AlpBinnedPivcoEncoded {
    let (exponents, encoded, exc_pos_u64, exc_vals, _chunk_offsets) = f64::encode(input, None);
    let binned = encode_i64_learned(&encoded, DEFAULT_BLOCK_SIZE);
    let syms_pha = compress_bytes(&binned.bin_ids, pha_opts).unwrap();
    let exc_pos: Vec<u32> = exc_pos_u64.into_iter().map(|p| p as u32).collect();
    AlpBinnedPivcoEncoded {
        exponents,
        binned,
        syms_pha,
        exc_pos,
        exc_vals,
    }
}

fn alp_binned_pivco_decode(
    enc: &AlpBinnedPivcoEncoded,
    luts: &DecodeLuts,
    tmp_i64: &mut [i64],
    out: &mut [f64],
) {
    let syms = decompress_bytes(&enc.syms_pha).unwrap();
    decode_binned_i64(&enc.binned, &syms, luts, tmp_i64);
    for (dst, &i) in out.iter_mut().zip(tmp_i64.iter()) {
        *dst = f64::decode_single(i, enc.exponents);
    }
    for (&pos, &val) in enc.exc_pos.iter().zip(enc.exc_vals.iter()) {
        out[pos as usize] = val;
    }
}

impl AlpBinnedPivcoEncoded {
    fn total_bytes(&self) -> usize {
        2 + binned_meta_and_raw_bytes(&self.binned)
            + self.syms_pha.len()
            + self.exc_pos.len() * 4
            + self.exc_vals.len() * 8
    }
}

pub(super) fn bench_f64_column(name: &str, is_real: bool, input: &[f64]) -> ColumnResult {
    let n = input.len();
    let raw_bytes = n * 8;
    let pha_opts = ByteOptions::pha().with_block_size(DEFAULT_BLOCK_SIZE);
    let op_opts = ByteOptions::op_pha().with_block_size(DEFAULT_BLOCK_SIZE);

    // 1. binned-raw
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

    // 2. binned + pivco(pha)
    let syms_pha = compress_bytes(&enc0.bin_ids, pha_opts).unwrap();
    let m_pha = Metrics {
        bpv: (binned_meta_and_raw_bytes(&enc0) + syms_pha.len()) as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let enc = encode_f64_learned(black_box(input), DEFAULT_BLOCK_SIZE);
                let s = compress_bytes(&enc.bin_ids, pha_opts).unwrap();
                (enc, s)
            }),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let syms = decompress_bytes(black_box(&syms_pha)).unwrap();
                decode_binned_f64(&enc0, &syms, &luts0, &mut out);
                out[0]
            }),
        ),
    };

    // 3. binned + pivco(op_pha)
    let syms_op = compress_bytes(&enc0.bin_ids, op_opts).unwrap();
    let m_op = Metrics {
        bpv: (binned_meta_and_raw_bytes(&enc0) + syms_op.len()) as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let enc = encode_f64_learned(black_box(input), DEFAULT_BLOCK_SIZE);
                let s = compress_bytes(&enc.bin_ids, op_opts).unwrap();
                (enc, s)
            }),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let syms = decompress_bytes(black_box(&syms_op)).unwrap();
                decode_binned_f64(&enc0, &syms, &luts0, &mut out);
                out[0]
            }),
        ),
    };

    // 4. binned + fastlanes(bp u8)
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

    // 5. ALP + FastLanes(FoR+BP)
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

    // 5b. ALP + Binned + Pivco(PHA)
    let alp_bp = alp_binned_pivco_encode(input, pha_opts);
    let alp_bp_luts = DecodeLuts::from_slices(&alp_bp.binned.lowers, &alp_bp.binned.ebits);
    let mut tmp_i64 = vec![0i64; n];
    alp_binned_pivco_decode(&alp_bp, &alp_bp_luts, &mut tmp_i64, &mut out);
    for (a, b) in out.iter().zip(input.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "alp+bin+piv f64 failed on {name}");
    }
    let m_alp_bp = Metrics {
        bpv: alp_bp.total_bytes() as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| alp_binned_pivco_encode(black_box(input), pha_opts)),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                alp_binned_pivco_decode(black_box(&alp_bp), &alp_bp_luts, &mut tmp_i64, &mut out);
                out[0]
            }),
        ),
    };

    let mut metrics = vec![m_raw, m_pha, m_op, m_bfl, m_alp, m_alp_bp];
    metrics.extend(bench_baselines(input, f64::to_le_bytes));
    ColumnResult {
        name: name.to_owned(),
        is_real,
        metrics,
    }
}
