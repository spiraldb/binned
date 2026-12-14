// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use std::hint::black_box;

use binned::DEFAULT_BLOCK_SIZE;
use binned::DecodeLuts;
use binned::POW2_EBITS;
use binned::POW2_LOWERS;
use binned::encode_i64_learned;
use binned::encode_u64_learned;
use binned::encode_u64_pow2;
use pivco::ByteOptions;
use pivco::compress_bytes;
use pivco::decompress_bytes;

use crate::ColumnResult;
use crate::Metrics;
use crate::adapters::bench_baselines;
use crate::adapters::binned_meta_and_raw_bytes;
use crate::adapters::decode_binned_i64;
use crate::adapters::decode_binned_u64;
use crate::adapters::fl_for_pack_u64;
use crate::adapters::fl_for_unpack_u64;
use crate::adapters::fl_pack_u8;
use crate::adapters::fl_unpack_u8;
use crate::measure::time_median;
use crate::measure::to_gbs;

pub(super) const INT_CODECS: &[&str] = &[
    "binned-raw",
    "binned+pivco",
    "binned+op",
    "binned+fl",
    "fl(for+bp)",
    "pcodec(o0)",
    "pcodec",
    "pcodec-12",
    "zstd-3",
    "zstd-9",
];

pub(super) fn bench_u64_column(
    name: &str,
    is_real: bool,
    input: &[u64],
    use_pow2: bool,
) -> ColumnResult {
    let n = input.len();
    let raw_bytes = n * 8;
    let pha_opts = ByteOptions::pha().with_block_size(DEFAULT_BLOCK_SIZE);
    let op_opts = ByteOptions::op_pha().with_block_size(DEFAULT_BLOCK_SIZE);

    let encode_binned = |data: &[u64]| {
        if use_pow2 {
            encode_u64_pow2(data, DEFAULT_BLOCK_SIZE)
        } else {
            encode_u64_learned(data, DEFAULT_BLOCK_SIZE)
        }
    };

    // 1. binned-raw
    let enc0 = encode_binned(input);
    let luts0 = if enc0.pow2_table {
        DecodeLuts::from_slices(&POW2_LOWERS, &POW2_EBITS)
    } else {
        DecodeLuts::from_slices(&enc0.lowers, &enc0.ebits)
    };
    let mut out = vec![0u64; n];
    decode_binned_u64(&enc0, &enc0.bin_ids, &luts0, &mut out);
    assert_eq!(out, input, "binned-raw roundtrip failed on {name}");
    let m_raw = Metrics {
        bpv: (binned_meta_and_raw_bytes(&enc0) + enc0.bin_ids.len()) as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(raw_bytes, time_median(|| encode_binned(black_box(input)))),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                decode_binned_u64(&enc0, black_box(&enc0.bin_ids), &luts0, &mut out);
                out[0]
            }),
        ),
    };

    // 2. binned + pivco(pha)
    let syms_pha = compress_bytes(&enc0.bin_ids, pha_opts).unwrap();
    let dec_syms = decompress_bytes(&syms_pha).unwrap();
    decode_binned_u64(&enc0, &dec_syms, &luts0, &mut out);
    assert_eq!(out, input, "binned+pivco(pha) roundtrip failed on {name}");
    let m_pha = Metrics {
        bpv: (binned_meta_and_raw_bytes(&enc0) + syms_pha.len()) as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let enc = encode_binned(black_box(input));
                let s = compress_bytes(&enc.bin_ids, pha_opts).unwrap();
                (enc, s)
            }),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let syms = decompress_bytes(black_box(&syms_pha)).unwrap();
                decode_binned_u64(&enc0, &syms, &luts0, &mut out);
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
                let enc = encode_binned(black_box(input));
                let s = compress_bytes(&enc.bin_ids, op_opts).unwrap();
                (enc, s)
            }),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let syms = decompress_bytes(black_box(&syms_op)).unwrap();
                decode_binned_u64(&enc0, &syms, &luts0, &mut out);
                out[0]
            }),
        ),
    };

    // 4. binned + fastlanes(bp u8)
    let syms_fl = fl_pack_u8(&enc0.bin_ids);
    let mut syms_buf = vec![0u8; n];
    fl_unpack_u8(&syms_fl, &mut syms_buf);
    decode_binned_u64(&enc0, &syms_buf, &luts0, &mut out);
    assert_eq!(out, input, "binned+fl roundtrip failed on {name}");
    let m_bfl = Metrics {
        bpv: (binned_meta_and_raw_bytes(&enc0) + syms_fl.total_bytes()) as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let enc = encode_binned(black_box(input));
                let s = fl_pack_u8(&enc.bin_ids);
                (enc, s)
            }),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                fl_unpack_u8(black_box(&syms_fl), &mut syms_buf);
                decode_binned_u64(&enc0, &syms_buf, &luts0, &mut out);
                out[0]
            }),
        ),
    };

    // 5. fastlanes(for + bp)
    let fl = fl_for_pack_u64(input);
    fl_for_unpack_u64(&fl, &mut out);
    assert_eq!(out, input, "fl(for+bp) roundtrip failed on {name}");
    let m_fl = Metrics {
        bpv: fl.total_bytes() as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(raw_bytes, time_median(|| fl_for_pack_u64(black_box(input)))),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                fl_for_unpack_u64(black_box(&fl), &mut out);
                out[0]
            }),
        ),
    };

    let mut metrics = vec![m_raw, m_pha, m_op, m_bfl, m_fl];
    metrics.extend(bench_baselines(input, u64::to_le_bytes));
    ColumnResult {
        name: name.to_owned(),
        is_real,
        metrics,
    }
}

pub(super) fn bench_i64_column(name: &str, is_real: bool, input: &[i64]) -> ColumnResult {
    let n = input.len();
    let raw_bytes = n * 8;
    let pha_opts = ByteOptions::pha().with_block_size(DEFAULT_BLOCK_SIZE);
    let op_opts = ByteOptions::op_pha().with_block_size(DEFAULT_BLOCK_SIZE);

    // 1. binned-raw
    let enc0 = encode_i64_learned(input, DEFAULT_BLOCK_SIZE);
    let luts0 = DecodeLuts::from_slices(&enc0.lowers, &enc0.ebits);
    let mut out = vec![0i64; n];
    decode_binned_i64(&enc0, &enc0.bin_ids, &luts0, &mut out);
    assert_eq!(out, input, "binned-raw i64 roundtrip failed on {name}");
    let m_raw = Metrics {
        bpv: (binned_meta_and_raw_bytes(&enc0) + enc0.bin_ids.len()) as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| encode_i64_learned(black_box(input), DEFAULT_BLOCK_SIZE)),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                decode_binned_i64(&enc0, black_box(&enc0.bin_ids), &luts0, &mut out);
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
                let enc = encode_i64_learned(black_box(input), DEFAULT_BLOCK_SIZE);
                let s = compress_bytes(&enc.bin_ids, pha_opts).unwrap();
                (enc, s)
            }),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let syms = decompress_bytes(black_box(&syms_pha)).unwrap();
                decode_binned_i64(&enc0, &syms, &luts0, &mut out);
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
                let enc = encode_i64_learned(black_box(input), DEFAULT_BLOCK_SIZE);
                let s = compress_bytes(&enc.bin_ids, op_opts).unwrap();
                (enc, s)
            }),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let syms = decompress_bytes(black_box(&syms_op)).unwrap();
                decode_binned_i64(&enc0, &syms, &luts0, &mut out);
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
                let enc = encode_i64_learned(black_box(input), DEFAULT_BLOCK_SIZE);
                let s = fl_pack_u8(&enc.bin_ids);
                (enc, s)
            }),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                fl_unpack_u8(black_box(&syms_fl), &mut syms_buf);
                decode_binned_i64(&enc0, &syms_buf, &luts0, &mut out);
                out[0]
            }),
        ),
    };

    // 5. fastlanes(for + bp) via order-preserving XOR-sign flip into u64
    let ordered: Vec<u64> = input
        .iter()
        .map(|&v| v.cast_unsigned() ^ (1u64 << 63))
        .collect();
    let fl = fl_for_pack_u64(&ordered);
    let mut out_u64 = vec![0u64; n];
    let m_fl = Metrics {
        bpv: fl.total_bytes() as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let ord: Vec<u64> = black_box(input)
                    .iter()
                    .map(|&v| v.cast_unsigned() ^ (1u64 << 63))
                    .collect();
                fl_for_pack_u64(&ord)
            }),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                fl_for_unpack_u64(black_box(&fl), &mut out_u64);
                for (d, &u) in out.iter_mut().zip(out_u64.iter()) {
                    *d = (u ^ (1u64 << 63)).cast_signed();
                }
                out[0]
            }),
        ),
    };

    let mut metrics = vec![m_raw, m_pha, m_op, m_bfl, m_fl];
    metrics.extend(bench_baselines(input, i64::to_le_bytes));
    ColumnResult {
        name: name.to_owned(),
        is_real,
        metrics,
    }
}
