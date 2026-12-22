// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use std::hint::black_box;

use binned::DEFAULT_BLOCK_SIZE;
use binned::encode_i64_learned;
use binned::encode_u64_learned;
use binned::encode_u64_pow2;

use crate::ColumnResult;
use crate::Metrics;
use crate::adapters::FlForU64;
use crate::adapters::bench_baselines;
use crate::adapters::bench_binned;
use crate::adapters::decode_binned_i64;
use crate::adapters::decode_binned_u64;
use crate::adapters::fl_for_pack_u64;
use crate::adapters::fl_for_unpack_u64;

pub(super) const INT_CODECS: &[&str] = &[
    "binned-raw",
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
    let encode = |vals: &[u64]| {
        if use_pow2 {
            encode_u64_pow2(vals, DEFAULT_BLOCK_SIZE)
        } else {
            encode_u64_learned(vals, DEFAULT_BLOCK_SIZE)
        }
    };
    let mut metrics = bench_binned(name, input, u64::to_le_bytes, encode, decode_binned_u64);
    if !*crate::BINNED_ONLY {
        metrics.push(bench_fl_u64(name, input));
        metrics.extend(bench_baselines(input, u64::to_le_bytes));
    }
    ColumnResult {
        name: name.to_owned(),
        is_real,
        metrics,
    }
}

pub(super) fn bench_i64_column(name: &str, is_real: bool, input: &[i64]) -> ColumnResult {
    let mut metrics = bench_binned(
        name,
        input,
        i64::to_le_bytes,
        |vals| encode_i64_learned(vals, DEFAULT_BLOCK_SIZE),
        decode_binned_i64,
    );
    if !*crate::BINNED_ONLY {
        metrics.push(bench_fl_i64(name, input));
        metrics.extend(bench_baselines(input, i64::to_le_bytes));
    }
    ColumnResult {
        name: name.to_owned(),
        is_real,
        metrics,
    }
}

/// fastlanes(for + bp).
fn bench_fl_u64(name: &str, input: &[u64]) -> Metrics {
    let n = input.len();
    let fl = fl_for_pack_u64(input);
    let mut out = vec![0u64; n];
    fl_for_unpack_u64(&fl, &mut out);
    assert_eq!(out, input, "fl(for+bp) roundtrip failed on {name}");
    Metrics::measure(
        n,
        fl.total_bytes(),
        || fl_for_pack_u64(black_box(input)),
        || {
            fl_for_unpack_u64(black_box(&fl), &mut out);
            out[0]
        },
    )
}

/// fastlanes(for + bp) via order-preserving XOR-sign flip into `u64`.
fn bench_fl_i64(name: &str, input: &[i64]) -> Metrics {
    let encode = |vals: &[i64]| {
        let ordered: Vec<u64> = vals
            .iter()
            .map(|&v| v.cast_unsigned() ^ (1u64 << 63))
            .collect();
        fl_for_pack_u64(&ordered)
    };
    let decode = |fl: &FlForU64, tmp_u64: &mut [u64], out: &mut [i64]| {
        fl_for_unpack_u64(fl, tmp_u64);
        for (d, &u) in out.iter_mut().zip(tmp_u64.iter()) {
            *d = (u ^ (1u64 << 63)).cast_signed();
        }
    };

    let n = input.len();
    let fl = encode(input);
    let mut tmp_u64 = vec![0u64; n];
    let mut out = vec![0i64; n];
    decode(&fl, &mut tmp_u64, &mut out);
    assert_eq!(out, input, "fl(for+bp) i64 roundtrip failed on {name}");
    Metrics::measure(
        n,
        fl.total_bytes(),
        || encode(black_box(input)),
        || {
            decode(black_box(&fl), &mut tmp_u64, &mut out);
            out[0]
        },
    )
}
