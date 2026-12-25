// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Microbenchmark comparing `binned` (raw, `+fastlanes`) against
//! bitpacking, `pco`, `zstd`, and `alp` baselines on synthetic and real numeric columns.
//!
//! Reports per-column **size (bits/val)**, **encode (GB/s)**, and **decode (GB/s)** along with
//! geometric means (synth, real, and overall).
//!
//! Run locally:
//! ```bash
//! cargo run --release --features std --example compare
//! ```
//!
//! Pass `--binned-only --tsv` to reproduce the `bench/all` measurements.
//! To include real columns, place raw little-endian `*.u64` or `*.f64` files under
//! `.bench-data/ints/` and `.bench-data/floats/` (or point `BINNED_BENCH_DATA` at a directory).

mod adapters;
mod floats;
mod input;
mod integers;
mod measure;
mod render;

use std::path::Path;
use std::path::PathBuf;
use std::sync::LazyLock;

use binned::DEFAULT_BLOCK_SIZE;

use crate::floats::FLOAT_CODECS;
use crate::floats::bench_f64_column;
use crate::input::gen_f64_continuous;
use crate::input::gen_f64_decimal;
use crate::input::gen_f64_multimodal;
use crate::input::gen_f64_price;
use crate::input::gen_i64_clustered;
use crate::input::gen_i64_sorted;
use crate::input::gen_u64_runs;
use crate::input::gen_u64_skewed;
use crate::input::gen_u64_wide;
use crate::input::gen_u64_zipf;
use crate::input::load_columns;
use crate::integers::INT_CODECS;
use crate::integers::bench_i64_column;
use crate::integers::bench_u64_column;
use crate::render::print_suite;

/// Vortex's block size. Work done once per block costs more here than at the default size.
const SMALL_BLOCK_SIZE: usize = 2048;

#[derive(Clone, Copy)]
struct Metrics {
    bpv: f64,
    enc_gbs: f64,
    dec_gbs: f64,
}

struct ColumnResult {
    name: String,
    is_real: bool,
    metrics: Vec<Metrics>,
}

static BINNED_ONLY: LazyLock<bool> =
    LazyLock::new(|| std::env::args().any(|arg| arg == "--binned-only"));

fn main() {
    let data_root = std::env::var("BINNED_BENCH_DATA")
        .map_or_else(|_| PathBuf::from(".bench-data"), PathBuf::from);

    let (int_codecs, float_codecs) = if *BINNED_ONLY {
        (&INT_CODECS[..1], &FLOAT_CODECS[..1])
    } else {
        (INT_CODECS, FLOAT_CODECS)
    };

    let int_results = bench_int_columns(&data_root);
    let tsv = std::env::args().any(|arg| arg == "--tsv");
    if tsv {
        println!("suite\tinput\tcodec\tbits\tencode\tdecode");
    }
    print_suite("Integer", int_codecs, &int_results, tsv);

    let float_results = bench_float_columns(&data_root);
    if !tsv {
        println!();
    }
    print_suite("Float", float_codecs, &float_results, tsv);
}

/// Measures the synthetic integer columns, then every file in `data_root/ints`.
fn bench_int_columns(data_root: &Path) -> Vec<ColumnResult> {
    let mut results = vec![
        bench_u64_column(
            "synth/u64_skewed(pow2)",
            false,
            &gen_u64_skewed(),
            DEFAULT_BLOCK_SIZE,
            true,
        ),
        bench_u64_column(
            "synth/u64_zipf(pow2)",
            false,
            &gen_u64_zipf(),
            DEFAULT_BLOCK_SIZE,
            true,
        ),
        bench_i64_column(
            "synth/i64_clustered",
            false,
            &gen_i64_clustered(),
            DEFAULT_BLOCK_SIZE,
        ),
        bench_i64_column(
            "2k blocks/i64_clustered_2k",
            false,
            &gen_i64_clustered(),
            SMALL_BLOCK_SIZE,
        ),
        bench_i64_column(
            "2k blocks/i64_sorted",
            false,
            &gen_i64_sorted(),
            SMALL_BLOCK_SIZE,
        ),
        bench_u64_column(
            "2k blocks/u64_wide",
            false,
            &gen_u64_wide(),
            SMALL_BLOCK_SIZE,
            false,
        ),
        bench_u64_column(
            "2k blocks/u64_runs",
            false,
            &gen_u64_runs(),
            SMALL_BLOCK_SIZE,
            false,
        ),
    ];

    for (stem, vals) in load_columns(&data_root.join("ints"), "u64", u64::from_le_bytes) {
        // Use learned bins for arbitrary real columns (handles shifted offsets like EventTime).
        results.push(bench_u64_column(
            &format!("real/{stem}"),
            true,
            &vals,
            DEFAULT_BLOCK_SIZE,
            false,
        ));
    }
    results
}

/// Measures the synthetic float columns, then every file in `data_root/floats`.
fn bench_float_columns(data_root: &Path) -> Vec<ColumnResult> {
    let mut results = vec![
        bench_f64_column(
            "synth/f64_decimal",
            false,
            &gen_f64_decimal(),
            DEFAULT_BLOCK_SIZE,
        ),
        bench_f64_column(
            "synth/f64_multimodal",
            false,
            &gen_f64_multimodal(),
            DEFAULT_BLOCK_SIZE,
        ),
        bench_f64_column(
            "synth/f64_continuous",
            false,
            &gen_f64_continuous(),
            DEFAULT_BLOCK_SIZE,
        ),
        bench_f64_column(
            "2k blocks/f64_continuous_2k",
            false,
            &gen_f64_continuous(),
            SMALL_BLOCK_SIZE,
        ),
        bench_f64_column(
            "2k blocks/f64_price",
            false,
            &gen_f64_price(),
            SMALL_BLOCK_SIZE,
        ),
    ];

    for (stem, vals) in load_columns(&data_root.join("floats"), "f64", f64::from_le_bytes) {
        results.push(bench_f64_column(
            &format!("real/{stem}"),
            true,
            &vals,
            DEFAULT_BLOCK_SIZE,
        ));
    }
    results
}
