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

#![allow(clippy::panic, clippy::similar_names, clippy::unwrap_used)]

mod adapters;
mod floats;
mod input;
mod integers;
mod measure;
mod render;

use std::path::PathBuf;
use std::sync::LazyLock;

use crate::floats::FLOAT_CODECS;
use crate::floats::bench_f64_column;
use crate::input::gen_f64_continuous;
use crate::input::gen_f64_decimal;
use crate::input::gen_f64_multimodal;
use crate::input::gen_i64_clustered;
use crate::input::gen_u64_skewed;
use crate::input::gen_u64_zipf;
use crate::input::list_files_with_ext;
use crate::input::load_f64_file;
use crate::input::load_u64_file;
use crate::integers::INT_CODECS;
use crate::integers::bench_i64_column;
use crate::integers::bench_u64_column;
use crate::render::print_suite;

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

impl ColumnResult {
    fn binned(name: &str, is_real: bool, raw: Metrics) -> Self {
        Self {
            name: name.to_owned(),
            is_real,
            metrics: vec![raw],
        }
    }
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

    // ---- Integers ----
    let mut int_results = vec![
        bench_u64_column("synth/u64_skewed(pow2)", false, &gen_u64_skewed(), true),
        bench_u64_column("synth/u64_zipf(pow2)", false, &gen_u64_zipf(), true),
        bench_i64_column("synth/i64_clustered", false, &gen_i64_clustered()),
    ];

    for path in list_files_with_ext(&data_root.join("ints"), "u64") {
        let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
        let vals = load_u64_file(&path);
        if vals.len() >= 1024 {
            // Use learned bins for arbitrary real columns (handles shifted offsets like EventTime).
            int_results.push(bench_u64_column(
                &format!("real/{stem}"),
                true,
                &vals,
                false,
            ));
        }
    }

    let tsv = std::env::args().any(|arg| arg == "--tsv");
    if tsv {
        println!("suite\tinput\tcodec\tbits\tencode\tdecode");
    }
    print_suite("Integer", int_codecs, &int_results, tsv);

    // ---- Floats ----
    let mut float_results = vec![
        bench_f64_column("synth/f64_decimal", false, &gen_f64_decimal()),
        bench_f64_column("synth/f64_multimodal", false, &gen_f64_multimodal()),
        bench_f64_column("synth/f64_continuous", false, &gen_f64_continuous()),
    ];

    for path in list_files_with_ext(&data_root.join("floats"), "f64") {
        let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
        let vals = load_f64_file(&path);
        if vals.len() >= 1024 {
            float_results.push(bench_f64_column(&format!("real/{stem}"), true, &vals));
        }
    }

    if !tsv {
        println!();
    }
    print_suite("Float", float_codecs, &float_results, tsv);
}
