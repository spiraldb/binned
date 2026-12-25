// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use std::fs;
use std::path::Path;
use std::path::PathBuf;

use rand::Rng;
use rand::SeedableRng as _;
use rand::rngs::StdRng;

/// Default rows per synthetic column (262,144 × 8B = 2 MiB).
const SYNTH_ROWS: usize = 262_144;
/// Maximum rows loaded from each real column file (keeps runs fast and sizes comparable).
const MAX_REAL_ROWS: usize = 262_144;

pub(super) fn gen_u64_skewed() -> Vec<u64> {
    let mut rng = StdRng::seed_from_u64(42);
    (0..SYNTH_ROWS)
        .map(|_| match rng.random_range(0..100u32) {
            0..60 => 0,
            60..85 => rng.random_range(1..16),
            85..95 => rng.random_range(16..4096),
            _ => rng.random_range(4096..1_000_000),
        })
        .collect()
}

pub(super) fn gen_u64_zipf() -> Vec<u64> {
    let mut rng = StdRng::seed_from_u64(45);
    (0..SYNTH_ROWS)
        .map(|_| {
            let draw = rng.random_range(0..1000u32);
            if draw < 520 {
                0
            } else if draw < 720 {
                1
            } else if draw < 830 {
                2
            } else if draw < 900 {
                rng.random_range(3..8)
            } else if draw < 960 {
                rng.random_range(8..64)
            } else {
                rng.random_range(64..65_536)
            }
        })
        .collect()
}

pub(super) fn gen_i64_clustered() -> Vec<i64> {
    let mut rng = StdRng::seed_from_u64(43);
    (0..SYNTH_ROWS)
        .map(|_| match rng.random_range(0..4u32) {
            0 => -1_000_000 + rng.random_range(0..1024),
            1 => 0,
            2 => 500_000 + rng.random_range(0..4096),
            _ => 10_000_000 + rng.random_range(0..256),
        })
        .collect()
}

pub(super) fn gen_f64_decimal() -> Vec<f64> {
    let mut rng = StdRng::seed_from_u64(46);
    (0..SYNTH_ROWS)
        .map(|_| {
            if rng.random_range(0..100u32) == 0 {
                rng.random_range(-10_000.0..10_000.0)
            } else {
                f64::from(rng.random_range(0..50_000i32)) * 0.01
            }
        })
        .collect()
}

pub(super) fn gen_f64_multimodal() -> Vec<f64> {
    let mut rng = StdRng::seed_from_u64(44);
    (0..SYNTH_ROWS)
        .map(|_| match rng.random_range(0..4u32) {
            0 => 0.0,
            1 => 100.0 + f64::from(rng.random_range(0..10_000u32)) * 0.01,
            2 => -50.0 + f64::from(rng.random_range(0..1000u32)) * 0.001,
            _ => 1_000_000.0 + f64::from(rng.random_range(0..500u32)),
        })
        .collect()
}

pub(super) fn gen_f64_continuous() -> Vec<f64> {
    let mut rng = StdRng::seed_from_u64(47);
    (0..SYNTH_ROWS)
        .map(|_| {
            let u1: f64 = rng.random_range(1e-6..1.0);
            let u2: f64 = rng.random_range(0.0..1.0);
            let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
            (z * 0.5).exp() * 100.0
        })
        .collect()
}

/// Values that rise slowly enough for most batches to stay in one bin.
pub(super) fn gen_i64_sorted() -> Vec<i64> {
    let mut rng = StdRng::seed_from_u64(48);
    (0..SYNTH_ROWS as i64)
        .map(|i| i * i / 7 + rng.random_range(0..64i64))
        .collect()
}

/// Values of every width up to 40 bits, which need more than 64 bins.
pub(super) fn gen_u64_wide() -> Vec<u64> {
    let mut rng = StdRng::seed_from_u64(49);
    (0..SYNTH_ROWS)
        .map(|_| {
            let width = rng.random_range(1..=40u32);
            rng.random::<u64>() >> (64 - width)
        })
        .collect()
}

/// Runs of about 50 similar values, which change bin within most batches.
pub(super) fn gen_u64_runs() -> Vec<u64> {
    let mut rng = StdRng::seed_from_u64(50);
    let mut start = 0;
    (0..SYNTH_ROWS)
        .map(|_| {
            if rng.random_range(0..50u32) == 0 {
                let width = rng.random_range(1..=30u32);
                start = rng.random::<u64>() >> (64 - width);
            }
            start + rng.random_range(0..8)
        })
        .collect()
}

/// Two-decimal prices spread around a few common values.
pub(super) fn gen_f64_price() -> Vec<f64> {
    let mut rng = StdRng::seed_from_u64(51);
    (0..SYNTH_ROWS)
        .map(|_| {
            let base = [5.0, 9.99, 20.0, 150.0][rng.random_range(0..4usize)];
            (base * rng.random_range(1.0..2.0f64) * 100.0).round() / 100.0
        })
        .collect()
}

/// Loads each column of at least 1024 values from the `ext` files in `dir`, with its file stem.
pub(super) fn load_columns<T>(
    dir: &Path,
    ext: &str,
    from_le_bytes: fn([u8; 8]) -> T,
) -> impl Iterator<Item = (String, Vec<T>)> {
    list_files_with_ext(dir, ext)
        .into_iter()
        .filter_map(move |path| {
            let bytes = fs::read(&path).expect("failed to read a column file");
            let vals: Vec<T> = bytes
                .as_chunks::<8>()
                .0
                .iter()
                .take(MAX_REAL_ROWS)
                .map(|&c| from_le_bytes(c))
                .collect();
            let stem = path
                .file_stem()
                .expect("listed files have a name")
                .to_string_lossy()
                .into_owned();
            (vals.len() >= 1024).then_some((stem, vals))
        })
}

fn list_files_with_ext(dir: &Path, ext: &str) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some(ext))
        .collect();
    paths.sort();
    paths
}
