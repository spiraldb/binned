// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use std::fs;
use std::path::Path;
use std::path::PathBuf;

use rand::Rng;
use rand::SeedableRng as _;
use rand::rngs::StdRng;

/// Default rows per synthetic column (262,144 × 8B = 2 MiB, matching `pivco/.bench-data`).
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

pub(super) fn load_u64_file(path: &Path) -> Vec<u64> {
    let bytes = fs::read(path).unwrap();
    let count = (bytes.len() / 8).min(MAX_REAL_ROWS);
    bytes[..count * 8]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| u64::from_le_bytes(c))
        .collect()
}

pub(super) fn load_f64_file(path: &Path) -> Vec<f64> {
    let bytes = fs::read(path).unwrap();
    let count = (bytes.len() / 8).min(MAX_REAL_ROWS);
    bytes[..count * 8]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect()
}

pub(super) fn list_files_with_ext(dir: &Path, ext: &str) -> Vec<PathBuf> {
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
