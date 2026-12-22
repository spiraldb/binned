// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use std::hint::black_box;
use std::time::Duration;
use std::time::Instant;

use crate::Metrics;

/// Minimum timing window per codec measurement.
const MIN_BENCH_TIME: Duration = Duration::from_millis(80);
/// Minimum timed iterations per codec measurement.
const MIN_ITERS: usize = 5;

impl Metrics {
    /// Times `encode` and `decode` over a column of `rows` 64-bit values stored in
    /// `encoded_bytes`.
    pub(super) fn measure<E, D>(
        rows: usize,
        encoded_bytes: usize,
        encode: impl FnMut() -> E,
        decode: impl FnMut() -> D,
    ) -> Self {
        let raw_bytes = rows * 8;
        Self {
            bpv: encoded_bytes as f64 * 8.0 / rows as f64,
            enc_gbs: to_gbs(raw_bytes, time_median(encode)),
            dec_gbs: to_gbs(raw_bytes, time_median(decode)),
        }
    }
}

fn time_median<T>(mut f: impl FnMut() -> T) -> Duration {
    // One warmup iteration.
    black_box(f());
    let mut times = Vec::with_capacity(16);
    let total_start = Instant::now();
    while times.len() < MIN_ITERS || total_start.elapsed() < MIN_BENCH_TIME {
        let t0 = Instant::now();
        black_box(f());
        times.push(t0.elapsed());
        if times.len() >= 200 {
            break;
        }
    }
    times.sort_unstable();
    times[times.len() / 2]
}

fn to_gbs(raw_bytes: usize, dur: Duration) -> f64 {
    let secs = dur.as_secs_f64();
    if secs <= 0.0 {
        0.0
    } else {
        (raw_bytes as f64) / (secs * 1e9)
    }
}
