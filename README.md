# binned

`no_std` + `alloc` Rust implementation of unified **Pow2** and **DP-learned** binned numeric compression with 4-way interleaved branchless bitpacking.

## Overview

`binned` splits a numeric column (integers `u8..u64`, `i8..i64` or IEEE-754 floats `f16`/`f32`/`f64`) into:

1. **Per-row `u8` bin IDs** (`0..256`), ready for any byte entropy coder (e.g. [`pivco`](https://github.com/spiraldb/pivco), rANS, or Zstd).
2. **4-way interleaved remainder `raw_bits`** in independently decodable blocks (default `8,192` rows) with per-block 4-lane `u32` byte offsets (`raw_lane_offsets`) for `O(1)` block seeking.

Two bin-table modes share the exact same remainder layout:

- **Implicit `Pow2` bins** (`0, 1, 2..3, 4..7, ...`): zero bin-table metadata overhead, `O(1)` `leading_zeros` encoding for non-negative integers.
- **DP-learned `Explicit` bins**: sampled dynamic programming picks up to 256 contiguous variable-width `[lower, lower + 2^ebits)` bins with zero patches, supporting arbitrary signed integers and floats with `FloatQuant` trailing-zero shift (`tz`).

On little-endian AArch64, Pow2 encoding uses NEON for values below `2^29`.
SVE packs all four lanes together when vectors are at least 256 bits wide;
128-bit SVE uses the NEON path. Select SVE with `-C target-feature=+sve`, or enable
`std` for runtime detection. Both paths preserve the scalar byte layout.

See [`FORMAT.md`](FORMAT.md) for the exact byte and bit layout specification.

## Benchmarks

Apply `bench/all` to a same-repository PR to compare its merge build with the base commit on
`neon`, `x86_v3` (AVX2) and `x86_v4` (AVX-512). Each host runs the same comparison program
on both revisions. The bot updates one comment with bits per value and encode and decode GB/s.
The run summary includes each input and the artifacts contain the raw TSV files.

Run `cargo run --locked --release --example compare` locally for synthetic data. To include
the CI inputs, run `python3 scripts/fetch_bench_data.py` with NumPy 2.3.5 and PyArrow 22.0.0
installed. Set `BINNED_BENCH_DATA` for both commands to use a directory other than `.bench-data`.
The script writes six ClickBench integer columns and four January 2024 NYC yellow taxi float
columns, each with 262,144 rows.

Use `bench/codspeed` for bare-metal microbenchmarks. Code changes already run CodSpeed
simulation on non-draft PRs.

When the benchmark source matches, each host also runs Divan on one pinned CPU, using the
same benchmark names and compiler flags for both builds. After warming both binaries, the
runner alternates base–PR–PR–base and PR–base–base–PR for 12 groups. Each process reports
its median of 100 samples. Each group compares the two PR timings with the two base timings.

The comment shows the median percentage change when at least 10 groups agree on direction.
Negative is faster. A warning requires at least 10 groups over 5% slower. Expand the report
for the middle 50%, both execution orders and the original CodSpeed results. The per-target
artifacts include `paired.json` with the process medians. If the benchmark source changed,
the comment shows only the individual CodSpeed runs.

## License

Apache-2.0
