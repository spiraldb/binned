# binned

`no_std` + `alloc` Rust implementation of unified **Pow2** and **DP-learned** binned numeric compression with 4-way interleaved branchless bitpacking.

## Overview

`binned` splits a numeric column (integers `u8..u64`, `i8..i64` or IEEE-754 floats `f16`/`f32`/`f64`) into:

1. **Per-row `u8` bin IDs** (`0..256`), ready for any byte entropy coder (e.g. rANS or Zstd).
2. **4-way interleaved remainder `raw_bits`** in independently decodable blocks (default `8,192` rows) with per-block 4-lane `u32` byte offsets (`raw_lane_offsets`) for `O(1)` block seeking.

Two bin-table modes share the exact same remainder layout:

- **Implicit `Pow2` bins** (`0, 1, 2..3, 4..7, ...`): zero bin-table metadata overhead, `O(1)` `leading_zeros` encoding for non-negative integers.
- **DP-learned `Explicit` bins**: sampled dynamic programming picks up to 256 contiguous variable-width `[lower, lower + 2^ebits)` bins with zero patches, supporting arbitrary signed integers and floats with `FloatQuant` trailing-zero shift (`tz`).

On little-endian AArch64, Pow2 encoding uses NEON for values below `2^29`.
SVE packs all four lanes together when vectors are at least 256 bits wide;
128-bit SVE uses the NEON path. Select SVE with `-C target-feature=+sve`, or enable
`std` for runtime detection. Both paths preserve the scalar byte layout.

On decode, blocks of at least 128 identical bin IDs share one lookup and
one bit cursor across all four lanes. A zero-width bin reduces to a fill.
On little-endian AArch64, NEON also unpacks 16 variable-width remainders
at a time for integers and unshifted floats with widths up to 25 bits.
Different bins with a common width can also share one cursor on NEON.
Small dictionaries use register lookups on NEON, AVX2 and AVX-512.
These paths use the same block format and public decode functions.

See [`FORMAT.md`](FORMAT.md) for the exact byte and bit layout specification.

## Decode cost and layout search

Use `cost::LayoutMetrics` and `cost::DecodeModel` to predict unpack time from
bin IDs and widths before packing. The opt-in `search::Search` encoder trades
estimated compressed bytes against decode time for a target CPU.
See [calibration, seeded sampling and measured results](COST_MODEL.md).

```sh
cargo run --locked --release --example cost -- --seed 42 --skip 0 --count 100
```

Run `cargo run --locked --release --example cost -- --kernels` for a
[focused sweep of dictionary sizes and remainder widths](COST_MODEL.md#specialized-kernels).

To benchmark physical layouts with the same IDs, use
`cargo run --locked --release --example cost -- --layouts --data .bench-data`.
See [layout experiments and results](LAYOUTS.md) for the lane, width and
wide-exception comparisons.

## Benchmarks

Apply `bench/all` to a same-repository PR to compare Binned against the first parent
of its merge build. One Intel host runs x86_v3 (AVX2) and x86_v4 (AVX-512). One
Graviton host runs NEON and SVE. Both revisions use the same driver and inputs.
Builds finish before timing starts on a single pinned CPU per host.

The PR comment shows bits per value including raw byte IDs (lower is better) and
encode and decode GB/s (higher is better). Each run takes the geometric mean
across columns in a suite. The table shows median throughput and the median
PR/base change across six alternating pairs. Speed changes get color when at
least five pairs agree on a change of 2% or more. 🟢 marks improvements and
🔴 marks regressions. Expand the comment to see individual inputs that cross
these thresholds, even when the suite average is flat. The job summaries show each
input and the artifacts contain the raw TSV files.

Run `cargo run --locked --release --example compare -- --binned-only --tsv` locally.
Omit both flags for a local comparison with the other codecs. To include
the CI inputs, run `python3 scripts/fetch_bench_data.py` with NumPy 2.3.5 and PyArrow 22.0.0
installed. Set `BINNED_BENCH_DATA` for both commands to use a directory other than `.bench-data`.
The script writes six ClickBench integer columns and four January 2024 NYC yellow taxi float
columns, each with 262,144 rows.

Use `bench/codspeed` for bare-metal microbenchmarks. Code changes already run CodSpeed
simulation on non-draft PRs.

Each walltime host also runs Divan on one pinned CPU, using the
same benchmark names and compiler flags for both builds. After warming both binaries, the
runner alternates base–PR–PR–base and PR–base–base–PR for 12 groups. Each process reports
its median of 100 samples. Each group compares the two PR timings with the two base timings.

The comment shows the median of the 12 group times for each build in µs, followed by the
percentage change from base to PR. Lower is better. 🟢 marks faster times and 🔴 marks
slower times when the medians and at least nine groups agree on a change of 2% or more.
The per-target artifacts include `paired.json` with the process medians.

## License

Apache-2.0
