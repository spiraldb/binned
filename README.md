# binned

Binned numeric compression for Rust. `binned` splits each value in a column into a one-byte
**bin ID** and a small **remainder** within that bin. The bin IDs compress well with any byte
entropy coder, such as rANS or Zstd. The remainders are bit-packed into four interleaved lanes
that decode without branches. The crate is `no_std` + `alloc`.

![Seven values split into bin IDs and remainder bits, then stored as metadata, bin_ids, raw_lane_offsets and raw_bits](docs/format-v1/example.svg)

## Usage

```rust
use binned::{DEFAULT_BLOCK_SIZE, ValueType, encode_u64_learned};

let values: Vec<u64> = (0..10_000).map(|i| (i * 7919) % 5_000).collect();
let encoded = encode_u64_learned(&values, DEFAULT_BLOCK_SIZE);

// `bin_ids` holds one byte per row, ready for an entropy coder.
assert_eq!(encoded.bin_ids.len(), values.len());

// Check the stored column, then decode it without `unsafe`.
let column = encoded
    .parts(ValueType::U64, DEFAULT_BLOCK_SIZE as u32)
    .validate()?;
assert_eq!(column.decode_u64()?, values);
# Ok::<(), binned::FormatError>(())
```

The encoders cover `u64`, `i64`, `f32` and `f64`, and the format also defines narrower integers
and `f16`. `validate` checks every structural rule of the format. `check_values` also decodes
the column and checks every row.

## How it works

Each value maps to an ordered `u64` that sorts like the original, so range predicates can run
on bin IDs. Floats can first drop trailing zero mantissa bits that every value shares.

Two kinds of bin table share one remainder layout:

- **Pow2**: implicit bins `0, 1, 2..3, 4..7, …` for non-negative integers. The table costs no
  bytes, and a value's bin is one `leading_zeros`.
- **Explicit**: up to 256 bins learned from a sample by dynamic programming. They fit clusters,
  negative numbers and floats.

Rows are grouped into blocks, `8,192` by default, that decode independently. Inside a block,
rows go round four lanes, so a decoder reads four rows at a time with four bit cursors. A small
offset table gives `O(1)` seeking to any block.

## Format

[`FORMAT.md`](FORMAT.md) specifies every byte and bit of **format v1**, with a diagram beside
each part. The [illustrated guide](https://spiraldb.github.io/binned/format-v1.html) collects the
same diagrams on one page, with a playground that encodes your own values in the browser.
Format v1 is defined but not yet frozen: `-unstable` releases may still change it. The test
vectors in [`tests/fixtures/v1`](tests/fixtures/v1) show its exact bytes.

## Platforms

Every SIMD path writes and reads the same bytes as the scalar code.

- **x86-64**: AVX2 and AVX-512 speed up Pow2 encoding. BMI2, AVX2 and AVX-512 (with
  VBMI2 for integers) speed up decoding.
- **AArch64** (little-endian): NEON encodes Pow2 values below `2^29`. SVE packs all four lanes
  together when vectors are at least 256 bits wide. 128-bit SVE uses the NEON path. NEON also
  speeds up decoding.

Enable the `std` feature to detect the x86-64 extensions and SVE at run time. Without it, select
them at compile time, for example with `-C target-feature=+sve`.

## Benchmarks

### Compare codecs locally

```bash
cargo run --locked --release --example compare
```

Add `--binned-only --tsv` for Binned alone, as tab-separated output. To include the CI inputs,
first run `python3 scripts/fetch_bench_data.py` with NumPy 2.3.5 and PyArrow 22.0.0 installed.
It writes six ClickBench integer columns and four January 2024 NYC yellow taxi float columns,
each with 262,144 rows. Set `BINNED_BENCH_DATA` for both commands to use a directory other than
`.bench-data`.

### Compare a pull request

Apply `bench/all` to a same-repository PR to compare Binned against the first parent of its
merge build. One Intel host runs x86_v3 (AVX2), x86_v4 (AVX-512) and x86_64, a
build with no target flags and the `std` feature. One Graviton host runs NEON
and SVE. Both revisions use the same driver and inputs. Builds finish before timing starts on a
single pinned CPU per host.

The `2k blocks` rows encode 2,048-value blocks, as Vortex does, and the others 8,192-value blocks.

The PR comment shows bits per value including raw byte IDs (lower is better) and encode and
decode GB/s (higher is better). Each run takes the geometric mean across columns in a suite.
The table shows median throughput and the median PR/base change across six alternating pairs.
Speed changes get color when at least five pairs agree on a change of 2% or more. 🟢 marks
improvements and 🔴 marks regressions. Expand the comment to see individual inputs that cross
these thresholds, even when the suite average is flat. The job summaries show each input and
the artifacts contain the raw TSV files.

### Microbenchmarks

Use `bench/codspeed` for bare-metal microbenchmarks. Code changes already run CodSpeed
simulation on non-draft PRs.

Each walltime host also runs Divan on one pinned CPU, using the same benchmark names and
compiler flags for both builds. After warming both binaries, the runner alternates
base–PR–PR–base and PR–base–base–PR for 12 groups. Each process reports its median of 100
samples. Each group compares the two PR timings with the two base timings.

The comment shows the median of the 12 group times for each build in µs, followed by the
percentage change from base to PR. Lower is better. 🟢 marks faster times and 🔴 marks slower
times when the medians and at least nine groups agree on a change of 2% or more. The per-target
artifacts include `paired.json` with the process medians.

## License

Apache-2.0
