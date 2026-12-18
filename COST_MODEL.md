<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
-->

# Predicting binned decode time

The model predicts nanoseconds for one warm, single-threaded pass through the
typed block unpackers, including reading lane offsets and writing output.
It assumes the lookup tables, expanded byte IDs and output buffer are ready.
It excludes allocation, container parsing, ID decompression and planning.

```rust
use binned::cost::{DecodeModel, LayoutMetrics, Output};
use binned::search::{Input, Search};

let input = [1_u64, 2, 5, 7, 1000];
let model = DecodeModel::X86_V3;
let search = Search { model, decodes: 1., ns_per_byte: 1.5 };
let encoded = search.encode(Input::U64(&input), 8192);
let layout = LayoutMetrics::from_encoded(&encoded, 8192, Output::U64);
let ns = model.predict_ns(&layout);
assert!(ns > 0.);
```

For a proposed layout, call `LayoutMetrics::from_symbols(ids, Some(widths),
max_ebits, block_size, output, tz)`. Pass `None` for Pow2. Use the maximum
passed to the decoder, including widths of unused explicit bins. Bin lower
bounds and the values of remainder bits do not affect the decoder's control flow.
ID order matters, especially for rare wide values. Use `Output::U64` for
ordered integers, including the intermediate output for f32. Converting those
ordered integers back to f32 is outside the prediction.

## Selecting a layout

`Search` accepts u64, i64, f32 and f64. The ordinary encoders retain their
existing behavior. Search evaluates the original sampled DP bins, a table
tightened to observed ranges with unused bins removed, up to 64 merged
ranges, a single range, a singleton dictionary for at most 256 distinct
values and, for u64, Pow2. On NEON, search can widen the compact
table's remainders to a shared width. That candidate keeps the same IDs
and lower bounds. It pays for every extra remainder bit in the size term.
Merging reuses the original IDs. Only the winner
is packed. The search is bounded and can miss a better partition.

The score in nanoseconds is

```text
decodes * unpack_ns + ns_per_byte * (bytes_without_ids + id_bytes)
```

Use nonnegative weights. Set `decodes` to zero to minimize size or
`ns_per_byte` to zero to minimize time. Ties favor the earlier table.
The default ID estimate uses order-zero entropy and charges no time for
expanding IDs. As in the DP learner, without the std feature the logarithm
is approximate. For raw IDs use

```rust
use binned::cost::DecodeModel;
use binned::search::{Input, Search};

let search = Search { model: DecodeModel::NEON, decodes: 1., ns_per_byte: 1.5 };
let encoded = search.encode_with(Input::U64(&[0, 1, 2]), 8192, |ids, _| ids.len() as f64);
```

An external byte codec can supply its whole-stream serialized size in bytes.
The callback is skipped for time-only search. The model always starts with
expanded IDs and never charges for decompressing them. Search
does full-column passes and materializes ordered values for signed and float
inputs. Encoding overhead can outweigh decode savings on infrequently read data.

## Sampling and replay

Build in release mode. For a fixed x86 decoder build, set
`RUSTFLAGS="-C target-cpu=x86-64-v3"` or `RUSTFLAGS="-C target-cpu=x86-64-v4"`
on supporting hardware, with default crate features. The std feature can
dispatch to AVX-512 on a v4 host even with a v3 compilation target.
AArch64 uses NEON. Select the prediction profile with `--profile` and
check the native decoder in the `backend` column. A profile never switches
the hardware used for timing.

```sh
cargo build --locked --release --example cost
target/release/examples/cost --profile m3 --seed 42 --skip 0 --count 3000 > target/a.tsv
target/release/examples/cost --profile m3 --seed 42 --skip 3000 --count 3000 > target/b.tsv
python3 scripts/fit_cost_model.py m3 target/a.tsv target/b.tsv > target/m3.rates
target/release/examples/cost --profile m3 --rates target/m3.rates \
  --data .bench-data --search 1.5 > target/columns.tsv
```

There are 9,556,992 indexed cases in the finite grid. A seed determines
an affine permutation with a stride coprime to the grid size. Case IDs
determine the random tables and values under the locked RNG version.
Shards with the same seed and disjoint position ranges visit different
indices. The first case is at position zero. Resume with the number of
completed rows as the next skip, excluding the header. The tool rejects
ranges past the end. Use `--case 5186820` to replay `grid/5186820` directly.
An index identifies a parameter combination, not
every possible sequence of 64-bit lower bounds or IDs. Distinct indices
can yield equivalent layouts, for example with one constant bin.

* Explicit tables cover 1–256 bins and maximum widths 0–64 for u64, i64
  and f64, plus 0–63 for shifted f64. Pow2 covers maximum widths 0–63.
* The ID patterns are uniform, singleton-heavy, clustered runs and a hot
  widest bin. Each case includes the last bin.
* Column lengths are 127, 1,024, 8,192, 32,771, 262,144 and 1,048,576.
  Block sizes are 7, 64, 128, 257, 1,024 and 8,192.

`--single-bin` replays 259 explicit grid cases with one bin, 262,144 rows
and 8,192-row blocks. This covers every supported width and output mode
for the one-range layout that search can propose. The case IDs belong to
the same grid, so this supplement can overlap a seeded sweep.

`--kernels` generates 180 additional cases outside the seeded grid. Each
uses 262,144 rows and 8,192-row blocks. The nine bin counts are 2, 8, 9,
16, 17, 32, 64, 65 and 256. For each, the sweep tests a dictionary, common
widths of 12 and 39, and mixed widths with peaks of 21 and 47. Each packed
input is decoded to u64, i64, unshifted f64 and f64 with a seven-bit shift.
The fitter reserves all 9- and 65-bin cases for validation.

`--data DIR` runs the comparison suite's six synthetic columns and reads
up to 262,144 rows from each little-endian `ints/*.u64` and `floats/*.f64`.
Use [the benchmark input script](scripts/fetch_bench_data.py) for the CI
columns. `--search PRICE` adds a search result after each baseline, with
one decode and the given nanoseconds per byte.

Every row checks the packed size, decompresses Pivco PHA IDs and verifies
unpacked values bitwise. `raw_bpv` includes uncompressed IDs. `entropy_bpv`
estimates compressed size and `pivco_bpv` uses actual PHA bytes with
8,192-row ID blocks. All use a 16-byte header
allowance, nine bytes per explicit bin, lane offsets and separately
byte-rounded lanes, excluding 16 bytes of allocation slack. `actual_ns`
is the median of nine warmed batches. `ape` is absolute relative time
error as a fraction. `encode_ns` is a single binned encode including
planning on suite inputs and zero for generated layouts.

On macOS, `binned_decode_cycles` and `binned_decode_instructions` come
from process counter deltas across the nine batches. The example divides
each delta by the number of complete column passes. These counts include
the small timer and counter overhead. They exclude table construction,
validation, packing and Pivco. Unavailable counters are reported as `NA`.

The fitter uses elapsed nanoseconds by default. Pass `--ghz 3.7` to fit
the measured cycles per column divided by 3.7 cycles/ns. This normalizes
to a reference clock without changing the clock on the machine. It needs
valid local cycle counts. To compare the model with counters at that
reference clock, multiply `predict_ns` by 3.7. Using a different operating
frequency can change memory latency in cycles. Verify performance on
the intended workload, particularly with large working sets.

## Parameters and validation

`DecodeModel::features` expands CPU-independent counts in the order of
[`TERMS`](src/cost.rs). Time is the dot product with the public `ns` array.
The terms distinguish zero, narrow and wide reads, shifted floats, signed
setup, NEON singleton probes and 16-row paths, the 64-entry lookup boundary,
BMI2 float scans in groups of 256, tails, blocks and remainder traffic.
The decoder and the metrics share these decisions.

* With at least 128 copies of one ID in a block, its width selects a fill,
  a byte-aligned loop or a shared bit cursor with one- or two-word reads.
  A repeated ID with a nonzero width still consumes remainder bits.
* On little-endian NEON, complete groups of 16 integers and unshifted
  floats can use 32-bit gathers up to 25 extra bits. A field might start
  seven bits into its first byte. The model charges separately for the
  extra table lookups when a gather needs more than 64 width entries.
  For blocks of at least 256 rows, the decoder can check that all IDs are
  below 64 or use a two-register lookup if widths after ID 31 are zero.
* A block of at least 256 rows with different IDs can use the NEON
  shared-cursor kernel if the table through the highest ID has one width
  in 1–57. Narrow integers retain the gather when the table fits in 64
  entries. Each quad reads the four lanes at the same bit offset, masks
  and adds the four lower bounds, and writes directly to the destination.
  The final one to three values still use lane zero.
* On zero-width blocks of at least 256 rows, NEON and AVX2 can hold eight
  lower bounds in registers. AVX-512F holds 16. Each path checks the full
  ID range first. For larger float dictionaries with at least 1,024 rows,
  NEON converts 256 entries once and then uses integer lookups. For
  AVX-512F floats with 1–57 extra bits and IDs below eight, two quads
  share a vector of bit positions and one gather. AVX2 retains the
  existing variable-width float decoder.
* Above 57 bits, two widely separated probes can select a whole block of
  128-bit reads. Otherwise each 16-row group checks its own widest field.
  A wrong guess affects speed only.

The cache approximation counts IDs, lane data, offsets, eight output bytes
per row and 17 lookup bytes per active bin. For each cache level the spill
term is traffic times `max(0, 1 - capacity / footprint)`. Coefficients are
incremental. This is a warm streaming approximation. It cannot capture cold
misses, multicore contention, frequency changes or scheduling.

Override effective L1d, L2 and last-level capacities in bytes with
`--cache 131072,16777216,16777216` or `model.cache_bytes`. Use the same
capacities for fitting and replay. The fitter requires NumPy and emits a
whitespace-separated `ns` array for `--rates`. It fits relative time errors
with nonnegative regularized least squares and downweights outliers.
Unobserved terms retain their starting estimates. The script rejects
mixed profiles, conflicting cache sizes and duplicate samples. Use
`--median-repeats` to combine repeated measurements of identical layouts
into one observation per case. Regenerate older TSVs and rate files
when the feature list changes. The current 35-term vector adds
`uniform_int`, `uniform_float`, `register_dict` and `register_float`.
The last term prices the AVX-512F small-table float path.

### Calibration after the decoder changes

These measurements used the decoder changes on top of 52155f2, before
the subsequent encoder updates on develop. Refit on your target build
before relying on the reported errors.

The M3 Max profile uses a 3.7 GHz reference clock. The fit uses the
median cycle count from three passes over 6,000 grid cases, 259 single-bin
cases and 180 kernel cases. The fitter holds out grid IDs divisible by
five and the 9- and 65-bin kernel tables. The next 1,000 positions and
the ten real columns are separate checks. No measured real column
contributes to the fit.

```sh
cost=target/release/examples/cost
for i in 1 2 3; do
  export PADDING=$(printf '%0*d' "$((73*i))" 0)
  "$cost" --seed 42 --count 6000 > "target/run-$i.tsv"
  "$cost" --kernels > "target/kern-$i.tsv"
  "$cost" --single-bin > "target/single-$i.tsv"
  "$cost" --data .bench-data > "target/real-$i.tsv"
  "$cost" --seed 42 --skip 6000 --count 1000 > "target/unseen-$i.tsv"
done
python3 scripts/fit_cost_model.py m3 --ghz 3.7 --median-repeats \
  target/{run,kern,single}-{1,2,3}.tsv > target/m3.rates
```

| M3 Max absolute error | Cases | Median cycles | P90 cycles | Median time | P90 time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fit | 5,149 | 3.21% | 9.98% | 3.52% | 10.95% |
| Held out | 1,290 | 2.99% | 10.04% | 3.37% | 11.28% |
| Next grid positions | 1,000 | 3.09% | 10.71% | 4.46% | 14.48% |
| Real columns | 10 | 6.34% | 12.43% | 4.62% | 13.03% |

Cycle error compares predicted ns times 3.7 with the median measured
cycle count. Time error compares the same prediction in ns with the
median elapsed time at the actual clock. The distinction matters when
the effective frequency changes. On a separate series of runs, an
elapsed-time fit had 6.64% median held-out error and 7.83% median error
on the next 1,000 positions. One later pass on the ten columns had
26% median error using that elapsed-time fit. Recalibrate for the
intended hardware and operating conditions.

### Earlier calibration on other CPUs

The other profiles retain coefficients from the earlier decoder. Their
new paths use provisional estimates until new native measurements are
available. The errors below apply to the earlier decoder only.

| Profile | CPU | Calibration / held out | Median absolute error | P90 |
| --- | --- | ---: | ---: | ---: |
| neon | Neoverse V1 | 11 / 5 columns | 3.65% | 6.30% |
| x86_v3 | AMD EPYC 7R13 | 11 / 5 columns | 0.27% | 0.88% |
| x86_v4 | Intel Xeon Platinum 8488C | 11 / 5 columns | 1.49% | 1.75% |

These profiles used the
[benchmark artifacts for 52155f2](https://github.com/spiraldb/binned/actions/runs/49581450226).
Those small samples cover only 262,144-row columns with 8,192-row blocks.
They provide limited evidence for short blocks, rare kernels and cache
effects. To fit from CI, generate a matching `--data` TSV without search
and pass the corresponding artifact's `--ci head.tsv` to the fitter. Use
the same decoder revision for both files.
The fitter matches input names and checks raw bits per value before converting GB/s
to nanoseconds. The five held-out columns are EventTime, RegionID,
SearchPhrase.dict, fare_amount and trip_distance.

For fresh samples, the manual **Benchmark Binned** workflow accepts
`cost_samples`, `cost_seed` and `cost_skip`. The default sample count of zero
skips calibration. The Intel runner measures v3 and v4 separately with
runtime dispatch disabled. Graviton measures NEON. Each profile gets
grid, kernel and real-column TSVs plus a fitted rates file in the artifact.

## Specialized kernels

These measurements isolate the incremental effect of the shared-cursor,
dictionary and width-table changes. Both versions already include the
initial NEON changes. The runs used an Apple M3 Max,
default Cargo release settings and the same `cost` example on both
versions. Seven pairs alternated executable order and varied the environment
length. The table averages the median ns/row of each equal-sized case.
All compressed sizes matched. Pivco ID expansion was outside the timer.

| Input | Cases | Earlier ns/row | Specialized ns/row | Time change |
| --- | ---: | ---: | ---: | ---: |
| Float dictionaries, 2 or 8 bins | 4 | 0.279 | 0.196 | −29.6% |
| Float dictionaries, 9–256 bins | 14 | 0.280 | 0.215 | −23.3% |
| Integer dictionaries, all sizes | 18 | 0.206 | 0.207 | +0.2% |
| Equal widths, all outputs | 72 | 0.650 | 0.510 | −21.6% |
| Mixed widths, all outputs | 72 | 0.653 | 0.659 | +0.9% |
| ClickBench integers | 6 | 0.383 | 0.368 | −4.0% |
| NYC taxi floats | 4 | 0.809 | 0.814 | +0.7% |
| All real columns | 10 | 0.553 | 0.546 | −1.3% |

The default learned tables rarely have equal widths. The largest real
improvement came from RegionID (11.1% less time). Only two rows used
ID 64, so most blocks could use a smaller width lookup. An independent
in-process comparison also found a 1.3% overall reduction and a 1.0%
increase on taxi floats. These small changes are sensitive to machine
load and code placement. Compare paired runs on the same host. Native
x86-v3, x86-v4 and other Arm timings are still needed.
