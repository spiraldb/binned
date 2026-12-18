<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
-->

# Comparing Binned remainder layouts

Keep the production four-lane format as the default. On the Apple M3 Max,
separating rare, scattered remainders wider than 57 bits helped on real
float columns. It hurt some synthetic workloads. Adding more independent
lanes brought little benefit over a comparable four-lane loop.

The [experiment](examples/cost/layouts/mod.rs) lives in the cost example.
It makes no changes to the [wire format](FORMAT.md). It encodes the column
once, freezes row order, bin boundaries, widths and IDs, then packs and
decodes each representation. Pivco PHA runs once per column for the size
and round-trip check. **Only Binned unpacking is timed.**

The historical timings below used a local build based on 52155f2.
Encoder and decoder changes can affect both the selected tables and
the relative timings. Re-run the experiments on the target revision.

## Real columns

These measurements used six ClickBench integer columns and four January
2024 NYC taxi float columns, each with 262,144 rows and 8,192-row blocks.
The table includes compressed IDs, table bytes, offsets, padding and any
exception records. The size and time changes are relative to production.
All rates are per row. Lower is better.

| Layout | Bits | Size change | Warm ns | Time change | Cycles | Instructions | ns after 64 MiB sweep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Production four lanes | 14.8356 | — | 0.392 | — | 1.46 | 9.76 | 0.445 |
| Four-lane control | 14.8356 | 0% | 0.632 | +61.4% | 2.34 | 15.48 | 0.665 |
| Eight lanes | 14.8528 | +0.116% | 0.624 | +59.3% | 2.31 | 15.41 | 0.676 |
| Sixteen lanes | 14.8870 | +0.346% | 0.969 | +147.4% | 3.57 | 17.57 | 1.068 |
| Grouped by width | 14.8739 | +0.258% | 1.824 | +365.5% | 6.72 | 21.80 | 1.837 |
| Four lanes with exceptions | 14.8493 | +0.092% | 0.380 | −3.0% | 1.41 | 9.40 | 0.426 |
| Four lanes with block maxima | 14.8366 | +0.007% | 0.388 | −0.9% | 1.45 | 9.60 | 0.443 |

The hybrid reduced total warm time in all seven runs, by 2.6% to 3.3%.
The integer columns used the unchanged production path. On the four
float columns the reduction was 5.1%. Substituting a second local sample
of those four columns gave an 8.0% reduction on the floats over three runs.

| Taxi column | Exceptions | Hybrid size change | Hybrid time change |
| --- | ---: | ---: | ---: |
| fare_amount | 661 | +0.401% | −6.4% |
| tip_amount | 0 | +0.018% | −3.4% |
| total_amount | 1,269 | +0.205% | −7.3% |
| trip_distance | 0 | +0.010% | −3.3% |

Two tables included wide bins that never occurred. Their improvement
came from avoiding wide-field checks. Tightening unused bins at encode
time can already address this within the current format.

## When exceptions help

The production NEON decoder can take the wide path for an entire group
of 16 if one value needs more than 57 bits. Scattering a few such values
across many groups makes the checks and wide reads expensive. Clustering
them leaves most groups on the cheaper path.

The controlled sweep uses 127 ordinary bins and one 63-bit bin, with
32 blocks of 8,192 values. Each rate replaces a subset of the same
ordinary values. The random pattern distributes exceptions over the
column. The clustered pattern puts them at the start of each block.
The last component of each case name is the average count per block.

| Ordinary width and output | Exceptions per block | Scattered time change | Clustered time change | Scattered size change |
| --- | ---: | ---: | ---: | ---: |
| 16-bit, u64 | 64 | −21.2% | −14.0% | +0.58% |
| 48-bit, f64 | 64 | −10.0% | −1.4% | +0.24% |
| 48-bit, f64 | 256 | −16.8% | −0.5% | +0.96% |
| 48-bit, f64 | 4,096 | +7.2% | +16.1% | +14.15% |

Across the first 1,000 grid positions with seed 7301, the hybrid **added
0.5% time and 3.2% bytes**. The block maximum control saved 6.0% time
for 1.17% more bytes, mostly on small blocks. At 8,192 rows per block
both were within 0.1% of production time on that grid subset. Small
blocks make offset overhead especially important. With eight lanes the
size increase was 17.85% across the grid versus 0.11% at 8,192 rows.

For an encoder decision, count both the number of wide rows and the
number of 16-row groups they touch. Compare the expected work saved
against the repair cost and actual extra bytes. The experiment leaves
this choice open for measurements on other CPUs.

## Representations

* **native4** uses the production typed decoder and its normal dispatch.
* **control4, lanes8, lanes16** share one portable unpack loop specialized
  for 4, 8 or 16 cursors. Complete groups go round-robin, with the tail
  on lane zero. Each lane has a 32-bit byte offset and ends at a byte
  boundary. The four-lane packer checks every byte against production.
  Eight lanes saved 1.3% against this control when warm. Production has
  additional SIMD and repeated-ID optimizations. The comparison does
  not establish the performance of a future hand-tuned eight-lane SIMD
  implementation.
* **widths** groups remainders by nonzero bit width within each block.
  It stores one 32-bit block offset and a 16-bit count per distinct
  nonzero table width. Full groups of 1,024 use FastLanes. Each tail
  ends on a 64-bit boundary. The timed decoder unpacks into scratch
  space, then follows the IDs to restore order and add lower bounds.
* **hybrid57** uses production unchanged if the table maximum is at
  most 57. Otherwise wider fields consume zero bits in the main stream.
  Each exception stores its block-local 16-bit row and its full 64-bit
  ordered value. A 32-bit offset per block indexes the patch list.
  Decoding includes writing repairs and converting them to the output
  type. Both the lane and patch offset arrays include a final end offset.
* **bounds4** keeps the original payload and adds a one-byte maximum
  width per block, read inside the timed loop.

The common size convention is the [cost example's](COST_MODEL.md)
16-byte header allowance and nine bytes per explicit bin. The layout
is known to the experiment. No additional container tag is priced.
Offset arrays include their end entry. Readable allocation slack is
excluded consistently. These are in-memory prototypes for the sampled
block sizes, up to 8,192 rows.

## Reproduce

Build the example and fetch the pinned columns with the repository
input script. Run on a quiet machine with a fixed CPU configuration.

```sh
cargo build --locked --release --example cost
python3 scripts/fetch_bench_data.py
run=target/release/examples/cost
for i in 1 2 3 4 5 6 7; do
  export LAYOUT_PADDING=$(printf '%0*d' "$((73*i))" 0)
  "$run" --layouts --data .bench-data --rounds 15 > "target/warm$i.tsv"
done
python3 scripts/layout_report.py --prefix real/ target/warm*.tsv
python3 scripts/layout_report.py --prefix real/ --by-input target/warm*.tsv
for i in 1 2 3; do
  "$run" --layouts --data .bench-data --rounds 5 --evict-mib 64 > "target/cold$i.tsv"
  "$run" --layouts --exceptions --rounds 7 > "target/exceptions$i.tsv"
done
python3 scripts/layout_report.py --prefix real/ target/cold*.tsv
python3 scripts/layout_report.py --by-input target/exceptions*.tsv
"$run" --layouts --seed 7301 --skip 0 --count 1000 --rounds 3 > target/layout-grid.tsv
python3 scripts/layout_report.py target/layout-grid.tsv
```

Each round shuffles the order and repeats it in reverse. Each input
and layout gets two samples per round. A warm sample follows an untimed
decode and processes at least 262,144 rows by repetition. With
`--evict-mib` each sample follows a write sweep over a separate buffer
and decodes once. This probes cache sensitivity without claiming a
particular cache miss count. Time excludes allocations, packing,
lookup table construction and verification. Every output is checked
bitwise before timing, including floating-point values.

On macOS the tool reads process cycles and instructions through
`proc_pid_rusage` around each batch. Counts include the small sampling
overhead. Missing counters appear as `NA`. The report takes the median
within each process, the median across processes for each input, then
weights by rows. The varying environment length samples different
stack placements.

The manual **Benchmark Binned** workflow can run the experiment
with `compare_layouts` on NEON, x86-v3 and x86-v4 hosts. Each CPU
artifact includes the raw layout TSV, exception sweep, table-span
results and real-data summary. The results above are local Apple M3 Max measurements only.

## One bin table per block or per array?

Keep the four-lane blocks at 8,192 rows and vary how many consecutive
blocks share one learned table. The [table experiment](examples/cost/layouts/tables.rs)
relearns bins independently for each group, so IDs can have different
meanings in successive groups. A predicate on IDs would also need to
consult the corresponding table. The production format still has one
table per array.

```sh
cargo run --release --locked --example cost -- --tables --data .bench-data --rounds 12 > target/tables.tsv
```

Each span is tested twice. The ordinary learner uses its usual sampling
stride. The compact variant then drops unused bins, tightens the remaining
ranges to the observed values and repacks. All groups use the same float
shift. One PHA stream compresses the concatenated IDs with 8,192-row
blocks. Its actual bytes count toward size. Decode timing starts from
expanded IDs and includes building each group's lookup table and writing
typed results. Every output is checked bitwise. The prototype charges
nine bytes per bin, the actual lane offsets and payload, and an assumed
16-byte header per group for metadata and indexing. Allocation slack and
host-container alignment are excluded.

On the same ten M3 Max benchmark columns, the compact results were as
follows. Each figure uses the median of seven runs per input, with
24 timed decodes per run. Encoding time covers bin learning, packing
and compaction on ordered values, excluding PHA and input conversion.

| Rows per table | Bits/value | Size change | Decode ns/row | Decode time change | Encode ns/row |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 262,144 | 14.817 | — | 0.379 | — | 7.53 |
| 131,072 | 14.797 | −0.1% | 0.379 | +0.2% | 8.02 |
| 65,536 | 14.738 | −0.5% | 0.379 | +0.1% | 9.07 |
| 32,768 | 14.431 | −2.6% | 0.380 | +0.5% | 11.26 |
| 16,384 | 14.215 | −4.1% | 0.384 | +1.4% | 15.40 |
| 8,192 | 14.082 | −5.0% | 0.391 | +3.2% | 17.61 |

### Recheck on the updated encoder

With the decoder and encoder from 660f43f, three runs of the same
`--tables` command on an M3 Max reproduced the size results. Taking the
median time per column and averaging the ten real columns gave
0.378 ns/row for a compact shared table, 0.3785 ns/row at 32,768 rows
and 0.391 ns/row at 8,192 rows. The 32,768-row span saved 2.6% in
size with a 0.2% timing difference, too small to establish a change
in speed. The 8,192-row span saved 5.0% and took 3.6% longer to decode.

### Where the bytes went in the original experiment

At 8,192 rows per table, remainder payload fell by 1.50 bits/value.
Tables and headers added 0.48 bits/value and IDs added 0.28 bits/value.
Without compaction, local tables saved only 1.3% against the ordinary
shared table. The 8,192-row compact tables saved 7.4% on taxi floats
but added 3.1% on ClickBench integers. Shuffling all ten columns with
the same NumPy seed-42 permutation turned the overall 5.0% saving into
a 2.9% size increase.

Choosing the smaller of the compact shared and 8,192-row layouts per
column would have saved 6.2% overall for 2.2% more decode time. Trying
all six spans raised the size saving to 6.5%. This is a retrospective
comparison and excludes the cost of searching. The largest wins were
on total_amount (14.9%) and tip_amount (11.9%). A useful encoder test
is whether the local reduction in remainder bits covers both the extra
metadata and the change in ID size.
